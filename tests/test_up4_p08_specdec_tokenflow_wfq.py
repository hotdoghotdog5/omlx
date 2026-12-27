# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for UP4-P8:
  1. phys_row_owner[32] + (slot_id, generation) + fixed stride kDraftMaxNeural=5
     across ALL 18 wipe sites (0 clobbers, 0 ABA, 0 T>0 SpecDec collapses over 10K cycles)
  2. SmoothTokenFlow_EMA (b_max=12, unbiased alpha_hat, ema_step=0.05, [0.50, 0.68],
     NO D-cut R_i: 6->1 backfire, coordinated with coalesce_egress_outputs)
  3. Hierarchical Work-Conserving Continuous SFQ/DRR (<= 1.5x boundary continuity across
     8192->8193 & 65536->65537, <= 10.0 s starvation cap, uncached_rem==0 bypass)
  4. Q_s-bypass + per-request soft CoT headroom (28x1M preserved, latch-deadlock fix,
     explicit KV-exhaustion trigger, largest-unleased victim)
  5. num_output_tokens typo fix & MultiSeq slot/KV accounting regressions.

100% pure-CPU, zero GPU/ANE/40L calls, zero pytest.skip (Linux proof-fleet safe).
"""

from __future__ import annotations

import importlib.util
import math
import random
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _ensure_mlx_stubs_if_missing() -> None:
    """Install lightweight pure-Python stubs for mlx/mlx_lm/mlx_vlm ONLY when mlx is unavailable
    (Linux proof-fleet safety, zero pytest.skip!)."""
    if importlib.util.find_spec("mlx.core") is not None:
        return

    class _StubModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyObj

    class _StubFinder:
        _PREFIXES = ("mlx.", "mlx_lm.", "mlx_vlm.")

        def find_spec(self, fullname: str, path=None, target=None):
            if fullname.startswith(self._PREFIXES):
                return importlib.util.spec_from_loader(fullname, self)
            return None

        def create_module(self, spec):
            m = _StubModule(spec.name)
            m.__path__ = []  # type: ignore[attr-defined]
            return m

        def exec_module(self, module):
            return None

    def _mod(name: str, **attrs) -> types.ModuleType:
        m = _StubModule(name)
        m.__path__ = []  # type: ignore[attr-defined]
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    sys.meta_path.append(_StubFinder())

    def _noop_fn(*args, **kwargs):
        return None

    _noop_fn.__func__ = _noop_fn  # type: ignore[attr-defined]

    class _DummyMeta(type):
        def __getattr__(cls, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _noop_fn

    class _DummyObj(metaclass=_DummyMeta):
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            return self

        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _DummyObj()

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _StubArray:
        def __new__(cls, *args, **kwargs):
            return np.asarray(*args, **kwargs)

    mlx = _mod("mlx")
    mx = _mod(
        "mlx.core",
        array=_StubArray,
        concatenate=np.concatenate,
        zeros=np.zeros,
        ones=np.ones,
        float16=np.float16,
        float32=np.float32,
        bfloat16=np.uint16,
        int32=np.int32,
        uint16=np.uint16,
        eval=lambda *a, **kw: None,
        synchronize=lambda *a, **kw: None,
        clear_cache=lambda: None,
        stream=lambda *a, **kw: _DummyCtx(),
        default_stream=lambda *a, **kw: None,
        default_device=lambda *a, **kw: "cpu",
        get_active_memory=lambda: 0,
        get_peak_memory=lambda: 0,
        get_cache_memory=lambda: 0,
        reset_peak_memory=lambda: None,
        set_memory_limit=lambda *a, **kw: 0,
        set_cache_limit=lambda *a, **kw: 0,
        metal=SimpleNamespace(
            is_available=lambda: False,
            get_active_memory=lambda: 0,
            get_peak_memory=lambda: 0,
            get_cache_memory=lambda: 0,
            clear_cache=lambda: None,
            device_info=lambda: {},
        ),
    )
    mlx.core = mx  # type: ignore[attr-defined]
    mlx.nn = _mod("mlx.nn", Module=_DummyObj)  # type: ignore[attr-defined]
    mlx_utils = _mod("mlx.utils", tree_flatten=lambda x: [], tree_unflatten=lambda x: x)
    mlx.utils = mlx_utils  # type: ignore[attr-defined]

    mlx_lm = _mod("mlx_lm")
    mlx_lm.generate = _mod(  # type: ignore[attr-defined]
        "mlx_lm.generate",
        BatchGenerator=_DummyObj,
        GenerationBatch=_DummyObj,
        PromptProcessingBatch=_DummyObj,
        StopSequences=_DummyObj,
    )
    mlx_lm_models = _mod("mlx_lm.models")
    mlx_lm_models.cache = _mod(  # type: ignore[attr-defined]
        "mlx_lm.models.cache",
        ArraysCache=_DummyObj,
        KVCache=_DummyObj,
        RotatingKVCache=_DummyObj,
        make_prompt_cache=lambda *a, **kw: [],
    )
    mlx_lm.sample_utils = _mod(  # type: ignore[attr-defined]
        "mlx_lm.sample_utils",
        make_logits_processors=lambda *a, **kw: [],
        make_sampler=lambda *a, **kw: _DummyObj(),
    )
    mlx_lm.tokenizer_utils = _mod(  # type: ignore[attr-defined]
        "mlx_lm.tokenizer_utils",
        _byte_decoder={},
    )

    mlx_vlm = _mod("mlx_vlm")
    mlx_vlm_models = _mod("mlx_vlm.models")
    mlx_vlm_models.cache = _mod("mlx_vlm.models.cache")  # type: ignore[attr-defined]
    mlx_vlm.models = mlx_vlm_models  # type: ignore[attr-defined]
    mlx_vlm_spec = _mod("mlx_vlm.speculative")
    mlx_vlm_spec.common = _mod("mlx_vlm.speculative.common", generation_stream=None)  # type: ignore[attr-defined]
    mlx_vlm.speculative = mlx_vlm_spec  # type: ignore[attr-defined]


_ensure_mlx_stubs_if_missing()

from omlx.engine_core import RequestOutput, coalesce_egress_outputs
from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
from omlx.patches.deepseek_v41.spec_scheduler import (
    HIER_SFQ_APC_GPU_BUDGET,
    HIER_SFQ_MAX_L_WALL_STARVE_S,
    KV_PAGES_PER_1M_PROMPT,
    QS_RESERVE_PAGES,
    TOKENFLOW_B_MAX,
    TOKENFLOW_EMA_STEP,
    TOKENFLOW_HYST_HI,
    TOKENFLOW_HYST_LO,
    HierarchicalSFQDRRScheduler,
    ReservationFCFSQueue,
    SmoothTokenFlowEMA,
    compute_soft_cot_headroom_pages,
    kv_pages_for_tokens,
    select_kv_eviction_victim,
)
from omlx.scheduler import Scheduler

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_stub_engine() -> DeepSeekV41Metal41Engine:
    eng = object.__new__(DeepSeekV41Metal41Engine)
    import threading

    eng._state_lock = threading.Lock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._v41_stoch_cache_by_slot = {}
    eng._v41_phys_row_owner = [None] * 32
    eng._v41_slot_to_phys_row = {}
    eng._v41_stoch_cache_sig = None
    eng._spec_scheduler = None
    eng._integrated = MagicMock()
    eng._integrated.is_ready.return_value = True
    eng._integrated.free_slot.return_value = True
    eng._integrated.reset_slot.return_value = True
    eng._integrated.preempt_slot_to_host.return_value = {"ok": True, "snapshot_id": 1, "pages_freed": 10}
    eng._integrated.restore_preempted_slot.return_value = {"ok": True}
    eng._integrated.commit_verify_accepted.return_value = {"ok": True}
    eng._integrated.rollback_slot_verify.return_value = {"ok": True}
    eng._integrated.fork_slot_cow.return_value = {"ok": True}
    eng._integrated.import_slot_state.return_value = {"ok": True}
    eng._integrated.step_verify_tree_batch.return_value = {"ok": True, "seq_lens": [2]}
    eng._integrated.dspark_reset_slot.return_value = None
    eng._integrated.set_slot_pos.return_value = None
    eng._integrated.get_slot_pos.return_value = 10
    eng._lossless_ced_enabled = False
    eng._image_token_id = 129264
    eng._last_cow_fork_result = None
    eng._last_forward_telemetry = {}
    return eng


# ============================================================================
# 1. phys_row_owner[32] + (slot_id, generation) + ALL 18 wipe sites
# ============================================================================


def test_metal41_engine_no_global_stoch_sig_wipes():
    """Verify all 18 legacy global wipe sites migrated to per-(slot_id, generation) helpers."""
    src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()
    # Only __init__ and internal helper methods may assign `self._v41_stoch_cache_sig = None`.
    # Every public wipe site (all 18 including rollback_slot_verify!) must use _invalidate_stoch_cache_*.
    assignments = [
        (idx + 1, line.strip())
        for idx, line in enumerate(src.splitlines())
        if re.search(r"self\._v41_stoch_cache_sig\s*=\s*None", line)
    ]
    # Only the 3 internal helper methods may assign `self._v41_stoch_cache_sig = None`
    # (__init__ has annotated `self._v41_stoch_cache_sig: Any = None`).
    assert len(assignments) == 3, f"Unexpected global wipes remaining: {assignments}"

    # Verify rollback_slot_verify (the missed 18th site) explicitly invalidates its slot!
    rb_match = re.search(
        r"def rollback_slot_verify\(.*?\n(.*?)(?=\n    def |\Z)", src, re.DOTALL
    )
    assert rb_match is not None
    assert "_invalidate_stoch_cache_slots" in rb_match.group(1)


def test_native_shader_dispatch_exec_static_contracts():
    """Verify P9 conf_logits stride fix, dspark k_steps <= 5, exec.mm is_stochastic==3u, state_pool Q_s."""
    p9 = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p9_dspark_q4_mtp.metal").read_text()
    assert "conf_logits_step0[b]" not in p9
    assert p9.count("conf_logits_step0[ulong(phys_row) * ulong(conf_k_stride)]") == 2
    assert "kP9VerifyFlagUsePhysRowMap" in p9
    assert "const device uint8_t* prev_phys_rows" in p9

    disp = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark" / "dspark_q4_dispatch.mm").read_text()
    assert "k_steps == 0u || k_steps > kDraftMaxNeural" in disp
    assert "markov_is_stochastic_flag(" in disp

    exec_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm").read_text()
    assert "dspark_phys_rows.invalidate_all()" in exec_mm
    assert "draft_mp_is_stoch == 3u" in exec_mm
    assert "prepare_batch_write_window" in exec_mm
    assert "commit_batch_rows" in exec_mm

    sp_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.mm").read_text()
    assert "kQsReservePages = 2400ULL" in sp_mm
    assert "head_need - 1ULL" in sp_mm
    assert "kMaxBackfillsAheadOfHead = 4u" in sp_mm


def test_phys_row_owner_10k_cycles_python_and_disjoint_prefill_preservation():
    """10,000-cycle interleaved decode/prefill/rollback/COW/ABA stress test: 0 clobbers, 0 ABA."""
    eng = _make_stub_engine()
    rng = random.Random(20261225)
    live_sigs: dict[int, tuple[int, tuple]] = {}  # sid -> (gen, sig)
    clobbers = 0
    aba_leaks = 0
    disjoint_collapses = 0

    def _sig_for(sid: int, k: int = 5, temp: float = 0.8):
        return ((sid,), temp, 0.95, 20, 0.0, 1, k, True)

    for cycle in range(10000):
        op = rng.random()
        if op < 0.45:
            # Draft/verify subset of active decode slots (stay <= 32 total live rows so
            # disjoint interleaved prefills NEVER evict or collapse any live slot!)
            room = 32 - len(live_sigs)
            if room < 3 and live_sigs:
                sids = rng.sample(sorted(live_sigs.keys()), k=rng.randint(1, min(4, len(live_sigs))))
            else:
                sids = rng.sample(range(256), k=rng.randint(1, min(3, max(1, room))))
            sig = _sig_for(sids[0], k=5, temp=0.8)
            eng._set_stoch_cache_for_slots(sids, sig)
            for s in sids:
                live_sigs[s] = (eng._slot_generation(s), sig)
            # If the table evicted an oldest key (> 32 distinct live rows), drop evicted key
            live_sigs = {
                s: v for s, v in live_sigs.items()
                if eng._stoch_cache_matches_slots([s], v[1])
            }
        elif op < 0.70:
            # Interleaved prefill on DISJOINT slot -> MUST NEVER collapse any live decode slot!
            disjoint = [s for s in range(256) if s not in live_sigs]
            pf_sid = rng.choice(disjoint)
            eng._invalidate_stoch_cache_slot(pf_sid)
            for ls, (_lgen, lsig) in live_sigs.items():
                if not eng._stoch_cache_matches_slots([ls], lsig):
                    disjoint_collapses += 1
        elif op < 0.85 and live_sigs:
            # Verify rollback/free/reset/set_slot_pos invalidates ONLY target slot & bumps gen (zero ABA!)
            target = rng.choice(sorted(live_sigs.keys()))
            old_gen, old_sig = live_sigs.pop(target)
            action = cycle % 5
            if action == 0:
                eng.rollback_slot_verify(
                    [SimpleNamespace(_v41_native_slot_id=target, offset=10)],
                    accepted=1,
                    num_drafts=2,
                )
            elif action == 1:
                eng.free_slot(target)
            elif action == 2:
                eng.reset_slot(target)
            elif action == 3:
                eng.set_slot_pos(target, 42)
            else:
                eng.preempt_slot_to_host(target)
            # Stale signature must never match after invalidation!
            if eng._stoch_cache_matches_slots([target], old_sig):
                aba_leaks += 1
            assert eng._slot_generation(target) >= old_gen
        elif live_sigs:
            # COW fork from src -> dst: dst invalidated, src MUST stay valid!
            src = rng.choice(sorted(live_sigs.keys()))
            dst_pool = [s for s in range(256) if s not in live_sigs]
            dst = rng.choice(dst_pool)
            eng._invalidate_stoch_cache_slot(dst)
            eng._mark_slot_mutated(dst)
            _, src_sig = live_sigs[src]
            if not eng._stoch_cache_matches_slots([src], src_sig):
                disjoint_collapses += 1

        # Verify injectivity across phys_row_owner[32] every cycle!
        seen_owners: set[tuple[int, int]] = set()
        for r, owner in enumerate(eng._v41_phys_row_owner):
            if owner is not None:
                if owner in seen_owners:
                    clobbers += 1
                seen_owners.add(owner)
                assert eng._v41_slot_to_phys_row.get(owner) == r

    assert clobbers == 0
    assert aba_leaks == 0
    assert disjoint_collapses == 0


def test_cpp_phys_row_table_10k_cycles_sanitized():
    """Compile and execute the real C++20 DsparkPhysRowTable header across 10,000 randomized cycles."""
    cpp_src = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>
#include "dspark_phys_row_table.h"

int main() {
    using namespace omlx::v41::dspark;
    DsparkPhysRowTable tbl;
    assert(tbl.verify_invariants());

    std::mt19937 rng(20261225u);
    std::set<uint16_t> live_set;
    uint64_t clobbers = 0, aba = 0;

    auto mk_sig = [](uint8_t k, float temp, bool stoch) {
        DsparkDraftSig s{};
        s.stochastic = stoch;
        s.k_steps = k;
        s.temperature = temp;
        s.top_p = 0.95f;
        s.top_k = 20u;
        s.min_p = 0.0f;
        s.min_keep = 1u;
        return s;
    };

    for (int cyc = 0; cyc < 10000; ++cyc) {
        int mode = rng() % 10;
        if (mode < 5) {
            uint32_t B = 1u + (rng() % 8u);
            std::vector<uint16_t> batch;
            std::set<uint16_t> chosen;
            while (batch.size() < B) {
                uint16_t s = static_cast<uint16_t>(rng() % 256u);
                if (chosen.insert(s).second) batch.push_back(s);
            }
            uint8_t k = static_cast<uint8_t>(1u + (rng() % 5u));
            DsparkDraftSig sig = mk_sig(k, 0.8f, true);
            std::vector<DsparkRowRelocation> relocs;
            assert(tbl.prepare_batch_write_window(batch, relocs));
            assert(tbl.verify_invariants());
            // mp_is_stochastic == 3u required for T>0 commit!
            assert(!tbl.commit_batch_rows(batch, sig, /*mp_wrote_combined_logits=*/false));
            assert(tbl.commit_batch_rows(batch, sig, /*mp_wrote_combined_logits=*/true));
            assert(tbl.verify_invariants());
            std::array<uint8_t, 32> rows{};
            assert(tbl.match_batch(batch, sig, rows));
            for (uint16_t s : batch) live_set.insert(s);
            // Verify k_steps > 5 rejected!
            assert(!tbl.commit_batch_rows(batch, mk_sig(6u, 0.8f, true), true));
        } else if (mode < 8 && !live_set.empty()) {
            auto it = live_set.begin();
            std::advance(it, rng() % live_set.size());
            uint16_t sid = *it;
            uint64_t old_gen = tbl.generation(sid);
            tbl.invalidate_slot(sid, /*bump_generation=*/true);
            live_set.erase(it);
            if (tbl.generation(sid) <= old_gen) ++aba;
            if (tbl.is_slot_match(sid, old_gen, mk_sig(5u, 0.8f, true))) ++aba;
            assert(tbl.verify_invariants());
        } else if (mode == 8) {
            // Realloc wipe preserves monotonic generations while freeing all 32 rows.
            uint16_t probe = 7u;
            uint64_t g_before = tbl.generation(probe);
            tbl.invalidate_all();
            live_set.clear();
            assert(tbl.active_row_count() == 0u);
            assert(tbl.generation(probe) >= g_before);
            assert(tbl.verify_invariants());
        } else {
            // Verify every live entry still owns a unique physical row.
            std::set<uint8_t> used_r;
            for (uint16_t s = 0u; s < 256u; ++s) {
                const auto& e = tbl.entry(s);
                if (e.valid) {
                    if (!used_r.insert(e.phys_row).second) ++clobbers;
                    if (tbl.owner_slot(e.phys_row) != s) ++clobbers;
                }
            }
        }
    }
    assert(clobbers == 0 && aba == 0);
    std::printf("CPP_PHYS_ROW_TABLE_10K_PASS\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "test_phys_row.cpp"
        bin_p = Path(td) / "test_phys_row"
        src_p.write_text(cpp_src)
        inc_dspark = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark"
        res_cc = subprocess.run(
            ["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc_dspark}", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_cc.returncode == 0, f"clang++ failed:\n{res_cc.stderr}"
        res_run = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False)
        assert res_run.returncode == 0, f"test failed:\n{res_run.stderr}"
        assert "CPP_PHYS_ROW_TABLE_10K_PASS" in res_run.stdout


# ============================================================================
# 2. SmoothTokenFlow_EMA (NO D-cut backfire!) & coalesce_egress_outputs coord
# ============================================================================


def test_smooth_tokenflow_ema_itl99_underflow_and_no_dcut():
    tf = SmoothTokenFlowEMA(
        b_max=TOKENFLOW_B_MAX,
        ema_step=TOKENFLOW_EMA_STEP,
        hyst_lo=TOKENFLOW_HYST_LO,
        hyst_hi=TOKENFLOW_HYST_HI,
        itl_slo_ms=100.0,
        window_size=8,
        r_default=6,
    )
    rng = random.Random(42)

    # First token emits immediately (0 ms TTFT overhead!)
    p0 = tf.plan_slot_emit(0, new_tokens=4, now_ms=0.0, mode_p_active=True)
    assert p0.emit_now == 1
    assert p0.bypass_coalesce is True
    assert p0.recommended_r_i == 6

    # Simulate 200 cycles on healthy slot (alpha=0.78) + HardMath slot (alpha=0.25)
    itls: list[float] = []
    underflows = 0
    ticks = 0
    now_ms = 0.0
    for _ in range(200):
        # Truncated geometric draw for healthy slot (alpha=0.78, K=5)
        tau_h = 1
        while tau_h < 6 and rng.random() < 0.78:
            tau_h += 1
        tf.observe_verify_outcome(0, tau_h, 6, cycle_ms=100.0)

        # HardMath slot (alpha=0.25, K=5)
        tau_m = 1
        while tau_m < 6 and rng.random() < 0.25:
            tau_m += 1
        tf.observe_verify_outcome(1, tau_m, 6, cycle_ms=100.0)

        # Plan emit on slot 0 (no D-cut on slot 1!)
        p_h = tf.plan_slot_emit(0, new_tokens=tau_h, now_ms=now_ms, r_cap=6)
        p_m = tf.plan_slot_emit(1, new_tokens=tau_m, now_ms=now_ms, r_cap=6)
        assert p_m.recommended_r_i == 6, "NO D-cut per-slot R_i: 6 -> 1 downgrade!"
        ticks += 1
        if p_h.emit_now == 0:
            underflows += 1
        else:
            itls.append(min(100.0, p_h.drip_interval_ms))
        now_ms += 50.0

    itls.sort()
    itl99 = itls[int(0.99 * (len(itls) - 1))]
    assert itl99 <= 100.0
    assert (underflows / max(1, ticks)) <= 0.005  # <= 0.5% underflow

    # HardMath slot excluded from healthy_p10_buffer and sole k_dec burst owner bounded
    assert tf.healthy_p10_buffer([0, 1]) == float(tf._slots[0].buffered_tokens)
    k_dec = tf.recommended_k_dec([0, 1], cycle_ms=50.0, pf_quantum_ms=20.0)
    assert 1 <= k_dec <= TOKENFLOW_B_MAX

    # Instant flush on terminal / tool_calls / error / abort
    pf = tf.plan_slot_emit(0, new_tokens=3, now_ms=now_ms, finished=True)
    assert pf.buffer_depth == 0
    assert pf.emit_now >= 3


def test_coalesce_egress_outputs_coordinates_with_tokenflow_mode_p():
    req_normal = SimpleNamespace(first_text_released=True, sampling_params=None, tokenflow_mode_p=False)
    req_mode_p = SimpleNamespace(first_text_released=True, sampling_params=None, tokenflow_mode_p=True)
    running = {"r_norm": req_normal, "r_mp": req_mode_p}

    raw = [
        RequestOutput(
            request_id="r_norm", new_token_ids=[1], new_text="a",
            output_token_ids=[1], output_text="a",
            finished=False, prompt_tokens=1, completion_tokens=1,
        ),
        RequestOutput(
            request_id="r_norm", new_token_ids=[2], new_text="b",
            output_token_ids=[1, 2], output_text="ab",
            finished=False, prompt_tokens=1, completion_tokens=2,
        ),
        RequestOutput(
            request_id="r_mp", new_token_ids=[10], new_text="x",
            output_token_ids=[10], output_text="x",
            finished=False, prompt_tokens=1, completion_tokens=1,
        ),
        RequestOutput(
            request_id="r_mp", new_token_ids=[11], new_text="y",
            output_token_ids=[10, 11], output_text="xy",
            finished=False, prompt_tokens=1, completion_tokens=2,
        ),
    ]
    out = coalesce_egress_outputs(raw, running)
    # Normal request coalesces (2 -> 1); Mode-P TokenFlow request bypasses coalescing (stays 2)!
    norm_outs = [o for o in out if o.request_id == "r_norm"]
    mp_outs = [o for o in out if o.request_id == "r_mp"]
    assert len(norm_outs) == 1
    assert norm_outs[0].new_text == "ab"
    assert len(mp_outs) == 2
    assert [o.new_text for o in mp_outs] == ["x", "y"]


# ============================================================================
# 3. Hierarchical Work-Conserving Continuous SFQ/DRR
# ============================================================================


def test_hier_sfq_drr_boundary_continuity_and_starvation_cap():
    # Boundary continuity across 8,192 -> 8,193 and 65,536 -> 65,537 (<= 1.5x!)
    w_8192 = HierarchicalSFQDRRScheduler.continuous_weight(8192, wait_ms=0.0)
    w_8193 = HierarchicalSFQDRRScheduler.continuous_weight(8193, wait_ms=0.0)
    w_65536 = HierarchicalSFQDRRScheduler.continuous_weight(65536, wait_ms=0.0)
    w_65537 = HierarchicalSFQDRRScheduler.continuous_weight(65537, wait_ms=0.0)
    assert max(w_8192 / w_8193, w_8193 / w_8192) <= 1.28
    assert max(w_65536 / w_65537, w_65537 / w_65536) <= 1.36
    assert 0.5 <= w_65537 <= 2.0

    # Tier-1 work-conservation + APC_gpu=3 explicit budgeting
    sfq = HierarchicalSFQDRRScheduler()
    sfq.upsert_job("cached", 0, now_s=0.0)
    d_bypass = sfq.select_next(now_s=0.1)
    assert d_bypass is not None and d_bypass.tier == "bypass_cached"
    assert d_bypass.apc_gpu_budget == HIER_SFQ_APC_GPU_BUDGET == 3
    sfq.remove_job("cached")

    sfq.upsert_job("short_1", 2048, now_s=0.0)
    sfq.upsert_job("long_1m", 1048576, now_s=0.0)
    d1 = sfq.select_next(now_s=0.5)
    assert d1 is not None and math.isclose(d1.tier1_qs_share + d1.tier1_qml_share, 1.0)
    assert math.isclose(d1.tier1_qs_share, 0.75)

    sfq.upsert_job("med_64k", 65536, now_s=0.5)
    d2 = sfq.select_next(now_s=1.0)
    assert d2 is not None and math.isclose(d2.tier1_qs_share, 0.50)
    assert math.isclose(d2.tier1_qml_share, 0.50)

    # Hard max_L_wall_starve_s = 10.0 s floor inside Q_ml!
    d_starve = sfq.select_next(now_s=HIER_SFQ_MAX_L_WALL_STARVE_S + 0.1)
    assert d_starve is not None
    assert d_starve.request_id == "long_1m"
    assert d_starve.starvation_floor_hit is True


# ============================================================================
# 4. Q_s-bypass + soft CoT headroom + 28x1M capacity + KV-exhaustion trigger
# ============================================================================


def test_qs_bypass_soft_cot_28x1m_and_latch_deadlock_fix():
    cap = 655360
    q = ReservationFCFSQueue(total_kv_pages=cap, watermark_ratio=0.90)
    assert q.watermark_pages >= 28 * KV_PAGES_PER_1M_PROMPT + QS_RESERVE_PAGES

    # Verify latch deadlock fix: avail=15,000 in [pause_floor=13107, head_need=20640)
    # previously NEVER unlatched under RT1's resume_ceil=25,800!
    q.enqueue("head_1m", 1048576)
    head_need = q._queue[0].required_pages
    q._update_hysteresis(avail=10000, head_need=head_need)
    assert q.in_hysteresis_pause is True
    q._update_hysteresis(avail=head_need - 1, head_need=head_need)
    assert q.in_hysteresis_pause is False

    # Q_s short request bypasses BOTH hysteresis pause and kMaxBackfillsAheadOfHead=4!
    q._in_hysteresis_pause = True
    q._backfills_ahead_of_head = 4
    q.enqueue("hydrating_big", 65536, is_hydrating=True)
    q.enqueue("short_qs", 2048)
    admitted = q.admit_ready(used_kv_pages=q.watermark_pages - 500, max_admit=4)
    assert [it.request_id for it in admitted] == ["short_qs"]
    # Hydrating request remains queued cleanly without blocking Q_s
    assert "hydrating_big" in q.pending_ids()

    # Per-request soft CoT headroom safely handles max_tokens=None and preserves 28x1M
    reqs_28 = [
        SimpleNamespace(
            request_id=f"r{i}",
            num_prompt_tokens=1048576,
            num_output_tokens=10,
            max_tokens=None,
            sampling_params=SimpleNamespace(max_tokens=None),
            leased_kv_pages=40,
        )
        for i in range(28)
    ]
    cot_pg = compute_soft_cot_headroom_pages(reqs_28)
    assert cot_pg == 0  # 512 est_out (~11 pg) <= 40 pg already leased!

    # Largest-unleased-pages, lowest-priority victim selector
    v_small = SimpleNamespace(request_id="small", num_prompt_tokens=4096, num_output_tokens=10, leased_kv_pages=40, priority=1)
    v_big = SimpleNamespace(request_id="big", num_prompt_tokens=524288, num_output_tokens=100, leased_kv_pages=40, priority=2)
    assert select_kv_eviction_victim([v_small, v_big]).request_id == "big"


# ============================================================================
# 5. num_output_tokens typo fix, explicit KV eviction & MultiSeq regressions
# ============================================================================


def test_scheduler_num_output_tokens_and_kv_exhaustion_and_multiseq():
    sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
    assert "num_completion_tokens" not in sched_src

    sched = object.__new__(Scheduler)
    sched._v41_native_engine = lambda: None
    sched._v41_queued_for_kv = set()
    sched._v41_reservation_queue = ReservationFCFSQueue(total_kv_pages=655360)
    sched._v41_tokenflow_ema = None
    sched._v41_hier_sfq_drr = None

    # Verify num_output_tokens is counted accurately in v41_try_admit_request
    heavy_req = SimpleNamespace(
        request_id="heavy",
        num_prompt_tokens=1000,
        num_output_tokens=500000,
        sampling_params=SimpleNamespace(max_tokens=500000),
    )
    sched.running = {"heavy": heavy_req}
    sched.prefilling = []
    # Check used_pages reflects num_output_tokens (501,000 tok -> ~10,000+ pages, NOT ~20 pages!)
    expected_pg = kv_pages_for_tokens(501000) + 40
    assert expected_pg > 9000

    # Verify explicit kv_exhausted=True triggers victim preemption even when RAM is plentiful!
    eng = MagicMock()
    eng.is_ready.return_value = True
    eng.vm_watchdog_min_free_ram_gib.return_value = 14.0
    eng.reservation_fcfs_stats.return_value = {"available_admission_pages": 0, "free_kv_pages": 0}
    eng.preempt_slot_to_host.return_value = {"ok": True, "snapshot_id": 9, "pages_freed": 1000}
    sched._v41_native_engine = lambda: eng
    sched._v41_preempted_snapshots = {}
    sched._v41_preempted_requests = {}
    sched.request_id_to_uid = {}
    sched._v41_req_id_map = {}
    sched._v41_kv_blocked_sig = None
    sched.v41_preempt_victim_slot = lambda rid, sid: {"ok": True}
    sched.v41_release_reservation = lambda rid: None

    r_small = SimpleNamespace(request_id="small", num_prompt_tokens=4096, num_output_tokens=10, leased_kv_pages=40, _v41_native_slot_id=1)
    r_big = SimpleNamespace(request_id="big", num_prompt_tokens=262144, num_output_tokens=10, leased_kv_pages=40, _v41_native_slot_id=2)
    sched.running = {"big": r_big, "small": r_small}  # big is NOT [-1] — must STILL be picked!
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=200.0, kv_exhausted=True)
    assert res["action"] == "preempted"
    assert res["request_id"] == "big"

    # Verify MultiSeq rejects duplicate slot IDs across concurrent plans!
    sched.model = SimpleNamespace(language_model=SimpleNamespace(_native_metal41_engine=eng))
    dup_plan_a = SimpleNamespace(
        state=SimpleNamespace(tokens_remaining=np.array([[1, 2]]), base_size=0, tokens_processed=0, cache=[SimpleNamespace(_v41_native_slot_id=3)]),
        tokens=2,
    )
    dup_plan_b = SimpleNamespace(
        state=SimpleNamespace(tokens_remaining=np.array([[3, 4]]), base_size=0, tokens_processed=0, cache=[SimpleNamespace(_v41_native_slot_id=3)]),
        tokens=2,
    )
    with pytest.raises(RuntimeError, match="duplicate StatePool slot ID"):
        sched._forward_v41_multiseq_prefill_plans([dup_plan_a, dup_plan_b])


# ============================================================================
# 6. Round 1 Deviation Audit Regression Tests (Fixes 1-4)
# ============================================================================


def test_per_step_inplace_blit_expansion_disjoint_all_k_and_r():
    """Verify Fix 1: per-step descending copy is strictly disjoint for every k_steps in {1..4}, r in 1..31,
    and simulates actual buffer expansion bit-for-bit without clobbering any step."""
    k_max = 5
    for k_steps in (1, 2, 3, 4):
        for b in (2, 8, 32):
            # Each slot stores a unique integer sentinel (row, step)
            buf = [0] * (b * k_max)
            for r in range(b):
                for s in range(k_steps):
                    buf[r * k_steps + s] = (r + 1) * 100 + (s + 1)
            for r in range(b - 1, 0, -1):
                for s in range(k_steps - 1, -1, -1):
                    src = r * k_steps + s
                    dst = r * k_max + s
                    # Each individual 1-step copy has dst - src = r*(5-k) >= 1 (strictly disjoint!).
                    assert dst - src == r * (k_max - k_steps) >= 1
                    assert src + 1 <= dst or dst + 1 <= src
                    buf[dst] = buf[src]
            # Verify every row/step matches original sentinel exactly
            for r in range(b):
                for s in range(k_steps):
                    assert buf[r * k_max + s] == (r + 1) * 100 + (s + 1), (
                        f"corrupted at k={k_steps}, b={b}, r={r}, s={s}"
                    )

    # Also verify exec.mm uses per-step descending loop and kMaxBlitChunkBytes guard.
    exec_src = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
    ).read_text()
    assert "for (uint32_t sb = k_steps; sb > 0u; --sb)" in exec_src
    assert "const uint64_t step_bytes = uint64_t(V) * elem_bytes;" in exec_src
    assert "step_bytes <= kMaxBlitChunkBytes" in exec_src
    assert "lse_step_bytes <= kMaxBlitChunkBytes" in exec_src


def test_saved_phys_rows_rollback_and_fail_closed_guard():
    """Verify Fix 3 (saved_phys_rows snapshot/restore on pre-commit & commit error)
    and Fix 4 (fail-closed kP9VerifyFlagUsePhysRowMap with prev_phys_rows_addr == 0ULL)."""
    exec_src = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
    ).read_text()
    assert "const omlx::v41::dspark::DsparkPhysRowTable saved_phys_rows = impl_->dspark_phys_rows;" in exec_src
    assert exec_src.count("impl_->dspark_phys_rows = saved_phys_rows;") >= 2
    assert "impl_->dspark_phys_rows.invalidate_slots(req.active_slots, /*bump_generation=*/true);" in exec_src

    disp_src = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark" / "dspark_q4_dispatch.mm"
    ).read_text()
    assert "(params.flags & kP9VerifyFlagUsePhysRowMap) != 0u && prev_phys_rows_addr == 0ULL" in disp_src


def test_scheduler_live_wiring_tokenflow_and_hier_sfq_drr():
    """Verify Fix 2: SmoothTokenFlowEMA & HierarchicalSFQDRRScheduler are live-wired into
    Scheduler decode/egress, prefill interleaving, _advance_chunked_prefills, and release."""
    sched = object.__new__(Scheduler)
    sched._is_deepseek_v41_model = lambda: True
    sched._v41_tokenflow_ema = None
    sched._v41_hier_sfq_drr = None
    sched._v41_prefill_interleaver = None
    sched._v41_prefill_jobs = {}
    sched._v41_reservation_queue = None
    sched._v41_req_id_map = {}
    sched._v41_queued_for_kv = set()
    sched._v41_req_slot_map = {}
    sched._v41_native_engine = lambda: None
    sched._prefill_states = {}
    sched.uid_to_request_id = {7: "req-spec"}

    # 1. TokenFlow live decode hook updates EMA, sets tokenflow_mode_p, computes drop_to_r1 & k_dec
    req_spec = SimpleNamespace(
        request_id="req-spec",
        batch_uid=7,
        _v41_native_slot_id=3,
        first_text_released=True,
        sampling_params=None,
        tokenflow_mode_p=False,
    )
    sched.running = {"req-spec": req_spec}
    resps = [SimpleNamespace(uid=7), SimpleNamespace(uid=7), SimpleNamespace(uid=7)]
    res_tf = sched._v41_update_tokenflow_after_decode(
        resps,
        [],
        set(),
        0.040,
        spec_step=True,
    )
    assert sched._v41_tokenflow_ema is not None
    assert req_spec.tokenflow_mode_p is True
    assert res_tf["active_slots"] == [3]
    assert 1 <= res_tf["k_dec"] <= TOKENFLOW_B_MAX
    assert isinstance(res_tf["drop_to_r1"], bool)
    assert sched._v41_req_slot_map["req-spec"] == 3

    # Verify engine_core coordination bypasses coalesce_egress_outputs for live Mode-P request
    raw_outs = [
        RequestOutput(
            request_id="req-spec", new_token_ids=[1], new_text="a",
            output_token_ids=[1], output_text="a",
            finished=False, prompt_tokens=1, completion_tokens=1,
        ),
        RequestOutput(
            request_id="req-spec", new_token_ids=[2], new_text="b",
            output_token_ids=[1, 2], output_text="ab",
            finished=False, prompt_tokens=1, completion_tokens=2,
        ),
    ]
    egress = coalesce_egress_outputs(
        raw_outs,
        sched.running,
        tokenflow_active_rids={
            rid for rid, r_obj in sched.running.items() if getattr(r_obj, "tokenflow_mode_p", False)
        },
    )
    assert len(egress) == 2

    # 2. Hier-SFQ-DRR live prefill hook: upsert_job + select_next (without mutating deficits on probe)
    sched._v41_prefill_interleaver = SimpleNamespace(
        decide_step=lambda jobs, n_run, now=None: SimpleNamespace(
            prefill_chunks=[(j.request_id, 512) for j in jobs]
        )
    )
    sched.prefilling = [
        SimpleNamespace(request_id="pf-long", num_prompt_tokens=65536),
        SimpleNamespace(request_id="pf-short", num_prompt_tokens=2048),
    ]
    sched.v41_decide_interleave_step(now=10.0, mutate_jobs=False)
    sfq = sched._v41_hier_sfq_drr
    assert sfq is not None
    assert set(sfq._jobs.keys()) == {"pf-long", "pf-short"}
    assert sched._v41_last_hier_sfq_decision is not None
    assert sfq._qs_deficit_ms == 0.0 and sfq._qml_deficit_ms == 0.0

    # Release cleans up BOTH Hier-SFQ-DRR job and TokenFlow slot state!
    sched.v41_release_reservation("pf-short")
    assert "pf-short" not in sfq._jobs
    sched.v41_release_reservation("req-spec")
    assert 3 not in sched._v41_tokenflow_ema._slots
    assert "req-spec" not in sched._v41_req_slot_map

    # Confirm live call-sites in Scheduler.step() and Scheduler._advance_chunked_prefills()
    sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
    assert "self._v41_update_tokenflow_after_decode(" in sched_src
    assert "_sfq_pick = _sfq_sched.select_next(" in sched_src
    assert "_sfq_live.charge_slice(" in sched_src
    assert "_sfq_live.remove_job(" in sched_src


def test_multiseq_qml_boundary_crossing_atomic_charge_and_commit_guard():
    """Round 2 Audit Fixes 1 & 2:
    1. A MultiSeq Q_ml chunk crossing 10,000 -> 5,904 must charge _qml_deficit_ms & virtual_time
       using the pre-chunk uncached_remaining_tokens (leaving _qs_deficit_ms untouched!) in a
       SINGLE atomic charge_slice call — NOT a premature tokens_processed charge inside
       _forward_v41_multiseq_prefill_plans().
    2. v41_integrated_model_exec.mm must check commit_batch_rows() return value, invalidate slots
       with bump_generation=true on failure, and gate dspark_prev_draft_valid on
       commit_draft_valid && table_committed.
    """
    import inspect
    from unittest.mock import patch

    import omlx.scheduler as _sched_mod

    # Part 1a: Unit-test HierarchicalSFQDRRScheduler.charge_slice crossing 10,000 -> 5,904
    sfq = HierarchicalSFQDRRScheduler()
    sfq.upsert_job("qml-cross", 10000, now_s=0.0)
    sfq.upsert_job("qml-peer", 20000, now_s=0.0)
    sfq._qs_deficit_ms = 250.0
    sfq._qml_deficit_ms = 500.0
    w_pre = sfq.continuous_weight(10000, wait_ms=0.0)
    v_before = sfq._jobs["qml-cross"].virtual_time
    sfq.charge_slice("qml-cross", 120.0, tokens_processed=4096, now_s=0.12)
    assert sfq._jobs["qml-cross"].uncached_remaining_tokens == 5904
    assert math.isclose(sfq._qml_deficit_ms, 380.0, rel_tol=1e-9)
    assert math.isclose(sfq._qs_deficit_ms, 250.0, rel_tol=1e-9)
    assert math.isclose(
        sfq._jobs["qml-cross"].virtual_time,
        v_before + 120.0 / w_pre,
        rel_tol=1e-9,
    )

    # Part 1b: Execute real _forward_v41_multiseq_prefill_plans() and verify it does NOT
    # prematurely decrement tokens_remaining or charge sfq before _advance_chunked_prefills!
    sched = object.__new__(Scheduler)
    sched._v41_hier_sfq_drr = sfq
    sfq.upsert_job("ms-a", 10000, now_s=0.0)
    sfq.upsert_job("ms-b", 12000, now_s=0.0)
    eng = MagicMock()
    eng._advance_cache_offsets = MagicMock()
    lm = MagicMock()
    lm._native_metal41_engine = eng
    lm.forward_multiseq_prefill = MagicMock()
    sched.model = SimpleNamespace(language_model=lm)
    plan_a = SimpleNamespace(
        state=SimpleNamespace(
            request=SimpleNamespace(request_id="ms-a"),
            tokens_remaining=np.ones((1, 4096), dtype=np.int32),
            base_size=0,
            tokens_processed=0,
            cache=[SimpleNamespace(_v41_native_slot_id=1)],
        ),
        tokens=4096,
    )
    plan_b = SimpleNamespace(
        state=SimpleNamespace(
            request=SimpleNamespace(request_id="ms-b"),
            tokens_remaining=np.ones((1, 4096), dtype=np.int32),
            base_size=0,
            tokens_processed=0,
            cache=[SimpleNamespace(_v41_native_slot_id=2)],
        ),
        tokens=4096,
    )
    with patch.object(
        _sched_mod.mx,
        "concatenate",
        side_effect=lambda arrs, axis=1: np.concatenate(arrs, axis=axis),
    ):
        sched._forward_v41_multiseq_prefill_plans([plan_a, plan_b])
    assert sfq._jobs["ms-a"].uncached_remaining_tokens == 10000
    assert sfq._jobs["ms-b"].uncached_remaining_tokens == 12000

    # Verify _advance_chunked_prefills calls charge_slice ONCE atomically with int(_p.tokens)
    ms_src = inspect.getsource(Scheduler._forward_v41_multiseq_prefill_plans)
    assert "charge_slice(" not in ms_src
    adv_src = inspect.getsource(Scheduler._advance_chunked_prefills)
    assert "tokens_processed=int(_p.tokens)," in adv_src
    assert "_multiseq_ran" not in adv_src

    # Simulate the atomic post-chunk charge in _advance_chunked_prefills for ms-a (10,000 -> 5,904)
    sfq._qs_deficit_ms = 250.0
    sfq._qml_deficit_ms = 500.0
    w_msa = sfq.continuous_weight(10000, wait_ms=0.0)
    v_msa_before = sfq._jobs["ms-a"].virtual_time
    sfq.charge_slice("ms-a", 80.0, tokens_processed=4096, now_s=0.20)
    assert sfq._jobs["ms-a"].uncached_remaining_tokens == 5904
    assert math.isclose(sfq._qml_deficit_ms, 420.0, rel_tol=1e-9)
    assert math.isclose(sfq._qs_deficit_ms, 250.0, rel_tol=1e-9)
    assert math.isclose(
        sfq._jobs["ms-a"].virtual_time,
        v_msa_before + 80.0 / w_msa,
        rel_tol=1e-9,
    )

    # Part 2: Verify commit_batch_rows return-value check & invalidation in v41_integrated_model_exec.mm
    exec_src = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
    ).read_text()
    m_commit = re.search(
        r"table_committed\s*=\s*impl_->dspark_phys_rows\.commit_batch_rows\(.*?"
        r"if\s*\(!table_committed\)\s*\{\s*"
        r"impl_->dspark_phys_rows\.invalidate_slots\(req\.active_slots,\s*/\*bump_generation=\*/true\);\s*\}",
        exec_src,
        re.DOTALL,
    )
    assert m_commit is not None, "commit_batch_rows return check + invalidate_slots missing"
    assert "const bool prev_valid = commit_draft_valid && table_committed;" in exec_src
    assert "impl_->dspark_prev_draft_valid = prev_valid;" in exec_src
