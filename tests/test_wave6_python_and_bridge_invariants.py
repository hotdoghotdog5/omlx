# SPDX-License-Identifier: MIT
"""T1-3/T1-5 Pass 6: Opus Wave 6 Python / Bridge / Scheduler / Sampling Contract Suite.

Pure CPU, < 5s, ZERO edits to omlx/, ZERO GPU/driver touch.
Runnable via:
  /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python -m pytest --noconftest -v \
    tests/test_wave6_python_and_bridge_invariants.py
"""

from __future__ import annotations

import ast
import re
import threading
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
V41_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41"
NATIVE_V41 = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


# ============================================================================
# 1. statepool_bridge.py C++/Python ABI & Locking Contracts (W6-03/04/05/16)
# ============================================================================

class TestStatePoolBridgeContracts:
    def test_w6_decode_attn_regime_enum_1to1_parity(self):
        """[W6-03] Python DecodeAttnRegime must match C++ enum class DecodeAttnRegime 1:1."""
        hdr = NATIVE_V41 / "statepool" / "decode_attn_dispatch.h"
        py_path = V41_PY / "statepool_bridge.py"
        cpp_entries = _parse_cpp_enum(hdr, "DecodeAttnRegime")
        py_entries = _parse_py_intenum(py_path, "DecodeAttnRegime")

        cpp_by_norm = {_norm_enum_name(k): (k, v) for k, v in cpp_entries.items()}
        py_by_norm = {_norm_enum_name(k): (k, v) for k, v in py_entries.items()}

        missing_in_py = {cpp_by_norm[k][0]: cpp_by_norm[k][1] for k in cpp_by_norm.keys() - py_by_norm.keys()}
        mismatched = {
            (cpp_by_norm[k][0], py_by_norm[k][0]): (cpp_by_norm[k][1], py_by_norm[k][1])
            for k in cpp_by_norm.keys() & py_by_norm.keys()
            if cpp_by_norm[k][1] != py_by_norm[k][1]
        }
        assert not missing_in_py and not mismatched, (
            f"[W6-03] DecodeAttnRegime parity drift! missing_in_py={missing_in_py}, mismatched={mismatched}"
        )

    def test_w6_rebind_views_partial_buffer_row_dim_matches_cpp(self):
        """[W6-04] _rebind_views() partial_kv/gate row dim must match state_pool.mm (1 row, not 2!)."""
        sp_mm = (NATIVE_V41 / "statepool" / "state_pool.mm").read_text()
        # state_pool.mm allocates ms * kNumRatio2SrcLayers * kHeadDim * sizeof(float) (row dim = 1)
        assert "static_cast<uint64_t>(ms) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)" in sp_mm
        py_src = (V41_PY / "statepool_bridge.py").read_text()
        bad_shapes = re.findall(
            r"shape=\(ms,\s*NUM_RATIO2_SRC_LAYERS,\s*2,\s*HEAD_DIM\)", py_src
        )
        assert not bad_shapes, (
            f"[W6-04] statepool_bridge.py _rebind_views() binds partial_kv/gate with row dim 2 "
            f"(2x over-read vs state_pool.mm row dim 1!): {bad_shapes}"
        )

    def test_w6_ensure_native_dylib_tracks_transitive_local_headers(self):
        """[W6-05] ensure_native_dylib() deps must include all transitive local #include \"...\" headers."""
        py_src = (V41_PY / "statepool_bridge.py").read_text()
        fn_start = py_src.index("def ensure_native_dylib(")
        fn_end = py_src.index("\ndef ", fn_start + 10)
        fn_body = py_src[fn_start:fn_end]

        # Recursively collect all local headers included by state_pool.mm / decode_attn_dispatch.mm
        seen: set[Path] = set()
        queue = [
            NATIVE_V41 / "statepool" / "state_pool.mm",
            NATIVE_V41 / "statepool" / "decode_attn_dispatch.mm",
        ]
        local_headers: set[str] = set()
        while queue:
            cur = queue.pop()
            if cur in seen or not cur.exists():
                continue
            seen.add(cur)
            txt = cur.read_text()
            for inc in re.findall(r'^\s*#include\s+"([^"]+)"', txt, re.M):
                cand = (cur.parent / inc).resolve()
                if cand.exists():
                    local_headers.add(cand.name)
                    if cand not in seen:
                        queue.append(cand)

        missing = sorted(h for h in local_headers if h not in fn_body)
        assert not missing, (
            f"[W6-05] ensure_native_dylib() deps missing transitive local headers: {missing}"
        )

    def test_w6_lib_lock_cannot_self_deadlock(self):
        """[W6-16] get_default_statepool_bridge() must not self-deadlock on non-reentrant _LIB_LOCK."""
        py_src = (V41_PY / "statepool_bridge.py").read_text()
        m_lock = re.search(r"_LIB_LOCK\s*=\s*threading\.(R?Lock)\(\)", py_src)
        assert m_lock, "_LIB_LOCK definition not found"
        is_rlock = m_lock.group(1) == "RLock"

        # Check whether get_default_statepool_bridge acquires _LIB_LOCK while calling V41StatePoolBridge
        # and V41StatePoolBridge.__init__ calls _load_lib() which also acquires _LIB_LOCK.
        gd_idx = py_src.index("def get_default_statepool_bridge(")
        gd_body = py_src[gd_idx : gd_idx + 450]
        ll_idx = py_src.index("def _load_lib(")
        ll_body = py_src[ll_idx : ll_idx + 300]
        nested_non_reentrant = (
            (not is_rlock)
            and ("with _LIB_LOCK:" in gd_body)
            and ("V41StatePoolBridge(" in gd_body)
            and ("with _LIB_LOCK:" in ll_body)
        )
        assert not nested_non_reentrant, (
            "[W6-16] SELF-DEADLOCK: get_default_statepool_bridge() holds non-reentrant "
            "threading.Lock() _LIB_LOCK while calling V41StatePoolBridge() -> _load_lib(), "
            "which re-acquires _LIB_LOCK!"
        )

        # Functional timeout guard against a non-reentrant Lock pattern
        if is_rlock:
            lk = threading.RLock()
            acquired_twice = False

            def _try_nest():
                nonlocal acquired_twice
                with lk:
                    with lk:
                        acquired_twice = True

            t = threading.Thread(target=_try_nest)
            t.start()
            t.join(timeout=1.0)
            assert not t.is_alive() and acquired_twice


# ============================================================================
# 2. 2D-Scale MXFP8 & DSpark Fast-Path Contracts (W6-01, W6-07, W6-08, W6-20)
# ============================================================================

class TestMxfp82dAndDsparkContracts:
    def test_w6_no_bare_weight_format_eq_mxfp8(self):
        """[W6-01/07] No patch file may compare weight_format(...) == ...MXFP8 without MXFP8_2D."""
        offenders: list[str] = []
        pat = re.compile(r"weight_format\([^)]*\)\s*==\s*[A-Za-z0-9_.]*\bMXFP8\b(?!_2D)")
        for py_file in sorted(V41_PY.glob("*.py")):
            if py_file.name.startswith("test_"):
                continue
            for lineno, line in enumerate(py_file.read_text().splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    continue
                if pat.search(line):
                    offenders.append(f"{py_file.name}:{lineno}: {line.strip()}")
        assert not offenders, (
            "[W6-01/07] Bare `weight_format(...) == MXFP8` misses MXFP8_2D!\n  "
            + "\n  ".join(offenders)
        )

    def test_w6_no_unsatisfiable_mxfp8_and_not_quantize_input(self):
        """[W6-08] Flag unsatisfiable `weight_format(...) == MXFP8 and not quantize_input`."""
        offenders: list[str] = []
        pat = re.compile(r"MXFP8.*and\s+not\s+quantize_input|not\s+quantize_input.*MXFP8")
        for py_file in sorted(V41_PY.glob("*.py")):
            for lineno, line in enumerate(py_file.read_text().splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                if pat.search(line):
                    offenders.append(f"{py_file.name}:{lineno}: {line.strip()}")
        assert not offenders, (
            "[W6-08] Found `MXFP8 and not quantize_input` pattern:\n  " + "\n  ".join(offenders)
        )

    def test_w6_raw_quantized_matmul_mxfp8_guarded(self):
        """[W6-20] Direct mx.quantized_matmul(..., mode='mxfp8') in dspark/mtp must guard 2D scales."""
        offenders: list[str] = []
        for fname in ("dspark.py", "mtp.py", "head.py"):
            fpath = V41_PY / fname
            if not fpath.exists():
                continue
            txt = fpath.read_text()
            for m in re.finditer(r"quantized_matmul\([^)]{0,240}mode\s*=\s*['\"]mxfp8['\"]", txt, re.S):
                start = max(0, m.start() - 350)
                ctx = txt[start : m.end() + 80]
                if "qmm_pad6" not in ctx and "2D" not in ctx and "s2d" not in ctx and "scales.ndim" not in ctx:
                    line_no = txt.count("\n", 0, m.start()) + 1
                    offenders.append(f"{fname}:{line_no}")
        assert not offenders, (
            f"[W6-20] Un-guarded mx.quantized_matmul(mode='mxfp8') call(s): {offenders}"
        )


# ============================================================================
# 3. Loader & Lifecycle Contracts (W6-15, W6-18, W6-19)
# ============================================================================

class TestLoaderAndLifecycleContracts:
    def test_w6_loading_propagates_lossless_ced_false_and_clears_ced_prefill(self):
        """[W6-15/18] loading.py must unconditionally propagate lossless_ced_prefill=False and clear ced_prefill."""
        loading_src = (V41_PY / "loading.py").read_text()
        # Check unconditional configure_lossless_ced (not gated behind `if config.lossless_ced_prefill:`)
        assert "if config.lossless_ced_prefill:\n            m41_engine.configure_lossless_ced(" not in loading_src, (
            "[W6-15] loading.py only calls m41_engine.configure_lossless_ced(...) when True; "
            "must propagate lossless_ced_prefill=False unconditionally!"
        )
        # Check exact-CED branch clears config.ced_prefill = False
        idx = loading_src.index('if lossless_ced_prefill or (ced_tail_mode in ("exact"')
        branch = loading_src[idx : idx + 600]
        assert "config.ced_prefill = False" in branch, (
            "[W6-18] loading.py exact lossless_ced_prefill branch fails to clear config.ced_prefill = False!"
        )

    def test_w6_model_close_evicts_own_sz12_head_cache_entry(self):
        """[W6-19] Model.close() must evict self.language_model.head.weight from _SZ12_HEAD_CACHE selectively."""
        head_src = (V41_PY / "head.py").read_text()
        model_src = (V41_PY / "model.py").read_text()
        has_selective_evict_helper = re.search(
            r"def\s+evict_sz12_head_cache\(|def\s+_evict_sz12", head_src
        )
        has_model_close_evict = (
            "def close(" in model_src and "sz12" in model_src.lower()
        )
        assert has_selective_evict_helper and has_model_close_evict, (
            "[W6-19] Model.close() does not selectively evict its own head.weight from _SZ12_HEAD_CACHE "
            f"(helper={bool(has_selective_evict_helper)}, model_close_evict={has_model_close_evict})"
        )


# ============================================================================
# 4. Scheduler & Delta-Cache Contracts (W6-06/09/10/13/17/21)
# ============================================================================

class TestSchedulerAndDeltaCacheContracts:
    def test_w6_delta_kv_source_layer_ids_constant(self):
        """[W6-10] deepseek_v41_delta.py must define V41_KV_SOURCE_LAYER_IDS = frozenset({2, 8, 14, 20})."""
        delta_path = REPO_ROOT / "omlx" / "cache" / "deepseek_v41_delta.py"
        assert delta_path.exists(), "deepseek_v41_delta.py missing"
        delta_src = delta_path.read_text()
        assert "V41_KV_SOURCE_LAYER_IDS" in delta_src, (
            "[W6-10] deepseek_v41_delta.py missing V41_KV_SOURCE_LAYER_IDS = frozenset({2, 8, 14, 20})"
        )
        prefix_src = (REPO_ROOT / "omlx" / "cache" / "prefix_cache.py").read_text()
        assert "V41_KV_SOURCE_LAYER_IDS" in prefix_src, (
            "[W6-10] prefix_cache.py does not use V41_KV_SOURCE_LAYER_IDS for non-source direct restore"
        )

    def test_w6_reservation_fcfs_consume_has_live_scheduler_caller(self):
        """[W6-13] reservation_fcfs_consume must have a live caller in scheduler.py (prevents double-charging!)."""
        sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
        assert "reservation_fcfs_consume(" in sched_src, (
            "[W6-13] scheduler.py has ZERO callers of reservation_fcfs_consume() (causes reservation double-charging!)"
        )

    def test_w6_batch_generator_no_accept_lps_slice_on_draft_accept_batch(self):
        """[W6-17] batch_generator.py must NOT slice accept_lps[:d_r] when assigning _draft_accept_batch."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        hits = [
            f"L{i}: {ln.strip()}"
            for i, ln in enumerate(bg_src.splitlines(), 1)
            if "_draft_accept_batch" in ln and "accept_lps[:" in ln
        ]
        assert not hits, (
            "[W6-17] batch_generator.py slices accept_lps[:d_r] in _draft_accept_batch "
            "(breaks `m[1] is not shared_lps` identity check!):\n  " + "\n  ".join(hits)
        )

    def test_w6_sampling_fast_nuc_no_post_bf16_exact_cert(self):
        """[W6-21/samp] _FAST_NUC_LOGITS_P2_SRC must compare raw float32 (not post-bf16 vals[k_lim-1] > drop)."""
        samp_src = (REPO_ROOT / "omlx" / "utils" / "sampling.py").read_text()
        start = samp_src.index("_FAST_NUC_LOGITS_P2_SRC")
        end = samp_src.index('"""', start + 40)
        kernel_src = samp_src[start:end]
        bad = re.search(r"vals\[\s*k_lim\s*-\s*1\s*\]\s*>\s*drop", kernel_src)
        assert not bad, (
            "[W6-sampling] _FAST_NUC_LOGITS_P2_SRC certifies `exact` using post-bf16-cast "
            "`vals[k_lim - 1] > drop` without raw float32 comparison!"
        )

    def test_w6_scheduler_reconciles_reservation_queue_and_passes_cache_obj(self):
        """[W6-06/09/21] scheduler.py must reconcile native reservation queue & pass deferred cache_obj."""
        sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
        assert '"cache_obj"' in sched_src or "'cache_obj'" in sched_src, (
            "[W6-06] scheduler.py does not pass deferred 'cache_obj' on boundary snapshot extraction!"
        )
        has_reconcile = "reconcile" in sched_src and "reservation" in sched_src
        assert has_reconcile, (
            "[W6-09] scheduler.py lacks native reservation queue reconciliation on inversion!"
        )


# ============================================================================
# 5. W7-07 Preemption StatePool Slot-Leak Regression (40-cycle loop)
# ============================================================================

class TestW7PreemptionSlotLeak:
    def test_w7_07_preemption_restore_40_cycles_no_slot_leak(self):
        """[W7-07] 40-cycle preemption+restore loop must call free_slot(v_slot) once per preempted slot.

        Executes the live `v41_reclaim_or_restore_if_needed`, `v41_preempt_victim_slot`,
        and `v41_restore_preempted_slot` methods extracted directly from `omlx/scheduler.py`
        against a fake 32-slot StatePool engine (bypassing unrelated prefix_cache.py import error).
        """
        from contextlib import suppress
        import logging
        import sys
        import types
        from typing import Any

        sched_path = REPO_ROOT / "omlx" / "scheduler.py"
        sched_src = sched_path.read_text()
        tree = ast.parse(sched_src)
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
        )
        wanted = {
            "v41_reclaim_or_restore_if_needed",
            "v41_preempt_victim_slot",
            "v41_restore_preempted_slot",
        }
        methods = [
            m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name in wanted
        ]
        assert {m.name for m in methods} == wanted, "Could not locate all 3 Scheduler methods"

        class _FakeRequestStatus:
            WAITING = "waiting"
            RUNNING = "running"

        # Provide minimal shim for `from .patches.deepseek_v41.metal41_engine import query_system_free_ram_gib`
        mod_ns: dict[str, Any] = {
            "__package__": "omlx",
            "Any": Any,
            "RequestStatus": _FakeRequestStatus,
            "logger": logging.getLogger("test_w7_07"),
            "suppress": suppress,
        }
        mod_code = ast.Module(
            body=[ast.ClassDef(name="_Extracted", bases=[], keywords=[], body=methods, decorator_list=[])],
            type_ignores=[],
        )
        ast.fix_missing_locations(mod_code)
        exec(compile(mod_code, str(sched_path), "exec"), mod_ns)
        extracted_cls = mod_ns["_Extracted"]

        class _FakeSlotLease:
            def __init__(self, slot_id: int):
                self.slot_id = slot_id
                self.detached = False

            def detach_without_free(self) -> None:
                self.detached = True

        class _FakeLayerCache:
            def __init__(self, slot_id: int):
                self._v41_native_slot_id = slot_id
                self._v41_native_slot_lease = _FakeSlotLease(slot_id)

        class _FakeReq:
            def __init__(self, rid: str, slot_id: int):
                self.request_id = rid
                self.status = _FakeRequestStatus.RUNNING
                self.batch_uid = None
                self.prompt_token_ids = [1] * 64
                self.output_token_ids = [2] * 32
                self._v41_native_slot_id = slot_id
                self._v41_native_slot_cache = [_FakeLayerCache(slot_id)]

        class _FakeEngine:
            MAX_SLOTS = 32

            def __init__(self):
                self._active: set[int] = set()
                self._next_id = 0
                self._snaps: dict[int, int] = {}
                self._next_snap = 1
                self.alloc_calls = 0
                self.free_calls: list[int] = []

            def is_ready(self) -> bool:
                return True

            def reservation_fcfs_stats(self) -> dict[str, int]:
                return {"free_kv_pages": 1024}

            def allocate_slot(self) -> int:
                for sid in range(self.MAX_SLOTS):
                    if sid not in self._active:
                        self._active.add(sid)
                        self.alloc_calls += 1
                        return sid
                raise RuntimeError("StatePool exhausted: all 32 slots active/leaked!")

            def free_slot(self, slot_id: int) -> bool:
                self.free_calls.append(int(slot_id))
                if int(slot_id) in self._active:
                    self._active.remove(int(slot_id))
                    return True
                return False

            def preempt_slot_to_host(self, slot_id: int) -> dict[str, Any]:
                snap_id = self._next_snap
                self._next_snap += 1
                self._snaps[snap_id] = int(slot_id)
                return {"ok": True, "snapshot_id": snap_id}

            def restore_preempted_slot(self, dst_slot: int, snap_id: int) -> dict[str, Any]:
                self._snaps.pop(int(snap_id), None)
                return {"ok": True, "slot_id": int(dst_slot)}

        eng = _FakeEngine()

        class _FakeScheduler(extracted_cls):
            def __init__(self):
                self.running: dict[str, Any] = {}
                self.waiting = []
                self._v41_preempted_snapshots: dict[str, int] = {}
                self._v41_preempted_requests: dict[str, Any] = {}
                self._v41_kv_blocked_sig = None

            def _v41_native_engine(self):
                return eng

            def v41_vm_watchdog_min_free_ram_gib(self) -> float:
                return 8.0

            def _v41_iter_requests(self, container):
                return list(container.values()) if isinstance(container, dict) else list(container or ())

            def _v41_resolve_request_slot_and_cache(self, req):
                return req._v41_native_slot_id, req._v41_native_slot_cache

            def v41_release_reservation(self, rid: str) -> None:
                pass

        sched = _FakeScheduler()
        # Keep 1 anchor running request (len(running_reqs) > 1 required to select victim!)
        anchor_sid = eng.allocate_slot()
        anchor_req = _FakeReq("anchor", anchor_sid)
        # Inject minimal shim for metal41_engine.query_system_free_ram_gib if needed
        m41_shim = types.ModuleType("omlx.patches.deepseek_v41.metal41_engine")
        m41_shim.query_system_free_ram_gib = lambda: 1.0  # type: ignore[attr-defined]
        prev_mod = sys.modules.get("omlx.patches.deepseek_v41.metal41_engine")
        if prev_mod is None:
            sys.modules["omlx.patches.deepseek_v41.metal41_engine"] = m41_shim
        try:
            for cycle in range(40):
                sched.running["anchor"] = anchor_req
                rid = f"req_{cycle}"
                sid = eng.allocate_slot()
                req = _FakeReq(rid, sid)
                sched.running[rid] = req
                # Trigger preemption of newest running victim (free RAM 1.0 < min_free 8.0)
                pre = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=1.0)
                assert pre.get("action") == "preempted", (
                    f"[W7-07] cycle {cycle}: preemption failed: {pre} (active_slots={len(eng._active)})"
                )
                assert pre.get("slot_id") == sid
                assert sid in eng.free_calls, (
                    f"[W7-07] BUG: cycle {cycle} preempted slot {sid} without calling "
                    f"eng.free_slot({sid})! (active_slots={len(eng._active)}/{eng.MAX_SLOTS}, "
                    f"total_free_calls={len(eng.free_calls)})"
                )
                # Recover RAM (20.0 >= 8.0 + 4.0) to restore snapshot into a free slot
                rst = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=20.0)
                assert rst.get("action") in ("restored", "noop")
                # Release restored victim slot simulating request completion (keep anchor alive)
                for active_sid in list(eng._active):
                    if active_sid != anchor_sid:
                        eng.free_slot(active_sid)
                sched.running.pop(rid, None)
            assert eng._active == {anchor_sid}, (
                f"[W7-07] leaked slots! active={sorted(eng._active)}, expected=[{anchor_sid}]"
            )
        finally:
            if prev_mod is None:
                sys.modules.pop("omlx.patches.deepseek_v41.metal41_engine", None)


# ============================================================================
# 6. Pass 8: D-0098 (statepool_bridge.py) & D-0070 (mtp.py) Invariants
# ============================================================================

def _parse_cpp_enum(header_path: Path, enum_name: str) -> dict[str, int]:
    # Strip line comments BEFORE matching `{...}` so braces inside comments (e.g. `{5,8,10}`)
    # never prematurely truncate the enum body!
    raw_lines = [ln.split("//", 1)[0] for ln in header_path.read_text().splitlines()]
    txt = "\n".join(raw_lines)
    m = re.search(rf"enum\s+class\s+{enum_name}\s*:\s*uint\d+_t\s*\{{([^}}]*)\}}", txt, re.S)
    assert m, f"Could not find C++ enum class {enum_name} in {header_path}"
    out: dict[str, int] = {}
    for line in m.group(1).splitlines():
        line = line.strip().rstrip(",")
        if not line or "=" not in line:
            continue
        name, val = [x.strip() for x in line.split("=", 1)]
        out[name] = int(val.rstrip("uU"), 0)
    return out


def _parse_py_intenum(py_path: Path, enum_name: str) -> dict[str, int]:
    tree = ast.parse(py_path.read_text())
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == enum_name:
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    tgt = stmt.targets[0]
                    if isinstance(tgt, ast.Name) and isinstance(stmt.value, ast.Constant):
                        out[tgt.id] = int(stmt.value.value)
    assert out, f"Could not find Python IntEnum {enum_name} in {py_path}"
    return out


def _norm_enum_name(n: str) -> str:
    if n.startswith("k") and len(n) > 1 and n[1].isupper():
        n = n[1:]
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", n).upper().replace("_", "")


class TestD0098StatePoolBridgeInvariants:
    """[D-0098#1,2,4,5 & W8-14] Pure-CPU ABI, locking, and teardown invariants."""

    def test_d0098_all_shared_intenum_parity(self):
        """[D-0098#4] Verify BOTH DecodeAttnRegime and LayerKvStage IntEnums match C++ 1:1."""
        sp_py = V41_PY / "statepool_bridge.py"
        pairs = [
            (NATIVE_V41 / "statepool" / "state_pool.h", "LayerKvStage"),
            (NATIVE_V41 / "statepool" / "decode_attn_dispatch.h", "DecodeAttnRegime"),
        ]
        mismatches = {}
        for hdr, name in pairs:
            cpp = {_norm_enum_name(k): (k, v) for k, v in _parse_cpp_enum(hdr, name).items()}
            py = {_norm_enum_name(k): (k, v) for k, v in _parse_py_intenum(sp_py, name).items()}
            missing = sorted(cpp[k][0] for k in cpp.keys() - py.keys())
            wrong = {
                cpp[k][0]: (cpp[k][1], py[k][1])
                for k in cpp.keys() & py.keys()
                if cpp[k][1] != py[k][1]
            }
            if missing or wrong:
                mismatches[name] = {"missing_in_py": missing, "wrong_value": wrong}
        assert not mismatches, f"[D-0098#4] Shared IntEnum parity drift: {mismatches}"

    def test_d0098_1_partial_view_shape_row0_only(self):
        """[D-0098#1] partial_kv_fp32 and partial_gate_fp32 must be (ms, NUM_RATIO2_SRC_LAYERS, 1, HEAD_DIM)."""
        src = (V41_PY / "statepool_bridge.py").read_text()
        matches = re.findall(r"shape=\(ms,\s*NUM_RATIO2_SRC_LAYERS,\s*(\d+),\s*HEAD_DIM\)", src)
        assert len(matches) == 2, f"Expected 2 partial view shapes, found {matches}"
        assert all(d == "1" for d in matches), (
            f"[D-0098#1] partial_kv/gate views use row dim {matches} instead of row-0-only [1, 1]!"
        )

    def test_d0098_2_get_default_bridge_lock_timeout_guard(self, monkeypatch):
        """[D-0098#2] Timeout-bounded call to get_default_statepool_bridge() must NOT self-deadlock."""
        from omlx.patches.deepseek_v41 import statepool_bridge as sb

        class _StubLib:
            def v41_p2_create(self, *a):
                return 0x1234

            def v41_p2_destroy(self, *a):
                pass

        # Ensure _DEFAULT_BRIDGE is None and _LIB is None so _load_lib() runs inside __init__
        monkeypatch.setattr(sb, "_DEFAULT_BRIDGE", None)
        monkeypatch.setattr(sb, "_LIB", None)
        monkeypatch.setattr(sb, "_load_lib_unlocked", lambda: _StubLib(), raising=False)
        monkeypatch.setattr(sb, "ensure_native_dylib", lambda force_rebuild=False: Path("/nonexistent"))

        def _fake_init(self, n_kv_pages_cap=16384, n_idx_pages_cap=16384):
            self._lib = sb._load_lib()
            self._handle = 0x1234
            self._max_slots = 0

        monkeypatch.setattr(sb.V41StatePoolBridge, "__init__", _fake_init)
        monkeypatch.setattr(sb.ctypes, "CDLL", lambda p: _StubLib())
        monkeypatch.setattr(sb, "_bind_abi", lambda lib: None)

        exc_box: list[BaseException] = []
        done = threading.Event()

        def _call():
            try:
                sb.get_default_statepool_bridge()
            except BaseException as e:  # pragma: no cover
                exc_box.append(e)
            finally:
                done.set()

        t = threading.Thread(target=_call, daemon=True)
        t.start()
        finished = done.wait(timeout=1.0)
        assert finished, (
            "[D-0098#2] DEADLOCK: get_default_statepool_bridge() hung >1.0s on non-reentrant _LIB_LOCK!"
        )
        assert not exc_box, f"Unexpected exception: {exc_box[0]!r}"

    def test_d0098_5_close_invalidates_all_7_views_and_max_slots(self):
        """[D-0098#5] V41StatePoolBridge.close() must clear all 7 views -> None & _max_slots -> 0 BEFORE destroy."""
        from omlx.patches.deepseek_v41 import statepool_bridge as sb

        events: list[tuple[str, object]] = []

        class _StubLib:
            def v41_p2_destroy(self, h):
                events.append(("destroy", h))
                events.append(("views_at_destroy", {
                    "slot_pos": bridge.slot_pos,
                    "engram_hist": bridge.engram_hist,
                    "win_ring": bridge.win_ring,
                    "page_table": bridge.page_table,
                    "partial_kv_fp32": bridge.partial_kv_fp32,
                    "partial_gate_fp32": bridge.partial_gate_fp32,
                    "topk_idx": bridge.topk_idx,
                    "_max_slots": bridge._max_slots,
                }))

        bridge = object.__new__(sb.V41StatePoolBridge)
        bridge._lib = _StubLib()
        bridge._handle = 0xCAFE
        bridge._max_slots = 32
        for attr in (
            "slot_pos", "engram_hist", "win_ring", "page_table",
            "partial_kv_fp32", "partial_gate_fp32", "topk_idx",
        ):
            setattr(bridge, attr, object())

        bridge.close()
        assert bridge._handle is None
        for attr in (
            "slot_pos", "engram_hist", "win_ring", "page_table",
            "partial_kv_fp32", "partial_gate_fp32", "topk_idx",
        ):
            assert getattr(bridge, attr) is None, (
                f"[D-0098#5] close() failed to invalidate zero-copy view {attr} -> None!"
            )
        assert bridge._max_slots == 0, f"[D-0098#5] close() left _max_slots={bridge._max_slots} != 0!"
        # Also verify clearing happened BEFORE v41_p2_destroy!
        snap = dict(events).get("views_at_destroy", {})
        assert all(snap.get(k) is None for k in (
            "slot_pos", "engram_hist", "win_ring", "page_table",
            "partial_kv_fp32", "partial_gate_fp32", "topk_idx",
        )) and snap.get("_max_slots") == 0, (
            f"[D-0098#5] close() did NOT invalidate views BEFORE calling v41_p2_destroy: {snap}"
        )


class TestD0070MtpInvariants:
    """[D-0070#1..6] Static + behavioral checks on omlx/patches/deepseek_v41/mtp.py."""

    def test_d0070_2_no_fail_open_sig_ok_or(self):
        """[D-0070#2] Ban fail-open `sig_ok = sig_ok or ...` in mtp.py."""
        src = (V41_PY / "mtp.py").read_text()
        assert "sig_ok = sig_ok or" not in src, (
            "[D-0070#2] BUG: mtp.py uses fail-open `sig_ok = sig_ok or bool(eng._match_stoch_cache_sig(...))`!"
        )

    def test_d0070_4_draft_q4_ms_4arg_filtered_calibration(self):
        """[D-0070#4] Every draft_q4_ms call in mtp.py must pass >= 4 args (or be in an except TypeError fallback of a >=4-arg try)."""
        src = (V41_PY / "mtp.py").read_text()
        tree = ast.parse(src)

        def _is_draft_q4_call(node: ast.AST) -> bool:
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "draft_q4_ms"
            )

        def _has_4arg_call(stmts: list[ast.stmt]) -> bool:
            for st in stmts:
                for sub in ast.walk(st):
                    if _is_draft_q4_call(sub) and (len(sub.args) + len(sub.keywords)) >= 4:
                        return True
            return False

        allowed_fallback_calls: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and _has_4arg_call(node.body):
                for h in node.handlers:
                    if isinstance(h.type, ast.Name) and h.type.id == "TypeError":
                        for st in h.body:
                            for sub in ast.walk(st):
                                if _is_draft_q4_call(sub):
                                    allowed_fallback_calls.add(id(sub))

        all_calls = [n for n in ast.walk(tree) if _is_draft_q4_call(n)]
        assert all_calls, "No draft_q4_ms(...) call found in mtp.py"
        bad = [
            (n.lineno, len(n.args) + len(n.keywords))
            for n in all_calls
            if (len(n.args) + len(n.keywords)) < 4 and id(n) not in allowed_fallback_calls
        ]
        assert not bad, (
            f"[D-0070#4] BUG: draft_q4_ms() call(s) with < 4 args outside TypeError fallback: {bad}"
        )

    def test_d0070_6_mixed_batch_sam_sibling_preservation(self):
        """[D-0070#6] Mixed-batch T>0 with mode_a_flags=[False, True] must NOT wipe neural sibling row 0."""
        src = (V41_PY / "mtp.py").read_text()
        assert "if any(sam_used_flags) or not sig_ok:" not in src, (
            "[D-0070#6] BUG: mtp.py checks `if any(sam_used_flags) or not sig_ok:` which wipes "
            "neural sibling rows to seq_lens=[1,1] whenever any single slot uses SAM!"
        )

    def test_d0070_1_path1_next_tree_plans_branching_reachable(self):
        """[D-0070#1] Path 1 linear_1cb tail must wire fixed_m_swap/next_alt_root_tokens into next_tree_plans."""
        src = (V41_PY / "mtp.py").read_text()
        start = src.index("# Path 1 & 3: Linear chain Strict 1-CB")
        end = src.index("sync_grammar_matcher_after_verify", start)
        tail = src[start:end]
        assert "next_tree_plans.append(" in tail, "Path 1 next_tree_plans.append(...) not found"
        assert "next_tree_plans.append(None)" not in tail, (
            "[D-0070#1] BUG: mtp.py Path 1 unconditionally appends None to next_tree_plans!"
        )
        for token in ("next_alt_root_tokens", "fixed_m_swap", "build_fixed_m_swap_plan"):
            assert token in tail, (
                f"[D-0070#1] BUG: mtp.py Path 1 tail missing {token!r} wiring for branching next_tree_plans!"
            )

    def test_d0070_3_overflow_or_empty_mask_clears_stoch_cache_sig(self):
        """[D-0070#3] mtp.py must clear _v41_stoch_cache_sig before raising on overflow or empty_mask."""
        src = (V41_PY / "mtp.py").read_text()
        pat = re.compile(
            r'if\s+bool\(step_res\.get\("(overflow|empty_mask)",\s*False\)\):(.*?)(?=\n\s*(?:if\b|#|gpu_ms_obs\b))',
            re.S,
        )
        matches = list(pat.finditer(src))
        assert len(matches) >= 2, (
            f"Expected >= 2 step_res overflow/empty_mask guard blocks in mtp.py, found {len(matches)}"
        )
        missing_clear: list[str] = []
        for m in matches:
            kind = m.group(1)
            body = m.group(2)
            has_raise = re.search(r"raise\s+(?:AssertionError|RuntimeError)\b", body) is not None
            has_clear = (
                "_clear_stoch_cache_sig" in body or "_v41_stoch_cache_sig = None" in body
            )
            if has_raise and not has_clear:
                line_no = src.count("\n", 0, m.start()) + 1
                missing_clear.append(f"{kind}@{line_no}")
        assert not missing_clear, (
            f"[D-0070#3] BUG: mtp.py raises on overflow/empty_mask without clearing "
            f"_v41_stoch_cache_sig first: {missing_clear}"
        )


# ============================================================================
# 7. Pass 9: D-0112 (dspark.py 3x P0) & Opus Wave 9 (batch_generator.py)
# ============================================================================

class TestD0112DsparkInvariants:
    """[D-0112#1..3] Pure-CPU AST/source contracts for omlx/patches/deepseek_v41/dspark.py."""

    def test_d0112_1_no_raw_2d_mxfp8_scales_in_dspark_sorted_moe(self):
        """[D-0112#1] _dspark_sorted_mxfp4_moe must guard 2D MXFP8 scales in both NAX & fallback paths."""
        dspark_src = (V41_PY / "dspark.py").read_text()
        start = dspark_src.index("def _dspark_sorted_mxfp4_moe(")
        next_def = dspark_src.find("\ndef ", start + 10)
        fn_body = dspark_src[start:] if next_def == -1 else dspark_src[start:next_def]

        has_2d_guard = (
            "is_2d_scales" in fn_body
            or "SCALE_2D" in fn_body
            or "MXFP8_2D" in fn_body
            or "_ephemeral_1d_scales" in fn_body
        )
        assert has_2d_guard, (
            "[D-0112#1] BUG: _dspark_sorted_mxfp4_moe does not check is_2d_scales / SCALE_2D!"
        )

        # Check fallback does not pass raw .scales directly to mx.quantized_matmul without qmm_pad6 / 1D conversion
        bad_raw = []
        for m in re.finditer(r"mx\.quantized_matmul\([^)]{0,280}(?:\.scales|fw\[1\])", fn_body, re.S):
            ctx = fn_body[max(0, m.start() - 250) : m.end() + 80]
            if "qmm_pad6" not in ctx and "_ephemeral_1d_scales" not in ctx and "is_2d_scales" not in ctx:
                bad_raw.append(m.group(0).splitlines()[0][:80])
        assert not bad_raw, (
            f"[D-0112#1] BUG: _dspark_sorted_mxfp4_moe passes raw 2D scales to mx.quantized_matmul: {bad_raw}"
        )

        # Cross-file scan across omlx/patches/deepseek_v41/*.py for raw mx.quantized_matmul(..., *.scales)
        # without 2D-scale protection in nearby context.
        cross_bad = []
        for py_file in sorted(V41_PY.glob("*.py")):
            if py_file.name.startswith("test_"):
                continue
            txt = py_file.read_text()
            for m in re.finditer(r"mx\.quantized_matmul\([^)]{0,280}\.scales\b", txt, re.S):
                ctx = txt[max(0, m.start() - 350) : m.end() + 80]
                if (
                    "is_2d_scales" not in ctx
                    and "MXFP8_2D" not in ctx
                    and "_ephemeral_1d_scales" not in ctx
                    and "qmm_pad6" not in ctx
                    and "scales.ndim" not in ctx
                ):
                    ln = txt.count("\n", 0, m.start()) + 1
                    cross_bad.append(f"{py_file.name}:{ln}")
        assert not cross_bad, (
            f"[D-0112#1] Raw mx.quantized_matmul(..., *.scales) lacking 2D-scale guard: {cross_bad}"
        )

    def test_d0112_2_batched_dspark_cache_cos_sin_length(self):
        """[D-0112#2] Single batched DSparkContextCache must expand first_caches/pos_caches to len==batch."""
        dspark_src = (V41_PY / "dspark.py").read_text()
        idx = dspark_src.index("first_caches =")
        snippet = dspark_src[max(0, idx - 80) : idx + 220]
        expands_to_batch = (
            "* batch" in snippet
            or "* b" in snippet
            or "range(batch)" in snippet
            or "range(b)" in snippet
            or "expand" in snippet
        )
        assert expands_to_batch and "else [cache[0]]" not in snippet, (
            "[D-0112#2] BUG: dspark.py sets `first_caches = cache[0] if isinstance(cache[0], list) "
            f"else [cache[0]]` (len 1 instead of batch -> cos/sin shape mismatch!):\n{snippet}"
        )

    def test_d0112_3_dspark_route_sort_tile_m_slots_cap(self):
        """[D-0112#3 / W14-09] _route_sort_tile_kernel must be strictly guarded by m_slots <= 1024 (with build_tile_table_sorted above 1024)."""
        dspark_src = (V41_PY / "dspark.py").read_text()
        start = dspark_src.index("can_nax_mxfp4 = (")
        end = dspark_src.index("tiled_aff13 =", start)
        block = dspark_src[start:end]
        rk_idx = block.index("_route_sort_tile_kernel()")
        before_rk = block[max(0, rk_idx - 200) : rk_idx]
        after_rk = block[rk_idx:]
        assert re.search(r"m_slots\s*<=\s*1024\b", before_rk), (
            "[D-0112#3/W14-09] BUG: dspark.py calls _route_sort_tile_kernel() without an "
            f"`m_slots <= 1024` guard matching `threadgroup int sel_e[1024]`:\n{before_rk}"
        )
        assert "build_tile_table_sorted" in after_rk, (
            "[D-0112#3/W14-09] BUG: dspark.py missing `build_tile_table_sorted` branch for m_slots > 1024!"
        )


class TestWave9BatchGeneratorLifecycleInvariants:
    """[W9-21..25] Pure-CPU contracts for batch_generator.py and speculative drafters."""

    def test_w9_21_22_native_to_fallback_and_reentry_handoff(self):
        """[W9-21/22] When _try_native_metal41_speculative_next returns None with state present, handoff must reconcile/clear it."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        fn_start = bg_src.index("def patched_next(")
        fn_end = bg_src.index("\n        def patched_filter(", fn_start)
        fn_body = bg_src[fn_start:fn_end]

        call_idx = fn_body.index("native_res = _try_native_metal41_speculative_next(self)")
        after = fn_body[call_idx : call_idx + 1200]
        assert "_omlx_native_m41_spec_state" in after, (
            "[W9-21/22] BUG: batch_generator.py patched_next() falls straight through when "
            "_try_native_metal41_speculative_next returns (None, None) without reconciling/clearing "
            "_omlx_native_m41_spec_state!"
        )

    def test_w9_23_batch_policy_for_next_has_live_caller(self):
        """[W9-23] _batch_policy_for_next must have >= 1 live call site inside patched_next."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        tree = ast.parse(bg_src)
        calls_in_patched_next = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "patched_next":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        if isinstance(fn, ast.Name) and fn.id == "_batch_policy_for_next":
                            calls_in_patched_next += 1
        assert calls_in_patched_next >= 1, (
            "[W9-23] BUG: _batch_policy_for_next is dead/uncalled inside patched_next!"
        )

    def test_w9_25_parked_cooldown_advances_drafter_fed_and_resumes_tail(self):
        """[W9-25] Parked cooldown must NOT drop observe() without advancing row.fed/row.end or tail window."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        idx = bg_src.index("def _is_batch_parked_for_drafter(")
        end = bg_src.index("def patched_bg_remove(", idx)
        scoped_block = bg_src[idx:end]
        assert "drafter_uids = None if _is_batch_parked_for_drafter(self) else uids" in scoped_block or "parked" in scoped_block
        if "drafter_uids = None if _is_batch_parked_for_drafter(self) else uids" in scoped_block:
            has_parked_advance = False
            for rel in ("dflash/drafter.py", "dspine/drafter.py"):
                dp = REPO_ROOT / "omlx" / "speculative" / rel
                if dp.exists():
                    dt = dp.read_text()
                    if "parked" in dt.lower() and ("ring_slots" in dt or ".fed" in dt):
                        has_parked_advance = True
            assert has_parked_advance, (
                "[W9-25] BUG: batch_generator.py sets drafter_uids=None while parked "
                "(silently dropping observe() with no parked fed/end or ring_slots tail handoff!)"
            )


class TestD0113PrefixCacheInvariants:
    """[D-0113#1..2] Pure-CPU contracts for prefix_cache.py and paged_cache.py."""

    def test_d0113_1_extra_key_ranges_3tuple_and_offsets_all_5_sites(self):
        """[D-0113#1] All 5 block-hash sites must use resolve_block_extra_key_ranges (3-tuples, multi-range, intra-block offsets)."""
        pc_path = REPO_ROOT / "omlx" / "cache" / "prefix_cache.py"
        pg_path = REPO_ROOT / "omlx" / "cache" / "paged_cache.py"

        required_sites = [
            (pc_path, "store_cache"),
            (pc_path, "_find_best_prefix_match"),
            (pc_path, "_update_prefix_index"),
            (pg_path, "get_computed_blocks"),
            (pg_path, "_match_tail_block"),
        ]

        legacy_sites = []
        missing_new_sites = []
        for path, fn_name in required_sites:
            tree = ast.parse(path.read_text())
            fn_node = next(
                (
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == fn_name
                ),
                None,
            )
            assert fn_node is not None, f"Could not locate {path.name}:{fn_name}"
            called_names = set()
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        called_names.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        called_names.add(sub.func.attr)
            if "resolve_block_extra_keys" in called_names:
                legacy_sites.append(f"{path.name}:{fn_name}")
            if "resolve_block_extra_key_ranges" not in called_names:
                missing_new_sites.append(f"{path.name}:{fn_name}")

        # Exercise the live resolver functions directly from paged_cache.py
        from omlx.cache.paged_cache import (
            compute_block_hash,
            resolve_block_extra_key_ranges,
            resolve_block_extra_keys,
        )

        # Verify resolve_block_extra_key_ranges handles 3-tuples, multi-range, and intra-block offsets cleanly.
        r3_a = resolve_block_extra_key_ranges(
            0, 16, extra_key_ranges=[(1, 5, ("img", "a")), (8, 12, ("img", "b"))]
        )
        r3_b = resolve_block_extra_key_ranges(
            0, 16, extra_key_ranges=[(2, 6, ("img", "a")), (8, 12, ("img", "b"))]
        )
        assert len(r3_a) == 2 and len(r3_b) == 2, f"Expected 2 overlapping ranges in [0,16), got {r3_a}, {r3_b}"
        h_a = compute_block_hash(None, list(range(16)), extra_keys=tuple(r3_a), model_name="m")
        h_b = compute_block_hash(None, list(range(16)), extra_keys=tuple(r3_b), model_name="m")
        h_a2 = compute_block_hash(None, list(range(16)), extra_keys=tuple(r3_a), model_name="m")
        assert h_a == h_a2, "Hash must be bit-identical for identical 3-tuple ranges"
        assert h_a != h_b, "Intra-block offset shift must produce distinct block hashes"

        # If any of the 5 sites still invokes legacy resolve_block_extra_keys, prove it crashes on 3-tuples.
        legacy_crash = None
        if legacy_sites:
            try:
                resolve_block_extra_keys(
                    16, extra_key_ranges=[(1, 5, ("img", "a")), (8, 12, ("img", "b"))]
                )
            except ValueError as exc:
                legacy_crash = str(exc)

        assert not legacy_sites and not missing_new_sites, (
            f"[D-0113#1] BUG: block-hash sites still call legacy resolve_block_extra_keys "
            f"(3-tuple ValueError={legacy_crash!r}): legacy={legacy_sites}, missing_new={missing_new_sites}"
        )

    def test_d0113_2_sealed_pin_overwrite_purges_dedup_and_single_exit_ast(self):
        """[D-0113#2] register_v41_sealed_pin overwrite must purge old_flat from SafeKV dedup, and all _v41_deferred_unpin_queue.append calls must route through one helper."""
        pc_path = REPO_ROOT / "omlx" / "cache" / "prefix_cache.py"
        src = pc_path.read_text()
        tree = ast.parse(src)

        # 1. AST single-exit check: every _v41_deferred_unpin_queue.append(...) must live in ONE helper function.
        append_sites = []

        def _visit(node: ast.AST, enclosing_fn: str | None) -> None:
            cur_fn = enclosing_fn
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cur_fn = node.name
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "append"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "_v41_deferred_unpin_queue"
                ):
                    append_sites.append((cur_fn, node.lineno))
            for child in ast.iter_child_nodes(node):
                _visit(child, cur_fn)

        _visit(tree, None)
        assert append_sites, "Expected to find _v41_deferred_unpin_queue.append calls in prefix_cache.py"
        unique_helpers = sorted({fn for fn, _ in append_sites})

        # 2. Behavioral check on register_v41_sealed_pin overwrite (compile isolated methods so we don't depend on unrelated NameError: Iterable).
        import collections
        import threading
        import time as _time
        from dataclasses import dataclass

        @dataclass
        class _FakePin:
            block_hash: bytes
            prefix_tokens: int
            phys_pages_by_src: tuple
            pinned_page_count: int
            is_checkpoint_endpoint: bool
            tenant_id: str | int
            last_access_ns: int

            def flat_phys_pages(self) -> tuple[int, ...]:
                return tuple(p for sp in self.phys_pages_by_src for p in sp if p >= 0)

        ns: dict = {
            "Any": object,
            "BlockHash": bytes,
            "Iterable": __import__("typing").Iterable,
            "V41EndpointSnapshot": object,
            "_V41SealedBlockPin": _FakePin,
            "time": _time,
        }
        method_nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name
            in (
                {"_purge_v41_dedup_pages_locked", "register_v41_sealed_pin", "_sync_v41_reclaimable_count"}
                | set(unique_helpers)
            )
        ]
        assert {"_purge_v41_dedup_pages_locked", "register_v41_sealed_pin", "_sync_v41_reclaimable_count"} <= {
            n.name for n in method_nodes
        }
        for fn_node in method_nodes:
            mod = ast.Module(body=[fn_node], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(pc_path), "exec"), ns)

        class _FakeIndex:
            def __init__(self):
                self._v41_pin_lock = threading.Lock()
                self._v41_sealed_pins = collections.OrderedDict()
                self._v41_pinned_pages_total = 0
                self._v41_deferred_unpin_queue = []
                self._v41_win_ring_lru = collections.OrderedDict()
                self._v41_win_ring_lru_cap = 8
                self._v41_state_pool_sync_cb = None
                self._v41_dedup_phys_index = {7: [("t0", b"dg7")]}
                self._v41_tenant_dedup_maps = {"t0": {b"dg7": (7, b"h0")}}
                self._v41_dedup_total_entries = 1

            _purge_v41_dedup_pages_locked = ns["_purge_v41_dedup_pages_locked"]
            _sync_v41_reclaimable_count = ns["_sync_v41_reclaimable_count"]
            register_v41_sealed_pin = ns["register_v41_sealed_pin"]

        if len(unique_helpers) == 1 and unique_helpers[0] not in (
            "_purge_v41_dedup_pages_locked",
            "_sync_v41_reclaimable_count",
            "register_v41_sealed_pin",
        ):
            setattr(_FakeIndex, unique_helpers[0], ns[unique_helpers[0]])

        idx = _FakeIndex()
        idx.register_v41_sealed_pin(b"h0", 16, ((7,), (), (), ()), tenant_id="t0")
        idx.register_v41_sealed_pin(b"h0", 16, ((42,), (), (), ()), tenant_id="t0")

        assert idx._v41_deferred_unpin_queue == [(7,)], f"Unexpected unpin queue: {idx._v41_deferred_unpin_queue}"
        stale_phys_left = 7 in idx._v41_dedup_phys_index
        stale_tenant_left = b"dg7" in idx._v41_tenant_dedup_maps.get("t0", {})
        assert not stale_phys_left and not stale_tenant_left and idx._v41_dedup_total_entries == 0, (
            f"[D-0113#2] BUG: register_v41_sealed_pin overwrite queued old_flat=(7,) for unpin "
            f"WITHOUT purging SafeKV dedup table! phys_index={idx._v41_dedup_phys_index}, "
            f"tenant_maps={idx._v41_tenant_dedup_maps}, total={idx._v41_dedup_total_entries}"
        )
        assert len(unique_helpers) == 1, (
            f"[D-0113#2] BUG: _v41_deferred_unpin_queue.append is scattered across {len(append_sites)} sites "
            f"in {unique_helpers} instead of routing through a single dedup-purging helper: {append_sites}"
        )


class TestD0114ProcessMemoryEnforcerInvariants:
    """[D-0114#1..4] Pure-CPU AST/symbol contracts for process_memory_enforcer.py and psutil_compat.py."""

    def test_d0114_1_no_await_inside_engine_pool_lock_ast(self):
        """[D-0114#1] process_memory_enforcer.py must NOT execute `await` while holding self._engine_pool._lock (or any *_lock)."""
        pme_path = REPO_ROOT / "omlx" / "process_memory_enforcer.py"
        tree = ast.parse(pme_path.read_text())
        violations = []

        def _is_lock_expr(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Attribute) and expr.attr.endswith("_lock"):
                return True
            if isinstance(expr, ast.Name) and expr.id.endswith("_lock"):
                return True
            return False

        def _find_awaits_no_nested_fn(node: ast.AST) -> list[int]:
            hits = []
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(child, ast.Await):
                    hits.append(child.lineno)
                hits.extend(_find_awaits_no_nested_fn(child))
            return hits

        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncWith):
                for item in node.items:
                    if _is_lock_expr(item.context_expr):
                        for stmt in node.body:
                            for ln in _find_awaits_no_nested_fn(stmt):
                                violations.append((node.lineno, ln))

        assert not violations, (
            f"[D-0114#1] BUG: process_memory_enforcer.py performs await while holding lock "
            f"(async_with_line, await_line)={violations}"
        )

    def test_d0114_1_engine_pool_method_resolution_ast(self):
        """[D-0114#1] Every self._engine_pool.<method>(...) call in process_memory_enforcer.py must exist on EnginePool."""
        pme_path = REPO_ROOT / "omlx" / "process_memory_enforcer.py"
        ep_path = REPO_ROOT / "omlx" / "engine_pool.py"

        ep_tree = ast.parse(ep_path.read_text())
        ep_cls = next(
            n for n in ep_tree.body if isinstance(n, ast.ClassDef) and n.name == "EnginePool"
        )
        ep_methods = {
            n.name
            for n in ep_cls.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        pme_tree = ast.parse(pme_path.read_text())
        missing_calls = []
        checked_calls = 0
        for node in ast.walk(pme_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if (
                    isinstance(val, ast.Attribute)
                    and val.attr == "_engine_pool"
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "self"
                ):
                    checked_calls += 1
                    method = node.func.attr
                    if method not in ep_methods:
                        missing_calls.append((method, node.lineno))

        assert checked_calls >= 5, f"Expected >=5 self._engine_pool.<method>() calls, saw {checked_calls}"
        assert not missing_calls, (
            f"[D-0114#1] BUG: process_memory_enforcer.py calls missing EnginePool method(s): {missing_calls}"
        )

    def test_d0114_2_3_4_required_safety_hooks_wired_in_enforcer(self):
        """[D-0114#2,3,4] Verify Lyapunov governor, pressure monitor, v41 metal bytes, WarmMmapPool, turn trie, and compressor watchdog hooks."""
        pme_src = (REPO_ROOT / "omlx" / "process_memory_enforcer.py").read_text()
        ps_src = (REPO_ROOT / "omlx" / "utils" / "psutil_compat.py").read_text()
        pme_tree = ast.parse(pme_src)
        ps_tree = ast.parse(ps_src)

        pme_missing = []
        for sym in (
            "MonotoneLyapunovGovernor",
            "start_memory_pressure_monitor",
            "stop_memory_pressure_monitor",
            "get_v41_metal_bytes",
            "try_reserve",
            "on_memory_pressure",
            "shed_turn_trie_memory",
        ):
            if sym not in pme_src:
                pme_missing.append(sym)
        if "WarmMmapPool" not in pme_src and "warm_mmap_pool" not in pme_src:
            pme_missing.append("WarmMmapPool/warm_mmap_pool")

        pme_cls = next(
            n for n in pme_tree.body if isinstance(n, ast.ClassDef) and n.name == "ProcessMemoryEnforcer"
        )
        pme_methods = {
            n.name for n in pme_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if "check_compressor_watchdog" not in pme_methods:
            pme_missing.append("ProcessMemoryEnforcer.check_compressor_watchdog")

        ps_defs = {
            n.name
            for n in ps_tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        ps_missing = []
        if "check_compressor_watchdog" not in ps_defs:
            ps_missing.append("psutil_compat.check_compressor_watchdog")
        if "HOST_VM_INFO64_REV6_BYTES" not in ps_src:
            ps_missing.append("psutil_compat.HOST_VM_INFO64_REV6_BYTES")

        assert not pme_missing and not ps_missing, (
            f"[D-0114#2,3,4] BUG: missing required safety hook wiring! "
            f"enforcer_missing={pme_missing}, psutil_compat_missing={ps_missing}"
        )


class TestWave10BatchGeneratorDrafterInvariants:
    """[W10-15..17] Pure-CPU contracts for DFlashDrafter, fused_batch.py, and batch_generator.py."""

    def test_w10_15_dflash_drafter_empty_jobs_safe(self):
        """[W10-15] DFlashDrafter.draft([]) must be a safe no-op and fused_batch.py must guard `if draft_jobs:`."""
        fb_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "fused_batch.py").read_text()
        fb_tree = ast.parse(fb_src)

        unguarded_calls = []

        def _walk_fb(node: ast.AST, in_draft_jobs_guard: bool) -> None:
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                now_guarded = in_draft_jobs_guard or (
                    ("draft_jobs" in test_src or re.search(r"\bjobs\b", test_src) is not None)
                    and "is not None" not in test_src
                )
                for stmt in node.body:
                    _walk_fb(stmt, now_guarded)
                for stmt in node.orelse:
                    _walk_fb(stmt, in_draft_jobs_guard)
                return
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "draft"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "drafter"
                    and not in_draft_jobs_guard
                ):
                    unguarded_calls.append(node.lineno)
            for child in ast.iter_child_nodes(node):
                _walk_fb(child, in_draft_jobs_guard)

        _walk_fb(fb_tree, False)

        # Directly invoke DFlashDrafter.draft(dummy, [])
        import types

        drafter_exc = None
        from omlx.speculative.dflash.drafter import DFlashDrafter

        dummy = object.__new__(DFlashDrafter)
        dummy.model = types.SimpleNamespace(context_dtype=object())
        dummy._window_size = 65
        dummy.block_size = 8
        try:
            dummy.draft([])
        except Exception as exc:  # noqa: BLE001
            drafter_exc = f"{type(exc).__name__}: {exc}"

        assert drafter_exc is None and not unguarded_calls, (
            f"[W10-15] BUG: DFlashDrafter.draft([]) raised {drafter_exc!r}; "
            f"unguarded drafter.draft(draft_jobs) lines in fused_batch.py={unguarded_calls}"
        )

    def test_w10_16_deferred_rollback_blocked_when_dfly2_active(self):
        """[W10-16] fused_batch.py must check dspark_dfly2_active before launching _dspark_draft_jobs ahead of _chain_rollback."""
        fb_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "fused_batch.py").read_text()
        idx = fb_src.index("bg._dspark_draft_jobs(jobs)", fb_src.index("defer_rollbacks"))
        window = fb_src[max(0, idx - 450) : idx + 250]
        assert "dspark_dfly2_active" in window, (
            "[W10-16] BUG: fused_batch.py launches bg._dspark_draft_jobs(jobs) ahead of "
            f"bg._chain_rollback without checking dspark_dfly2_active!\n{window}"
        )

    def test_w10_17_wide_window_verbatim_copy_clipped(self):
        """[W10-17] batch_generator.py must clip copied[:copy_block] when len(copied) >= copy_block instead of discarding."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        idx = bg_src.index("copy_block = drafter.depth if draft_jobs is None else state.depth")
        snippet = bg_src[idx : idx + 320]
        # Execute the exact `if draft_jobs is not None ...` block from batch_generator.py
        match = re.search(
            r"(if draft_jobs is not None and len\(copied\)[^\n]*:\n(?:\s+[^\n]+\n)+)",
            snippet,
        )
        assert match, f"Could not locate copy_block length guard in batch_generator.py:\n{snippet}"
        guard_code = match.group(1)
        # If there is an `elif` or `if len(copied) > copy_block:` clip right before it, include the whole snippet logic
        exec_ns = {"draft_jobs": [], "copied": [10, 11, 12, 13, 14, 15, 16], "copy_block": 4}
        exec(guard_code, exec_ns)
        assert exec_ns["copied"] == [10, 11, 12, 13] and "copied[:copy_block]" in snippet, (
            f"[W10-17] BUG: batch_generator.py discards wide-window verbatim copy when len(copied) > copy_block "
            f"(got copied={exec_ns['copied']} for copy_block=4):\n{guard_code}"
        )


class TestD0115LoadingInvariants:
    """[D-0115#1..4] Pure-CPU contracts for loading.py, scheduler.py, engine_pool.py, a8.py, and model.py."""

    def test_d0115_1_shell_engine_never_deadlocks_admission_or_keepwarm(self):
        """[D-0115#1] Shell engine (is_ready=True, has_loaded_weights=False) must NOT deadlock v41_select_waiting_index, enter keep-warm, or leak on loading exception."""
        import types

        # 1. Behavioral test of Scheduler.v41_select_waiting_index (isolated AST exec avoids unrelated prefix_cache NameError).
        sched_path = REPO_ROOT / "omlx" / "scheduler.py"
        sched_tree = ast.parse(sched_path.read_text())
        fn_select = next(
            n
            for n in ast.walk(sched_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "v41_select_waiting_index"
        )
        # Provide minimal Python FCFS stub matching the real queue API.
        from omlx.patches.deepseek_v41.spec_scheduler import KV_LEASE_PAGES_PER_2048_TOK

        class _FakeNativeShell:
            has_loaded_weights = False

            def is_ready(self) -> bool:
                return True

            def reservation_fcfs_stats(self) -> dict:
                return {"available_admission_pages": 0}

            def reservation_fcfs_enqueue(self, *_a, **_kw) -> None:
                pass

            def reservation_fcfs_try_admit(self, **_kw) -> dict:
                return {"admitted": False}

        class _FakePyQueue:
            total_kv_pages = 1024

            def __init__(self):
                self._items = []

            def enqueue(self, rid, pages, **kw):
                self._items.append((rid, pages))

            def remove(self, rid):
                self._items = [(r, p) for r, p in self._items if r != rid]

            def try_admit(self, **_kw):
                return self._items[0][0] if self._items else None

            def can_admit(self, **_kw):
                return True

            def try_admit_next(self, **_kw):
                return {"admitted": True, "req_id": self._items[0][0]} if self._items else {"admitted": False}

            def peek_head(self):
                return self._items[0] if self._items else None

            def pending_ids(self):
                return {r for r, _ in self._items}

            def admit_ready(self, *, used_kv_pages: int = 0, max_admit: int = 1):
                out = []
                while self._items and len(out) < max_admit:
                    rid, _pt = self._items.pop(0)
                    out.append(types.SimpleNamespace(request_id=rid))
                return out

            def stats(self):
                return {"available_admission_pages": 1024}

        sched_ns: dict = {
            "__name__": "omlx.scheduler",
            "__package__": "omlx",
            "KV_LEASE_PAGES_PER_2048_TOK": KV_LEASE_PAGES_PER_2048_TOK,
            "suppress": __import__("contextlib").suppress,
        }
        mod_s = ast.Module(body=[fn_select], type_ignores=[])
        ast.fix_missing_locations(mod_s)
        exec(compile(mod_s, str(sched_path), "exec"), sched_ns)

        fake_sched = types.SimpleNamespace(
            waiting=[types.SimpleNamespace(request_id="r0", num_prompt_tokens=64)],
            running=[],
            prefilling=[],
            _v41_req_id_map={},
            _v41_next_native_req_id=1,
            _v41_queued_for_kv=set(),
            _q=_FakePyQueue(),
            _eng=_FakeNativeShell(),
        )
        fake_sched._v41_iter_requests = lambda x: list(x or [])
        fake_sched._get_v41_reservation_queue = lambda: fake_sched._q
        fake_sched._v41_native_engine = lambda: fake_sched._eng
        sel_idx, sel_reason = sched_ns["v41_select_waiting_index"](fake_sched)

        # 2. Behavioral test of EnginePool._collect_native_metal41_engines
        ep_path = REPO_ROOT / "omlx" / "engine_pool.py"
        ep_tree = ast.parse(ep_path.read_text())
        fn_collect = next(
            n
            for n in ast.walk(ep_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_collect_native_metal41_engines"
        )
        ep_ns: dict = {}
        mod_e = ast.Module(body=[fn_collect], type_ignores=[])
        ast.fix_missing_locations(mod_e)
        exec(compile(mod_e, str(ep_path), "exec"), ep_ns)

        shell_eng = types.SimpleNamespace(
            has_loaded_weights=False,
            keep_warm_q4=lambda: None,
        )
        fake_pool = types.SimpleNamespace(
            _gpu_keep_warm_unloading_ids=set(),
            _entries={
                "m0": types.SimpleNamespace(
                    engine=types.SimpleNamespace(
                        _vlm_model=types.SimpleNamespace(
                            language_model=types.SimpleNamespace(_native_metal41_engine=shell_eng)
                        )
                    )
                )
            },
        )
        collected = ep_ns["_collect_native_metal41_engines"](fake_pool)

        # 3. AST check in loading.py: every m41_engine = DeepSeekV41Metal41Engine(...) must close m41_engine on exception.
        load_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "loading.py"
        load_tree = ast.parse(load_path.read_text())
        unprotected_inits = []

        def _has_m41_close_in_handlers(try_node: ast.Try) -> bool:
            for h in try_node.handlers:
                for sub in ast.walk(h):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "close"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "m41_engine"
                    ):
                        return True
            return False

        def _check_body(stmts: list[ast.stmt], protected: bool) -> None:
            for i, stmt in enumerate(stmts):
                if isinstance(stmt, ast.Try):
                    inner_prot = protected or _has_m41_close_in_handlers(stmt)
                    _check_body(stmt.body, inner_prot)
                    for h in stmt.handlers:
                        _check_body(h.body, protected)
                    _check_body(stmt.orelse, protected)
                    _check_body(stmt.finalbody, protected)
                    continue
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "m41_engine"
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "DeepSeekV41Metal41Engine"
                ):
                    # Protected if either already inside a try..except calling m41_engine.close(),
                    # OR immediately followed by such a try..except block.
                    next_prot = False
                    if i + 1 < len(stmts) and isinstance(stmts[i + 1], ast.Try):
                        next_prot = _has_m41_close_in_handlers(stmts[i + 1])
                    if not (protected or next_prot):
                        unprotected_inits.append(stmt.lineno)
                for field in ("body", "orelse"):
                    sub_stmts = getattr(stmt, field, None)
                    if isinstance(sub_stmts, list) and sub_stmts and isinstance(sub_stmts[0], ast.stmt):
                        _check_body(sub_stmts, protected)

        _check_body(load_tree.body, False)

        assert sel_idx == 0 and collected == [] and not unprotected_inits, (
            f"[D-0115#1] BUG: shell engine defect(s): "
            f"v41_select_waiting_index={(sel_idx, sel_reason)!r} (expected index 0 via Python FCFS), "
            f"_collect_native_metal41_engines len={len(collected)} (expected 0), "
            f"loading.py unprotected DeepSeekV41Metal41Engine lines={unprotected_inits}"
        )

    def test_d0115_2_repack_preserves_a8_and_num_experts(self):
        """[D-0115#2] repack_v41_weights_tiled must preserve num_experts (never 0) and loading.py/repack must not zero routed MoE when a8_prefill=True."""
        tiled_src = (V41_PY / "moe_expert_tiled.py").read_text()
        load_src = (V41_PY / "loading.py").read_text()

        fn_start = tiled_src.index("def repack_v41_weights_tiled(")
        fn_body = tiled_src[fn_start:]

        preserves_num_experts = (
            "num_experts" in fn_body
            and (
                'setattr(e, "num_experts"' in fn_body
                or "e.num_experts =" in fn_body
                or "setattr(e, '_num_experts'" in fn_body
                or 'setattr(e, "_num_experts"' in fn_body
            )
        )
        load_call_idx = load_src.index("repack_v41_weights_tiled(model.language_model)")
        load_window = load_src[max(0, load_call_idx - 250) : load_call_idx + 120]
        guards_a8 = "a8_prefill" in load_window or "a8_prefill" in fn_body

        assert preserves_num_experts and guards_a8, (
            f"[D-0115#2] BUG: repack_v41_weights_tiled zeroes e.w1/w2/w3 weights with "
            f"preserves_num_experts={preserves_num_experts}, guards_a8_prefill={guards_a8}!"
        )

    def test_d0115_3_tag_dense_a8_handles_pipeline_none_layers(self):
        """[D-0115#3] tag_dense_a8 must skip None layers in pipeline-parallel rank (start_idx > 0)."""
        import types

        from omlx.patches.deepseek_v41.a8 import tag_dense_a8

        class _MockLayer:
            def named_modules(self):
                return []

        stub_lm = types.SimpleNamespace(layers=[None, None, _MockLayer()])
        exc_msg = None
        tagged = None
        try:
            tagged = tag_dense_a8(stub_lm, 128)
        except Exception as exc:  # noqa: BLE001
            exc_msg = f"{type(exc).__name__}: {exc}"
        assert exc_msg is None and tagged == 0, (
            f"[D-0115#3] BUG: tag_dense_a8 crashed on pipeline-parallel None layers: {exc_msg!r}"
        )

    def test_d0115_4_model_close_balances_loader_gc_freeze(self):
        """[D-0115#4] Model.close() must check _v41_gc_frozen_by_loader and unfreeze/restore GC threshold (700, 10, 10) when native_eng is None."""
        model_src = (V41_PY / "model.py").read_text()
        fn_start = model_src.index("def close(self):")
        fn_body = model_src[fn_start:]
        has_flag_check = "_v41_gc_frozen_by_loader" in fn_body
        has_unfreeze = "unfreeze" in fn_body
        has_threshold_restore = "700" in fn_body and "set_threshold" in fn_body
        assert has_flag_check and has_unfreeze and has_threshold_restore, (
            f"[D-0115#4] BUG: Model.close() does not balance loader GC freeze "
            f"(flag_check={has_flag_check}, unfreeze={has_unfreeze}, threshold_restore={has_threshold_restore})!"
        )


class TestD0150SchedulerCedInvariants:
    """[D-0150#1, #3, #4] Pure-CPU contracts for scheduler.py CED snapshot guards and cache clearing."""

    def test_d0150_1_prefill_sites_set_ced_total_prompt_len(self):
        """[D-0150#1] Both _do_external_prefill and _forward_prefill_chunk must set ced_total_prompt_len."""
        sched_path = REPO_ROOT / "omlx" / "scheduler.py"
        sched_tree = ast.parse(sched_path.read_text())
        missing = []
        for fn_name in ("_do_external_prefill", "_forward_prefill_chunk"):
            fn_node = next(
                (
                    n
                    for n in ast.walk(sched_tree)
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ),
                None,
            )
            assert fn_node is not None, f"Could not find {fn_name} in scheduler.py"
            fn_src = ast.unparse(fn_node)
            if "ced_total_prompt_len" not in fn_src:
                missing.append(fn_name)
        assert not missing, (
            f"[D-0150#1] BUG: scheduler.py prefill site(s) missing `ced_total_prompt_len`: {missing}"
        )

    def test_d0150_3_legacy_ced_snapshot_boundary_exact_off_by_one(self):
        """[D-0150#3] _has_legacy_ced_full_snapshot_boundary must detect boundary == total_length - 1 (exact off-by-one)."""
        sched_path = REPO_ROOT / "omlx" / "scheduler.py"
        sched_tree = ast.parse(sched_path.read_text())
        fn_node = next(
            n
            for n in ast.walk(sched_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_has_legacy_ced_full_snapshot_boundary"
        )
        ns: dict = {}
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(sched_path), "exec"), ns)
        fn = ns["_has_legacy_ced_full_snapshot_boundary"]

        c_bs_hit = fn(
            boundary_enabled=True, chunk_start=0, chunk_end=130, total_length=257, block_size=256
        )
        c_tail_hit = fn(
            boundary_enabled=True, chunk_start=0, chunk_end=130, total_length=257, block_size=0, tail_at=256
        )
        c_sys_hit = fn(
            boundary_enabled=True, chunk_start=0, chunk_end=130, total_length=257, block_size=0, system_at=256
        )
        c_miss = fn(
            boundary_enabled=True, chunk_start=0, chunk_end=130, total_length=256, block_size=256
        )
        assert (c_bs_hit, c_tail_hit, c_sys_hit, c_miss) == (True, True, True, False), (
            "[D-0150#3] BUG: _has_legacy_ced_full_snapshot_boundary off-by-one! "
            f"got (bs_256_of_257={c_bs_hit}, tail_256_of_257={c_tail_hit}, "
            f"sys_256_of_257={c_sys_hit}, bs_256_of_256={c_miss}), "
            "expected (True, True, True, False)"
        )

    def test_d0150_4_all_prefill_loops_use_should_clear_after_chunk_ast(self):
        """[D-0150#4] Both _do_external_prefill and _run_prefill_chunks must call self._should_clear_after_chunk()."""
        sched_path = REPO_ROOT / "omlx" / "scheduler.py"
        sched_tree = ast.parse(sched_path.read_text())
        missing_helper = []
        opencoded = []
        for fn_name in ("_do_external_prefill", "_run_prefill_chunks"):
            fn_node = next(
                (
                    n
                    for n in ast.walk(sched_tree)
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ),
                None,
            )
            assert fn_node is not None, f"Could not find {fn_name} in scheduler.py"
            has_helper = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "_should_clear_after_chunk"
                for n in ast.walk(fn_node)
            )
            if not has_helper:
                missing_helper.append(fn_name)
            fn_src = ast.unparse(fn_node)
            if "self._memory_limit_bytes > 0 and usage_after_chunk >=" in fn_src:
                opencoded.append(fn_name)
        assert not missing_helper and not opencoded, (
            f"[D-0150#4] BUG: prefill loop(s) do not delegate inter-chunk clear to _should_clear_after_chunk(): "
            f"missing_helper={missing_helper}, opencoded={opencoded}"
        )


class TestW12StatePoolBridgeInvariants:
    """[W12-11..15] Pure-CPU contracts for statepool_bridge.py and decode_attn_dispatch.h."""

    def test_w12_11_partial_kv_gate_row_dim_1(self):
        """[W12-11] statepool_bridge.py must bind partial_kv_fp32 and partial_gate_fp32 with row dim 1 (not stale dim 2)."""
        bridge_src = (V41_PY / "statepool_bridge.py").read_text()
        stale = re.findall(r"shape\s*=\s*\(\s*ms\s*,\s*NUM_RATIO2_SRC_LAYERS\s*,\s*2\s*,\s*HEAD_DIM\s*\)", bridge_src)
        assert not stale, (
            f"[W12-11] BUG: statepool_bridge.py binds partial_kv_fp32/partial_gate_fp32 with stale dim 2 "
            f"(expected dim 1 matching state_pool.mm): {stale}"
        )
        ok = re.findall(r"shape\s*=\s*\(\s*ms\s*,\s*NUM_RATIO2_SRC_LAYERS\s*,\s*1\s*,\s*HEAD_DIM\s*\)", bridge_src)
        assert len(ok) == 2, f"[W12-11] Expected 2 row-dim-1 partial view bindings, got {len(ok)}"

    def test_w12_12_decode_attn_regime_1to1_parity(self):
        """[W12-12] Python DecodeAttnRegime must have exact 1:1 numeric parity with decode_attn_dispatch.h."""
        cpp_path = (
            REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "decode_attn_dispatch.h"
        )
        cpp_map = _parse_cpp_enum(cpp_path, "DecodeAttnRegime")
        from omlx.patches.deepseek_v41.statepool_bridge import DecodeAttnRegime

        py_map = {m.name: int(m.value) for m in DecodeAttnRegime}
        cpp_by_norm = {_norm_enum_name(k): (k, v) for k, v in cpp_map.items()}
        py_by_norm = {_norm_enum_name(k): (k, v) for k, v in py_map.items()}
        missing = {cpp_by_norm[k][0]: cpp_by_norm[k][1] for k in cpp_by_norm.keys() - py_by_norm.keys()}
        mismatched = {
            (cpp_by_norm[k][0], py_by_norm[k][0]): (cpp_by_norm[k][1], py_by_norm[k][1])
            for k in cpp_by_norm.keys() & py_by_norm.keys()
            if cpp_by_norm[k][1] != py_by_norm[k][1]
        }
        extra = {py_by_norm[k][0]: py_by_norm[k][1] for k in py_by_norm.keys() - cpp_by_norm.keys()}
        assert not missing and not mismatched and not extra, (
            f"[W12-12] BUG: DecodeAttnRegime drift vs decode_attn_dispatch.h! "
            f"missing={missing}, mismatched={mismatched}, extra={extra}"
        )

    def test_w12_13_14_bridge_methods_validate_slots_and_shapes(self):
        """[W12-13/14] decode_write_win_ring, compressor_ratio2_fp32, update_engram_hist_l0, benchmark_40l must validate slots_arr.shape==(B,), slot bounds via _sync_views_if_resized(), and Q/sink/cos/sin shapes."""
        bridge_path = V41_PY / "statepool_bridge.py"
        tree = ast.parse(bridge_path.read_text())
        targets = (
            "decode_write_win_ring",
            "compressor_ratio2_fp32",
            "update_engram_hist_l0",
            "benchmark_40l",
        )
        issues = []
        for fn_name in targets:
            fn_node = next(
                (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name),
                None,
            )
            assert fn_node is not None, f"Missing {fn_name}"
            body_src = ast.unparse(fn_node)
            if "slots_arr.shape" not in body_src:
                issues.append(f"{fn_name}: missing slots_arr.shape==(B,) check")
            if "_sync_views_if_resized" not in body_src:
                issues.append(f"{fn_name}: missing _sync_views_if_resized() bounds sync")
            if fn_name == "benchmark_40l":
                for arr_name in ("q_arr.shape", "sink_arr.shape", "cos_arr.shape", "sin_arr.shape"):
                    if arr_name not in body_src:
                        issues.append(f"benchmark_40l: missing {arr_name} check")
        assert not issues, (
            f"[W12-13/14] BUG: statepool_bridge.py missing input/bounds validation: {issues}"
        )

    def test_w12_15_import_preserves_engram_hist_for_nonempty_native_cache(self):
        """[W12-15] import_from_deepseek_v41_caches must NOT wipe engram_hist to -1 for non-empty (seq_len > 0) native-backed caches while keeping seq_len == 0 guard."""
        import types

        import numpy as np

        bridge_path = V41_PY / "statepool_bridge.py"
        tree = ast.parse(bridge_path.read_text())
        fn_node = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "import_from_deepseek_v41_caches"
        )
        ns: dict = {
            "Any": object,
            "ENGRAM_HISTORY_DEPTH": 3,
            "NUM_LAYERS": 40,
            "Optional": __import__("typing").Optional,
            "Sequence": __import__("typing").Sequence,
            "WIN_ROW_BYTES": 528,
            "compute_win_len": lambda pos: 0,
            "compute_win_slot": lambda pos, j: j,
            "np": np,
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(bridge_path), "exec"), ns)

        class _NativeCacheLayer:
            _v41_native_slot_id = 3

            def __init__(self, seq_len: int, eh: list[int]):
                self._items = [
                    np.array([seq_len], dtype=np.int64),
                    None,
                    None,
                    None,
                    None,
                    None,
                    np.array(eh, dtype=np.int64),
                    None,
                ]

            def __getitem__(self, i: int):
                return self._items[i]

        bridge = types.SimpleNamespace(
            slot_pos=np.zeros((4,), dtype=np.int32),
            engram_hist=np.full((4, 3), -99, dtype=np.int64),
            _sync_views_if_resized=lambda: 4,
            reset_slot=lambda s: None,
        )
        # Non-empty native-backed cache (seq_len=10) with real engram history [11, 22, 33]
        layers_nonempty = [_NativeCacheLayer(10, [11, 22, 33]) for _ in range(40)]
        ns["import_from_deepseek_v41_caches"](bridge, layers_nonempty, 0)
        got_nonempty = bridge.engram_hist[0, :].tolist()

        # Empty native-backed cache (seq_len=0) must still keep UP3-P1 -1 guard
        layers_empty = [_NativeCacheLayer(0, [11, 22, 33]) for _ in range(40)]
        ns["import_from_deepseek_v41_caches"](bridge, layers_empty, 1)
        got_empty = bridge.engram_hist[1, :].tolist()

        assert got_nonempty == [11, 22, 33] and got_empty == [-1, -1, -1], (
            f"[W12-15] BUG: import_from_deepseek_v41_caches wiped Slot 6 engram_hist on seq_len>0 native cache! "
            f"nonempty={got_nonempty} (expected [11, 22, 33]), empty={got_empty} (expected [-1, -1, -1])"
        )


class TestW12MtpFallbackAndStorageInvariants:
    """[W12-08, W12-16, W12-17] Pure-CPU contracts for MTP eligibility, F8 safetensors raw loading, and UP6-P8 pin hooks."""

    def test_w12_08_mtp_eligibility_false_for_native_only_mtp_and_slot_release(self):
        """[W12-08] _is_mtp_eligible & _is_mtp_batch_eligible must return False when _has_native_m41_mtp(model) is True with inner.mtp=None, and patched_next must release _omlx_native_m41_spec_state on fallback."""
        import types

        bg_path = REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py"
        bg_src = bg_path.read_text()
        bg_tree = ast.parse(bg_src)

        needed = (
            "_has_native_m41_mtp",
            "_model_has_mtp_module",
            "_cluster_mtp",
            "_model_supports_batch_mtp",
            "_is_mtp_eligible",
            "_is_mtp_batch_eligible",
        )
        ns: dict = {
            "Any": object,
            "Optional": __import__("typing").Optional,
            "inspect": __import__("inspect"),
            "_mtp_common_eligible": lambda gb: ns["_model_has_mtp_module"](gb.model),
            "_allows_new_mtp_activation": lambda gb, attr: True,
            "_has_grammar_processors": lambda gb: False,
        }
        for name in needed:
            fn = next(
                (n for n in ast.walk(bg_tree) if isinstance(n, ast.FunctionDef) and n.name == name),
                None,
            )
            assert fn is not None, f"Missing {name} in batch_generator.py"
            mod = ast.Module(body=[fn], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(bg_path), "exec"), ns)

        # Override _has_native_m41_mtp to simulate native-only Metal 4.1 DSpark MTP (inner.mtp is None, no external drafter).
        ns["_has_native_m41_mtp"] = lambda m: True
        native_only_model = types.SimpleNamespace(
            language_model=types.SimpleNamespace(mtp=None, _omlx_mtp_multi_request=True),
            _omlx_mtp_multi_request=True,
        )
        gb_single = types.SimpleNamespace(model=native_only_model, uids=[0])
        gb_batch = types.SimpleNamespace(model=native_only_model, uids=[0, 1])

        elig_single = ns["_is_mtp_eligible"](gb_single)
        elig_batch = ns["_is_mtp_batch_eligible"](gb_batch)

        fn_start = bg_src.index("def patched_next(")
        fn_end = bg_src.index("\n        def patched_filter(", fn_start)
        fn_body = bg_src[fn_start:fn_end]
        call_idx = fn_body.index("native_res = _try_native_metal41_speculative_next(self)")
        fallback_slice = fn_body[call_idx : call_idx + 1200]
        releases_state = "_omlx_native_m41_spec_state" in fallback_slice

        assert not elig_single and not elig_batch and releases_state, (
            f"[W12-08] BUG: native-only MTP (inner.mtp=None) treated as MLX MTP eligible! "
            f"_is_mtp_eligible={elig_single}, _is_mtp_batch_eligible={elig_batch}, "
            f"patched_next_releases_state={releases_state}"
        )

    def test_w12_16_load_safetensors_nocache_preserves_raw_f8_uint8_bytes(self, tmp_path):
        """[W12-16] load_safetensors_nocache must return raw mx.uint8 bit-identical bytes for F8_E4M3 and F8_E8M0 tensors."""
        import json
        import struct

        import mlx.core as mx
        import numpy as np

        from omlx.patches.deepseek_v41.storage import load_safetensors_nocache

        e4m3_bytes = bytes([0x00, 0x38, 0x40, 0x7E, 0x80, 0xBE, 0xC0, 0x3C])
        e8m0_bytes = bytes([0x00, 0x01, 0x7E, 0x7F, 0x80, 0xFE, 0x55, 0x42])
        payload = e4m3_bytes + e8m0_bytes
        header = {
            "t_e4m3": {"dtype": "F8_E4M3", "shape": [8], "data_offsets": [0, 8]},
            "t_e8m0": {"dtype": "F8_E8M0", "shape": [8], "data_offsets": [8, 16]},
        }
        hdr_raw = json.dumps(header).encode("utf-8")
        st_path = tmp_path / "f8_test.safetensors"
        st_path.write_bytes(struct.pack("<Q", len(hdr_raw)) + hdr_raw + payload)

        loaded = load_safetensors_nocache(st_path)
        t_e4 = loaded["t_e4m3"]
        t_e8 = loaded["t_e8m0"]
        assert t_e4.dtype == mx.uint8 and t_e8.dtype == mx.uint8, (
            f"[W12-16] BUG: load_safetensors_nocache converted F8 tensors away from uint8! "
            f"F8_E4M3 dtype={t_e4.dtype}, F8_E8M0 dtype={t_e8.dtype}"
        )
        assert np.asarray(t_e4).tobytes() == e4m3_bytes
        assert np.asarray(t_e8).tobytes() == e8m0_bytes

    def test_w12_17_pin_overwrite_purges_dedup_and_scheduler_wires_up6_p8_hooks(self):
        """[W12-17] register_v41_sealed_pin must call _purge_v41_dedup_pages_locked(old_flat) AND scheduler.py must call UP6-P8 pin hooks."""
        pc_src = (REPO_ROOT / "omlx" / "cache" / "prefix_cache.py").read_text()
        reg_start = pc_src.index("def register_v41_sealed_pin(")
        reg_end = pc_src.index("\n    def lookup_v41_endpoint(", reg_start)
        reg_body = pc_src[reg_start:reg_end]
        purges_in_reg = "_purge_v41_dedup_pages_locked(old_flat)" in reg_body

        sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
        missing_hooks = [
            hook
            for hook in ("bind_v41_prefix_cache", "flush_v41_deferred_unpins", "reclaim_v41_gpu_pins")
            if hook not in sched_src
        ]
        assert purges_in_reg and not missing_hooks, (
            f"[W12-17] BUG: purges_in_register_v41_sealed_pin={purges_in_reg}, "
            f"scheduler.py missing UP6-P8 pin hooks={missing_hooks}"
        )


class TestW12DsparkMxfp8AndQuantInvariants:
    """[W12-18..20] Pure-CPU contracts for dspark.py and decode_layer.py MXFP8/act-quant parity."""

    def test_w12_18_dspark_attn_mid_and_fallback_quantize_qr(self):
        """[W12-18] dspark_attn_mid_kernel must apply act_quant_value to qr_b AND dspark.py else branch must call quantize_activation(self.q_norm(...))."""
        dl_src = (V41_PY / "decode_layer.py").read_text()
        src_start = dl_src.index("_DSPARK_ATTN_MID_SRC = r\"\"\"")
        src_end = dl_src.index('"""', src_start + 30)
        kernel_src = dl_src[src_start:src_end]
        qr_line = next((ln for ln in kernel_src.splitlines() if "qr_b[d] =" in ln), "")
        kernel_quantizes_qr = "act_quant_value" in qr_line

        ds_src = (V41_PY / "dspark.py").read_text()
        else_idx = ds_src.index("qr = self.q_norm(")
        else_snippet = ds_src[max(0, else_idx - 60) : else_idx + 120]
        else_quantizes_qr = "quantize_activation(" in else_snippet and "self.q_norm(" in else_snippet

        assert kernel_quantizes_qr and else_quantizes_qr, (
            f"[W12-18] BUG: DSpark qr act_quant missing! "
            f"kernel_qr_line={qr_line!r} (has act_quant_value={kernel_quantizes_qr}), "
            f"dspark_else_quantizes_qr={else_quantizes_qr}"
        )

    def test_w12_19_no_unsatisfiable_mxfp8_not_quantize_input_and_qakv_uses_pad6(self):
        """[W12-19] dspark.py must not pair weight_format==MXFP8 with `not quantize_input`, and can_fused_qakv must use qmm_pad6 + quantize_activation."""
        ds_src = (V41_PY / "dspark.py").read_text()
        start = ds_src.index("can_fused_qakv = (")
        end = ds_src.index("\n        if can_fused_qakv:", start)
        block = ds_src[start:end]
        bad_not_qi = "not getattr(self.wq_a, \"quantize_input\"" in block or "not getattr(self.wkv, \"quantize_input\"" in block

        after_end = ds_src.index("defer_q_rope =", end)
        qakv_body = ds_src[end:after_end]
        uses_pad6 = "qmm_pad6" in qakv_body
        uses_qa = "quantize_activation(" in qakv_body

        assert not bad_not_qi and uses_pad6 and uses_qa, (
            f"[W12-19] BUG: dspark.py can_fused_qakv defect! "
            f"unsatisfiable_not_quantize_input={bad_not_qi}, uses_qmm_pad6={uses_pad6}, uses_quantize_activation={uses_qa}"
        )

    def test_w12_20_zero_bare_weight_format_eq_mxfp8_in_dspark(self):
        """[W12-20] Zero bare `weight_format(...) == decode_moe.MXFP8` checks may remain in dspark.py (must accept MXFP8_2D)."""
        ds_src = (V41_PY / "dspark.py").read_text()
        hits = []
        for lineno, line in enumerate(ds_src.splitlines(), start=1):
            if re.search(r"weight_format\([^)]*\)\s*==\s*(?:decode_moe\.)?MXFP8\b", line):
                hits.append(f"dspark.py:{lineno}: {line.strip()}")
        assert not hits, (
            f"[W12-20] BUG: bare weight_format(...) == decode_moe.MXFP8 check(s) remain in dspark.py:\n  "
            + "\n  ".join(hits)
        )


class TestW13NativeShellAndVmCompatInvariants:
    """[W13-04, W13-06, W13-07] Pure-CPU contracts for DSpine native head/embed, DFly2 native early return, and pre-macOS-27 inactive fallback."""

    def test_w13_04_dspine_binds_native_m41_head_without_disabling_option_a(self):
        """[W13-04] DSpine _find_embed must accept callable NativeMetal41Embedding without .weight AND HeadAccess must support native head adapters (.matmul/.rows/.rows_range)."""
        import types

        from omlx.speculative.dspine.model import HeadAccess, _find_embed

        class _NativeMetal41Embedding:
            def __call__(self, ids):
                return ids

        class _NativeMetal41Head:
            vocab_size = 129280
            hidden_size = 5120

            def matmul(self, x):
                return x

            def rows(self, ids):
                return ids

            def rows_range(self, start, end):
                return (start, end)

        native_embed = _NativeMetal41Embedding()
        native_head = _NativeMetal41Head()
        target = types.SimpleNamespace(
            language_model=types.SimpleNamespace(embed=native_embed, head=native_head)
        )

        embed_err = None
        found_embed = None
        try:
            found_embed = _find_embed(target)
        except Exception as exc:  # noqa: BLE001
            embed_err = f"{type(exc).__name__}: {exc}"

        head_err = None
        head_obj = None
        try:
            head_obj = HeadAccess(native_head)
        except Exception as exc:  # noqa: BLE001
            head_err = f"{type(exc).__name__}: {exc}"

        assert embed_err is None and found_embed is native_embed and head_err is None and head_obj is not None, (
            f"[W13-04] BUG: DSpine cannot bind native Metal 4.1 embedding/head without .weight! "
            f"_find_embed_err={embed_err!r}, HeadAccess_err={head_err!r}"
        )

    def test_w13_06_loading_native_m41_handles_dfly2_path_and_mtp_uses_project_lm_head(self):
        """[W13-06] loading.py native_metal41_only branch must consult dfly2_model_path() AND mtp.py:dspark_dfly2_step_logits must delegate to eng.project_lm_head when _native_m41_loaded() is active."""
        load_src = (V41_PY / "loading.py").read_text()
        start = load_src.index("m41_engine = DeepSeekV41Metal41Engine(")
        early_ret_end = load_src.index("return model, processor", start)
        native_branch = load_src[start:early_ret_end]
        handles_dfly2 = "dfly2_model_path" in native_branch

        mtp_src = (V41_PY / "mtp.py").read_text()
        fn_start = mtp_src.index("def dspark_dfly2_step_logits(")
        fn_end = mtp_src.index("\n    def dspark_forward(", fn_start)
        fn_body = mtp_src[fn_start:fn_end]
        uses_native_proj = "_native_m41_loaded" in fn_body and "project_lm_head" in fn_body

        assert handles_dfly2 and uses_native_proj, (
            f"[W13-06] BUG: DFly2 native Metal 4.1 wiring incomplete! "
            f"loading_native_branch_handles_dfly2={handles_dfly2}, "
            f"dspark_dfly2_step_logits_uses_project_lm_head={uses_native_proj}"
        )

    def test_w13_07_process_memory_enforcer_macos_pre27_inactive_fallback(self):
        """[W13-07] On macOS 15-26.x stats lacking active_internal & inactive_external, file_active must be max(0, reclaimable_ext - inactive)."""
        import types

        from omlx.utils import psutil_compat

        pme_path = REPO_ROOT / "omlx" / "process_memory_enforcer.py"
        pme_tree = ast.parse(pme_path.read_text())
        fn_node = next(
            n
            for n in ast.walk(pme_tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_dynamic_ceiling_terms"
        )

        # Realistic pre-macOS-27 vm stats: no active_internal, no inactive_external.
        # external=10 GiB, secluded=0, inactive=6 GiB, active=20 GiB, free=4 GiB, spec=0.
        GiB = 1 << 30
        pre27_stats = {
            "free": 4 * GiB,
            "speculative": 0,
            "external": 10 * GiB,
            "secluded": 0,
            "inactive": 6 * GiB,
            "active": 20 * GiB,
            "purgeable": 0,
        }
        ns: dict = {
            "get_phys_footprint": lambda: 2 * GiB,
            "get_graphics_footprint": lambda: 1 * GiB,
            "get_macos_vm_stats": lambda: pre27_stats,
            "psutil_compat": psutil_compat,
            "_OTHER_APP_RECLAIM_RATIO": {"balanced": 1.0},
            "logger": types.SimpleNamespace(warning=lambda *a, **k: None),
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(pme_path), "exec"), ns)

        fake_enforcer = types.SimpleNamespace(
            _memory_guard_tier="balanced",
            _tier_reserve_bytes=lambda: 4 * GiB,
            _external_process_bytes=lambda: 0,
            _get_static_ceiling=lambda: 16 * GiB,
            _release_credit=lambda usage, free: 0,
        )
        terms = ns["_dynamic_ceiling_terms"](fake_enforcer)
        # own_cpu = 2 - 1 = 1 GiB
        # reclaimable_ext = 10 GiB, inactive = 6 GiB -> expected file_active = 4 GiB
        # expected anon_active = 20 - 4 - 1 = 15 GiB
        # buggy code: file_active = 10 - 0 = 10 GiB -> anon_active = 20 - 10 - 1 = 9 GiB
        expected_other_apps = 15 * GiB
        assert terms["other_apps"] == expected_other_apps, (
            f"[W13-07] BUG: pre-macOS-27 fallback ignored stats['inactive'] when inactive_external is absent! "
            f"other_apps={terms['other_apps'] // GiB} GiB, expected {expected_other_apps // GiB} GiB "
            f"(file_active should be max(0, reclaimable_ext - inactive)=4 GiB, not reclaimable_ext=10 GiB)"
        )


class TestD0079AndD0121Invariants:
    """[D-0079#1..4, D-0121#3] Pure-CPU contracts for PCTree fallback/lazy-Q, B=1 conf truncation, DFly2 rollback deferral, and ANE ViT poisoned-bundle eviction."""

    def test_d0079_1_pctree_nonlinear_fallback_extracts_primary_chain_not_flat_siblings(self):
        """[D-0079#1] PCTree linear fallback must walk plan.children[u][0] and pair node_q[chain_nodes[j]] when not plan.is_linear."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        anchor = bg_src.index("if (\n            not plan.is_linear")
        fallback_end = bg_src.index("elif state.draft_tree is not None:", anchor)
        block = bg_src[anchor:fallback_end]

        has_flat_slice = "lin_ids = list(plan.token_ids[1:])" in block
        walks_children = "plan.children" in block
        pairs_chain_q = "chain_nodes" in block or "node_q[n_idx" in block or "node_q[nid" in block
        assert not has_flat_slice and walks_children and pairs_chain_q, (
            f"[D-0079#1] BUG: PCTree linear fallback flattens branching siblings! "
            f"flat_token_ids_slice={has_flat_slice}, walks_children={walks_children}, "
            f"pairs_chain_node_q={pairs_chain_q}"
        )

    def test_d0079_2_pctree_linear_fastpath_resolves_lazy_gpu_q_via_ensure_plan_node_q(self):
        """[D-0079#2] PCTree linear fast-path must resolve lazy GPU q via ensure_plan_node_q(plan) or pass lazy_q=False."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        anchor = bg_src.index("materialize_pctree_batch_row(")
        fallback_end = bg_src.index("elif state.draft_tree is not None:", anchor)
        block = bg_src[anchor:fallback_end]

        resolves_q = "ensure_plan_node_q" in block or "lazy_q=False" in block
        assert resolves_q, (
            "[D-0079#2] BUG: PCTree linear fast-path reads plan.node_q without calling "
            "ensure_plan_node_q(plan) or passing lazy_q=False (silently collapsing lazy GPU q to one-hot _copy_draft_q!)"
        )

    def test_d0079_3_b1_confidence_truncation_gated_on_is_greedy_and_clips_sparse_q(self):
        """[D-0079#3] B=1 post-draft confidence truncation must be gated on is_greedy AND call _clip_block_drafts(state, k_opt)."""
        bg_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "batch_generator.py").read_text()
        anchor = bg_src.index("# Proactive DSpark confidence_head truncation at B=1")
        end = bg_src.index("# Adaptive depth:", anchor)
        block = bg_src[anchor:end]

        cond_end = block.index("confs_list =")
        cond_src = block[:cond_end]
        gated_greedy = "is_greedy" in cond_src
        uses_clip_helper = "_clip_block_drafts(" in block
        assert gated_greedy and uses_clip_helper, (
            f"[D-0079#3] BUG: B=1 confidence truncation defect! "
            f"gated_on_is_greedy={gated_greedy}, uses_clip_block_drafts={uses_clip_helper}:\n{block}"
        )

    def test_d0079_4_defer_rollbacks_disabled_when_dspark_dfly2_active(self):
        """[D-0079#4] fused_batch.py must disable defer_rollbacks when dspark_dfly2_active is True."""
        fb_src = (REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "fused_batch.py").read_text()
        idx = fb_src.index("defer_rollbacks = ")
        window = fb_src[max(0, idx - 200) : idx + 220]
        assert "dspark_dfly2_active" in window, (
            "[D-0079#4] BUG: fused_batch.py enables defer_rollbacks without disabling it when "
            f"dspark_dfly2_active is True (DFly2 would draft over un-rolled-back rejected KV!):\n{window}"
        )

    def test_d0121_3_ane_vit_evicts_poisoned_has_error_bundle(self):
        """[D-0121#3] DualAneVisionExecutor must evict a cached bundle whose program has_error() is True and recompile on next call."""
        import collections
        import threading
        import types

        import numpy as np

        from omlx.patches.deepseek_v41.ane_vit import DualAneVisionExecutor

        class _FakeProg:
            def __init__(self, poisoned: bool = False, fail_eval: bool = False):
                self._err = poisoned
                self._fail_eval = fail_eval

            def has_error(self) -> bool:
                return self._err

            def evaluate(self, _inputs):
                if self._fail_eval:
                    self._err = True
                    raise RuntimeError("ANE eval boom")
                return _inputs

        ex = object.__new__(DualAneVisionExecutor)
        ex._cache_lock = threading.Lock()
        ex._die_locks = {1: threading.Lock(), 2: threading.Lock()}
        ex._program_cache = collections.OrderedDict()
        ex._closed = False
        ex._max_cached_shapes = 4
        ex._aligner = types.SimpleNamespace(downsample_ratio=2)
        ex.policy = types.SimpleNamespace(
            fused_sdpa_available=False,
            s_max_ane=1024,
            can_run_ane=lambda h, w: True,
        )
        ex._extract_weights_np = lambda: {
            "pe_w": np.zeros((4, 4), dtype=np.float16),
            "pe_b": np.zeros((4,), dtype=np.float16),
            "n_heads": 1,
            "blocks": [],
            "vnorm_w": np.ones((4,), dtype=np.float16),
            "al_w1": np.zeros((4, 4), dtype=np.float16),
            "al_b1": np.zeros((4,), dtype=np.float16),
            "al_w2": np.zeros((4, 4), dtype=np.float16),
            "al_b2": np.zeros((4,), dtype=np.float16),
            "rope_theta": 10000.0,
        }
        compile_calls = []

        def _fake_compiler(*_a, **_kw):
            compile_calls.append(1)
            return _FakeProg(poisoned=False, fail_eval=False)

        ex._get_compiler = lambda: _fake_compiler

        # Patch MIL builders inside ane_vit module temporarily? Only needed if eviction actually recompiles!
        # First test _get_or_compile_programs with a poisoned bundle already in _program_cache.
        poisoned_pe = _FakeProg(poisoned=True)
        poisoned_bundle = {
            "pe": poisoned_pe,
            "blocks": [],
            "vnorm": _FakeProg(poisoned=False),
            "aligner": _FakeProg(poisoned=False),
            "rope_dim": 2,
            "rope_theta": 10000.0,
            "ratio": 2,
            "dim": 4,
            "al_out_dim": 4,
        }
        cache_key = (4, 1, 1, False)
        ex._program_cache[cache_key] = poisoned_bundle

        import unittest.mock as _mock

        import omlx.patches.deepseek_v41.ane_vit as ane_mod

        fake_mil = lambda *a, **kw: ("mil", b"")
        with (
            _mock.patch.object(ane_mod, "build_m2_c4_fixed_patch_embed_mil", fake_mil),
            _mock.patch.object(ane_mod, "build_m2_c4_fixed_final_norm_mil", fake_mil),
            _mock.patch.object(ane_mod, "build_m2_c4_fixed_aligner_mil", fake_mil),
        ):
            got_bundle = ex._get_or_compile_programs(2, 2, 1)

        recompiled_on_get = got_bundle is not poisoned_bundle and len(compile_calls) > 0

        # Also test encode_single_image_on_die eviction when pe.evaluate latches has_error()=True.
        failing_bundle = {
            "pe": _FakeProg(poisoned=False, fail_eval=True),
            "blocks": [],
            "vnorm": _FakeProg(poisoned=False),
            "aligner": _FakeProg(poisoned=False),
            "rope_dim": 2,
            "rope_theta": 10000.0,
            "ratio": 2,
            "dim": 4,
            "al_out_dim": 4,
        }
        ex._program_cache[cache_key] = failing_bundle
        try:
            ex.encode_single_image_on_die(np.zeros((4, 4), dtype=np.float16), 2, 2, 1)
        except RuntimeError:
            pass
        evicted_on_eval = cache_key not in ex._program_cache

        assert recompiled_on_get and evicted_on_eval, (
            f"[D-0121#3] BUG: DualAneVisionExecutor kept poisoned has_error()==True bundle! "
            f"recompiled_on_get={recompiled_on_get}, evicted_on_eval={evicted_on_eval}"
        )








