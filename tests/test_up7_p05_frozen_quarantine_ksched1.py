# SPDX-License-Identifier: Apache-2.0
"""Campaign UP-7 Pillar UP7-P5 (v3 Binding) CPU-safe verification suite.

Covers:
  - Option A max_slots=64 (StatePool + DSpark ctx_ring_buf), zero-diff v41_metal41_abi.h
  - Split 16 KiB-aligned freed_pages_ring[3] (197,760 B) & cb_slot offset 44
  - p2_decode_attn_bk64.metal cb_slot + per-row kSlotFlagStopped + runtime max_batch
  - exec.mm:5139 unconditional transactional_verify guard & max_slots propagation
  - Per-uid VLM mRoPE position state isolation (omlx/models/vlm.py)
  - Narrowed _mx_buffer_access_lock scope & token-tracked bounded_pending_writes
  - BoundarySnapshotSSDStore.save() try/finally rollback on BaseException
  - All 7 v41_reclaim_or_restore_if_needed fixes + dict/list running support
  - PRE_STAGING -> READY_TO_ADMIT FSM, Read-Before-Write gate & CPU host-wait fence
  - Hardened cw2 Part C interleaving verifier (6 interleavings, zero pmax=0 livelock)
  - Zero mx.* calls spy on persist/staging/fence worker paths
  - Formal/CI contracts (V41EngineSafety.tla, StatePoolBounds.lean, proof_obligation_map.json)
  - Real C++20 compilation & execution of quarantine_ring.h (-O3 -std=c++20 -Wall -Wextra -Werror)
"""

from __future__ import annotations

import ast
import collections
import contextlib
import importlib.util
import json
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from types import SimpleNamespace

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QUARANTINE_H = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "statepool"
    / "quarantine_ring.h"
)
DECODE_DISPATCH_H = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "statepool"
    / "decode_attn_dispatch.h"
)
P2_METAL = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "shaders"
    / "p2_decode_attn_bk64.metal"
)
EXEC_MM = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "runtime"
    / "v41_integrated_model_exec.mm"
)
STATE_POOL_H = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "statepool"
    / "state_pool.h"
)
DSPARK_H = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "dspark"
    / "dspark_q4_dispatch.h"
)


def _extract_method_source(path: pathlib.Path, class_name: str, method_name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.get_source_segment(src, item) or ""
    raise AssertionError(f"{class_name}.{method_name} not found in {path}")


def _extract_function_source(path: pathlib.Path, func_name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return ast.get_source_segment(src, node) or ""
    raise AssertionError(f"{func_name} not found in {path}")


def _compile_method(
    path: pathlib.Path,
    class_name: str,
    method_name: str,
    extra_globals: dict | None = None,
):
    code = _extract_method_source(path, class_name, method_name)
    ns: dict = {
        "contextlib": contextlib,
        "threading": threading,
        "time": __import__("time"),
        "queue": queue,
        "os": __import__("os"),
        "suppress": contextlib.suppress,
        "logger": SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            debug=lambda *a, **k: None,
        ),
        "Any": object,
        "Optional": object,
        "Dict": dict,
        "List": list,
        "Path": pathlib.Path,
        "HAS_MLX": True,
        "_PENDING_WRITE_SLOT_TIMEOUT_SECONDS": 0.05,
        "_PENDING_RESERVATION_TIMEOUT_S": 0.05,
        "_unique_tmp_path": lambda p: p.with_suffix(".tmp"),
        "compact_pooling_cache_snapshot": lambda *a, **k: None,
        "compact_deepseek_v41_snapshot": lambda *a, **k: None,
    }
    if extra_globals:
        ns.update(extra_globals)
    dedented = "\n".join(line[4:] if line.startswith("    ") else line for line in code.splitlines())
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmpf:
        tmpf.write("from __future__ import annotations\n" + dedented + "\n")
        tmp_path = pathlib.Path(tmpf.name)
    try:
        mod_name = f"_up7_p05_{class_name}_{method_name}"
        spec = importlib.util.spec_from_file_location(mod_name, tmp_path)
        if spec is None or spec.loader is None:
            raise AssertionError(f"Failed to create module spec for {class_name}.{method_name}")
        mod = importlib.util.module_from_spec(spec)
        mod.__dict__.update(ns)
        spec.loader.exec_module(mod)
        mod.__package__ = "omlx"
        return getattr(mod, method_name)
    finally:
        tmp_path.unlink(missing_ok=True)


# ----------------------------------------------------------------------------
# 1. Native / Metal / ABI Static Contracts (Linux CPU CI safe)
# ----------------------------------------------------------------------------
def test_native_option_a_max_slots_64_and_zero_abi_diff():
    dspark_txt = DSPARK_H.read_text(encoding="utf-8")
    sp_txt = STATE_POOL_H.read_text(encoding="utf-8")
    dd_txt = DECODE_DISPATCH_H.read_text(encoding="utf-8")
    assert "max_slots              = 64u;" in dspark_txt
    assert "max_slots        = kDefaultRuntimeMaxSlots;" in sp_txt
    assert "kSlotFlagStopped" in sp_txt
    assert "kSlotFlagPreStaging" in sp_txt
    assert "kSlotFlagFrozenCommitting" in sp_txt
    assert "kSlotFlagDrainingToFree" in sp_txt
    assert "kSlotFlagReadyToAdmit" in sp_txt
    assert "V41_OFFSETOF(V41VerifyCommitArgs, cb_slot) == 44" in dd_txt
    assert "uint32_t _pad_vc[20];" in dd_txt

    # Confirm v41_metal41_abi.h is unmodified relative to merge-base (fd5476c6).
    git_bin = shutil.which("git")
    if (REPO_ROOT / ".git").exists() and git_bin is not None:
        mb = subprocess.run(
            [git_bin, "merge-base", "HEAD", "fd5476c6"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        base_ref = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else "fd5476c6"
        diff = subprocess.run(
            [
                git_bin,
                "diff",
                "--name-only",
                base_ref,
                "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert diff.stdout.strip() == ""


def test_metal_p2_commit_uses_cb_slot_stopped_flag_and_runtime_max_batch():
    txt = P2_METAL.read_text(encoding="utf-8")
    assert "static inline uint v41_rt_max_batch(uint mb)" in txt
    m = re.search(r"kernel void v41_p2_commit_verify_accepted\((.*)", txt, re.DOTALL)
    assert m is not None
    body = m.group(1)
    assert "v41_rt_max_batch(sp->max_batch)" in body
    assert "a.cb_slot % kFreedPagesRingSlots" in body
    assert "kMetalSlotFlagStopped" in body
    assert "row_stopped" in body
    # Ensure no hardcoded kMaxBatch stride remains inside commit kernel.
    assert "size_t)kMaxBatch" not in body
    # FIXABLE-04 / FIXABLE-10: max_slabs == 8u in v41_p2_append_page_row & zero unguarded kMaxBatch strides.
    assert "uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in txt
    assert "slot_id < kMaxBatch" not in txt
    assert "slot_id >= kMaxBatch" not in txt
    p1_txt = (
        REPO_ROOT
        / "omlx"
        / "native"
        / "deepseek_v41_metal41"
        / "shaders"
        / "p1_barriers_common.metal"
    ).read_text(encoding="utf-8")
    assert "const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in p1_txt
    # Round 2 FIXABLE-01: enforce runtime rt_max_b stride in p1_barriers_common.metal & p5_indexer_w0p1v2.metal!
    assert "const uint rt_max_b = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;" in p1_txt
    assert "ulong(a.kv_src_idx) * ulong(kMaxBatch)" not in p1_txt
    assert "if (slot_id >= kMaxBatch) return;" not in p1_txt
    assert "if (cur_m >= a.M_cap || slot >= kMaxBatch) return;" not in p1_txt
    p5_txt = (
        REPO_ROOT
        / "omlx"
        / "native"
        / "deepseek_v41_metal41"
        / "shaders"
        / "p5_indexer_w0p1v2.metal"
    ).read_text(encoding="utf-8")
    p5_key_m = re.search(r"p5_key_ptr\s*\([^)]*\)\s*\{(.*?)\n\}", p5_txt, re.S)
    assert p5_key_m is not None
    p5_key_body = p5_key_m.group(1)
    assert "rt_max_b" in p5_key_body
    assert "ulong(kMaxBatch)" not in p5_key_body
    assert "slot_id >= kMaxBatch" not in p5_key_body
    # Round 2 FIXABLE-06: kSlotFlagStopped guards on p1 prep_meta & p9 append/advance/verify!
    assert "const device uint32_t* slot_flags [[buffer(1)]]" in p1_txt
    p9_txt = (
        REPO_ROOT
        / "omlx"
        / "native"
        / "deepseek_v41_metal41"
        / "shaders"
        / "p9_dspark_q4_mtp.metal"
    ).read_text(encoding="utf-8")
    assert "const device uint32_t* slot_flags        [[buffer(23)]]" in p9_txt
    assert "device uint8_t* stop_table_raw           [[buffer(24)]]" in p9_txt
    assert "const device uint32_t* slot_flags      [[buffer(8)]]" in p9_txt
    assert "const device uint32_t* slot_flags  [[buffer(4)]]" in p9_txt


def test_exec_mm_transactional_verify_guard_and_max_slots():
    txt = EXEC_MM.read_text(encoding="utf-8")
    assert "if (!req.transactional_verify)" in txt
    assert "flp.max_slots          = impl_->p2_pool.max_slots();" in txt
    assert "const uint32_t dspark_max_slots = impl_->dspark.policy().max_slots;" in txt
    assert "ns.dspark_anchor_tok = mk(" in txt
    assert "ns.dspark_mk_cur_tok = mk(" in txt
    assert "if (impl.ksched1_t_gt0_enabled)" in txt
    assert "impl_->ksched1_enabled ? 0u : kVerifyCommitReleaseSpecPages" in txt
    # FIXABLE-01 / FIXABLE-03: live fence/ring signal + all 3 T>0 ping-pong buffers + anchor
    assert "sc.dspark_draft_lse_pp[pp_prev].gpuAddress" in txt
    assert "sc.dspark_draft_toks_pp[cycle_id & 1u].contents" in txt
    assert "sc.dspark_anchor_tok.gpuAddress" in txt
    assert "impl_->p2_pool.note_freed_ring_signal(" in txt
    assert "impl_->p2_pool.set_cb_fence_state(" in txt


def test_quarantine_header_has_zero_mx_or_metal_deps():
    txt = QUARANTINE_H.read_text(encoding="utf-8")
    assert "import mlx" not in txt
    assert "#include <Metal/" not in txt
    assert "mx::" not in txt
    assert "sizeof(HybridGpuStopTable) == 24672u" in txt
    assert "kDefaultActiveMaxB + kDefaultFrozenMax + kDefaultPrestageMax + kDefaultDrainReserve ==" in txt


# ----------------------------------------------------------------------------
# 2. Per-uid VLM position state isolation (omlx/models/vlm.py)
# ----------------------------------------------------------------------------
def test_vlm_per_uid_position_state_isolation():
    vlm_path = REPO_ROOT / "omlx" / "models" / "vlm.py"
    ensure_fn = _compile_method(vlm_path, "VLMModelAdapter", "_ensure_uid_position_states")
    save_fn = _compile_method(vlm_path, "VLMModelAdapter", "save_vlm_position_state")
    restore_fn = _compile_method(vlm_path, "VLMModelAdapter", "restore_vlm_position_state")
    clear_fn = _compile_method(vlm_path, "VLMModelAdapter", "clear_vlm_position_state")
    unreg_fn = _compile_method(vlm_path, "VLMModelAdapter", "unregister_rope_delta")

    class _FakeVlm:
        def __init__(self):
            self._language_model = SimpleNamespace(_position_ids=None, _rope_deltas=None)
            self._batch_rope_deltas = None
            self._qwen4_text_prefill_positions = False
            self._qwen4_step_text_positions = False
            self._uid_rope_deltas = {}
            self._uid_position_states = {}
            self._uid_text_positions = set()

        _ensure_uid_position_states = ensure_fn
        save_vlm_position_state = save_fn
        restore_vlm_position_state = restore_fn
        clear_vlm_position_state = clear_fn
        unregister_rope_delta = unreg_fn

    vlm = _FakeVlm()
    vlm._language_model._position_ids = "pos-A"
    vlm._language_model._rope_deltas = "delta-A"
    vlm._uid_rope_deltas[1] = 3.0
    vlm.save_vlm_position_state(1)

    vlm._language_model._position_ids = "pos-B"
    vlm._language_model._rope_deltas = "delta-B"
    vlm._uid_rope_deltas[2] = 7.0
    vlm.save_vlm_position_state(2)

    # Clearing UID 1 must NOT wipe UID 2's state or shared LM fields.
    vlm.clear_vlm_position_state(uid=1)
    assert 1 not in vlm._uid_position_states
    assert 1 not in vlm._uid_rope_deltas
    assert 2 in vlm._uid_position_states
    assert vlm._language_model._position_ids == "pos-B"

    # Legacy no-uid clear preserves active UID 2 state.
    vlm.clear_vlm_position_state()
    assert 2 in vlm._uid_position_states
    assert vlm._language_model._position_ids == "pos-B"

    # Once UID 2 clears, shared LM fields reset cleanly.
    vlm.clear_vlm_position_state(uid=2)
    assert vlm._uid_position_states == {}
    assert vlm._language_model._position_ids is None
    assert vlm._language_model._rope_deltas is None


# ----------------------------------------------------------------------------
# 3. _mx_buffer_access_lock narrowed + bounded_pending_writes concurrency-safe
# ----------------------------------------------------------------------------
def test_mx_buffer_access_lock_narrowed_to_fast_copy():
    sched_src = _extract_method_source(
        REPO_ROOT / "omlx" / "scheduler.py", "Scheduler", "_async_store_cache_worker"
    )
    # store_cache and _store_system_prefix must NOT be inside `with _mx_buffer_access_lock:`.
    tree = ast.parse(
        "\n".join(line[4:] if line.startswith("    ") else line for line in sched_src.splitlines())
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            names = [ast.unparse(item.context_expr) for item in node.items]
            if "_mx_buffer_access_lock" in names:
                body_src = "\n".join(ast.unparse(s) for s in node.body)
                assert "store_cache(" not in body_src
                assert "_store_system_prefix(" not in body_src

    ssd_src = _extract_function_source(
        REPO_ROOT / "omlx" / "cache" / "paged_ssd_cache.py", "_extract_tensor_bytes"
    )
    assert "with _mx_buffer_access_lock:" in ssd_src
    assert "bytes(memoryview(" in ssd_src
    # FIXABLE-08: mx.eval MUST run strictly OUTSIDE _mx_buffer_access_lock!
    ssd_tree = ast.parse(ssd_src)
    for node in ast.walk(ssd_tree):
        if isinstance(node, ast.With):
            names = [ast.unparse(item.context_expr) for item in node.items]
            if "_mx_buffer_access_lock" in names:
                body_src = "\n".join(ast.unparse(s) for s in node.body)
                assert "mx.eval(" not in body_src

    requeue_src = _extract_method_source(
        REPO_ROOT / "omlx" / "scheduler.py", "Scheduler", "_store_for_memory_requeue"
    )
    assert "with _mx_buffer_access_lock:" not in requeue_src


def test_bounded_pending_writes_nested_and_concurrent():
    ssd_path = REPO_ROOT / "omlx" / "cache" / "paged_ssd_cache.py"
    bpw_fn = _compile_method(ssd_path, "PagedSSDCacheManager", "bounded_pending_writes")
    wait_fn = _compile_method(ssd_path, "PagedSSDCacheManager", "_wait_for_pending_write_slot")

    class _FakeSSD:
        def __init__(self):
            self._pending_write_hashes = set()
            self._pending_write_hashes_lock = threading.Lock()
            self._pending_write_cond = threading.Condition(self._pending_write_hashes_lock)
            self._pending_write_limit = None
            self._pending_write_limits = {}
            self._pending_write_limit_seq = 0
            self._pending_write_slot_timeouts = 0

        bounded_pending_writes = contextlib.contextmanager(bpw_fn)
        _wait_for_pending_write_slot = wait_fn

    ssd = _FakeSSD()
    with ssd.bounded_pending_writes(8):
        assert ssd._pending_write_limit == 8
        with ssd.bounded_pending_writes(2):
            assert ssd._pending_write_limit == 2
        assert ssd._pending_write_limit == 8
    assert ssd._pending_write_limit is None

    # Concurrent overlap in non-LIFO order must keep min active limit and reset to None.
    entered_a = threading.Event()
    entered_b = threading.Event()
    exit_a = threading.Event()
    errors: list[BaseException] = []

    def _run_a():
        try:
            with ssd.bounded_pending_writes(4):
                entered_a.set()
                exit_a.wait(timeout=2.0)
        except BaseException as exc:
            errors.append(exc)

    def _run_b():
        try:
            entered_a.wait(timeout=2.0)
            with ssd.bounded_pending_writes(2):
                assert ssd._pending_write_limit == 2
                entered_b.set()
                exit_a.set()
                assert ssd._pending_write_limit == 2
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_run_a)
    tb = threading.Thread(target=_run_b)
    ta.start()
    tb.start()
    ta.join(timeout=3.0)
    tb.join(timeout=3.0)
    assert not errors
    assert entered_b.is_set()
    assert ssd._pending_write_limit is None

    # Condition wakeup releases waiter immediately when hash discarded.
    ssd._pending_write_hashes.add(b"blk0")
    woke = threading.Event()

    def _waiter():
        with ssd.bounded_pending_writes(1):
            ssd._wait_for_pending_write_slot()
            woke.set()

    tw = threading.Thread(target=_waiter)
    tw.start()
    threading.Event().wait(0.01)
    with ssd._pending_write_hashes_lock:
        ssd._pending_write_hashes.discard(b"blk0")
        ssd._pending_write_cond.notify_all()
    tw.join(timeout=2.0)
    assert woke.is_set()


# ----------------------------------------------------------------------------
# 4. BoundarySnapshotSSDStore.save() try/finally rollback on BaseException
# ----------------------------------------------------------------------------
def test_boundary_snapshot_save_rolls_back_on_base_exception(tmp_path):
    bss_path = REPO_ROOT / "omlx" / "cache" / "boundary_snapshot_store.py"
    save_fn = _compile_method(bss_path, "BoundarySnapshotSSDStore", "save")

    class _ExplodingQueue:
        def put_nowait(self, _item):
            raise KeyboardInterrupt("simulated BaseException before enqueue")

    class _FakeStore:
        def __init__(self):
            self._pending_lock = threading.Lock()
            self._pending_cond = threading.Condition(self._pending_lock)
            self._registry_lock = threading.Lock()
            self._pending_writes = {}
            self._pending_bytes = 0
            self._pending_peak_bytes = 0
            self._pending_max_bytes = 1024 * 1024
            self._backpressure_ms = 0.0
            self._file_registry = {}
            self._write_queue = _ExplodingQueue()

        def _file_path(self, rid, tok):
            return tmp_path / f"{rid}_{tok}.safetensors"

        def _is_safe_snapshot_path(self, _p):
            return True

        def _serialize_extracted(self, _extracted, _rid, _tok):
            return {"k": (b"0123456789abcdef", "U8", [16])}, {"ok": "1"}

        def _write_inline(self, *_a):
            raise AssertionError("should not reach _write_inline on KeyboardInterrupt")

        save = save_fn

    store = _FakeStore()
    with pytest.raises(KeyboardInterrupt):
        store.save(
            "req-1",
            128,
            object(),
            lambda _c: ([{"layer": 0}], {"cfg": 1}),
        )
    assert store._pending_writes == {}
    assert store._pending_bytes == 0
    assert store._file_registry == {}


# ----------------------------------------------------------------------------
# 5. All 7 v41_reclaim_or_restore_if_needed fixes + PRE_STAGING host-wait FSM
# ----------------------------------------------------------------------------
class _FakeRequestStatus:
    WAITING = "WAITING"
    RUNNING = "RUNNING"


class _FakeLease:
    def __init__(self):
        self.detached = False

    def detach_without_free(self):
        self.detached = True


def _build_fake_scheduler(running_mode: str = "dict"):
    sched_path = REPO_ROOT / "omlx" / "scheduler.py"
    extra = {
        "RequestStatus": _FakeRequestStatus,
    }

    class _FakeSched:
        _v41_remove_running_request = _compile_method(
            sched_path, "Scheduler", "_v41_remove_running_request", extra
        )
        _v41_requeue_waiting_unique = _compile_method(
            sched_path, "Scheduler", "_v41_requeue_waiting_unique", extra
        )
        _v41_detach_cache_leases = staticmethod(
            _compile_method(sched_path, "Scheduler", "_v41_detach_cache_leases", extra)
        )
        _v41_drop_preempted_tracking = _compile_method(
            sched_path, "Scheduler", "_v41_drop_preempted_tracking", extra
        )
        _v41_is_slot_preemptible = _compile_method(
            sched_path, "Scheduler", "_v41_is_slot_preemptible", extra
        )
        v41_reclaim_or_restore_if_needed = _compile_method(
            sched_path, "Scheduler", "v41_reclaim_or_restore_if_needed", extra
        )
        v41_release_reservation = _compile_method(
            sched_path, "Scheduler", "v41_release_reservation", extra
        )
        v41_preempt_victim_slot = _compile_method(
            sched_path, "Scheduler", "v41_preempt_victim_slot", extra
        )
        v41_restore_preempted_slot = _compile_method(
            sched_path, "Scheduler", "v41_restore_preempted_slot", extra
        )
        v41_pre_stage_and_wait_host_fence = _compile_method(
            sched_path, "Scheduler", "v41_pre_stage_and_wait_host_fence", extra
        )
        v41_writers_must_yield = _compile_method(
            sched_path, "Scheduler", "v41_writers_must_yield", extra
        )

        def __init__(self, eng):
            self._eng = eng
            self._v41_preempted_snapshots = {}
            self._v41_preempted_requests = {}
            self._v41_preempted_page_counts = {}
            self._v41_queued_for_kv = set()
            self._v41_prefill_jobs = {}
            self._v41_reservation_queue = None
            self._v41_req_id_map = {}
            self._v41_kv_blocked_sig = "sig"
            self.running = {} if running_mode == "dict" else []
            self.waiting = collections.deque()
            self.request_id_to_uid = {}
            self.uid_to_request_id = {}
            self.detach_fn = None

        def _v41_native_engine(self):
            return self._eng

        def v41_vm_watchdog_min_free_ram_gib(self):
            return 16.0

        def _v41_iter_requests(self, obj):
            if isinstance(obj, dict):
                return list(obj.values())
            if isinstance(obj, list):
                return list(obj)
            return []

        def _v41_resolve_request_slot_and_cache(self, req):
            return getattr(req, "_v41_native_slot_id", None), getattr(req, "prompt_cache", None)

    return _FakeSched


def _inject_dummy_metal41_engine():
    mod = types.ModuleType("omlx.patches.deepseek_v41.metal41_engine")
    mod.query_system_free_ram_gib = lambda: 32.0
    sys.modules["omlx.patches.deepseek_v41.metal41_engine"] = mod
    return mod


def test_v41_reclaim_or_restore_all_7_fixes(monkeypatch):
    fake_mod = types.ModuleType("omlx.patches.deepseek_v41.metal41_engine")
    fake_mod.query_system_free_ram_gib = lambda: 32.0
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.metal41_engine", fake_mod)

    class _FakeEng:
        def __init__(self):
            self.free_kv_pages = 300
            self.freed_slots = []
            self.rebind_result = True
            self.has_rebind = True
            self.preempt_ok = True
            self.next_snap = 1

        def is_ready(self):
            return True

        def reservation_fcfs_stats(self):
            return {"free_kv_pages": self.free_kv_pages}

        def allocate_slot(self):
            return 5

        def free_slot(self, s):
            self.freed_slots.append(s)

        def preempt_slot_to_host(self, slot_id):
            if not self.preempt_ok:
                return {"ok": False, "error": "boom"}
            sid = self.next_snap
            self.next_snap += 1
            return {"ok": True, "snapshot_id": sid, "required_pages": 512}

        def restore_preempted_slot(self, _dst, _snap):
            return {"ok": True}

        def rebind_cache_slot(self, cache, dst_slot):
            if not self.rebind_result:
                return False
            for lc in cache:
                lc._v41_native_slot_id = dst_slot
            return True

    # Test with list-based self.running (Bug #6!)
    eng = _FakeEng()
    sched_cls = _build_fake_scheduler(running_mode="list")
    sched = sched_cls(eng)

    lease1 = _FakeLease()
    c1 = [SimpleNamespace(_v41_native_slot_id=3, _v41_native_slot_lease=lease1)]
    r1 = SimpleNamespace(
        request_id="r1",
        _v41_native_slot_id=3,
        prompt_cache=c1,
        status=_FakeRequestStatus.RUNNING,
        batch_uid=101,
    )
    sched.running = [r1]
    sched.request_id_to_uid = {"r1": 101}
    sched.uid_to_request_id = {101: "r1"}

    # Bug #5: missing _remove_uid_from_active_batch MUST abort preemption.
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
    assert res["action"] == "noop"
    assert res["reason"] == "missing_detach_fn"

    # Bug #4: skip PRE_STAGING / READY_TO_ADMIT / FROZEN_COMMITTING / DRAINING_TO_FREE victims.
    sched._remove_uid_from_active_batch = lambda _uid: None
    for non_preempt in ("PRE_STAGING", "READY_TO_ADMIT", "FROZEN_COMMITTING", "DRAINING_TO_FREE"):
        r1._v41_slot_lifecycle_state = non_preempt
        res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
        assert res["action"] == "noop"
    r1._v41_slot_lifecycle_state = "ACTIVE"

    # Bug #4 + #6 + #7: single-request severe-pressure preemption removes from list & detaches lease.
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
    assert res["action"] == "preempted"
    assert sched.running == []
    assert lease1.detached is True
    assert c1[0]._v41_native_slot_lease is None
    assert sched._v41_preempted_page_counts["r1"] == 512

    # Bug #1: restore MUST NOT run when free_kv_pages (300) < required_pages (512).
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=25.0)
    assert res["action"] == "noop"
    assert "r1" in sched._v41_preempted_snapshots

    # Bug #2 + FIXABLE-07: restore fails closed if rebind_cache_slot returns False
    # AND preserves snapshot/page_count tracking so it is NEVER lost!
    eng.free_kv_pages = 600
    eng.rebind_result = False
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=25.0)
    assert res["action"] == "noop"
    assert res["reason"] == "rebind_cache_slot_failed"
    assert 5 in eng.freed_slots
    assert "r1" in sched._v41_preempted_snapshots
    assert sched._v41_preempted_page_counts["r1"] == 512

    # Succeed restore with unique waiting requeue (Bug #3) — using preserved snapshot!
    eng.rebind_result = True
    sched.waiting.append(r1)  # Pre-existing duplicate should not duplicate!
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=25.0)
    assert res["action"] == "restored"
    assert len(sched.waiting) == 1
    assert c1[0]._v41_native_slot_id == 5

    # Bug #3: orphan snapshot cleaned up instead of wedging.
    sched._v41_preempted_snapshots["orphan"] = 99
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=25.0)
    assert "orphan" not in sched._v41_preempted_snapshots

    # Bug #6 + #7: requeue_on_preempt_fail detaches lease & removes from list.
    lease2 = _FakeLease()
    c2 = [SimpleNamespace(_v41_native_slot_id=7, _v41_native_slot_lease=lease2)]
    r2 = SimpleNamespace(
        request_id="r2",
        _v41_native_slot_id=7,
        prompt_cache=c2,
        status=_FakeRequestStatus.RUNNING,
        batch_uid=202,
    )
    sched.running = [r2]
    sched.request_id_to_uid = {"r2": 202}
    sched.uid_to_request_id = {202: "r2"}
    eng.preempt_ok = False
    res = sched.v41_reclaim_or_restore_if_needed(available_free_ram_gib=10.0)
    assert res["action"] == "requeued_on_preempt_fail"
    assert sched.running == []
    assert lease2.detached is True


def test_pre_staging_fsm_rbw_gate_and_cpu_host_wait_zero_mx():
    events: list[str] = []
    mx_calls: list[str] = []

    class _FakeEng:
        def __init__(self):
            self.state = {}

        def is_ready(self):
            return True

        def begin_pre_staging(self, pages):
            events.append(f"begin:{pages}")
            self.state[40] = "PRE_STAGING"
            return 40

        def mark_ready_to_admit(self, slot_id):
            events.append(f"ready:{slot_id}")
            self.state[slot_id] = "READY_TO_ADMIT"
            return True

        def abort_pre_staging(self, slot_id):
            events.append(f"abort:{slot_id}")
            self.state[slot_id] = "FREE"
            return True

        def writers_must_yield(self):
            return any(v == "PRE_STAGING" for v in self.state.values())

    # Spy: fail if ANY mx.* call runs on staging / host-wait path.
    fake_mx = SimpleNamespace(
        synchronize=lambda *a, **k: mx_calls.append("sync"),
        eval=lambda *a, **k: mx_calls.append("eval"),
    )
    orig_mx = sys.modules.get("mlx.core")
    sys.modules["mlx.core"] = fake_mx
    try:
        eng = _FakeEng()
        sched = _build_fake_scheduler()(eng)
        req = SimpleNamespace(request_id="ps-1")

        # Fence behind retire_cb_seq -> host-wait fires STRICTLY before pread.
        waited = []
        pread_saw_yield = []

        def _pread(sid, pages):
            pread_saw_yield.append(sched.v41_writers_must_yield())
            events.append(f"pread:{sid}:{pages}")

        res = sched.v41_pre_stage_and_wait_host_fence(
            req,
            [10, 11],
            pread_fn=_pread,
            alloc_ev_seq_fn=lambda: 5,
            retire_cb_seq_fn=lambda p: 9 if p == 11 else 4,
            event_wait_fn=lambda target: (waited.append(target), events.append(f"wait:{target}"))[0] is None or True,
        )
        assert res["ok"] is True
        assert res["state"] == "READY_TO_ADMIT"
        assert pread_saw_yield == [True]
        assert waited == [9]
        assert events == ["begin:[10, 11]", "wait:9", "pread:40:[10, 11]", "ready:40"]
        assert sched.v41_writers_must_yield() is False
        assert mx_calls == []

        # BaseException during pread aborts cleanly and resets writers_must_yield.
        with pytest.raises(KeyboardInterrupt):
            sched.v41_pre_stage_and_wait_host_fence(
                req,
                [12],
                pread_fn=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("cancel")),
                alloc_ev_seq_fn=lambda: 10,
                retire_cb_seq_fn=lambda _: 10,
            )
        assert req._v41_slot_lifecycle_state == "FREE"
        assert sched.v41_writers_must_yield() is False
        assert mx_calls == []
    finally:
        if orig_mx is None:
            sys.modules.pop("mlx.core", None)
        else:
            sys.modules["mlx.core"] = orig_mx


# ----------------------------------------------------------------------------
# 6. Hardened cw2 Part C Verifier (6 interleavings) & Real C++20 Execution
# ----------------------------------------------------------------------------
def test_hardened_cw2_part_c_and_quarantine_ring_cpp20():
    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None, "C++20 compiler required to verify quarantine_ring.h"

    cpp_src = r'''
#include <cassert>
#include <atomic>
#include <iostream>
#include <thread>
#include <vector>
#include "quarantine_ring.h"

using namespace omlx::v41;

int main() {
    // 1. Exact ABI / budget checks
    static_assert(sizeof(HybridGpuStopTable) == 24672u, "stop table size");
    static_assert(kDefaultActiveMaxB + kDefaultFrozenMax + kDefaultPrestageMax + kDefaultDrainReserve == 64u, "partition");
    static_assert(compute_p_pin_max_pages(32.0) == 65536u, ">=32G");
    static_assert(compute_p_pin_max_pages(31.982) == 20480u, "FP6_nz < 32G");
    static_assert(compute_p_pin_max_pages(19.9) == 0u, "<20G");

    // 2. HybridGpuStopTable EOS + custom sorted + >32 host-only + max_tokens
    HybridGpuStopTable st;
    st.clear();
    st.add_global_eos(2u);
    assert(st.is_stop_token(0u, 2u));
    uint32_t custom[3] = {500u, 100u, 300u};
    assert(st.set_slot_stops(1u, custom, 3u, 2));
    assert(!st.is_host_only_stop(1u));
    assert(st.is_stop_token(1u, 100u));
    assert(st.is_stop_token(1u, 300u));
    assert(st.is_stop_token(1u, 500u));
    assert(!st.is_stop_token(1u, 200u));
    assert(!st.consume_token_check_limit(1u)); // 2 -> 1
    assert(st.consume_token_check_limit(1u));  // 1 -> 0 (stop!)
    uint32_t too_many[33]{};
    for (uint32_t i = 0; i < 33u; ++i) too_many[i] = 1000u + i;
    assert(!st.set_slot_stops(2u, too_many, 33u, -1));
    assert(st.is_host_only_stop(2u));

    // 3. QuarantineRing exact +7.500 MiB delta @ 655,360 pages
    QuarantineRing qr;
    assert(qr.init(655360u, 17u));
    assert(qr.delta_bytes() == 7864320ULL);

    // Interleaving 1: concurrent pin_async_commit + pin_io_pread on SAME page (no underflow!)
    std::thread t1([&]() {
        for (int i = 0; i < 2000; ++i) {
            assert(qr.pin_async_commit(42u));
            assert(qr.unpin_async_commit(42u));
        }
    });
    std::thread t2([&]() {
        for (int i = 0; i < 2000; ++i) {
            assert(qr.pin_io_pread(42u));
            assert(qr.unpin_io_pread(42u));
        }
    });
    t1.join();
    t2.join();
    assert(qr.pinned_pages_total() == 0u);
    assert(qr.active_preads() == 0u);

    // Interleaving 2: monotonic retire_cb_seq blocks reclaim until alloc_ev >= retire_cb_seq
    qr.record_retire_cb_seq(7u, 10u);
    qr.record_retire_cb_seq(7u, 6u); // stale lower seq must not regress!
    assert(qr.get_retire_cb_seq(7u) == 10u);
    qr.enqueue_retired(7u, 10u);
    std::vector<uint32_t> reclaimed;
    assert(qr.drain_reclaimable(9u, [](uint32_t) { return 0u; }, reclaimed) == 0u);
    assert(qr.drain_reclaimable(10u, [](uint32_t) { return 0u; }, reclaimed) == 1u);
    assert(reclaimed.size() == 1u && reclaimed[0] == 7u);

    // Interleaving 3: host-wait fence before pread
    qr.record_retire_cb_seq(8u, 15u);
    std::atomic<uint64_t> cached_ev{12u};
    bool waited = false;
    uint64_t target = 0u;
    assert(qr.wait_host_fence_before_pread({8u}, cached_ev, [&](uint64_t t) {
        waited = true;
        return t == 15u;
    }, &target));
    assert(waited && target == 15u && cached_ev.load() == 15u);

    // Interleaving 4: ShadowSlotFsm Case-C gate (alloc_ev < frozen_cb_seq rejected!)
    ShadowSlotFsm fsm;
    int32_t s0 = fsm.acquire_active();
    assert(s0 >= 0);
    assert(fsm.detach_active_swap_pop(uint32_t(s0), 20u, true, false, 32.0, 0u, {100u, 101u}, &qr)
           == SlotLifecycleState::kFrozenCommitting);
    assert(!fsm.attach_case_c_reader(uint32_t(s0), 19u, 1u)); // Torn read blocked!
    assert(fsm.attach_case_c_reader(uint32_t(s0), 20u, 1u));  // Safe after fence!
    assert(!fsm.release_frozen_to_draining(uint32_t(s0), 20u, &qr)); // Reader pinned!

    // Interleaving 5: FIXABLE-06 cooperative cancel flag + uint64_t TTL (ZERO reader UAF!)
    assert(fsm.expire_readers_for_pressure_or_ttl(2u, 19.0) == 1u);
    assert(fsm.is_reader_cancel_requested(uint32_t(s0)));
    // New Case-C attach blocked while cancel requested; active reader STILL prevents release!
    assert(!fsm.attach_case_c_reader(uint32_t(s0), 20u, 2u));
    assert(!fsm.release_frozen_to_draining(uint32_t(s0), 20u, &qr));
    // Once active reader cooperatively detaches, release succeeds with zero UAF!
    assert(fsm.detach_case_c_reader(uint32_t(s0)));
    assert(!fsm.is_reader_cancel_requested(uint32_t(s0)));
    assert(fsm.release_frozen_to_draining(uint32_t(s0), 21u, &qr));
    assert(fsm.reclaim_drained_slots(20u) == 0u);
    assert(fsm.reclaim_drained_slots(21u) == 1u);
    assert(fsm.conservation_ok());

    // FIXABLE-02: claim_active_slot & release_active_to_free single-source-of-truth sync
    assert(fsm.claim_active_slot(3u));
    assert(!fsm.claim_active_slot(3u));
    assert(fsm.release_active_to_free(3u));
    assert(fsm.conservation_ok());

    // Interleaving 6: pmax=0 detach falls back to DRAINING_TO_FREE + PRE_STAGING -> READY_TO_ADMIT -> ACTIVE
    int32_t s1 = fsm.acquire_active();
    assert(fsm.detach_active_swap_pop(uint32_t(s1), 30u, true, false, 18.0, 0u, {200u}, &qr)
           == SlotLifecycleState::kDrainingToFree);
    assert(fsm.reclaim_drained_slots(30u) == 1u);
    int32_t ps = fsm.begin_pre_staging({300u, 301u}, &qr);
    assert(ps >= 0 && qr.writers_must_yield());
    assert(fsm.mark_ready_to_admit(uint32_t(ps), &qr));
    assert(!qr.writers_must_yield());
    assert(fsm.promote_ready_to_active(uint32_t(ps)));
    assert(fsm.conservation_ok());

    // PosixUmaPersistPool concurrent execution
    PosixUmaPersistPool pool;
    pool.start(2u);
    std::atomic<int> sum{0};
    for (int i = 0; i < 64; ++i) {
        assert(pool.submit([&sum]() { sum.fetch_add(1, std::memory_order_relaxed); }));
    }
    pool.wait_idle();
    pool.stop();
    assert(sum.load() == 64 && pool.completed_tasks() == 64u);

    std::cout << "UP7_P05_CPP20_OK\n";
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as tmpd:
        src = pathlib.Path(tmpd) / "test_up7_p05.cpp"
        exe = pathlib.Path(tmpd) / "test_up7_p05"
        src.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                f"-I{QUARANTINE_H.parent}",
                str(src),
                "-o",
                str(exe),
            ],
            check=True,
        )
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "UP7_P05_CPP20_OK" in run.stdout


# ----------------------------------------------------------------------------
# 7. Formal / CI registration contracts
# ----------------------------------------------------------------------------
def test_formal_tla_lean_and_proof_obligation_map():
    tla_txt = (REPO_ROOT / "formal" / "tla" / "V41EngineSafety.tla").read_text(encoding="utf-8")
    cfg_txt = (REPO_ROOT / "formal" / "tla" / "V41EngineSafety.cfg").read_text(encoding="utf-8")
    for inv in (
        "QuarantinePinNoUseAfterFree",
        "CaseCReaderFenceSafety",
        "SplitFreedRingSlotIsolation",
        "StoppedSlotNoNewDispatch",
    ):
        assert inv in tla_txt
        assert inv in cfg_txt

    lean_txt = (
        REPO_ROOT / "formal" / "lean" / "V41Formal" / "StatePoolBounds.lean"
    ).read_text(encoding="utf-8")
    assert "def canFreeQuarantined" in lean_txt
    assert "theorem quarantined_free_forbidden_when_async_commit_pinned" in lean_txt
    assert "theorem quarantined_free_forbidden_when_io_pread_pinned" in lean_txt
    assert "theorem quarantined_free_forbidden_before_cb_fence" in lean_txt
    assert "theorem slot_partition_64_exact" in lean_txt

    omap = json.loads((REPO_ROOT / "ci" / "proof_obligation_map.json").read_text(encoding="utf-8"))
    ids = {o["id"]: o for o in omap["obligations"]}
    assert "engine_loop_and_admission" in ids
    entry = ids["engine_loop_and_admission"]
    assert "omlx/scheduler.py" in entry["patterns"]
    assert "omlx/models/vlm.py" in entry["patterns"]
    assert "omlx/cache/paged_ssd_cache.py" in entry["patterns"]
    assert "omlx/cache/boundary_snapshot_store.py" in entry["patterns"]
