# SPDX-License-Identifier: Apache-2.0
"""CPU-only CI-safe tests for Campaign UP-7 Pillar UP7-P11 (v3).

Covers:
1. Pure-C++20 residency_lock_core.h & v41_scratch_policy.h invariants & 100% public symbols
2. Harmonized 5-tier macOS QoS x Disk-IOPOL matrix & CriticalKqueueTimer
3. Persistent 1-2 arena WarmMmapPool with paired MADV_FREE_REUSABLE / MADV_FREE_REUSE
4. loading.py native fast-path gc.freeze() parity, engine_pool.py weakref & multi-model GC gate
5. boundary_snapshot_store.py atomic cancelled_gen (zero _writer_busy held across disk I/O)
6. system_sampler.py zero mx.* calls, ServerMetrics/ResponseStore/UsageHistory/QueueListener off-loop
7. Lazy PEP 562 omlx/utils/__init__.py exports
8. Executable scripts/wheel_d5_silicon_v3.py --dry-run & fail-closed FIFO lock enforcement
"""

from __future__ import annotations

import ast
import gc
import json
import logging
import logging.handlers
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_cxx() -> str | None:
    for cand in ("clang++", "g++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def test_qos_5tier_matrix_no_darwin_bg_on_tiers_0_to_3():
    from omlx.utils.macos_qos import (
        IOPOL_IMPORTANT,
        IOPOL_THROTTLE,
        IOPOL_UTILITY,
        QOS_CLASS_BACKGROUND,
        QOS_CLASS_UNSPECIFIED,
        QOS_CLASS_USER_INITIATED,
        QOS_CLASS_USER_INTERACTIVE,
        QOS_CLASS_UTILITY,
        TIER_SPECS,
        CriticalKqueueTimer,
        QosTier,
        apply_thread_qos_tier,
        get_current_thread_darwin_bg,
        get_current_thread_qos_class,
    )

    assert TIER_SPECS[QosTier.TIER0_HOT].qos_class == QOS_CLASS_USER_INTERACTIVE
    assert TIER_SPECS[QosTier.TIER0_HOT].disk_iopol == IOPOL_IMPORTANT
    assert TIER_SPECS[QosTier.TIER0_HOT].use_darwin_bg is False

    # RT2-D5-15 regression law: UP7-P8 8T demand reads MUST be USER_INITIATED + IOPOL_IMPORTANT!
    assert TIER_SPECS[QosTier.TIER1_DEMAND_READ].qos_class == QOS_CLASS_USER_INITIATED
    assert TIER_SPECS[QosTier.TIER1_DEMAND_READ].disk_iopol == IOPOL_IMPORTANT
    assert TIER_SPECS[QosTier.TIER1_DEMAND_READ].use_darwin_bg is False

    assert TIER_SPECS[QosTier.TIER2_PY_MAINTENANCE].qos_class == QOS_CLASS_UTILITY
    assert TIER_SPECS[QosTier.TIER2_PY_MAINTENANCE].disk_iopol == IOPOL_UTILITY
    assert TIER_SPECS[QosTier.TIER2_PY_MAINTENANCE].use_darwin_bg is False

    assert TIER_SPECS[QosTier.TIER3_GIL_FREE_BG].qos_class == QOS_CLASS_BACKGROUND
    assert TIER_SPECS[QosTier.TIER3_GIL_FREE_BG].disk_iopol == IOPOL_THROTTLE
    assert TIER_SPECS[QosTier.TIER3_GIL_FREE_BG].use_darwin_bg is False

    assert TIER_SPECS[QosTier.TIER4_IDLE_ONLY].qos_class == QOS_CLASS_BACKGROUND
    assert TIER_SPECS[QosTier.TIER4_IDLE_ONLY].disk_iopol == IOPOL_THROTTLE

    # Even if caller passes allow_darwin_bg_idle_only=True on Tier 1..3, it MUST stay False!
    # Run inside a dedicated worker thread (FIXABLE-09) so pytest's main thread QoS is never mutated.
    errors: list[BaseException] = []

    def _run_in_worker() -> None:
        try:
            for tier in (
                QosTier.TIER0_HOT,
                QosTier.TIER1_DEMAND_READ,
                QosTier.TIER2_PY_MAINTENANCE,
                QosTier.TIER3_GIL_FREE_BG,
            ):
                res = apply_thread_qos_tier(tier, allow_darwin_bg_idle_only=True)
                assert res.used_darwin_bg is False
                if sys.platform == "darwin":
                    assert res.supported is True
                    assert res.qos_rc == 0
                    assert res.applied_qos_class == TIER_SPECS[tier].qos_class
                    assert res.applied_qos_class != QOS_CLASS_UNSPECIFIED
                    assert get_current_thread_qos_class() == TIER_SPECS[tier].qos_class
                    assert get_current_thread_darwin_bg() == 0
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=_run_in_worker, name="test-qos-worker")
    worker.start()
    worker.join(timeout=5.0)
    assert not errors, f"Worker QoS check failed: {errors[0]!r}"

    with CriticalKqueueTimer(ident=77) as timer:
        elapsed_us = timer.wait_us(50)
        assert elapsed_us >= 1.0
        if sys.platform == "darwin":
            assert timer.uses_kqueue is True


def test_warm_mmap_pool_reusable_and_reuse_pairing():
    from omlx.utils.warm_mmap_pool import (
        MADV_FREE_REUSABLE,
        MADV_FREE_REUSE,
        ArenaState,
        WarmMmapPool,
    )

    assert MADV_FREE_REUSABLE == 7
    assert MADV_FREE_REUSE == 8

    pool = WarmMmapPool(max_arenas=2, min_pooled_bytes=64 * 1024, idle_ttl_s=0.01)
    try:
        lease1 = pool.acquire(64 * 1024)
        assert lease1.capacity_bytes >= 64 * 1024
        assert lease1.state is ArenaState.ACTIVE
        lease1.view[0] = 0x5A
        pool.release(lease1)

        # Hot-path re-acquire performs zero madvise transitions!
        with pool.borrow(64 * 1024) as lease2:
            assert lease2.arena_id == lease1.arena_id
            assert lease2.view[0] == 0x5A
        st_hot = pool.stats()
        assert st_hot.warm_hit_count == 1
        assert st_hot.reusable_transitions == 0
        assert st_hot.reuse_transitions == 0
        assert st_hot.malloc_large_cache_disabled is False

        # Idle reclaim marks REUSABLE; next checkout MUST pair MADV_FREE_REUSE!
        reclaimed = pool.reclaim_idle(force=True)
        assert reclaimed == 1
        st_reclaimed = pool.stats()
        assert st_reclaimed.reusable_arenas == 1
        assert st_reclaimed.reusable_transitions == 1

        with pool.borrow(64 * 1024) as lease3:
            assert lease3.state is ArenaState.ACTIVE
            lease3.view[0] = 0xA5
        st_reused = pool.stats()
        assert st_reused.reuse_transitions == 1
        assert st_reused.active_arenas == 1
        assert st_reused.reusable_arenas == 0

        # Memory pressure hook releases idle arenas cleanly.
        assert pool.on_memory_pressure() == 1
        assert pool.stats().reusable_arenas == 1
    finally:
        pool.close()

    with pytest.raises(ValueError):
        WarmMmapPool(max_arenas=3)


def test_utils_package_uses_lazy_pep562_exports():
    src = (REPO_ROOT / "omlx" / "utils" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    func_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "__getattr__" in func_names
    assert "__dir__" in func_names
    # Zero eager relative imports of heavy submodules at module top level
    eager = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module != "__future__"]
    assert eager == []


def test_loading_native_fast_path_calls_gc_freeze():
    src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "loading.py").read_text(
        encoding="utf-8"
    )
    marker = src.find("model.eval()")
    assert marker != -1
    window = src[marker : marker + 400]
    assert "_gc.collect()" in window
    assert "_gc.freeze()" in window
    assert "_gc.set_threshold(50000, 20, 20)" in window


def test_engine_pool_weakref_and_multimodel_gc_gate():
    src = (REPO_ROOT / "omlx" / "engine_pool.py").read_text(encoding="utf-8")
    assert "_pool_ref = _weakref.ref(self)" in src
    assert "pool = _pool_ref()" in src
    assert "self._pending_unfreeze_gc = False" in src
    assert "def _maybe_unfreeze_recollect_refreeze_gc(" in src
    assert "if self._shutting_down:" in src
    assert "if self._other_entries_serving(model_id) or self._total_active_requests() > 0:" in src
    # Verify warm_mmap_pool pressure hook moved strictly to ProcessMemoryEnforcer (FIXABLE-05)
    assert "get_default_warm_mmap_pool().on_memory_pressure()" not in src
    enforcer_src = (REPO_ROOT / "omlx" / "process_memory_enforcer.py").read_text(
        encoding="utf-8"
    )
    assert "get_default_warm_mmap_pool().on_memory_pressure()" in enforcer_src
    ssd_src = (REPO_ROOT / "omlx" / "cache" / "paged_ssd_cache.py").read_text(
        encoding="utf-8"
    )
    assert "with pool.borrow(total_size) as lease:" in ssd_src
    # Verify unload invokes multi-model gate once and _release_engine_lease drains _pending_unfreeze_gc
    assert src.count("self._maybe_unfreeze_recollect_refreeze_gc(model_id)") == 1
    assert "if self._pending_unfreeze_gc:" in src
    assert 'self._maybe_unfreeze_recollect_refreeze_gc("")' in src

    # Behavioral deferred drain test (FIXABLE-06)
    import asyncio
    from types import SimpleNamespace

    from omlx.engine_pool import EnginePool

    fake_pool = object.__new__(EnginePool)
    fake_pool._shutting_down = False
    fake_pool._pending_unfreeze_gc = False
    entry_a = SimpleNamespace(
        in_use=1, last_access=0.0, pending_unload_reason=None, is_loading=False, engine=object()
    )
    fake_pool._entries = {"m_a": entry_a}
    fake_pool._entry_has_active_requests = lambda _e: False
    # While m_a is serving, unload gate MUST defer via _pending_unfreeze_gc.
    assert fake_pool._maybe_unfreeze_recollect_refreeze_gc("m_b") is False
    assert fake_pool._pending_unfreeze_gc is True
    # Releasing final lease drains deferred GC cleanly!
    asyncio.run(fake_pool._release_engine_lease("m_a"))
    assert entry_a.in_use == 0
    assert fake_pool._pending_unfreeze_gc is False


def test_system_sampler_removes_mx_calls():
    src = (REPO_ROOT / "omlx" / "utils" / "system_sampler.py").read_text(encoding="utf-8")
    assert "import mlx.core" not in src
    assert "HAS_MLX" not in src
    assert "mx.get_active_memory()" not in src
    assert "mx.get_cache_memory()" not in src
    assert "QosTier.TIER2_PY_MAINTENANCE" in src


def test_boundary_snapshot_store_atomic_cancelled_gen_no_writer_busy_io():
    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    src = (REPO_ROOT / "omlx" / "cache" / "boundary_snapshot_store.py").read_text(
        encoding="utf-8"
    )
    # _writer_busy MUST NOT wrap disk I/O in cleanup_request, cleanup_all, _write_inline, _writer_loop
    assert "self._writer_busy.acquire(" not in src
    assert "with self._writer_busy:" not in src
    assert "self._cancelled_gen" in src
    assert "self._global_cancelled_gen" in src
    assert "QosTier.TIER2_PY_MAINTENANCE" in src

    with tempfile.TemporaryDirectory() as tmp:
        store = BoundarySnapshotSSDStore(Path(tmp) / "snaps")
        try:
            g0 = store._snapshot_cancel_gen("req-a")
            store._bump_cancel_gen("req-a")
            assert store._is_cancel_gen_stale("req-a", g0) is True
            g1 = store._snapshot_cancel_gen("req-a")
            assert store._is_cancel_gen_stale("req-a", g1) is False
            store._bump_global_cancel_gen()
            assert store._is_cancel_gen_stale("req-a", g1) is True
            # cleanup_request completes immediately without waiting on _writer_busy
            # and does NOT grow _cancelled_gen when no pending write exists (FIXABLE-08)!
            before_len = len(store._cancelled_gen)
            store.cleanup_request("req-no-pending")
            assert len(store._cancelled_gen) == before_len
            # Rollover bounds _cancelled_gen into _global_cancelled_gen.
            # Note: "req-a" is already in _cancelled_gen (len == 1), so inserting "r1" fills
            # capacity (2), "r2" triggers rollover -> clear(), and "r3" inserts 1 fresh entry.
            store._max_cancelled_gen_entries = 2
            g_start = store._global_cancelled_gen
            store._bump_cancel_gen("r1")
            assert len(store._cancelled_gen) == 2
            store._bump_cancel_gen("r2")
            assert store._global_cancelled_gen == g_start + 1
            assert len(store._cancelled_gen) == 0
            store._bump_cancel_gen("r3")
            assert len(store._cancelled_gen) == 1
        finally:
            store.shutdown()


def test_metrics_response_store_usage_history_logging_off_loop():
    from omlx.api.responses_utils import ResponseStore, build_response_store_record
    from omlx.logging_config import configure_file_logging, configure_logging
    from omlx.server_metrics import ServerMetrics
    from omlx.usage_history import UsageHistory

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        stats_path = tdir / "stats.json"
        metrics = ServerMetrics(stats_path=stats_path)
        metrics._last_save_time = 0.0
        metrics.record_request_complete(10, 20, model_id="m1")
        metrics.close()
        saved = json.loads(stats_path.read_text(encoding="utf-8"))
        assert saved["total_requests"] == 1
        assert saved["total_prompt_tokens"] == 10
        sm_src = (REPO_ROOT / "omlx" / "server_metrics.py").read_text(encoding="utf-8")
        assert "{k: dict(v) for k, v in self._alltime_per_model.items()}" in sm_src

        rs_dir = tdir / "resp"
        s1 = ResponseStore(max_size=4, state_dir=rs_dir)
        rec = build_response_store_record(
            {"id": "r1", "created_at": 1, "output": []},
            [{"role": "user", "content": "hi"}],
            [],
        )
        s1.put("r1", rec)
        # Reopening same directory flushes pending async writes cleanly.
        s2 = ResponseStore(max_size=4, state_dir=rs_dir)
        assert s2.get("r1") is not None
        # Transient OSError must NOT kill background writer thread (FIXABLE-07)!
        s1._write_record_sync({"response_id": "bad/../../../nope", "public_response": {}})
        assert s1._io_thread is not None and s1._io_thread.is_alive()
        s1.close()
        s2.close()
        ru_src = (REPO_ROOT / "omlx" / "api" / "responses_utils.py").read_text(encoding="utf-8")
        assert "assert self._state_dir is not None" not in ru_src

        uh = UsageHistory(tdir / "usage.sqlite3", enabled=True)
        uh.close()

        from omlx import logging_config as lc

        root = logging.getLogger()
        prev_handlers = list(root.handlers)
        try:
            configure_logging(level="INFO", colored=False)
            configure_file_logging(log_dir=tdir / "logs", level="INFO")
            assert len(root.handlers) == 1
            assert isinstance(root.handlers[0], logging.handlers.QueueHandler)
            logging.getLogger("omlx.test").info("off-loop smoke")
            # File handler must be routed via QueueListener, not directly on root logger!
            assert lc._LOG_QUEUE_LISTENER is not None
            assert len(lc._LOG_QUEUE_LISTENER.handlers) >= 2
        finally:
            lc._stop_log_listener()
            root.handlers.clear()
            for h in prev_handlers:
                root.addHandler(h)


def test_dual_site_564k_fix_and_residency_dag_wiring():
    exec_src = (
        REPO_ROOT
        / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    # Both run_forward_step_locked AND step_speculative_verify_and_draft call will_use_o3b_fast_verify
    assert exec_src.count("will_use_o3b_fast_verify(") >= 2
    assert "compute_p6_pool_wave_target(" in exec_src
    assert "compute_p6_pool_next_cap(" in exec_src
    assert "compute_p6_prefill_waves(" in exec_src
    assert "P6PoolSubArena bounds guard tripped" in exec_src
    assert "kIdxScoresStaticBytes" in exec_src
    assert "for (uint32_t row_off = 0u; row_off < M; row_off += max_tile_m)" in exec_src
    assert "quarantined_on_timeout.store(true, std::memory_order_release);" in exec_src
    assert "set_residency_callbacks(" in exec_src
    assert "release forward_mu (L2) strictly before start_heartbeat (L1)" in exec_src
    assert "L0 strictly outside forward_mu (L2)" in exec_src
    # Duplicate memset on dspark_conf_logits_ring removed
    assert "std::memset(ns.dspark_conf_logits_ring.contents" not in exec_src

    arena_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm"
    ).read_text(encoding="utf-8")
    assert "RefreshFenceCore refresh_fence;" in arena_src
    assert "ExternalSetRegistry<id<MTLResidencySet>> external_sets;" in arena_src
    assert "WarnBackoffPolicy warn_backoff;" in arena_src
    assert "kern.memorystatus_vm_pressure_level" in arena_src
    assert "bool ResidencyArena::add_allocation_to_slot(" in arena_src
    assert "std::atomic<uint64_t> runtime_commit_count{0};" in arena_src
    assert "attached_atomic[" in arena_src

    fwd_src = (
        REPO_ROOT
        / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm"
    ).read_text(encoding="utf-8")
    assert "arena.stats();" in fwd_src
    assert "impl_->dspark.is_quarantined()" in fwd_src

    dspark_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    ).read_text(encoding="utf-8")
    assert "std::atomic<bool> quarantined_on_timeout{false};" in dspark_src
    assert "Impl::ScopedHbPause hb_pause(impl_.get());" in dspark_src
    assert dspark_src.count("Impl::ScopedHbPause hb_pause(impl_.get());") == 5


def test_wheel_d5_silicon_v3_dry_run_and_fifo_guard():
    script = REPO_ROOT / "scripts" / "wheel_d5_silicon_v3.py"
    assert script.is_file()
    wheel_src = script.read_text(encoding="utf-8")
    assert "READY_FOR_LIVE_SILICON_EXEC" not in wheel_src
    for fn_name in (
        "_run_subwheel_a",
        "_run_subwheel_b",
        "_run_subwheel_c",
        "_run_subwheel_d",
        "_run_subwheel_e",
    ):
        assert f"def {fn_name}(" in wheel_src
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "dry_run.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--dry-run",
                "--subwheels",
                "A,B,C,D,E",
                "--check-streamhub",
                "--out",
                str(out_json),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["status"] == "PASS"
        assert data["host_vm_info64_count"] == 104
        assert data["force_exclusive_removed"] is True
        assert set(data["subwheels"].keys()) == {"A", "B", "C", "D", "E"}
        assert len(data["receipt_sha256"]) == 64

        # --execute MUST fail closed when OMLX_FIFO_EXCLUSIVE_HELD != 1
        env = dict(os.environ)
        env.pop("OMLX_FIFO_EXCLUSIVE_HELD", None)
        fail_proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--execute",
                "--model-dir",
                tmp,
                "--out",
                str(Path(tmp) / "fail.json"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert fail_proc.returncode != 0
        assert "OMLX_FIFO_EXCLUSIVE_HELD=1" in fail_proc.stderr


def test_cpp20_scratch_policy_and_residency_lock_core():
    cxx = _find_cxx()
    assert cxx is not None, "C++20 compiler required to verify headers"
    driver = r"""
#include "v41_scratch_policy.h"
#include "residency_lock_core.h"

#include <atomic>
#include <cassert>
#include <thread>
#include <vector>

int main() {
    using namespace v41;

    // 1. v41_scratch_policy.h public symbol coverage (100%)
    assert(scratch_align_up_u32(1, 256) == 256u);
    assert(scratch_align_up_u32(256, 0) == 256u);
    assert(scratch_align_up_u64(1, 4096) == 4096ULL);
    assert(scratch_align_up_u64(7, 0) == 7ULL);

    const bool fast_v = will_use_o3b_fast_verify(true, true, 32u, 192u, 6u, true, 32u, 262144u, 4096u);
    assert(fast_v);
    assert(!will_use_o3b_fast_verify(false, true, 32u, 192u, 6u, true, 32u, 262144u, 4096u));
    assert(!will_use_o3b_fast_verify(true, true, 33u, 192u, 6u, true, 32u, 262144u, 4096u));
    assert(!will_use_o3b_fast_verify(true, true, 32u, 513u, 6u, true, 32u, 262144u, 4096u));
    assert(!will_use_o3b_fast_verify(true, true, 32u, 192u, 6u, false, 32u, 262144u, 4096u));
    assert(!will_use_o3b_fast_verify(true, true, 32u, 192u, 17u, true, 32u, 262144u, 4096u));

    assert(compute_effective_p6_pool_need(true, true, 18063631u) == 0u);
    assert(compute_effective_p6_pool_need(false, false, 18063631u) == 0u);
    assert(compute_effective_p6_pool_need(true, false, 12345u) == 12345u);

    assert(compute_p6_pool_next_cap(0u, 0u) == 0u);
    assert(compute_p6_pool_next_cap(1024u, 512u) == 1024u);
    const uint32_t g0 = compute_p6_pool_next_cap(0u, 100u);
    assert(g0 == kP6PoolMinRows);
    const uint32_t g1 = compute_p6_pool_next_cap(100000u, 120000u);
    assert(g1 >= 120000u && g1 <= kP6PoolMaxRows);
    const uint32_t gmax = compute_p6_pool_next_cap(1400000u, 5000000u);
    assert(gmax == kP6PoolMaxRows);

    std::vector<ScratchSeqWave> waves;
    assert(compute_p6_prefill_waves({}, 1024u, waves) && waves.empty());
    assert(!compute_p6_prefill_waves({100u}, 0u, waves));
    assert(!compute_p6_prefill_waves({2000u}, 1024u, waves));
    assert(compute_p6_prefill_waves({600u, 600u, 500u}, 1024u, waves));
    assert(waves.size() == 3u);
    assert(compute_p6_pool_wave_target({100u, 200u}) == 300u);
    assert(compute_p6_pool_wave_target({900000u, 900000u}) == kP6PoolMaxChunkRows);

    assert(compute_p5_row_tile(0u, 1024u) == 0u);
    assert(compute_p5_row_tile(256u, 524288u, kIdxScoresStaticBytes) == 128u);
    assert(compute_p5_row_tile(32u, 1024u, kIdxScoresStaticBytes) == 32u);

    uint32_t offs[4] = {0u, 48u, 96u, 144u};
    uint32_t lens[3] = {48u, 48u, 48u};
    std::vector<P5VerifySeqTile> tiles;
    assert(compute_p5_verify_seq_tiles(offs, lens, 3u, 1048576u, kIdxScoresStaticBytes, tiles));
    assert(tiles.size() == 3u);
    assert(!compute_p5_verify_seq_tiles(offs, lens, 3u, 2000000u, 1024u, tiles));

    // 2. residency_lock_core.h public symbol coverage (100%)
    RefreshFenceCore rf;
    assert(rf.is_accepting());
    assert(rf.pause_depth() == 0u);
    assert(rf.in_flight_count() == 0u);
    {
        RefreshFenceCore::TickGuard tg(rf);
        assert(static_cast<bool>(tg));
        assert(rf.in_flight_count() == 1u);
    }
    assert(rf.in_flight_count() == 0u);
    rf.pause_and_wait();
    assert(rf.pause_depth() == 1u);
    assert(!rf.try_enter_tick());
    rf.resume();
    assert(rf.pause_depth() == 0u);
    assert(rf.try_enter_tick());
    rf.leave_tick();
    rf.begin_drain_and_wait();
    assert(!rf.is_accepting());
    rf.reset_accepting_for_test();
    assert(rf.is_accepting());

    WarnBackoffPolicy wb;
    assert(wb.current_backoff_s() == 0u);
    assert(wb.record_tick(kVmPressureWarn, 300000000ULL) == 2u);
    assert(wb.record_tick(kVmPressureWarn, 300000000ULL) == 4u);
    assert(wb.record_tick(kVmPressureWarn, 300000000ULL) == 8u);
    assert(wb.record_tick(kVmPressureWarn, 300000000ULL) == 8u);
    assert(wb.effective_interval_s(1.0) == 8.0);
    assert(wb.record_tick(kVmPressureWarn, 10000000ULL) == 0u);
    assert(wb.record_tick(kVmPressureWarn, 300000000ULL) == 2u);
    assert(wb.record_tick(kVmPressureNormal, 300000000ULL) == 0u);
    wb.reset();

    ExternalSetRegistry<int> reg;
    auto e1 = reg.insert(1, 100ULL);
    auto e2 = reg.insert(2, 250ULL);
    assert(reg.size_relaxed() == 2u);
    assert(reg.total_bytes() == 350ULL);
    assert(reg.max_entry_bytes() == 250ULL);
    assert(reg.find(1) == e1);
    int seen_sum = 0;
    uint64_t skipped = reg.for_each_live_try_lock([&](int h) { seen_sum += h; });
    assert(skipped == 0u && seen_sum == 3);
    auto ex1 = reg.extract(1);
    assert(ex1 == e1 && ex1->removed.load());
    assert(reg.size_relaxed() == 1u);
    auto rest = reg.extract_all();
    assert(rest.size() == 1u && rest[0] == e2 && reg.size_relaxed() == 0u);

    // Concurrent pause/resume vs heartbeat tick stress
    std::atomic<bool> done{false};
    std::thread hb([&]() {
        while (!done.load(std::memory_order_acquire)) {
            RefreshFenceCore::TickGuard tg(rf);
            if (tg) {
                (void)reg.for_each_live_try_lock([](int) {});
            }
        }
    });
    for (int i = 0; i < 200; ++i) {
        rf.pause_and_wait();
        assert(rf.in_flight_count() == 0u);
        auto ep = reg.insert(i + 10, 64ULL);
        (void)reg.extract(i + 10);
        rf.resume();
    }
    done.store(true, std::memory_order_release);
    hb.join();
    return 0;
}
"""
    runtime_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime"
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "test_p11_core.cpp"
        bin_path = Path(tmp) / "test_p11_core"
        src_path.write_text(driver, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{runtime_dir}",
                str(src_path),
                "-pthread",
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        subprocess.run([str(bin_path)], check=True)
        # Verify clean gc cycle doesn't throw
        gc.collect()
