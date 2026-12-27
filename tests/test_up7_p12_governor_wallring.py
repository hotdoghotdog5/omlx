# SPDX-License-Identifier: MIT
"""UP7-P12 Verification Suite: proc_memory packing, REV6=104 governor, OPT-210 & WallRing.

Linux CPU CI safe: zero unconditional macOS-only `.so`, Mach, or `mlx` imports,
and zero `pytest.mark.skip` markers.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import struct
import sys
import threading
from pathlib import Path

import pytest

from omlx import telemetry_opt210 as opt210
from omlx import wall_ring
from omlx.utils import (
    metal_sync,
    proc_memory,
    psutil_compat,
    system_sampler,
    vm_governor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
MIB = 1024**2


def _make_snap(
    *,
    avail_clean_gib: float = 20.0,
    cur_mtl_gib: float = 472.0,
    iogpu_limit_gib: float = 486.399,
    sys_comp_gib: float = 2.0,
    uncomp_in_comp_gib: float = 0.0,
    proc_comp_gib: float = 0.5,
    phys_footprint_gib: float = 472.0,
    limit_bytes_remaining: int = 0,
    pageouts: int = 0,
    swapouts: int = 0,
    timestamp_s: float = 1.0,
    abort_limit_bytes: int = 0,
    mem_pressure_flags: int = 0,
) -> vm_governor.VMSnapshot:
    return vm_governor.VMSnapshot(
        avail_clean_bytes=int(avail_clean_gib * GIB),
        cur_mtl_bytes=int(cur_mtl_gib * GIB),
        iogpu_wired_limit_bytes=int(iogpu_limit_gib * GIB),
        sys_comp_bytes=int(sys_comp_gib * GIB),
        uncomp_in_comp_bytes=int(uncomp_in_comp_gib * GIB),
        proc_comp_bytes=int(proc_comp_gib * GIB),
        phys_footprint_bytes=int(phys_footprint_gib * GIB),
        limit_bytes_remaining=limit_bytes_remaining,
        pageouts=pageouts,
        swapouts=swapouts,
        timestamp_s=timestamp_s,
        abort_limit_bytes=abort_limit_bytes,
        mem_pressure_flags=mem_pressure_flags,
    )


def test_task_vm_info_pack4_exact_sdk_abi() -> None:
    assert proc_memory._TaskVMInfo._pack_ == 4
    assert ctypes.sizeof(proc_memory._TaskVMInfo) == 372
    assert proc_memory._TASK_VM_INFO_COUNT == 93
    assert proc_memory._TaskVMInfo.limit_bytes_remaining.offset == 336
    assert proc_memory._TaskVMInfo.decompressions.offset == 344
    assert proc_memory._TaskVMInfo.ledger_swapins.offset == 348
    assert proc_memory._TaskVMInfo.ledger_tag_neural_nofootprint_total.offset == 356
    assert proc_memory._TaskVMInfo.ledger_tag_neural_nofootprint_peak.offset == 364
    field_names = [name for name, _ctype in proc_memory._TaskVMInfo._fields_]
    assert "_pad" not in field_names


def test_rev6_count_and_struct_unpack_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    assert psutil_compat.HOST_VM_INFO64_REV5_COUNT == 70
    assert psutil_compat.HOST_VM_INFO64_REV6_COUNT == 104
    assert psutil_compat._VM_STATS64_REV6_STRUCT.size == 416

    ps = 16384
    raw_buf = psutil_compat._VM_STATS64_REV6_STRUCT.pack(
        1000,  # free_count (includes 200 speculative)
        500,   # active_count
        300,   # inactive_count
        800,   # wire_count
        7,     # pageouts
        99,    # purgeable_count (MUST NOT be added directly!)
        200,   # speculative_count
        3,     # swapins
        2,     # swapouts
        150,   # compressor_page_count
        400,   # external_page_count (includes 50 secluded)
        600,   # internal_page_count
        220,   # total_uncompressed_pages_in_compressor
        50,    # secluded_count
        40,    # purgeable_pageable_count
    )
    monkeypatch.setattr(psutil_compat, "_VM_PAGE_SIZE", ps)
    monkeypatch.setattr(psutil_compat, "_call_host_statistics64", lambda: (raw_buf, 104))

    stats = psutil_compat.get_macos_vm_stats_rev6()
    assert stats is not None
    expected_avail = ((1000 - 200) + (400 - 50) + 40) * ps
    assert stats["count"] == 104
    assert stats["avail_clean"] == expected_avail
    assert stats["secluded"] == 50 * ps
    assert stats["purgeable_pageable"] == 40 * ps
    assert stats["pageouts"] == 7
    assert stats["swapins"] == 3
    assert stats["swapouts"] == 2
    assert stats["uncomp_in_comp"] == 220 * ps


def test_avail_clean_clamps_underflow() -> None:
    assert (
        vm_governor.compute_avail_clean_bytes(
            free_pages=10,
            speculative_pages=50,
            external_pages=20,
            secluded_pages=100,
            purgeable_pageable_pages=5,
            page_size=16384,
        )
        == 5 * 16384
    )


def test_monotone_floor_zero_phantom_jump_and_hysteresis() -> None:
    gov = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB)
    # 14.5 GiB clean -> YELLOW (even across slab transitions 2 -> 3 -> 4 -> 5!)
    for slabs in (2, 3, 4, 5):
        dec = gov.evaluate(_make_snap(avail_clean_gib=14.5), active_kv_slabs=slabs)
        assert dec.state == "YELLOW"
    # 15.5 GiB clean stays YELLOW (exit hysteresis requires >= 16.0 GiB)
    assert gov.evaluate(_make_snap(avail_clean_gib=15.5), active_kv_slabs=4).state == "YELLOW"
    # 16.2 GiB clean exits back to GREEN, while decoupled feature-shed watermarks stay active
    dec_exit = gov.evaluate(_make_snap(avail_clean_gib=16.2), active_kv_slabs=4)
    assert dec_exit.state == "GREEN"
    assert dec_exit.shed.tier2_off is True
    assert dec_exit.shed.sam_cap_gib == 2.0
    assert dec_exit.shed.radix_cap_mib == 256

    # Adding a slab reducing avail_clean from 22.5 -> 16.938 NEVER flips YELLOW -> GREEN
    gov2 = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB)
    d_pre = gov2.evaluate(_make_snap(avail_clean_gib=14.8), active_kv_slabs=3)
    d_post = gov2.evaluate(_make_snap(avail_clean_gib=14.8 - 5.5625), active_kv_slabs=4)
    assert d_pre.state == "YELLOW"
    assert d_post.state == "YELLOW"


def test_feature_shedding_watermarks_decoupled() -> None:
    s_high = vm_governor.feature_shed_directives(26.0, 2)
    assert (s_high.tier2_off, s_high.sam_cap_gib, s_high.radix_cap_mib) == (False, 4.0, 512)
    s_mid = vm_governor.feature_shed_directives(22.0, 2)
    assert (s_mid.tier2_off, s_mid.sam_cap_gib, s_mid.radix_cap_mib) == (True, 4.0, 512)
    s_sam = vm_governor.feature_shed_directives(19.0, 2)
    assert (s_sam.tier2_off, s_sam.sam_cap_gib, s_sam.radix_cap_mib) == (True, 2.0, 512)
    s_radix = vm_governor.feature_shed_directives(17.0, 2)
    assert (s_radix.tier2_off, s_radix.sam_cap_gib, s_radix.radix_cap_mib) == (True, 2.0, 256)
    s_slabs = vm_governor.feature_shed_directives(30.0, 4)
    assert (s_slabs.tier2_off, s_slabs.sam_cap_gib, s_slabs.radix_cap_mib) == (True, 2.0, 256)


def test_atomic_reservation_gate_and_release() -> None:
    gov = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB, u_base_bytes=1 * GIB)
    snap = _make_snap(avail_clean_gib=20.0, cur_mtl_gib=472.0, uncomp_in_comp_gib=1.5)
    # avail_room = 6 GiB, wired_room = 14.399 GiB, u_delta = 0.5 GiB -> B_adm = 5.5 GiB
    tok = gov.try_reserve(4 * GIB, snap, tag="kv_slab")
    assert tok is not None
    assert gov.reserved_in_flight_bytes == 4 * GIB
    # Second 2 GiB request fails atomically (remaining 1.5 GiB < 2 GiB)
    assert gov.try_reserve(2 * GIB, snap, tag="overflow") is None
    # Idempotent release restores full budget
    tok.release()
    tok.release()
    assert gov.reserved_in_flight_bytes == 0
    tok2 = gov.try_reserve(5 * GIB, snap, tag="fits")
    assert tok2 is not None
    tok2.release()


def test_sticky_jetsam_latch_and_hot_restart_c_base() -> None:
    gov_no_limit = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB)
    assert gov_no_limit.evaluate(_make_snap(limit_bytes_remaining=0)).state == "GREEN"
    assert gov_no_limit.jetsam_limit_known_active is False

    # Once a positive remaining limit is seen, latch sticks and 0 triggers EMERGENCY!
    d_pos = gov_no_limit.evaluate(_make_snap(limit_bytes_remaining=6 * GIB))
    assert d_pos.jetsam_limit_known_active is True
    assert d_pos.state == "GREEN"
    d_zero = gov_no_limit.evaluate(_make_snap(limit_bytes_remaining=0))
    assert d_zero.state == "EMERGENCY"
    assert d_zero.emergency_reason == "jetsam_limit_exceeded_zero"

    # C_base_boot > 16 GiB fails closed by default
    with pytest.raises(RuntimeError, match="16.00 GiB"):
        vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=int(17.7 * GIB))

    # Override succeeds with bounded ceiling; C_base_eff caps at 8.0 GiB when <= 16 GiB
    gov_cap = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=12 * GIB)
    assert gov_cap.c_base_eff_bytes == 8 * GIB
    gov_ovr = vm_governor.MonotoneLyapunovGovernor(
        c_base_boot_bytes=int(17.7 * GIB), allow_high_baseline_compressor=True
    )
    assert gov_ovr.comp_abs_ceiling_bytes > 17 * GIB


def test_compressor_share_floor_and_adaptive_poll_and_pressure_events() -> None:
    gov = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB)
    # Below 8 GiB system compressor floor, >35% share does NOT trip RED
    assert (
        gov.evaluate(
            _make_snap(sys_comp_gib=3.0, proc_comp_gib=2.5, timestamp_s=1.0)
        ).state
        == "YELLOW"  # comp_delta = 1.0 GiB >= 0.75 GiB
    )
    # At >= 8 GiB system compressor floor, >35% share DOES trip RED
    d_red = gov.evaluate(
        _make_snap(sys_comp_gib=9.0, proc_comp_gib=4.0, timestamp_s=2.0)
    )
    assert d_red.state == "RED"
    assert d_red.poll_interval_s == vm_governor.K_POLL_FAST_S

    # 0-tick MEMORYPRESSURE critical -> RED immediately, NORMAL clears latch
    gov2 = vm_governor.MonotoneLyapunovGovernor(c_base_boot_bytes=2 * GIB)
    gov2.on_memory_pressure_event(vm_governor.MEMPRESSURE_CRITICAL)
    assert gov2.state == "RED"
    gov2.on_memory_pressure_event(vm_governor.MEMPRESSURE_NORMAL)
    assert gov2.evaluate(_make_snap(avail_clean_gib=20.0)).state == "GREEN"


def test_indexer_charge_and_iogpu_lwm_polarity_and_v41_metal_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert vm_governor.estimate_v41_set24_indexer_bytes(192) == 343 * MIB
    assert vm_governor.estimate_v41_set24_indexer_bytes(4096, sk_le_256=True) == 344 * MIB
    assert vm_governor.estimate_v41_set24_indexer_bytes(8192) == 471 * MIB
    assert vm_governor.estimate_v41_set24_indexer_bytes(8192, sk_le_256=True) == 472 * MIB

    # Verify memory_monitor wrapper delegates without double-counting (via AST so
    # this test remains 100% mlx-free on Linux CPU CI).
    mm_tree = ast.parse((REPO_ROOT / "omlx/memory_monitor.py").read_text())
    fn_nodes = [
        n
        for n in mm_tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "estimate_v41_native_indexer_transient_bytes"
    ]
    assert len(fn_nodes) == 1
    fn_src = ast.unparse(fn_nodes[0])
    assert "if already_counted_in_set24:" in fn_src
    assert "return 0" in fn_src
    assert "estimate_v41_set24_indexer_bytes(cap_m, sk_le_256=sk_le_256)" in fn_src

    assert proc_memory.iogpu_wired_lwm_polarity_active(100 * MIB, 0) is False
    assert proc_memory.iogpu_wired_lwm_polarity_active(100 * MIB, None) is False
    assert proc_memory.iogpu_wired_lwm_polarity_active(99 * MIB, 100) is False
    assert proc_memory.iogpu_wired_lwm_polarity_active(100 * MIB, 100) is True

    monkeypatch.setattr(metal_sync, "get_graphics_footprint", lambda: 10 * GIB)
    monkeypatch.setattr(metal_sync, "_torch_mps_bytes", 0)
    monkeypatch.setattr(metal_sync, "_v41_metal_bytes", 0)
    monkeypatch.setattr(metal_sync, "_v41_metal_buffers", {})
    metal_sync._residuals.clear()
    try:
        metal_sync.record_v41_metal_bytes("set24", 6 * GIB)
        assert metal_sync.get_v41_metal_bytes() == 6 * GIB
        assert metal_sync.unreleased_graphics_bytes(4 * GIB) == 0
        metal_sync.record_v41_metal_bytes("set24", 0)
        assert metal_sync.get_v41_metal_bytes() == 0
    finally:
        metal_sync.record_v41_metal_bytes("set24", 0)
        metal_sync._residuals.clear()


def test_opt210_defaults_false_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_OPT210_ENABLED", raising=False)
    monkeypatch.delenv("OMLX_OPT210_PROFILE", raising=False)
    opt210.refresh_flags()
    assert opt210.is_enabled() is False
    assert opt210.is_profile_mode() is False
    # Cached bool ignores env mutation until refresh_flags() / reset()
    monkeypatch.setenv("OMLX_OPT210_ENABLED", "1")
    assert opt210.is_enabled() is False
    opt210.refresh_flags()
    assert opt210.is_enabled() is True
    # Restore default False
    monkeypatch.delenv("OMLX_OPT210_ENABLED", raising=False)
    opt210.refresh_flags()
    assert opt210.is_enabled() is False


def test_system_sampler_no_ioreg_default_and_no_gpu_util_poll() -> None:
    assert system_sampler.HAS_MLX is False
    reader = system_sampler._GPUReader()
    assert reader.sample() is None
    reader.close()


def test_gpu_power_cfrelease_null_checks() -> None:
    src = (REPO_ROOT / "omlx/utils/gpu_power.py").read_text()
    tree = ast.parse(src)
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
            if "CFRelease" in body_src:
                checked += 1
    assert checked >= 3


def test_wall_ring_full_api_and_omlxtrace_roundtrip(tmp_path: Path) -> None:
    wall_ring.reset_for_test()
    tb = wall_ring.timebase_info()
    assert tb["numer"] > 0 and tb["denom"] > 0
    assert wall_ring.ticks_to_ns(3000) == (3000 * tb["numer"]) // tb["denom"]
    assert wall_ring.now_ns() > 0

    st = wall_ring.memory_stats()
    assert st["slot_bytes"] == 72
    assert st["max_pool_rings"] == 32
    assert st["total_storage_bytes"] <= 16 * MIB

    ridx = wall_ring.acquire_pool_ring()
    assert ridx >= 4
    leased = wall_ring.lease_thread_ring_id()
    assert leased >= 4
    assert wall_ring.HOT_RING_MEM_PRESSURE == 3
    assert wall_ring.record_stage(
        wall_ring.STAGE_MEM_PRESSURE,
        ring_idx=wall_ring.HOT_RING_MEM_PRESSURE,
        aux0=2,
    )
    assert wall_ring.record_stage(
        wall_ring.STAGE_TCP_RX,
        ring_idx=wall_ring.HOT_RING_EVENT_LOOP,
        req_id=42,
        step_seq=1,
        span_ns=250,
        batch_size=32,
        width_r=6,
    )
    assert wall_ring.record_stage(
        wall_ring.STAGE_ADMIT,
        ring_idx=ridx,
        req_id=42,
        step_seq=2,
        span_ns=120,
    )
    # Invalid / zero GPU timestamps rejected
    assert wall_ring.record_gpu_feedback(42, 1, 0.0, 1.0) is False
    assert wall_ring.record_gpu_feedback(42, 1, 2.0, 1.0) is False
    assert wall_ring.record_gpu_feedback(42, 3, 100.0, 100.002, 7) is True
    wall_ring.release_pool_ring(ridx)

    # Generation-tagged RequestAttrSlot ABA immunity
    h1 = wall_ring.set_request_attr(
        5,
        first_ts_ns=100,
        last_ts_ns=200,
        prompt_tokens=1024,
        cached_tokens=512,
        emitted_tokens=64,
        flags=3,
        model_tag_hash=0xABCD,
    )
    attr1 = wall_ring.read_request_attr(h1)
    assert attr1 is not None
    assert attr1["prompt_tokens"] == 1024
    assert attr1["model_tag_hash"] == 0xABCD
    assert wall_ring.release_request_attr(h1) is True
    assert wall_ring.read_request_attr(h1) is None
    h2 = wall_ring.set_request_attr(5, first_ts_ns=300, last_ts_ns=400, prompt_tokens=2048)
    assert h2 != h1
    assert wall_ring.read_request_attr(h1) is None  # old handle cannot alias new slot!
    attr2 = wall_ring.read_request_attr(h2)
    assert attr2 is not None and attr2["prompt_tokens"] == 2048

    snap = wall_ring.snapshot_events(since_ns=0, max_per_ring=0)
    assert len(snap["events"]) >= 3
    assert len(snap["attrs"]) == 1
    assert snap["torn_skips"] == 0

    trace_path = tmp_path / "hindsight.omlxtrace"
    dump = wall_ring.dump_omlxtrace(trace_path, since_ns=0, trigger_code=9)
    assert dump["ok"] is True
    assert trace_path.is_file()
    blob = trace_path.read_bytes()
    magic, ver, trig = struct.unpack_from("<8sII", blob, 0)
    assert magic == b"OMLXTRC1"
    assert ver == 1
    assert trig == 9
    assert dump["events_written"] == len(snap["events"])
    assert dump["attrs_written"] == 1

    # Memory pressure monitor lifecycle (returns False on Linux CPU CI, True on Darwin)
    active = wall_ring.start_memory_pressure_monitor(lambda _f: None)
    assert wall_ring.memory_pressure_monitor_active() is active
    wall_ring.stop_memory_pressure_monitor()
    assert wall_ring.memory_pressure_monitor_active() is False


def test_wall_ring_multithreaded_lossless_stress() -> None:
    wall_ring.reset_for_test()
    errors: list[Exception] = []

    def worker(wid: int) -> None:
        try:
            ridx = wall_ring.acquire_pool_ring(4 + wid)
            assert ridx >= 4
            for i in range(100):
                assert wall_ring.record_stage(
                    wall_ring.STAGE_SCHED_QUEUE,
                    ring_idx=ridx,
                    req_id=wid,
                    step_seq=i,
                    span_ns=50 + i,
                )
            wall_ring.release_pool_ring(ridx)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap = wall_ring.snapshot_events()
    assert len(snap["events"]) == 800
    assert snap["torn_skips"] == 0
    assert snap["wrap_drops"] == 0


def test_gate0_sast_cppcheck_includes_nanobind() -> None:
    src = (REPO_ROOT / "ci/gate0_sast.py").read_text()
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_cppcheck_check":
            fn_src = ast.unparse(node)
            assert "_locate_nanobind_includes" in fn_src
            found = True
    assert found is True


def test_cpp_public_symbol_surface_and_darwin_guard() -> None:
    hdr = (REPO_ROOT / "omlx/native/wall_ring/wall_ring.h").read_text()
    for sym in (
        "is_always_lock_free",
        "SeparatedAtomicRing",
        "RequestAttrSlot",
        "PoolRingLease",
        "WallRingRegistry",
        "feedback_queue_ring",
        "acquire_pool_ring",
        "release_pool_ring",
        "lease_thread_ring",
        "record_event",
        "record_gpu_feedback",
        "set_request_attr",
        "read_request_attr",
        "release_request_attr",
        "snapshot_events",
        "dump_omlxtrace",
        "start_memory_pressure_monitor",
        "stop_memory_pressure_monitor",
        "dispatch_memory_pressure_callback",
        "memory_pressure_monitor_active",
        "memory_stats",
        "reset_for_test",
    ):
        assert sym in hdr
    if sys.platform == "darwin":
        assert proc_memory.get_system_compressor_bytes_used() > 0
        rev6 = psutil_compat.get_macos_vm_stats_rev6()
        assert rev6 is not None and rev6["count"] == 104


def test_fixable_02_03_04_05_06_08_regressions(tmp_path: Path) -> None:
    import subprocess

    # FIXABLE-02 & FIXABLE-05: dedicated mempressure ring & init order before _running = True
    pme_src = (REPO_ROOT / "omlx/process_memory_enforcer.py").read_text()
    assert "ring_idx=wall_ring.HOT_RING_MEM_PRESSURE" in pme_src
    assert "self._init_lyapunov_governor()\n        self._running = True" in pme_src
    assert "def try_reserve(" in pme_src
    assert "self._propagate_shed_directives(dec.shed)" in pme_src

    # FIXABLE-03: no dispatch_barrier_sync inside !q4_idle quarantine branch of Metal41Runtime::close()
    mm_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm"
    ).read_text()
    q_start = mm_src.index("if (!q4_idle) {")
    q_end = mm_src.index("if (impl_->arena) {", q_start)
    assert "dispatch_barrier_sync" not in mm_src[q_start:q_end]
    assert "dispatch_barrier_sync" in mm_src[q_end:]
    assert "record_gpu_feedback(" in mm_src

    # FIXABLE-04: metal_sync imports cleanly with mlx / mlx_lm blocked
    probe = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None; "
        "sys.modules['mlx_lm'] = None; sys.modules['mlx_lm.generate'] = None; "
        "from omlx.utils import metal_sync; "
        "metal_sync.record_v41_metal_bytes('ci', 4096); "
        "assert metal_sync.get_v41_metal_bytes() == 4096; "
        "metal_sync.record_v41_metal_bytes('ci', 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # FIXABLE-05: MemoryMonitor & _DeepSeekV41PrefillMemoryProfile Set-24 hooks.
    # Always verify via AST (mlx-free Linux CI safe), and run live runtime checks
    # whenever mlx is importable.
    mm_src_text = (REPO_ROOT / "omlx/memory_monitor.py").read_text()
    assert "def estimate_v41_set24_chunk_bytes(" in mm_src_text
    assert "use_native_set24_indexer: bool = False" in mm_src_text
    try:
        mlx_spec = importlib.util.find_spec("mlx")
    except ModuleNotFoundError:
        mlx_spec = None
    if mlx_spec is not None:
        from omlx.memory_monitor import MemoryMonitor, _DeepSeekV41PrefillMemoryProfile

        mon = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        assert mon.estimate_v41_set24_chunk_bytes(192) == 343 * MIB
        assert mon.estimate_v41_set24_chunk_bytes(8192, sk_le_256=True) == 472 * MIB
        prof = _DeepSeekV41PrefillMemoryProfile(
            num_attention_heads=64,
            head_dim=128,
            dim=4096,
            window_size=128,
            index_topk=512,
            index_n_heads=32,
            index_head_dim=128,
            n_activated_experts=6,
            moe_inter_dim=2048,
            hc_mult=4,
            resident_kv_bytes_per_token=576,
            dtype_size=2.0,
            use_native_set24_indexer=True,
            already_counted_in_set24=True,
        )
        prof_full = _DeepSeekV41PrefillMemoryProfile(
            **{**prof.__dict__, "already_counted_in_set24": False}
        )
        assert (
            prof_full.estimate_prefill_transient_bytes(192, 4096)
            - prof.estimate_prefill_transient_bytes(192, 4096)
            == 343 * MIB
        )

    # FIXABLE-06: zero awaits inside ANY async with self._lock / self._engine_pool._lock
    for rel in ("omlx/engine_pool.py", "omlx/process_memory_enforcer.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncWith):
                targets = [ast.unparse(it.context_expr) for it in node.items]
                if "self._lock" in targets or "self._engine_pool._lock" in targets:
                    awaits = [n.lineno for n in ast.walk(node) if isinstance(n, ast.Await)]
                    assert not awaits, f"{rel}:{node.lineno} holds lock across awaits {awaits}"

    # FIXABLE-08: vm_watchdog catches pageouts_delta > 0 (loaded by path so mypy
    # matches tests/test_v3_vm_watchdog.py without duplicate module name)
    wd_spec = importlib.util.spec_from_file_location(
        "vm_watchdog", REPO_ROOT / "formal/silicon/vm_watchdog.py"
    )
    assert wd_spec is not None and wd_spec.loader is not None
    vm_watchdog = importlib.util.module_from_spec(wd_spec)
    wd_spec.loader.exec_module(vm_watchdog)

    base = {
        "filebacked_gib": 1.0,
        "free_gib": 30.0,
        "compressor_gib": 1.0,
        "pageouts": 10.0,
        "swapouts": 0.0,
    }
    cur = {**base, "pageouts": 11.0}
    reason = vm_watchdog.check_vm_thresholds(
        base,
        cur,
        max_filebacked_growth_gib=8.0,
        min_free_gib=14.0,
        max_compressor_gib=2.0,
    )
    assert reason is not None and "pageouts" in reason

    # FIXABLE-08: real C++ compile & execution check covering PoolRingLease,
    # feedback_queue_ring, and re-entrant stop inside dispatch_memory_pressure_callback
    if wall_ring.is_native() or sys.platform == "darwin":
        wr_dir = REPO_ROOT / "omlx/native/wall_ring"
        cpp_src = tmp_path / "p12_cov.cpp"
        cpp_bin = tmp_path / "p12_cov"
        cpp_src.write_text(
            '#include "wall_ring.h"\n'
            "#include <cassert>\n"
            "int main() {\n"
            "  using namespace omlx::wall_ring;\n"
            "  WallRingRegistry reg(kHotRingCount, kDefaultAuxRings, 64, 32);\n"
            "  assert(reg.feedback_queue_ring() != nullptr);\n"
            "  PoolRingLease lease = reg.lease_thread_ring();\n"
            "  assert(lease.valid() && lease.index() >= static_cast<int>(kHotRingCount));\n"
            "  assert(reg.record_event(lease.index(), StageId::kSchedQueue, 1, 2, 3));\n"
            "  lease.release();\n"
            "  assert(!lease.valid());\n"
            "  bool fired = false;\n"
            "  bool mp = reg.start_memory_pressure_monitor([&](uint32_t) {\n"
            "    fired = true;\n"
            "    reg.stop_memory_pressure_monitor();\n"
            "  });\n"
            "  if (mp) { reg.dispatch_memory_pressure_callback(); }\n"
            "  assert(!mp || fired);\n"
            "  reg.stop_memory_pressure_monitor();\n"
            "  assert(!reg.memory_pressure_monitor_active());\n"
            "  return 0;\n"
            "}\n"
        )
        sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
        cmd = ["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if sdk.is_dir():
            cmd.extend(["-isysroot", str(sdk)])
        cmd.extend([f"-I{wr_dir}", str(wr_dir / "wall_ring.cpp"), str(cpp_src), "-o", str(cpp_bin)])
        c_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert c_res.returncode == 0, c_res.stderr
        r_res = subprocess.run([str(cpp_bin)], capture_output=True, text=True, check=False)
        assert r_res.returncode == 0, r_res.stderr
