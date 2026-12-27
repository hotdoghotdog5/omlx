# SPDX-License-Identifier: MIT
"""Pure-CPU Phase A contract & invariant tests for Pillar NP-10:
  - 2c MoE Portfolio (79/80 B2_14S2(119) + L39.W2 B2_RegBM_M2_O1(120)) + UP-6 v2 119u audit
  - q_eng-overlapped Canon-Mag-tANS12_2s (M<=256) / inline serial (M>256) / 2s_Par / FP6_nz gate
  - Huff8 32-stream embed_tokens (native simd_prefix_exclusive_sum + bit-63 wide_hdr)
  - 24/32 Residency map (Set 22' = Idx + StatePool, Set 23 free, Set 24 Scratch separate)
  - 227-site runtime max_slots = 32/256 + DSpark residency mutator + StatePool prefix dedup
  - Unified rev5 (count=104) vm_watchdog / psutil_compat / SAM adaptive pressure eviction
"""

from __future__ import annotations

import collections
import ctypes
import ctypes.util
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from omlx.patches.deepseek_v41 import metal41_engine as eng

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS = NATIVE_ROOT / "shaders"


def test_np10_python_policy_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    # moe_scales_portfolio()
    monkeypatch.delenv("OMLX_V41_STRICT_DEC1_EXACT", raising=False)
    monkeypatch.delenv("OMLX_V41_MOE_SCALES", raising=False)
    assert eng.moe_scales_portfolio() == "2c"
    for mode in ("2c", "b1-capacity", "sel7-capacity", "2a", "c4-exact"):
        monkeypatch.setenv("OMLX_V41_MOE_SCALES", mode)
        assert eng.moe_scales_portfolio() == mode
    monkeypatch.setenv("OMLX_V41_MOE_SCALES", "invalid-mode")
    assert eng.moe_scales_portfolio() == "2c"
    monkeypatch.setenv("OMLX_V41_STRICT_DEC1_EXACT", "1")
    monkeypatch.setenv("OMLX_V41_MOE_SCALES", "b1-capacity")
    assert eng.moe_scales_portfolio() == "c4-exact"

    # engram_codec_posture()
    monkeypatch.delenv("OMLX_V41_ENGRAM_CODEC", raising=False)
    assert eng.engram_codec_posture() == "tans12_2s"
    for codec in (
        "tans12_2s",
        "tans12_2s_par",
        "ecf4_meta3_4s",
        "fp6_e2m3_nz_03125",
        "fp6_e2m3_nz_0625_mse",
        "l1_2s_l14_fp6_nz",
    ):
        monkeypatch.setenv("OMLX_V41_ENGRAM_CODEC", codec)
        assert eng.engram_codec_posture() == codec
    monkeypatch.setenv("OMLX_V41_ENGRAM_CODEC", "bogus")
    assert eng.engram_codec_posture() == "tans12_2s"

    # runtime_max_slots_default()
    monkeypatch.delenv("OMLX_V41_RUNTIME_MAX_SLOTS", raising=False)
    assert eng.runtime_max_slots_default() == 32
    monkeypatch.setenv("OMLX_V41_RUNTIME_MAX_SLOTS", "256")
    assert eng.runtime_max_slots_default() == 256
    monkeypatch.setenv("OMLX_V41_RUNTIME_MAX_SLOTS", "0")
    assert eng.runtime_max_slots_default() == 32
    monkeypatch.setenv("OMLX_V41_RUNTIME_MAX_SLOTS", "not-an-int")
    assert eng.runtime_max_slots_default() == 32

    # sam_lru_cap_gib() and vm_watchdog_min_free_ram_gib()
    assert eng.sam_lru_cap_gib(1) == 4.0
    assert eng.sam_lru_cap_gib(3) == 4.0
    assert eng.sam_lru_cap_gib(4) == 2.0
    assert eng.sam_lru_cap_gib(5) == 2.0
    assert eng.vm_watchdog_min_free_ram_gib(2) == 32.0
    assert eng.vm_watchdog_min_free_ram_gib(3) == 24.0
    assert eng.vm_watchdog_min_free_ram_gib(4) == 14.0
    assert eng.vm_watchdog_min_free_ram_gib(5) == 14.0

    # maybe_evict_sam_under_vm_pressure()
    calls: list[int] = []

    def cb() -> None:
        calls.append(1)

    assert eng.maybe_evict_sam_under_vm_pressure(None, 4, avail_clean_gib=10.0) is False
    assert eng.maybe_evict_sam_under_vm_pressure(cb, 4, avail_clean_gib=16.5) is False
    assert len(calls) == 0
    assert eng.maybe_evict_sam_under_vm_pressure(cb, 4, avail_clean_gib=15.9) is True
    assert len(calls) == 1
    assert eng.maybe_evict_sam_under_vm_pressure(cb, 3, avail_clean_gib=25.9) is True
    assert len(calls) == 2
    assert eng.maybe_evict_sam_under_vm_pressure(cb, 2, avail_clean_gib=33.9) is True
    assert len(calls) == 3
    monkeypatch.setattr(eng, "query_system_free_ram_gib", lambda: None)
    assert eng.maybe_evict_sam_under_vm_pressure(cb, 4) is False


def _load_vm_watchdog_module():
    import importlib.util

    path = REPO_ROOT / "formal" / "silicon" / "vm_watchdog.py"
    spec = importlib.util.spec_from_file_location("vm_watchdog", path)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_np10_rev5_vm_watchdog_contract() -> None:
    import omlx.utils.psutil_compat as psutil_compat

    vm_watchdog = _load_vm_watchdog_module()

    assert vm_watchdog._HOST_INFO64_REV5_COUNT == 104
    assert vm_watchdog._VM_SECLUDED_U64_INDEX == 76
    assert vm_watchdog._VM_PURGEABLE_PAGEABLE_U64_INDEX == 86
    assert psutil_compat._HOST_INFO64_REV5_COUNT == 104

    # Direct behavioral checks on canonical rev5 formula (excludes dirty inactive_internal!)
    clean_bytes = psutil_compat.compute_available_clean_bytes(
        {
            "free": 1000,
            "speculative": 200,
            "external": 500,
            "secluded": 100,
            "purgeable_pageable": 50,
            "inactive_internal": 999999,
        }
    )
    assert clean_bytes == (1000 - 200) + (500 - 100) + 50
    clean_vmstat = psutil_compat.compute_available_clean_bytes(
        {
            "free": 800,
            "speculative": 200,
            "free_excludes_speculative": True,
            "external": 100,
            "secluded": 300,
            "purgeable": 25,
            "inactive_internal": 888888,
        }
    )
    assert clean_vmstat == 800 + 0 + 25

    src_ps = (REPO_ROOT / "omlx" / "utils" / "psutil_compat.py").read_text(encoding="utf-8")
    src_wd = (REPO_ROOT / "formal" / "silicon" / "vm_watchdog.py").read_text(encoding="utf-8")
    assert "inactive_internal" not in src_wd.split("def read_vm_gib_host_statistics64")[1].split("return {")[0]
    assert "compute_available_clean_bytes" in src_ps


def test_np10_query_free_ram_and_enforcer_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import omlx.utils.psutil_compat as psutil_compat

    # 1. Primary available_memory_bytes() path
    monkeypatch.setattr(psutil_compat, "available_memory_bytes", lambda **_: 24 * (1 << 30))
    got = eng.query_system_free_ram_gib()
    assert got is not None and abs(got - 24.0) < 1e-6

    # 2. Fallback to virtual_memory().available when available_memory_bytes() returns None
    monkeypatch.setattr(psutil_compat, "available_memory_bytes", lambda **_: None)
    monkeypatch.setattr(
        psutil_compat,
        "virtual_memory",
        lambda: types.SimpleNamespace(available=18 * (1 << 30)),
    )
    got_vm = eng.query_system_free_ram_gib()
    assert got_vm is not None and abs(got_vm - 18.0) < 1e-6

    # 3. Fallback to psutil module when psutil_compat raises
    def _boom(**_: object) -> int | None:
        raise OSError("probe failed")

    monkeypatch.setattr(psutil_compat, "available_memory_bytes", _boom)
    fake_psutil = types.SimpleNamespace(
        virtual_memory=lambda: types.SimpleNamespace(available=16 * (1 << 30))
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    got_ps = eng.query_system_free_ram_gib()
    assert got_ps is not None and abs(got_ps - 16.0) < 1e-6

    # 4. Fail-closed None when both fail
    fake_bad_psutil = types.SimpleNamespace(virtual_memory=lambda: (_ for _ in ()).throw(OSError("bad")))
    monkeypatch.setitem(sys.modules, "psutil", fake_bad_psutil)
    assert eng.query_system_free_ram_gib() is None


def test_np10_vm_watchdog_reader_and_kv_grow_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import types

    import omlx.utils.psutil_compat as psutil_compat

    vm_watchdog = _load_vm_watchdog_module()

    # 1. Exercise host_statistics64 path unconditionally (cross-platform mock) + parse_vm_stat_text
    #    (Live macOS Mach host_statistics64 smoke test lives in tests/test_np10_apple_cpu.py.)
    class _FakeLibc:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls = 0

        def host_statistics64(self, host: int, flavor: int, buf: Any, count_p: Any) -> int:
            del host, flavor
            self.calls += 1
            cnt = count_p._obj
            if self.mode == "mig_retry" and self.calls == 1:
                cnt.value = 104
                return int(vm_watchdog._MIG_ARRAY_TOO_LARGE)
            if self.mode == "mig_bad_count":
                cnt.value = 9999
                return int(vm_watchdog._MIG_ARRAY_TOO_LARGE)
            if self.mode == "rev2_fallback" and self.calls == 1:
                return 5
            if self.mode == "always_fail":
                return 5
            buf[0] = 1000
            buf[22] = 10
            buf[23] = 200
            buf[32] = 50
            buf[34] = 500
            buf[76] = 100
            buf[86] = 40
            return 0

    orig_libc = vm_watchdog._libc
    orig_host = vm_watchdog._MACH_HOST
    try:
        monkeypatch.setattr(vm_watchdog, "_MACH_HOST", 123)
        monkeypatch.setattr(vm_watchdog, "_libc", _FakeLibc("rev5_ok"))
        snap = vm_watchdog.read_vm_gib_host_statistics64()
        assert snap is not None
        assert snap["host_info64_count"] >= 35
        assert snap["free_gib"] >= 0.0
        assert snap["compressor_gib"] >= 0.0

        # 2. Exercise MIG_ARRAY_TOO_LARGE retry + REV2 fallback + failure paths in vm_watchdog
        monkeypatch.setattr(vm_watchdog, "_libc", _FakeLibc("mig_retry"))
        s_retry = vm_watchdog.read_vm_gib_host_statistics64()
        assert s_retry is not None and s_retry["free_gib"] > 0.0

        monkeypatch.setattr(vm_watchdog, "_libc", _FakeLibc("mig_bad_count"))
        assert vm_watchdog.read_vm_gib_host_statistics64() is None

        monkeypatch.setattr(vm_watchdog, "_libc", _FakeLibc("rev2_fallback"))
        s_rev2 = vm_watchdog.read_vm_gib_host_statistics64()
        assert s_rev2 is not None and s_rev2["free_gib"] > 0.0

        monkeypatch.setattr(vm_watchdog, "_libc", _FakeLibc("always_fail"))
        assert vm_watchdog.read_vm_gib_host_statistics64() is None
        monkeypatch.setattr(
            vm_watchdog.subprocess,
            "check_output",
            lambda *_, **__: "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 500.\n",
        )
        assert vm_watchdog.read_vm_gib()["free_gib"] > 0.0
    finally:
        monkeypatch.setattr(vm_watchdog, "_libc", orig_libc)
        monkeypatch.setattr(vm_watchdog, "_MACH_HOST", orig_host)

    parsed = vm_watchdog.parse_vm_stat_text(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 100.\n"
        "Pages speculative: 20.\n"
        "Pages wired down: 50.\n"
        "File-backed pages: 200.\n"
        "Pages purgeable: 10.\n"
        "Pages occupied by compressor: 30.\n"
        "Pageouts: 0.\n"
        "Swapouts: 0.\n"
    )
    assert parsed["free_gib"] > 0.0
    assert parsed["pageouts"] == 0.0
    assert parsed["swapouts"] == 0.0

    # 3. Exercise check_vm_thresholds swapouts/compressor/free/filebacked branches
    base = {"filebacked_gib": 1.0, "compressor_gib": 1.0, "free_gib": 40.0, "swapouts": 0.0}
    assert vm_watchdog.check_vm_thresholds(base, {**base, "swapouts": 1.0}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) is not None
    assert vm_watchdog.check_vm_thresholds(base, {**base, "compressor_gib": 4.0}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) is not None
    assert vm_watchdog.check_vm_thresholds(base, {**base, "compressor_gib": 17.0}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=20.0) is not None
    assert vm_watchdog.check_vm_thresholds(base, {**base, "free_gib": 10.0}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) is not None
    assert vm_watchdog.check_vm_thresholds(base, {**base, "filebacked_gib": 10.0}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) is not None
    assert vm_watchdog.check_vm_thresholds(base, {**base, "free_gib": float("nan")}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) == "non-finite VM telemetry (fail-closed)"
    assert vm_watchdog.check_vm_thresholds(base, {**base, "compressor_gib": float("inf")}, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) == "non-finite VM telemetry (fail-closed)"
    assert vm_watchdog.check_vm_thresholds(base, base, max_filebacked_growth_gib=8.0, min_free_gib=14.0, max_compressor_gib=2.0) is None

    # 4. Exercise psutil_compat _sysctlbyname_u64, query_iogpu_wired_limit_bytes,
    #    get_total_memory, available_memory_bytes, and virtual_memory branches
    class _FakeSysctlLibc:
        def __init__(self, rc: int, size: int, val: int, raise_err: bool = False) -> None:
            self.rc = rc
            self.size = size
            self.val = val
            self.raise_err = raise_err

        def sysctlbyname(self, name: bytes, out_p: Any, sz_p: Any, new_p: Any, new_sz: Any) -> int:
            del name, new_p, new_sz
            if self.raise_err:
                raise OSError("sysctl boom")
            out_p._obj.value = self.val
            sz_p._obj.value = self.size
            return self.rc

    orig_platform = psutil_compat.sys.platform
    orig_ps_libc = psutil_compat._libc
    orig_cached_tot = psutil_compat._cached_total_memory
    try:
        monkeypatch.setattr(psutil_compat, "_libc", None)
        assert psutil_compat._sysctlbyname_u64("hw.memsize") is None
        monkeypatch.setattr(psutil_compat, "_libc", _FakeSysctlLibc(0, 4, 0x10002000))
        assert psutil_compat._sysctlbyname_u64("iogpu.wired_limit_mb") == 0x10002000
        monkeypatch.setattr(psutil_compat, "_libc", _FakeSysctlLibc(0, 8, 512 << 30))
        assert psutil_compat._sysctlbyname_u64("hw.memsize") == (512 << 30)
        monkeypatch.setattr(psutil_compat, "_libc", _FakeSysctlLibc(1, 8, 0))
        assert psutil_compat._sysctlbyname_u64("hw.memsize") is None
        monkeypatch.setattr(psutil_compat, "_libc", _FakeSysctlLibc(0, 8, 0, raise_err=True))
        assert psutil_compat._sysctlbyname_u64("hw.memsize") is None

        monkeypatch.setattr(psutil_compat.sys, "platform", "darwin")
        monkeypatch.setattr(psutil_compat, "_sysctlbyname_u64", lambda n: 498073 if "wired" in n else (512 << 30))
        assert psutil_compat.query_iogpu_wired_limit_bytes() == 498073 * (1 << 20)
        monkeypatch.setattr(psutil_compat, "_cached_total_memory", None)
        assert psutil_compat.get_total_memory() == (512 << 30)
        monkeypatch.setattr(psutil_compat, "_sysctlbyname_u64", lambda _: None)
        assert psutil_compat.query_iogpu_wired_limit_bytes(fallback_bytes=1234) == 1234
        # Non-macOS fallback path (Linux runners have no iogpu.wired_limit_mb sysctl)
        monkeypatch.setattr(psutil_compat.sys, "platform", "linux")
        assert psutil_compat.query_iogpu_wired_limit_bytes() == 480 * (1 << 30)
        assert psutil_compat.query_iogpu_wired_limit_bytes(fallback_bytes=1234) == 1234
    finally:
        monkeypatch.setattr(psutil_compat.sys, "platform", orig_platform)
        monkeypatch.setattr(psutil_compat, "_libc", orig_ps_libc)
        monkeypatch.setattr(psutil_compat, "_cached_total_memory", orig_cached_tot)

    # available_memory_bytes / virtual_memory darwin branches
    monkeypatch.setattr(psutil_compat.sys, "platform", "darwin")
    try:
        monkeypatch.setattr(
            psutil_compat,
            "get_macos_vm_stats",
            lambda: {"available_clean": 42, "total": 100, "free": 10, "active": 20, "inactive": 30, "wired": 10, "external": 5, "secluded": 0, "speculative": 0, "purgeable": 0, "purgeable_pageable": 0, "compressed": 0},
        )
        assert psutil_compat.available_memory_bytes() == 42
        monkeypatch.setattr(psutil_compat, "get_macos_vm_stats", lambda: None)
        monkeypatch.setattr(psutil_compat, "_virtual_memory_from_vm_stat_cached", lambda: types.SimpleNamespace(available=99))
        assert psutil_compat.available_memory_bytes(allow_slow_fallback=True) == 99
        assert psutil_compat.available_memory_bytes(allow_slow_fallback=False) is None
        assert psutil_compat.virtual_memory(allow_slow_fallback=True).available == 99
        with pytest.raises(RuntimeError):
            psutil_compat.virtual_memory(allow_slow_fallback=False)
    finally:
        monkeypatch.setattr(psutil_compat.sys, "platform", orig_platform)
    _ = ctypes.c_uint32(0)

    # 5. Exercise grow_kv_slab_if_needed SAM eviction branch without GPU initialization
    evicted: list[int] = []
    dummy: Any = object.__new__(eng.DeepSeekV41Metal41Engine)
    dummy._integrated = types.SimpleNamespace(is_ready=lambda: True)
    dummy._kv_slab_cache = None
    dummy._sam_evict_cb = lambda: evicted.append(1)
    dummy.reservation_fcfs_stats = lambda: {"active_kv_slabs": 3, "max_kv_slabs": 5, "free_kv_pages": 10}
    dummy.residency_summary = lambda: {
        "active_kv_slabs": 3,
        "max_kv_slabs": 5,
        "n_kv_pages_cap": 393216,
        "recommended_max_working_set_bytes": 486 << 30,
        "current_allocated_bytes": 460 << 30,
    }
    res = eng.DeepSeekV41Metal41Engine.grow_kv_slab_if_needed(dummy, available_free_ram_gib=18.0)
    assert res["blocked_by_vm_watchdog"] is True
    assert res["reason"] == "vm_watchdog_floor"
    assert len(evicted) == 1

    # Also exercise auto-refresh path when available_free_ram_gib is None
    monkeypatch.setattr(eng, "query_system_free_ram_gib", lambda: 18.0)
    res2 = eng.DeepSeekV41Metal41Engine.grow_kv_slab_if_needed(dummy)
    assert res2["blocked_by_vm_watchdog"] is True
    assert len(evicted) == 2


def test_np10_p3_zero_hardcoded_119u_up6_audit() -> None:
    """UP-6 v2/v3 P0 check: ZERO hardcoded kP3B2ScaleBase (119u) sites may remain
    anywhere in p3_moe_c4_b2_nax.metal; ALL 13 scale sites and ALL 11 apply_b2_delta
    calls MUST use runtime c4_base_w13 / c4_base_w2 (so L39.W2=120u never drops to 119u)."""
    p3 = (SHADERS / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    lines = p3.splitlines()

    hardcoded = [
        f"{idx}: {line}"
        for idx, line in enumerate(lines, 1)
        if "kP3B2ScaleBase" in line and not line.lstrip().startswith("//")
    ]
    assert not hardcoded, f"Hardcoded kP3B2ScaleBase left in p3: {hardcoded}"

    # Verify apply_b2_delta takes explicit runtime uint b2_base and every call passes c4_base_w13/w2
    assert "static inline float apply_b2_delta(float acc, float d_raw, uchar sc_true, uint b2_base)" in p3
    call_count = 0
    for idx, line in enumerate(lines, 1):
        if "apply_b2_delta(" not in line or idx == 102 or line.lstrip().startswith("//"):
            continue
        call_count += 1
        assert "c4_base_w13)" in line or "c4_base_w2)" in line, (
            f"apply_b2_delta missing runtime c4_base_w13/w2 at p3:{idx}: {line}"
        )
    assert call_count == 11, f"Expected 11 apply_b2_delta call sites, got {call_count}"

    # Verify MODE == 2 uses runtime c4_base_w13 / c4_base_w2
    assert "const uint sc_base = (MODE == 2) ? c4_base_w13 : uint(kP3B1ScaleBase);" in p3
    assert "const uint sc_base = (MODE == 2) ? c4_base_w2 : uint(kP3B1ScaleBase);" in p3
    assert "scale_fp4_dot_safe<false>" in p3 or "MODE == 2" in p3

    # Verify moe_dispatch.mm bench helper never hardcodes kC4ExpBaseDefault (113u) for B2 modes
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "lw.c4_exp_base      = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;" in moe_mm
    assert "lw.c4_exp_base_w2   = lw.c4_exp_base;" in moe_mm


def test_np10_p7_tans2s_huff8_fp6_and_residency_source_invariants() -> None:
    p7 = (SHADERS / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    for kname in (
        "p7_engram_gather_tans12_2s_single",
        "p7_engram_gather_tans12_2s_multislab",
        "p7_engram_gather_tans12_2s_par_single",
        "p7_engram_gather_tans12_2s_par_multislab",
        "p7_embed_gather_huff8_u8len",
        "p7_engram_gather_fp6_e2m3_nz_single",
        "p7_engram_gather_fp6_e2m3_nz_multislab",
    ):
        assert f"kernel void {kname}(" in p7, f"Missing p7 kernel: {kname}"
    assert "simd_prefix_exclusive_sum(my_len)" in p7
    assert "0x7FFFFFFFFFFFFFFFul" in p7

    # mlx#4603 guard: ZERO bfloat += across modified shaders
    for name in (
        "p1_barriers_common.metal",
        "p2_decode_attn_bk64.metal",
        "p3_moe_c4_b2_nax.metal",
        "p7_head_embed_engram.metal",
        "p8_mhc_gate_w0p3v2.metal",
    ):
        txt = (SHADERS / name).read_text(encoding="utf-8")
        assert not re.search(r"\bbfloat\d*\s+\w+\s*\+=", txt), f"bfloat += hit in {name}"

    # Residency order: addResidencySet BEFORE requestResidency in both arena & p7 dispatch
    arena_mm = (NATIVE_ROOT / "runtime" / "residency_arena.mm").read_text(encoding="utf-8")
    p7_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text(encoding="utf-8")
    assert "addResidencySet:rs" in arena_mm and "requestResidency" in arena_mm
    assert arena_mm.index("addResidencySet:rs") < arena_mm.index("[rs requestResidency]", arena_mm.index("addResidencySet:rs"))
    assert p7_mm.index("addResidencySet:rset") < p7_mm.index("[rset requestResidency]", p7_mm.index("addResidencySet:rset"))
    assert "set_mirror_queue" in arena_mm
    assert "mutate_set_under_lock" in arena_mm
    assert "register_state_pool_in_set22" in arena_mm
    assert "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);" in arena_mm

    # Runtime max_slots default=32, DSpark mutator, StatePool prefix dedup, q_eng side queue
    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8")
    assert "sp->max_batch = 32u;" in sd_mm
    sp_mm = (NATIVE_ROOT / "statepool" / "state_pool.mm").read_text(encoding="utf-8")
    assert "resize_max_slots_with_external_residency" in sp_mm
    assert "dedup_shared_prefix_pages_256" in sp_mm
    dsp_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8")
    assert "set_residency_mutator_callback" in dsp_mm
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "eng_queue4" in exec_mm or "set_mirror_queue" in (NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8")
    assert "signalEvent:" in exec_mm and "waitForEvent:" in exec_mm
    assert "kDeferredL14Only" in exec_mm or "defer_engram_l14" in exec_mm
    assert "allow_lossy_fp6_gate" in exec_mm


def test_np10_audit_rules_r22_to_r26_negative_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise all negative/failure branches of formal/audit_real_code.py R22..R26."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    arc: Any = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, arc)
    spec.loader.exec_module(arc)

    def _put(rel: str, text: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    # R22 failures (missing 2c case, hardcoded kP3B2ScaleBase, wrong apply_b2_delta sig)
    _put("omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.cpp", "// empty\n")
    _put("omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal", "uint x = kP3B2ScaleBase;\n")
    assert len(arc.check_r22_np10_moe2c_no_119u_hardcode(tmp_path)) == 3

    # R23 failures (missing dirty-skip, wrong residency order, wrong num_sets)
    _put("omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm", "[rs requestResidency]; addResidencySet:rs;\n")
    assert len(arc.check_r23_np10_residency24_dirtyskip(tmp_path)) == 3

    # R24 failures (missing mutator, wrong max_batch, missing max_slots in p1/p8)
    _put("omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm", "// empty\n")
    _put("omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm", "sp->max_batch = 256u;\n")
    _put("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", "// empty\n")
    _put("omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal", "// empty\n")
    assert len(arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path)) == 4

    # R25 failures (wrong MinDirect, missing q_eng enum, missing wide_hdr/simd_prefix, missing fp6 gate)
    _put("omlx/native/deepseek_v41_metal41/codecs/np10_engram_codecs.h", "// empty\n")
    _put("omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal", "// empty\n")
    _put("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm", "// empty\n")
    assert len(arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(tmp_path)) == 4

    # R26 failures (missing rev5 constants + inactive_internal leak)
    _put(
        "formal/silicon/vm_watchdog.py",
        "def read_vm_gib_host_statistics64():\n    x = inactive_internal\n    return {}\n",
    )
    _put("omlx/utils/psutil_compat.py", "# missing\n")
    assert len(arc.check_r26_np10_rev5_vm_no_dirty_anon(tmp_path)) == 7

    # Empty tmp_path covers the not-exists branches cleanly
    empty = tmp_path / "empty"
    empty.mkdir()
    assert arc.check_r22_np10_moe2c_no_119u_hardcode(empty) == []
    assert arc.check_r23_np10_residency24_dirtyskip(empty) == []
    assert arc.check_r24_np10_dspark_setmu12_maxslots(empty) == []
    assert arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(empty) == []
    assert arc.check_r26_np10_rev5_vm_no_dirty_anon(empty) == []


def test_np10_cpp_api_and_metal_kernel_parity_contract() -> None:
    """Gate 1b pure-CPU contract verification covering ALL touched NP-10 public C++/ObjC++
    symbols and ALL modified Metal 4.1 kernels across p1, p2, p3, p7, and p8."""
    cpp_symbol_map: dict[str, tuple[str, ...]] = {
        "codecs/head_embed_engram_dispatch.mm": (
            "encode_p7_engram_gather_tans12_2s_multislab_mtl4",
            "encode_p7_embed_gather_huff8_mtl4",
            "encode_p7_engram_gather_fp6_nz_multislab_mtl4",
        ),
        "codecs/np10_engram_codecs.cpp": (
            "build_tans12_model_from_rows",
            "pack_tans12_2s_bf16_rows",
            "pack_tans12_2s_rows",
            "unpack_tans12_2s_row_bf16",
            "verify_tans12_2s_exact",
            "tans12_2s_footprint_bytes",
            "pack_huff8_embed_rows",
            "unpack_huff8_embed_row_bf16",
            "verify_huff8_embed_exact",
            "huff8_embed_footprint_bytes",
            "pack_fp6_e2m3_nz_rows",
            "unpack_fp6_e2m3_nz_row_bf16",
            "fp6_e2m3_nz_footprint_bytes",
        ),
        "codecs/np10_engram_codecs.h": (
            "select_np10_engram_dispatch_path",
            "np10_engram_codec_is_lossless",
        ),
        "dspark/dspark_q4_dispatch.mm": ("resize_max_slots",),
        "moe/moe_c4_b2_pack.cpp": (
            "resolve_moe_portfolio_layer_modes",
            "pack_w2_regbm_m2",
            "unpack_w13_regbm_m2",
            "unpack_w2_regbm_m2",
        ),
        "moe/moe_c4_b2_pack.h": (
            "w13_b1_packed_bytes",
            "w2_b1_packed_bytes",
        ),
        "moe/moe_dispatch.mm": (
            "encode_b1",
            "encode_b1_routed_fused_add",
            "encode_b1_w13_only",
            "encode_b1_w2_160tg_6sg_fused_add",
            "encode_w13_fp32_verify",
        ),
        "runtime/residency_arena.mm": (
            "make_canonical_v3_plan",
            "reserve_external_set_slot",
            "detach_buffers_from_set_safe",
        ),
        "runtime/v41_integrated_model_exec.mm": (
            "set_moe_scale_portfolio",
            "set_engram_codec",
            "runtime_max_slots",
            "resize_max_slots",
            "safe_detach_sz7_shadow",
            "load_huff8_embed_tokens",
            "load_host_engram_tans12_2s",
            "load_host_engram_fp6_nz",
            "profile_b1_stages",
        ),
        "statepool/decode_attn_dispatch.mm": ("run_decode_win_ring_write_sync",),
        "statepool/state_pool.h": ("page_table_offset", "win_ring_byte_offset"),
        "statepool/state_pool.mm": ("resize_max_slots", "is_slot_active"),
    }
    for rel, syms in cpp_symbol_map.items():
        text = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
        for sym in syms:
            assert sym in text, f"Missing public symbol {sym} in {rel}"

    # Verify all modified Metal 4.1 kernels exist with runtime max_slots / c4_base parity
    metal_kernel_map: dict[str, tuple[str, ...]] = {
        "p1_barriers_common.metal": (
            "v41_p1_prefill_append_pages",
            "v41_p1_prefill_gather_seq_kv",
            "v41_p1_tree_compress_r2",
            "v41_p1_verify_merge_staged_idx",
        ),
        "p2_decode_attn_bk64.metal": (
            "v41_p2_reg_alu_sk",
            "v41_p2_reg_alu_b1_sk1_8sg",
            "v41_p2_reg_alu_b1_sk4_fused",
            "v41_p2_bk16_hg4_swa",
            "v41_p2_bk128_vec_sk1",
            "v41_p2_a1_bk64_8sg_sk1",
            "v41_p2_decode_write_win_ring",
            "v41_p2_prefill_write_win_ring_guarded",
            "v41_p2_append_page_row",
            "rt2_remap_topk_to_union",
            "rt2_fused_paged_dedup_unpack_bf16",
        ),
        "p3_moe_c4_b2_nax.metal": (
            "p3_b1_w13_b2m2",
            "p3_b1_w13_b1m2",
            "p3_b1_w2_b2m2_12sg",
            "p3_b1_w2_b1m2_12sg",
            "p3_b1_w2_b2m2_6sg_160tg",
            "p3_b1_w2_b1m2_6sg_160tg",
            "p3_w13_mr4_b2m2",
            "p3_w13_mr4_b1m2",
            "p3_w13_mr4_b2m2_fp32",
            "p3_w13_mr4_b1m2_fp32",
            "p3_w2_mr4_b2m2",
            "p3_w2_mr4_b1m2",
            "p3_w2_mr4_b2m2_fp32",
            "p3_w2_mr4_b1m2_fp32",
        ),
        "p7_head_embed_engram.metal": (
            "p7_engram_ngram_hash_decode",
            "p7_engram_ngram_hash_prefill",
            "p7_engram_ngram_hash_verify_tree",
            "p7_engram_hist_commit_prefill",
        ),
        "p8_mhc_gate_w0p3v2.metal": (
            "p8_multiseq_update_engram_hist",
            "p8_multiseq_compressor_r2",
            "p8_multiseq_swa128_winring",
            "p8_multiseq_write_winring",
        ),
    }
    for shader, kernels in metal_kernel_map.items():
        text = (SHADERS / shader).read_text(encoding="utf-8")
        for k in kernels:
            assert f"kernel void {k}(" in text, f"Missing kernel {k} in {shader}"
        if shader == "p3_moe_c4_b2_nax.metal":
            assert "kP3B2ScaleBase" not in "\n".join(
                ln for ln in text.splitlines() if not ln.lstrip().startswith("//")
            )
            assert "c4_base_w13" in text and "c4_base_w2" in text
        else:
            assert "max_slots" in text or "max_batch" in text


def test_np10_native_symbol_contracts() -> None:
    """Verify exact behavioral contracts for all 5 remaining NP-10 native symbols."""
    # 1. decode_attn_dispatch.mm: run_prefill_win_ring_guarded_sync wires live max_batch & guards.
    dad_mm = (NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm").read_text(encoding="utf-8")
    pws_sig = "bool DecodeAttnDispatcher::run_prefill_win_ring_guarded_sync("
    assert pws_sig in dad_mm
    pws_body = dad_mm.split(pws_sig, 1)[1].split("\n}\n", 1)[0]
    assert "meta.total_tokens > kMaxPrefillChunk || layer_idx >= kNumLayers" in pws_body
    assert "args.win_ring     = impl_->pool->abi().win_ring_ptr;" in pws_body
    assert "args.max_batch    = impl_->pool->abi().max_batch;" in pws_body

    # 2. np10_engram_codecs.cpp: build_tans12_model_from_bf16 masks sign bit (0x7FFF) into mag hist.
    codecs_cpp = (NATIVE_ROOT / "codecs" / "np10_engram_codecs.cpp").read_text(encoding="utf-8")
    tans_sig = "Tans12Model build_tans12_model_from_bf16("
    assert tans_sig in codecs_cpp
    tans_body = codecs_cpp.split(tans_sig, 1)[1].split("\n}\n", 1)[0]
    assert "size_t(num_rows) * 256u" in tans_body
    assert "rows_bf16[i] & 0x7FFFu" in tans_body
    assert "return build_tans12_from_mag_hist(hist, max_direct_mags);" in tans_body

    # 3. moe_c4_b2_pack.cpp: pack_w13_regbm_m2 & unpack_w13_regbm_m2 pair symmetrically (is_w2=false).
    moe_cpp = (NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp").read_text(encoding="utf-8")
    pw13_sig = "uint64_t pack_w13_regbm_m2("
    uw13_sig = "void unpack_w13_regbm_m2("
    assert pw13_sig in moe_cpp and uw13_sig in moe_cpp
    pw13_body = moe_cpp.split(pw13_sig, 1)[1].split("\n}\n", 1)[0]
    uw13_body = moe_cpp.split(uw13_sig, 1)[1].split("\n}\n", 1)[0]
    assert "pack_regbm_m2_common(\n        false, num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8," in pw13_body
    assert "unpack_regbm_m2_common(\n        false, num_experts, in_tiles, in_m2_blob," in uw13_body

    # 4. residency_arena.mm: transition_to_hybrid_ssd_locked un-maps Engram before growing KV + rollback.
    ra_mm = (NATIVE_ROOT / "runtime" / "residency_arena.mm").read_text(encoding="utf-8")
    hyb_sig = "bool ResidencyArena::Impl::transition_to_hybrid_ssd_locked("
    assert hyb_sig in ra_mm
    hyb_body = ra_mm.split(hyb_sig, 1)[1].split("\nbool ResidencyArena::", 1)[0]
    detach_pos = hyb_body.index("kEngramPinnedSetId + 1u")
    cap_pos = hyb_body.index("active_after_detach + extra_kv_slab_bytes.size() > kMaxResidencySets")
    alloc_pos = hyb_body.index("[device newBufferWithLength:")
    assert detach_pos < cap_pos < alloc_pos
    assert "rollback_to_full_ram_locked();" in hyb_body
    assert "plan.unmap_before_grow_state = 2u;" in hyb_body

    # 5. residency_arena.mm: transition_to_full_ram_locked checks all 7 Engram sets + drain + rollback.
    ram_sig = "bool ResidencyArena::Impl::transition_to_full_ram_locked("
    assert ram_sig in ra_mm
    ram_body = ra_mm.split(ram_sig, 1)[1].split("\nbool ResidencyArena::", 1)[0]
    assert "for (uint32_t id = kEngramSetStart; id < kEngramSetStart + kEngramSetCount; ++id)" in ram_body
    assert "(active_sets_on_queue - hybrid_attached) + engram_to_attach > kMaxResidencySets" in ram_body
    assert "drain_in_flight_gpu_unlocked(error_out)" in ram_body
    assert "rollback_to_hybrid_locked" in ram_body
    assert ram_body.index("kHybridKvSetStart + i") < ram_body.index("newly_attached_engram_ids")


def test_np10_audit_real_code_r22_to_r26_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise pass and fail branches of NP-10 audit rules R22..R26 cleanly on tmp_path."""
    spec = importlib.util.spec_from_file_location("audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    arc: Any = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, arc)
    spec.loader.exec_module(arc)

    assert arc.check_r22_np10_moe2c_no_119u_hardcode(REPO_ROOT) == []
    assert arc.check_r23_np10_residency24_dirtyskip(REPO_ROOT) == []
    assert arc.check_r24_np10_dspark_setmu12_maxslots(REPO_ROOT) == []
    assert arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(REPO_ROOT) == []
    assert arc.check_r26_np10_rev5_vm_no_dirty_anon(REPO_ROOT) == []

    def _put(rel: str, text: str) -> None:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")

    pack_rel = "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.cpp"
    p3_rel = "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal"
    arena_rel = "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm"
    dsp_rel = "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    sd_rel = "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm"
    p1_rel = "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
    p8_rel = "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"
    hdr_rel = "omlx/native/deepseek_v41_metal41/codecs/np10_engram_codecs.h"
    p7_rel = "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    exec_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    wd_rel = "formal/silicon/vm_watchdog.py"
    ps_rel = "omlx/utils/psutil_compat.py"

    # R22: missing files -> empty, missing case, wrong case body, hardcoded 119u, missing sig, valid
    assert arc.check_r22_np10_moe2c_no_119u_hardcode(tmp_path) == []
    _put(pack_rel, "switch (p) { default: break; }\n")
    _put(p3_rel, "// kP3B2ScaleBase comment ok\nconst uint x = kP3B2ScaleBase;\n")
    f22 = arc.check_r22_np10_moe2c_no_119u_hardcode(tmp_path)
    assert len(f22) == 3
    _put(pack_rel, "case kMoePortfolio2cDefault: sel.w2_base = 0u; break;\n")
    _put(p3_rel, "static inline float apply_b2_delta(float acc, float d_raw, uchar sc_true, uint b2_base) {}\n")
    f22b = arc.check_r22_np10_moe2c_no_119u_hardcode(tmp_path)
    assert len(f22b) == 1
    _put(pack_rel, "case kMoePortfolio2cDefault: sel.w2_base = kL39W2B2Base; break;\n")
    assert arc.check_r22_np10_moe2c_no_119u_hardcode(tmp_path) == []

    # R23: missing file, missing guards, no pair site, inverted same-line, missing next_win, valid
    assert arc.check_r23_np10_residency24_dirtyskip(tmp_path) == []
    _put(arena_rel, "void f() {}\n")
    assert len(arc.check_r23_np10_residency24_dirtyskip(tmp_path)) == 3
    _put(
        arena_rel,
        "if (prev20_bufs == kv_g0 && prev21_bufs == kv_g1 && prev22_bufs == set22_bufs) {}\n"
        "[rs requestResidency]; [q addResidencySet:rs];\n"
        "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);\n",
    )
    assert len(arc.check_r23_np10_residency24_dirtyskip(tmp_path)) == 1
    _put(
        arena_rel,
        "if (prev20_bufs == kv_g0 && prev21_bufs == kv_g1 && prev22_bufs == set22_bufs) {}\n"
        "[q addResidencySet:rs];\n"
        "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);\n",
    )
    assert len(arc.check_r23_np10_residency24_dirtyskip(tmp_path)) == 1
    _put(
        arena_rel,
        "if (prev20_bufs == kv_g0 && prev21_bufs == kv_g1 && prev22_bufs == set22_bufs) {}\n"
        "[rs requestResidency];\n"
        "[q addResidencySet:rs];\n"
        "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);\n",
    )
    assert len(arc.check_r23_np10_residency24_dirtyskip(tmp_path)) == 1
    _put(
        arena_rel,
        "if (prev20_bufs == kv_g0 && prev21_bufs == kv_g1 && prev22_bufs == set22_bufs) {}\n"
        "[q addResidencySet:rs]; [rs requestResidency];\n"
        "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);\n",
    )
    assert arc.check_r23_np10_residency24_dirtyskip(tmp_path) == []
    _put(
        arena_rel,
        "if (prev20_bufs == kv_g0 && prev21_bufs == kv_g1 && prev22_bufs == set22_bufs) {}\n"
        "[q addResidencySet:rs];\n"
        "[rs requestResidency];\n"
        "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);\n",
    )
    assert arc.check_r23_np10_residency24_dirtyskip(tmp_path) == []

    # R24: missing files, all 4 failures, valid
    assert arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path) == []
    _put(dsp_rel, "void a() {}\n")
    _put(sd_rel, "void b() {}\n")
    _put(p1_rel, "void c() {}\n")
    _put(p8_rel, "void d() {}\n")
    assert len(arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path)) == 4
    _put(
        dsp_rel,
        "set_residency_mutator_callback\n"
        "bool attach_locked() {\n"
        "    if (bytes > kMaxSetBytes || total_bytes > kMaxSetBytes - bytes) return false;\n"
        "    if (!owns_rset && ext_residency_mutator) {\n"
        "        return true;\n"
        "        }\n"
        "    }\n"
        "    void other() {}\n"
        "bool DsparkQ4Dispatcher::resize_max_slots() {\n"
        "    std::lock_guard<std::mutex> resize_lk(impl_->resize_mu);\n"
        "    if (!impl_->ctx_ring_buf || !impl_->ctx_pos_buf || !impl_->philox_seeds_buf) return false;\n"
        "    const uint64_t nb = uint64_t(nRing.length) + uint64_t(nPos.length) + uint64_t(nSeed.length);\n"
        "    if (!impl_->owns_rset && impl_->ext_residency_mutator) return true;\n"
        "}\n",
    )
    _put(sd_rel, "sp->max_batch = 32u;\n")
    _put(p1_rel, "a.max_slots\n")
    _put(p8_rel, "P.max_slots\n")
    assert arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path) == []
    # Fail closed if attach_locked commits residency_set directly inside !owns_rset or resize drops resize_mu
    _put(
        dsp_rel,
        "set_residency_mutator_callback\n"
        "bool attach_locked() {\n"
        "    if (!owns_rset && ext_residency_mutator) { [residency_set commit]; return true;\n        }\n"
        "    void other() {}\n"
        "bool DsparkQ4Dispatcher::resize_max_slots() {\n"
        "    return true;\n"
        "}\n",
    )
    assert len(arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path)) == 2

    # R25: missing files, all 4 failures, whitespace-tolerant kTans12MinDirect, setter/dispatch gate
    assert arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(tmp_path) == []
    _put(hdr_rel, "enum E {};\n")
    _put(p7_rel, "kernel void k() {}\n")
    _put(exec_rel, "void e() {}\n")
    assert len(arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(tmp_path)) == 4
    _put(hdr_rel, "kTans12MinDirect = 150u;\nkQEngOverlapSideQueue\nkInlineSerialOnQ4\n")
    _put(p7_rel, "simd_prefix_exclusive_sum(my_len)\n0x7FFFFFFFFFFFFFFFul\n")
    _put(
        exec_rel,
        "void IntegratedForwardEngine::set_engram_codec() {\n"
        "    if (c >= kFp6E2m3Nz03125 && !allow_lossy_fp6_gate) return;\n"
        "}\n"
        "const uint32_t eng_codec_eff = topo.engram_allow_lossy_fp6_gate ? kFp6E2m3Nz03125 : 0u;\n",
    )
    assert arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(tmp_path) == []
    _put(exec_rel, "void IntegratedForwardEngine::set_engram_codec() {\n    return;\n}\n")
    assert len(arc.check_r25_np10_engram_tans2s_huff8_fp6_gate(tmp_path)) == 1

    # R26: missing files, missing constants, missing def, dirty inactive_internal, valid
    assert arc.check_r26_np10_rev5_vm_no_dirty_anon(tmp_path) == []
    _put(wd_rel, "x = 1\n")
    _put(ps_rel, "y = 2\n")
    assert len(arc.check_r26_np10_rev5_vm_no_dirty_anon(tmp_path)) == 7
    rev5_consts = (
        "_HOST_INFO64_REV5_COUNT = 104\n"
        "_VM_SECLUDED_U64_INDEX = 76\n"
        "_VM_PURGEABLE_PAGEABLE_U64_INDEX = 86\n"
    )
    _put(ps_rel, rev5_consts)
    _put(wd_rel, rev5_consts + "def read_vm_gib_host_statistics64():\n    return inactive_internal\n")
    assert len(arc.check_r26_np10_rev5_vm_no_dirty_anon(tmp_path)) == 1
    _put(wd_rel, rev5_consts + "def read_vm_gib_host_statistics64():\n    return None\n")
    assert arc.check_r26_np10_rev5_vm_no_dirty_anon(tmp_path) == []


def test_np10_psutil_compat_rev5_decoder_all_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _read_u64_le and every rev5/rev2/MIG/error branch of get_macos_vm_stats on Linux & macOS."""
    import omlx.utils.psutil_compat as psutil_compat

    assert psutil_compat._read_u64_le([0x12345678, 0x00000002], 0) == ((2 << 32) | 0x12345678)

    class _FakeHostLibc:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls = 0

        def host_statistics64(self, host: int, flavor: int, buf: Any, count_p: Any) -> int:
            del host, flavor
            self.calls += 1
            cnt = count_p._obj
            if self.mode == "raise":
                raise OSError("host_statistics64 boom")
            if self.mode == "mig_retry" and self.calls == 1:
                cnt.value = 104
                return int(psutil_compat._MIG_ARRAY_TOO_LARGE)
            if self.mode == "mig_too_small":
                cnt.value = 2
                return int(psutil_compat._MIG_ARRAY_TOO_LARGE)
            if self.mode == "mig_too_large":
                cnt.value = 9999
                return int(psutil_compat._MIG_ARRAY_TOO_LARGE)
            if self.mode == "rev2_fallback" and self.calls == 1:
                return 5
            if self.mode == "always_fail":
                return 5
            if self.mode == "short_count":
                cnt.value = 2
                return 0
            if self.mode == "minimal_rev2":
                cnt.value = 35
            buf[0] = 1000
            buf[1] = 200
            buf[2] = 300
            buf[3] = 400
            buf[10] = 7
            buf[11] = 0
            buf[22] = 20
            buf[23] = 100
            buf[30] = 3
            buf[31] = 0
            buf[32] = 50
            buf[34] = 500
            if cnt.value > 35:
                buf[35] = 600
                buf[76] = 40
                buf[78] = 111
                buf[80] = 222
                buf[82] = 333
                buf[84] = 444
                buf[86] = 15
                buf[88] = 5
            return 0

    orig_libc = psutil_compat._libc
    orig_host = psutil_compat._MACH_HOST
    orig_ps = psutil_compat._VM_PAGE_SIZE
    try:
        monkeypatch.setattr(psutil_compat, "_libc", None)
        assert psutil_compat.get_macos_vm_stats() is None

        monkeypatch.setattr(psutil_compat, "_MACH_HOST", 123)
        monkeypatch.setattr(psutil_compat, "_VM_PAGE_SIZE", 16384)

        monkeypatch.setattr(psutil_compat, "_libc", _FakeHostLibc("full_rev5"))
        full = psutil_compat.get_macos_vm_stats()
        assert full is not None
        assert full["host_info64_count"] == 104
        assert full["pageouts"] == 7
        assert full["swapouts"] == 3
        assert full["secluded"] == 40 * 16384
        assert full["active_internal"] == 111 * 16384
        assert full["inactive_internal"] == 222 * 16384
        assert full["active_external"] == 333 * 16384
        assert full["inactive_external"] == 444 * 16384
        assert full["purgeable_pageable"] == 15 * 16384
        assert full["purgeable_wired"] == 5 * 16384
        assert full["internal"] == 600 * 16384
        assert full["available_clean"] == ((1000 - 100) + (500 - 40) + 15) * 16384

        monkeypatch.setattr(psutil_compat, "_libc", _FakeHostLibc("minimal_rev2"))
        mini = psutil_compat.get_macos_vm_stats()
        assert mini is not None
        assert "secluded" not in mini
        assert "internal" not in mini
        assert mini["available_clean"] == ((1000 - 100) + 500 + 20) * 16384

        monkeypatch.setattr(psutil_compat, "_libc", _FakeHostLibc("mig_retry"))
        retried = psutil_compat.get_macos_vm_stats()
        assert retried is not None and retried["available_clean"] > 0

        for bad_mode in ("mig_too_small", "mig_too_large", "always_fail", "short_count", "raise"):
            monkeypatch.setattr(psutil_compat, "_libc", _FakeHostLibc(bad_mode))
            assert psutil_compat.get_macos_vm_stats() is None

        monkeypatch.setattr(psutil_compat, "_libc", _FakeHostLibc("rev2_fallback"))
        rev2 = psutil_compat.get_macos_vm_stats()
        assert rev2 is not None and rev2["available_clean"] > 0
    finally:
        monkeypatch.setattr(psutil_compat, "_libc", orig_libc)
        monkeypatch.setattr(psutil_compat, "_MACH_HOST", orig_host)
        monkeypatch.setattr(psutil_compat, "_VM_PAGE_SIZE", orig_ps)


def test_np10_vm_watchdog_darwin_init_and_fallback_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover Darwin ctypes init block, exception return, and read_vm_gib fast/fallback paths."""
    wd_path = REPO_ROOT / "formal" / "silicon" / "vm_watchdog.py"

    def _load_isolated(tag: str) -> Any:
        spec = importlib.util.spec_from_file_location(f"_np10_wd_{tag}", wd_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    class _HostFn:
        restype: Any = None

        def __call__(self) -> int:
            return 77

    class _FakeMachLibc:
        def __init__(self, page_size: int) -> None:
            self._page_size = page_size
            self.mach_host_self: Any = _HostFn()

        def host_page_size(self, host: int, out_ps: Any) -> int:
            del host
            out_ps._obj.value = self._page_size
            return 0

    def _fake_cdll_ok(_name: Any) -> Any:
        return _FakeMachLibc(16384)

    def _fake_cdll_zero(_name: Any) -> Any:
        return _FakeMachLibc(0)

    def _fake_cdll_boom(_name: Any) -> Any:
        raise OSError("no libc")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: "libc.dylib")

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_ok)
    m_ok = _load_isolated("ok")
    assert m_ok._MACH_HOST == 77
    assert m_ok._VM_PAGE_BYTES == 16384.0

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_zero)
    m_zero = _load_isolated("zero")
    assert m_zero._VM_PAGE_BYTES == m_zero.DEFAULT_PAGE_BYTES

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll_boom)
    m_boom = _load_isolated("boom")
    assert m_boom._libc is None
    assert m_boom._MACH_HOST is None

    # Exception path inside read_vm_gib_host_statistics64 + read_vm_gib fast & fallback paths
    class _RaisingLibc:
        def host_statistics64(self, *args: Any, **kwargs: Any) -> int:
            del args, kwargs
            raise OSError("vm read boom")

    monkeypatch.setattr(m_ok, "_libc", _RaisingLibc())
    assert m_ok.read_vm_gib_host_statistics64() is None

    fake_snap = {"free_gib": 12.5}
    monkeypatch.setattr(m_ok, "read_vm_gib_host_statistics64", lambda: fake_snap)
    assert m_ok.read_vm_gib() is fake_snap

    monkeypatch.setattr(m_ok, "read_vm_gib_host_statistics64", lambda: None)
    monkeypatch.setattr(
        m_ok.subprocess,
        "check_output",
        lambda *args, **kwargs: "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 64.\n",
    )
    assert m_ok.read_vm_gib()["free_only_gib"] > 0.0


def test_np10_process_memory_enforcer_dynamic_ceiling_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover ProcessMemoryEnforcer._dynamic_ceiling_terms unified NP-10 rev5 branches on Linux & macOS."""
    try:
        import omlx.process_memory_enforcer as pme
    except (ImportError, OSError):
        # Linux CI runners may lack mlx or optional deps; stub leaf imports only for module load.
        stub_mlx = types.ModuleType("mlx")
        stub_mx = types.ModuleType("mlx.core")
        monkeypatch.setitem(sys.modules, "mlx", stub_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", stub_mx)
        if "omlx.settings" not in sys.modules:
            monkeypatch.setitem(sys.modules, "omlx.settings", types.ModuleType("omlx.settings"))
        if "omlx.engine" not in sys.modules:
            stub_eng_pkg: Any = types.ModuleType("omlx.engine")
            stub_eng_pkg.__path__ = []
            monkeypatch.setitem(sys.modules, "omlx.engine", stub_eng_pkg)
        if "omlx.engine.base" not in sys.modules:
            stub_eb: Any = types.ModuleType("omlx.engine.base")
            stub_eb.BaseNonStreamingEngine = object
            monkeypatch.setitem(sys.modules, "omlx.engine.base", stub_eb)
            monkeypatch.setattr(sys.modules["omlx.engine"], "base", stub_eb, raising=False)
        if "omlx.utils.image" not in sys.modules:
            stub_img: Any = types.ModuleType("omlx.utils.image")
            stub_img.clear_image_decode_cache = lambda: None
            monkeypatch.setitem(sys.modules, "omlx.utils.image", stub_img)
        if "omlx.utils.metal_sync" not in sys.modules:
            stub_ms: Any = types.ModuleType("omlx.utils.metal_sync")
            stub_ms.unreleased_graphics_bytes = lambda: 0
            monkeypatch.setitem(sys.modules, "omlx.utils.metal_sync", stub_ms)
        if "omlx.utils.proc_memory" not in sys.modules:
            stub_pm: Any = types.ModuleType("omlx.utils.proc_memory")
            stub_pm.get_graphics_footprint = lambda: 0
            stub_pm.get_graphics_footprint_compressed = lambda: 0
            stub_pm.get_phys_footprint = lambda: 0
            stub_pm.release_free_malloc_memory = lambda: 0
            monkeypatch.setitem(sys.modules, "omlx.utils.proc_memory", stub_pm)
        monkeypatch.delitem(sys.modules, "omlx.process_memory_enforcer", raising=False)
        import omlx.process_memory_enforcer as pme

    dummy: Any = object.__new__(pme.ProcessMemoryEnforcer)
    dummy._tier_reserve_bytes = lambda: 100
    dummy._external_process_bytes = lambda: 50
    dummy._get_static_ceiling = lambda: 9999
    dummy._last_release_sample = None
    dummy._release_credits = collections.deque()
    dummy._early_free_rises = collections.deque()

    monkeypatch.setattr(pme, "get_phys_footprint", lambda: 1000)
    monkeypatch.setattr(pme, "get_graphics_footprint", lambda: 600)

    # 1. safe tier (ratio == 0): excludes dirty inactive_internal and speculative
    dummy._memory_guard_tier = "safe"
    monkeypatch.setattr(
        pme,
        "get_macos_vm_stats",
        lambda: {
            "free": 2000,
            "speculative": 400,
            "external": 900,
            "secluded": 100,
            "purgeable_pageable": 50,
            "inactive_internal": 8000,
        },
    )
    t_safe = dummy._dynamic_ceiling_terms()
    assert t_safe["free"] == 1600
    assert t_safe["inactive"] == 850
    assert t_safe["other_apps"] == 0
    assert t_safe["dynamic"] == (1050 + 1600 + 850 - 100)

    # 2. balanced tier (ratio == 0.25) with active_internal present
    dummy._memory_guard_tier = "balanced"
    monkeypatch.setattr(
        pme,
        "get_macos_vm_stats",
        lambda: {
            "free": 1000,
            "speculative": 100,
            "external": 600,
            "secluded": 100,
            "purgeable": 40,
            "active_internal": 2400,
        },
    )
    t_bal = dummy._dynamic_ceiling_terms()
    assert t_bal["free"] == 900
    assert t_bal["inactive"] == 540
    assert t_bal["other_apps"] == int((2400 - 400) * 0.25)

    # 3. aggressive tier (ratio == 0.5) without active_internal (fallback path)
    dummy._memory_guard_tier = "aggressive"
    monkeypatch.setattr(
        pme,
        "get_macos_vm_stats",
        lambda: {
            "free": 1000,
            "speculative": 0,
            "external": 800,
            "secluded": 200,
            "purgeable_pageable": 0,
            "active": 2000,
            "inactive_external": 100,
        },
    )
    t_agg = dummy._dynamic_ceiling_terms()
    assert t_agg["free"] == 1000
    assert t_agg["inactive"] == 600
    # file_active = 600 - 100 = 500; own_cpu = 400; anon_active = 2000 - 500 - 400 = 1100
    assert t_agg["other_apps"] == int(1100 * 0.5)

    # 4. stats is None -> psutil_compat fallback, and exception -> static ceiling
    monkeypatch.setattr(pme, "get_macos_vm_stats", lambda: None)
    monkeypatch.setattr(pme.psutil_compat, "virtual_memory", lambda: types.SimpleNamespace(available=777))
    t_fb = dummy._dynamic_ceiling_terms()
    assert t_fb["free"] == 777
    monkeypatch.setattr(
        pme.psutil_compat,
        "virtual_memory",
        lambda: (_ for _ in ()).throw(OSError("no vm")),
    )
    assert dummy._dynamic_ceiling_terms()["dynamic"] == 9999
