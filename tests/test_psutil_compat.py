# SPDX-License-Identifier: Apache-2.0
"""Tests for unified NP-10 rev5 psutil_compat memory telemetry."""

from unittest.mock import patch

import omlx.utils.psutil_compat as psutil_compat


def test_virtual_memory_uses_macos_host_stats_rev5():
    """Unified NP-10 rev5 contract:
    avail_clean = (free - spec) + max(0, external - secluded) + purgeable_pageable.
    Dirty inactive_internal anonymous memory MUST NOT be counted as available!
    """
    with (
        patch("omlx.utils.psutil_compat.sys.platform", "darwin"),
        patch(
            "omlx.utils.psutil_compat.get_macos_vm_stats",
            return_value={
                "free": 3 * 1024**3,
                "speculative": 1 * 1024**3,
                "external": 4 * 1024**3,
                "secluded": 1 * 1024**3,
                "purgeable_pageable": 1 * 1024**3,
                "inactive": 9 * 1024**3,  # includes 7 GiB dirty inactive_internal anon!
                "active": 4 * 1024**3,
                "wired": 1 * 1024**3,
                "available_clean": 6 * 1024**3,
            },
        ),
        patch("omlx.utils.psutil_compat.get_total_memory", return_value=16 * 1024**3),
    ):
        vm = psutil_compat.virtual_memory()

    # (3 - 1) + (4 - 1) + 1 = 6 GiB (NOT 3 + 9 = 12 GiB!)
    assert vm.total == 16 * 1024**3
    assert vm.available == 6 * 1024**3
    assert vm.free == 3 * 1024**3
    assert vm.inactive == 9 * 1024**3
    assert vm.active == 4 * 1024**3
    assert vm.wired == 1 * 1024**3


def test_virtual_memory_vm_stat_fallback_is_cached_and_excludes_dirty_inactive():
    vm_stat_output = """Mach Virtual Memory Statistics: (page size of 4096 bytes)
Pages free:                               10.
Pages active:                             20.
Pages inactive:                           30.
Pages speculative:                         5.
Pages wired down:                         40.
Pages purgeable:                           4.
File-backed pages:                        12.
"""
    with (
        patch("omlx.utils.psutil_compat.sys.platform", "darwin"),
        patch("omlx.utils.psutil_compat.get_macos_vm_stats", return_value=None),
        patch("omlx.utils.psutil_compat.get_total_memory", return_value=1024**3),
        patch("omlx.utils.psutil_compat._cached_slow_virtual_memory", None),
        patch("omlx.utils.psutil_compat._cached_slow_virtual_memory_at", 0.0),
        patch(
            "omlx.utils.psutil_compat.subprocess.check_output",
            return_value=vm_stat_output,
        ) as mock_check_output,
    ):
        first = psutil_compat.virtual_memory()
        second = psutil_compat.virtual_memory()

    # vm_stat Pages free (10) already excludes speculative; + File-backed (12) + Purgeable (4) = 26
    assert first.available == (10 + 12 + 4) * 4096
    assert second.available == first.available
    mock_check_output.assert_called_once()


def test_vm_stats_include_rev5_fields():
    class FakeLibc:
        def host_statistics64(self, host, flavor, stats, count):
            count._obj.value = psutil_compat._HOST_INFO64_REV5_COUNT
            for index, value in enumerate((20, 30, 40, 50)):
                stats[index] = value
            stats[psutil_compat._VM_PURGEABLE_INDEX] = 4
            stats[psutil_compat._VM_SPECULATIVE_INDEX] = 3
            stats[psutil_compat._VM_COMPRESSOR_INDEX] = 10
            stats[psutil_compat._VM_EXTERNAL_INDEX] = 15
            stats[psutil_compat._VM_SECLUDED_U64_INDEX] = 2
            stats[psutil_compat._VM_PURGEABLE_PAGEABLE_U64_INDEX] = 1
            return 0

    with (
        patch.object(psutil_compat.sys, "platform", "darwin"),
        patch.object(psutil_compat, "_libc", FakeLibc()),
        patch.object(psutil_compat, "_MACH_HOST", 123),
        patch.object(psutil_compat, "_VM_PAGE_SIZE", 4096),
    ):
        stats = psutil_compat.get_macos_vm_stats()
        avail_live = psutil_compat.available_memory_bytes()
    assert stats is not None
    assert {"free", "active", "inactive", "wired", "available_clean"} <= set(stats)
    for key in ("speculative", "compressed", "external"):
        assert stats[key] >= 0
    assert avail_live is not None and avail_live > 0
    assert avail_live == stats["available_clean"]


def test_vm_stats_omits_tail_counters_on_short_reply(monkeypatch):
    class FakeLibc:
        def host_statistics64(self, host, flavor, stats, count):
            count._obj.value = 35
            for index, value in enumerate((10, 20, 30, 40)):
                stats[index] = value
            return 0

    monkeypatch.setattr(psutil_compat, "_VM_COMPRESSOR_INDEX", 10**6)
    monkeypatch.setattr(psutil_compat, "_VM_SPECULATIVE_INDEX", 10**6)
    monkeypatch.setattr(psutil_compat.sys, "platform", "darwin")
    monkeypatch.setattr(psutil_compat, "_libc", FakeLibc())
    monkeypatch.setattr(psutil_compat, "_MACH_HOST", 123)
    monkeypatch.setattr(psutil_compat, "_VM_PAGE_SIZE", 4096)
    stats = psutil_compat.get_macos_vm_stats()
    assert stats is not None
    assert "compressed" not in stats
    assert "speculative" not in stats
    assert {"free", "active", "inactive", "wired"} <= set(stats)


def test_vm_stats_retries_with_kernel_requested_count():
    calls = []

    class FakeLibc:
        def host_statistics64(self, host, flavor, stats, count):
            calls.append(count._obj.value)
            if len(calls) == 1:
                count._obj.value = 104
                return psutil_compat._MIG_ARRAY_TOO_LARGE
            assert count._obj.value == 104
            for index, value in enumerate((10, 20, 30, 40)):
                stats[index] = value
            stats[psutil_compat._VM_SPECULATIVE_INDEX] = 2
            stats[psutil_compat._VM_EXTERNAL_INDEX] = 7
            stats[psutil_compat._VM_SECLUDED_U64_INDEX] = 1
            stats[psutil_compat._VM_PURGEABLE_PAGEABLE_U64_INDEX] = 3
            count._obj.value = 104
            return 0

    with (
        patch.object(psutil_compat, "_libc", FakeLibc()),
        patch.object(psutil_compat, "_MACH_HOST", 123),
        patch.object(psutil_compat, "_VM_PAGE_SIZE", 4096),
    ):
        stats = psutil_compat.get_macos_vm_stats()

    assert calls == [psutil_compat._HOST_INFO64_INITIAL_COUNT, 104]
    assert stats is not None
    assert stats["free"] == 10 * 4096
    assert stats["speculative"] == 2 * 4096
    assert stats["external"] == 7 * 4096
    assert stats["secluded"] == 1 * 4096
    assert stats["purgeable_pageable"] == 3 * 4096
    # (10 - 2) + (7 - 1) + 3 = 17 pages
    assert stats["available_clean"] == 17 * 4096


def test_vm_stats_rejects_oversized_kernel_requirement():
    class FakeLibc:
        def host_statistics64(self, host, flavor, stats, count):
            count._obj.value = psutil_compat._HOST_INFO64_MAX_COUNT + 1
            return psutil_compat._MIG_ARRAY_TOO_LARGE

    with (
        patch.object(psutil_compat, "_libc", FakeLibc()),
        patch.object(psutil_compat, "_MACH_HOST", 123),
    ):
        assert psutil_compat.get_macos_vm_stats() is None
