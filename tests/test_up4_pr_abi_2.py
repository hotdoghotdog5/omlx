# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for UP-4 Phase 1: PR-ABI-2.

Covers:
  1. `TokenSpan v2` hardening across all 8 RT2-D5 defects (copy isolation,
     `adopt_owned` alias guard, exact-int `__eq__`, lazy large `__iter__`,
     compact tail1 & chained-slice retention, compact pickle/deepcopy,
     `__add__`/`__radd__`/chunked `.index()`/`.count()`/`__contains__`,
     `Sequence[int]` ABC compliance, zero-copy readonly `memoryview`/`ndarray`,
     `common_prefix_len`, unhashable, `<i4` wire format).
  2. `BackgroundCpuBudget` (`<= 12T` compute cap, 2 reserved `P9` permits,
     split `io_wait()` release, Schmitt hysteresis `275 W` 2 ms / `255 W` 10 ms /
     `290 W` critical ramp `12 -> 6 -> 2`, zero `P9` starvation under jitter).
  3. `ci/agent_mr_review.py` Gate 3 scope (`p4` & `p7` in `up4`, `up4/pr-abi-2`,
     `pr-abi-2`).
  4. C++20 `-Werror` verification of ALL UP-4 `PR-ABI-2` constants, `0 B` struct
     growth, `UnifiedHybridExt` offsets, `CbKind`, IEEE `FP16` `dspark_base_logits`
     (`41369600ULL`), `P9FilterLogitsParams` Option A+ (`128 B`), `P9RowFilterParams`
     (`64 B`), and `kDefaultIdxSlabShift == 17u` + `max_batch` field offsets.
  5. Static wiring verification across `p1`, `p2`, `p4`, `p5`, `exec.mm`,
     `residency_arena.mm`, `v41_metal41_ext.mm`, and `metal41_engine.py`.
"""

from __future__ import annotations

import array
import copy
import importlib.util
import pickle
import shutil
import subprocess
import tempfile
import threading
import tracemalloc
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from omlx.cache.token_span import TokenSpan
from omlx.patches.deepseek_v41 import metal41_engine
from omlx.utils.bg_cpu_budget import (
    BackgroundCpuBudget,
    BgCpuBudgetConfig,
    ThrottleState,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _load_agent_mr_review():
    spec = importlib.util.spec_from_file_location("ci.agent_mr_review", REPO_ROOT / "ci" / "agent_mr_review.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. TokenSpan v2 (All 8 RT2-D5 Defects Hardened)
# ============================================================================


def test_token_span_sequence_abc_and_basic_types() -> None:
    sp = TokenSpan([10, 20, 30, 40])
    assert isinstance(sp, Sequence)
    assert bool(sp) is True
    assert bool(TokenSpan.empty()) is False
    assert TokenSpan([]) is TokenSpan.empty()
    assert len(sp) == 4
    assert type(sp[0]) is int
    assert sp[-1] == 40
    assert sp.to_list() == [10, 20, 30, 40]
    assert list(reversed(sp)) == [40, 30, 20, 10]
    assert sp.nbytes == 16
    assert sp.tobytes() == np.array([10, 20, 30, 40], dtype="<i4").tobytes()
    assert hashable(sp) is False

    mv = sp.as_memoryview()
    assert mv.readonly is True
    assert mv.nbytes == 16
    arr = sp.as_array()
    assert arr.flags.writeable is False
    with pytest.raises(ValueError):
        arr[0] = 999
    with pytest.raises(IndexError):
        _ = sp[4]
    with pytest.raises(TypeError):
        _ = sp["bad"]  # type: ignore[index]


def hashable(obj: object) -> bool:
    try:
        hash(obj)
        return True
    except TypeError:
        return False


def test_token_span_no_alias_corruption_and_adopt_owned() -> None:
    # 1. from_sequence copies and NEVER mutates caller's ndarray flags
    src = np.array([1, 2, 3, 4], dtype=np.int32)
    alias = src[:]
    sp = TokenSpan.from_sequence(src)
    assert src.flags.writeable is True
    alias[0] = 999
    assert sp[0] == 1

    # 2. from_sequence copies mutable memoryview
    raw = bytearray(np.array([7, 8, 9], dtype="<i4").tobytes())
    mv = memoryview(raw).cast("i")
    sp_mv = TokenSpan.from_sequence(mv)
    mv[0] = 777
    assert sp_mv[0] == 7

    # 3. adopt_owned transfers owned array zero-copy and locks it read-only
    owned = np.array([11, 22, 33], dtype="<i4")
    owned_ptr = owned.ctypes.data
    sp_own = TokenSpan.adopt_owned(owned)
    assert owned.flags.writeable is False
    assert sp_own.as_array().ctypes.data == owned_ptr

    # 4. adopt_owned rejects writable non-owning slice alias and writable memoryview
    parent = np.arange(10, dtype="<i4")
    with pytest.raises(ValueError, match="alias corruption"):
        TokenSpan.adopt_owned(parent[2:6])
    with pytest.raises(ValueError, match="writable memoryview"):
        TokenSpan.adopt_owned(mv)

    # 5. adopt_owned accepts readonly memoryview zero-copy
    ro_bytes = np.array([5, 6, 7], dtype="<i4").tobytes()
    ro_mv = memoryview(ro_bytes).cast("i")
    assert ro_mv.readonly is True
    sp_ro = TokenSpan.adopt_owned(ro_mv)
    assert sp_ro.to_list() == [5, 6, 7]
    assert sp_ro.as_array().flags.writeable is False


def test_token_span_exact_int_eq_and_validation() -> None:
    sp = TokenSpan([10])
    assert sp == [10]
    assert sp == (10,)
    assert sp == TokenSpan([10])
    assert sp == np.array([10], dtype=np.int32)
    assert sp == np.array([10], dtype=np.int64)
    assert sp == array.array("i", [10])
    # Defect 3: NO float coercion, NO bool match, NO ValueError, NO OverflowError!
    assert (sp == [10.0]) is False
    assert (sp == [10.5]) is False
    assert (sp == ["x"]) is False
    assert (sp == [2**40]) is False
    assert (TokenSpan([1]) == [True]) is False
    assert (sp == np.array([10.0], dtype=np.float32)) is False
    assert (sp == np.array([True], dtype=np.bool_)) is False
    assert (sp == np.array([2**40], dtype=np.int64)) is False
    assert (sp == "10") is False
    assert (sp == b"\x0a\x00\x00\x00") is False

    # Construction rejects invalid types and out-of-range values
    with pytest.raises(TypeError):
        TokenSpan([10.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        TokenSpan([True])
    with pytest.raises(TypeError):
        TokenSpan("1234")  # type: ignore[arg-type]
    with pytest.raises(OverflowError):
        TokenSpan([2**40])


def test_token_span_no_4mib_tail_pickle_or_chained_leak() -> None:
    arr = np.arange(1_048_576, dtype="<i4")  # 4 MiB
    sp1m = TokenSpan.adopt_owned(arr)
    assert sp1m.backing_nbytes == 4 * 1024 * 1024

    # Empty slice returns singleton
    assert sp1m[4:4] is TokenSpan.empty()

    # tail1 compacts to 4 B (NOT 4 MiB!)
    tail1 = sp1m[-1:]
    assert tail1.to_list() == [1_048_575]
    assert tail1.backing_nbytes == 4
    assert tail1.as_array().base is None

    # Chained slice compaction prevents root retention leak (both ndarray and readonly memoryview bases!)
    s1 = sp1m[:200_000]
    s2 = s1[:50_000]
    assert s2.backing_nbytes == 50_000 * 4
    assert s2.as_array().base is None

    ro_bytes = np.arange(1_048_576, dtype="<i4").tobytes()
    ro_mv = memoryview(ro_bytes).cast("i")
    sp1m_mv = TokenSpan.adopt_owned(ro_mv)
    assert sp1m_mv.backing_nbytes == 4 * 1024 * 1024
    mv_s1 = sp1m_mv[:200_000]
    mv_s2 = mv_s1[:50_000]
    assert mv_s2.backing_nbytes == 50_000 * 4
    assert mv_s2.as_array().base is None
    assert mv_s2[0] == 0 and mv_s2[-1] == 49_999

    # Pickle of tail1 must be tiny (<< 4 MiB)
    pkl = pickle.dumps(tail1)
    assert len(pkl) < 256
    assert pickle.loads(pkl) == [1_048_575]

    # Immutable copy / deepcopy return self
    assert copy.copy(sp1m) is sp1m
    assert copy.deepcopy(sp1m) is sp1m

    # Bounded repr
    r = repr(sp1m)
    assert "len=1048576" in r and len(r) < 128


def test_token_span_lazy_iter_low_peak_memory() -> None:
    arr = np.arange(1_048_576, dtype="<i4")
    sp1m = TokenSpan.adopt_owned(arr)

    tracemalloc.start()
    try:
        it = iter(sp1m)
        first = next(it)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert first == 0
    # Must be tiny (<< 39.99 MiB peak of list materialization!)
    assert peak < 1 * 1024 * 1024


def test_token_span_add_radd_search_and_prefix() -> None:
    a = TokenSpan([1, 2, 3, 2, 5])
    b = TokenSpan([6, 7])
    assert (a + b).to_list() == [1, 2, 3, 2, 5, 6, 7]
    assert (a + [8, 9]).to_list() == [1, 2, 3, 2, 5, 8, 9]
    assert ([0] + a).to_list() == [0, 1, 2, 3, 2, 5]
    assert (a + TokenSpan.empty()) is a
    assert (TokenSpan.empty() + a) is a
    assert a.count(2) == 2
    assert a.count(2.0) == 0
    assert a.count(2**40) == 0
    assert (3 in a) is True
    assert (3.0 in a) is False
    assert (True in a) is False
    assert a.index(2) == 1
    assert a.index(2, 2) == 3
    with pytest.raises(ValueError):
        a.index(2, 4)
    with pytest.raises(ValueError):
        a.index("x")
    with pytest.raises(ValueError):
        a.index(2**40)

    p1 = TokenSpan(range(20_000))
    p2 = TokenSpan(list(range(12_345)) + [999_999] + list(range(7_654)))
    assert p1.common_prefix_len(p2) == 12_345
    assert p1.common_prefix_len(list(range(50)) + [999]) == 50


# ============================================================================
# 2. BackgroundCpuBudget (<= 12T, 2 Reserved P9 Permits, Schmitt Hysteresis)
# ============================================================================


def test_bg_cpu_budget_schmitt_hysteresis_and_no_p9_starvation() -> None:
    now = [0.0]
    budget = BackgroundCpuBudget(BgCpuBudgetConfig(), clock_ms=lambda: now[0])
    assert budget.effective_total_cap == 12
    assert budget.effective_bg_cap == 10
    assert budget.p9_reserved_permits == 2

    # Phase A: short < 2 ms spikes above 275 W (1 ms high, 1 ms below) MUST be filtered out.
    for tick in range(100):
        now[0] = float(tick)
        pkg_w = 277.0 if (tick % 2 == 0) else 273.5
        assert budget.update_package_power(pkg_w, now_ms=now[0]) is ThrottleState.NORMAL
    assert budget.snapshot().toggles == 0

    # Phase B: sustained >= 2 ms pulses > 275 W followed by >= 10 ms < 255 W recovery across 2,000 ms.
    throttled_ticks = 0
    recovered_ticks = 0
    verified_throttled_caps = False
    for i in range(2000):
        now[0] = float(100 + i)
        phase = i % 40
        # 4 ms sustained > 275 W (enters THROTTLED), 6 ms deadband/jitter, 12 ms < 255 W (recovers), 18 ms cool.
        if phase < 4:
            pkg_w = 277.5
        elif phase < 10:
            pkg_w = 276.0 if (phase % 2 == 0) else 273.5
        else:
            pkg_w = 250.0
        st = budget.update_package_power(pkg_w, now_ms=now[0])
        cap = budget.effective_total_cap
        if st is ThrottleState.THROTTLED:
            throttled_ticks += 1
            assert cap == 6
            assert budget.effective_bg_cap == 4
            if not verified_throttled_caps:
                with pytest.raises(TimeoutError):
                    budget.acquire_bg(5, timeout_s=0.02)
                with budget.acquire_p9(2, timeout_s=0.05):
                    pass
                verified_throttled_caps = True
        else:
            assert st is ThrottleState.NORMAL
            recovered_ticks += 1
        bg_req = min(4, max(0, cap - 2))
        with budget.acquire_bg(bg_req, timeout_s=0.1), budget.acquire_p9(2, timeout_s=0.1):
            pass

    snap = budget.snapshot()
    # Non-vacuous: MUST actually enter THROTTLED, suppress chatter, recover cleanly, and never starve P9!
    assert verified_throttled_caps is True
    assert throttled_ticks > 0 and recovered_ticks > 0
    assert 1 <= snap.toggles <= 120
    assert snap.toggles == 100  # 50 clean cycles x (enter + exit)
    assert snap.p9_starved_ticks == 0
    assert snap.p9_max_wait_ms == 0.0
    assert budget.state is ThrottleState.NORMAL
    assert budget.effective_total_cap == 12
    assert budget.effective_bg_cap == 10

    # Critical >= 290 W ramp: 12 -> 2 total, bg_cap = 0, P9 still gets 2 reserved permits!
    now[0] = 2200.0
    budget.update_package_power(295.0, now_ms=now[0])
    now[0] = 2203.0
    assert budget.update_package_power(295.0, now_ms=now[0]) is ThrottleState.CRITICAL
    assert budget.effective_total_cap == 2
    assert budget.effective_bg_cap == 0
    with budget.acquire_p9(2, timeout_s=0.1):
        pass
    with pytest.raises(TimeoutError):
        budget.acquire_bg(1, timeout_s=0.02)

    # Recovery requires < 255 W continuously for >= 10 ms.
    now[0] = 2210.0
    assert budget.update_package_power(250.0, now_ms=now[0]) is ThrottleState.CRITICAL
    now[0] = 2215.0
    assert budget.update_package_power(250.0, now_ms=now[0]) is ThrottleState.CRITICAL
    now[0] = 2221.0
    assert budget.update_package_power(250.0, now_ms=now[0]) is ThrottleState.NORMAL
    assert budget.effective_total_cap == 12
    assert budget.effective_bg_cap == 10

    # NaN / negative power readings are ignored without corrupting state.
    assert budget.update_package_power(float("nan"), now_ms=2222.0) is ThrottleState.NORMAL
    assert budget.update_package_power(-10.0, now_ms=2223.0) is ThrottleState.NORMAL


def test_bg_cpu_budget_split_io_wait_and_clpc_hook() -> None:
    budget = BackgroundCpuBudget()
    entered_io = threading.Event()
    proceed_io = threading.Event()
    bg2_acquired = threading.Event()

    def worker_bg1() -> None:
        with budget.acquire_bg(10, timeout_s=1.0) as lease, lease.io_wait():
            entered_io.set()
            assert proceed_io.wait(timeout=2.0)

    def worker_bg2() -> None:
        assert entered_io.wait(timeout=2.0)
        # While bg1 is parked in io_wait(), all 10 bg permits are available!
        with budget.acquire_bg(10, timeout_s=1.0):
            bg2_acquired.set()
        proceed_io.set()

    t1 = threading.Thread(target=worker_bg1)
    t2 = threading.Thread(target=worker_bg2)
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert bg2_acquired.is_set()
    assert budget.snapshot().active_io_parked == 0
    assert budget.snapshot().active_bg_permits == 0

    # Optional CLPC hook slot ready for UP4-P4
    samples = iter([280.0, 280.0])
    clock = iter([0.0, 3.0])
    b2 = BackgroundCpuBudget(clock_ms=lambda: next(clock))
    b2.register_clpc_hook(lambda: next(samples))
    assert b2.poll_clpc_once() is ThrottleState.NORMAL
    assert b2.poll_clpc_once() is ThrottleState.THROTTLED


def test_bg_cpu_budget_io_wait_interrupt_safety() -> None:
    """BaseException inside `_cond.wait()` during `io_wait()` exit must NOT corrupt active counts."""
    budget = BackgroundCpuBudget()

    class _SimulatedInterrupt(BaseException):
        pass

    orig_wait = budget._cond.wait
    entered_wait = False

    def _boom_on_wait(timeout: float | None = None) -> bool:
        nonlocal entered_wait
        entered_wait = True
        raise _SimulatedInterrupt("simulated signal during io_wait exit")

    holder_other = None
    lease_interrupted = None
    try:
        with (
            pytest.raises(_SimulatedInterrupt),
            budget.acquire_bg(7, timeout_s=1.0) as lease_interrupted,
            lease_interrupted.io_wait(),
        ):
            # Acquire 4 bg permits while lease_interrupted (7) is parked -> 4 active, 7 parked.
            holder_other = budget.acquire_bg(4, timeout_s=1.0)
            snap_mid = budget.snapshot()
            assert snap_mid.active_bg_permits == 4
            assert snap_mid.active_io_parked == 7
            # Now 4 + 7 = 11 > bg_cap(10), so io_wait() exit MUST block in _cond.wait()!
            budget._cond.wait = _boom_on_wait  # type: ignore[method-assign]
        budget._cond.wait = orig_wait  # type: ignore[method-assign]
        assert entered_wait is True
        assert holder_other is not None and lease_interrupted is not None
        # holder_other's 4 permits MUST remain intact (NOT stolen to 0 or negative!) and parked == 0.
        snap_after = budget.snapshot()
        assert snap_after.active_bg_permits == 4
        assert snap_after.active_io_parked == 0
        # Double-release is a safe no-op.
        lease_interrupted.release()
        assert budget.snapshot().active_bg_permits == 4
        # Only 6 permits may be acquired alongside holder_other (4 + 6 == 10 bg_cap); 7 MUST fail!
        with pytest.raises(TimeoutError):
            budget.acquire_bg(7, timeout_s=0.02)
        with budget.acquire_bg(6, timeout_s=0.05):
            assert budget.snapshot().active_bg_permits == 10
    finally:
        budget._cond.wait = orig_wait  # type: ignore[method-assign]
        if holder_other is not None:
            holder_other.release()

    snap_final = budget.snapshot()
    assert snap_final.active_bg_permits == 0
    assert snap_final.active_p9_permits == 0
    assert snap_final.active_io_parked == 0


# ============================================================================
# 3. CI Gate Scope Fix (`ci/agent_mr_review.py`)
# ============================================================================


def test_agent_mr_review_up4_pr_abi_2_scope() -> None:
    amr = _load_agent_mr_review()
    assert "p4" in amr.UP_CAMPAIGN_ALLOWED_SUBSYSTEMS["up4"]
    assert "p7" in amr.UP_CAMPAIGN_ALLOWED_SUBSYSTEMS["up4"]

    for alias in ("up4/pr-abi-2", "pr-abi-2", "PR-ABI-2", "refs/heads/up4/pr-abi-2"):
        assert amr._resolve_v3_pillar_scope(alias) == ("up4/pr-abi-2", None)

    # Multi-subsystem PR-ABI-2 passes when canonical ABI header is modified, fails otherwise.
    ok = amr.deterministic_review(
        [
            amr.CANONICAL_V3_ABI_HEADER,
            "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
            "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
            "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h",
            "tests/test_up4_pr_abi_2.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up4/pr-abi-2",
    )
    assert ok["ok"] is True

    bad = amr.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
            "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
            "tests/test_up4_pr_abi_2.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up4/pr-abi-2",
    )
    assert bad["ok"] is False
    assert any(f["rule"] == "SINGLE_PILLAR_VIOLATION" for f in bad["findings"])

    # UP-4 campaign branches may now touch p4 and p7.
    up4_ok = amr.deterministic_review(
        [
            "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
            "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
            "tests/test_up4_pr_abi_2.py",
            "formal/audit_real_code.py",
        ],
        "",
        pillar_scope="up4/p03-hybrid-pd-batching",
    )
    assert up4_ok["ok"] is True


# ============================================================================
# 4. C++20 -Werror ABI Verification & Static Shader/Dispatcher Parity
# ============================================================================


def test_pr_abi_2_cpp20_static_asserts_and_zero_struct_growth() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "No C++20 compiler available on PATH"

    cpp_src = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "include/v41_metal41_abi.h"
#include "dspark/dspark_pack.h"
#include "statepool/decode_attn_dispatch.h"

static_assert(kDefaultIdxSlabShift == 17u && kDefaultIdxSlabMask == 0x1FFFFu, "shift=17u");
static_assert(5u * (1u << kDefaultIdxSlabShift) >= kMaxRefPagesUpfront, "5 slabs cover 655,360");
static_assert(kUp4MaxActiveResidencySets == 29u && kUp4MinSpareResidencySets == 3u, "UP-4 29/32");
static_assert(kDsparkBaseLogitsBytes == 41369600ULL, "IEEE FP16 39.453 MiB");
static_assert(kDsparkBaseLogitsFp16RingBytes == 82739200ULL, "IEEE FP16 [2]-ring 78.906 MiB");
static_assert(sizeof(MultiSeqMeta) == 36736u && offsetof(MultiSeqMeta, is_prefill_seq_bits) == 36656u && offsetof(MultiSeqMeta, _pad_ms) == 36688u, "MultiSeqMeta 0B growth");
static_assert(sizeof(UnifiedHybridExt) == 40u, "UnifiedHybridExt 40B");
static_assert(sizeof(UnifiedStepMeta) == 45056u && offsetof(UnifiedStepMeta, hybrid) == 44952u && offsetof(UnifiedStepMeta, _pad_um) == 44992u, "UnifiedStepMeta 0B growth");
static_assert(sizeof(StepHeader) == 4096u && offsetof(StepHeader, cb_kind) == 1932u && offsetof(StepHeader, _pad_header) == 1936u, "StepHeader 0B growth");
static_assert(sizeof(P9FilterLogitsParams) == 128u && sizeof(P9RowFilterParams) == 64u, "Option A+ params");
static_assert(sizeof(V41DecodeAttnArgs) == 384u && offsetof(V41DecodeAttnArgs, max_batch) == 276u, "DecodeAttn max_batch");
static_assert(sizeof(V41VerifyFusedUnpackArgs) == 384u, "VerifyFusedUnpack 384B");
static_assert(sizeof(V41PageAppendArgs) == 256u, "PageAppend 256B");
static_assert(uint32_t(omlx::v41::CbKind::kDecode) == 0u);
static_assert(uint32_t(omlx::v41::CbKind::kPrefill) == 1u);
static_assert(uint32_t(omlx::v41::CbKind::kHybrid) == 2u);
static_assert(uint32_t(omlx::v41::CbKind::kFallback) == 3u);
static_assert(uint32_t(omlx::v41::CbKind::kAux) == 4u);

int main() {
    std::printf("PASS_PR_ABI_2_CPP20\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="pr_abi_2_cpp_") as td:
        src = Path(td) / "verify_pr_abi_2.cpp"
        out = Path(td) / "verify_pr_abi_2"
        src.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src), "-o", str(out)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"clang++ failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(out)], capture_output=True, text=True)
        assert r.returncode == 0 and "PASS_PR_ABI_2_CPP20" in r.stdout


def test_pr_abi_2_static_shader_and_abi_exports() -> None:
    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p4 = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    ext = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")

    # p1/p2 max_slabs == 8u for idx_slab_shift=17u and ZERO hardcoded kMaxBatch page_table strides
    assert "const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in p1
    assert "uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in p2
    assert "ulong(kMaxBatch)" not in p1
    assert "(size_t)kMaxBatch + (size_t)slot_id) * (size_t)kMaxPagesPerSeq" not in p2
    assert "(size_t)kMaxBatch + (size_t)slot_rel) * (size_t)kMaxPagesPerSeq" not in p2
    assert "kMaxBatch + slot) * kMaxPagesPerSeq" not in p1
    assert "kMaxBatch + a.slot_id) * kMaxPagesPerSeq" not in p1

    # p4 ALL 4 sites use unevaluated SA0_t type alias
    assert p4.count("using SA0_t = decltype(tA.template slice<BK, BM>(0, 0));") == 4
    assert "auto sA0 = tA.slice<BK, BM>(k0, int(m0));" not in p4

    # All 16+ new abi_info() exports match EXPECTED_ABI_CONSTANTS keys
    for key in (
        "sizeof_UnifiedStepMeta",
        "sizeof_V41VerifyStageBufferDesc",
        "sizeof_V41VerifyStageSlotHeader",
        "sizeof_V41VerifyAttnArgs",
        "sizeof_V41GpuFreedPagesRingHeader",
        "kDefaultKvSlabShift",
        "kDefaultIdxSlabShift",
        "kDefaultIdxSlabMask",
        "kBootResidencySets",
        "kMaxRamEcf4ResidencySets",
        "off_is_prefill_seq_bits",
        "off_prefill_row_offset",
        "off_hybrid_flags",
        "kMultiSeqFlagHasPrefillBits",
        "kStepFlagIsHybridPd",
        "kDsparkBaseLogitsBytes",
        "sizeof_P9FilterLogitsParams",
        "sizeof_P9RowFilterParams",
        "kCbKindDecode",
        "kCbKindAux",
    ):
        assert f'd["{key}"]' in ext
        assert key in metal41_engine.EXPECTED_ABI_CONSTANTS
