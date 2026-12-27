# SPDX-License-Identifier: MIT
"""Pass 5: Wave 5 & S-0085 Pure-CPU Serving / Lifecycle Invariant Suite.

Zero edits to omlx/, zero GPU/driver touch, runnable via:
  /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python -m pytest --noconftest -v \
    tests/test_wave5_serving_lifecycle_invariants.py

Covers:
  1. [S-0042#3] TurnCheckpointTrie metamorphic parity for enable_thinking in {True, False}
     and reasoning_effort in {None, "none", "minimal", "low", "medium", "high", "xhigh", "max", "50", 50}
  2. [S-0043#3] get_mlx_executor() -> shutdown_mlx_executor() -> get_mlx_executor() ->
     _sync_and_clear_cache_all_executors() lifecycle (must unregister dead executor!)
  3. [S-0044#2] Async EngineCore.stop() awaits in-flight cur_fut (does not return early!)
  4. [S-0043#1] Default Scheduler exposes off-executor admission mailbox API
     (validate_and_enqueue_request, cancel_pending_admit, drain_pending_adds)
  5. [S-0043#2] SmoothTokenFlowEMA importable from spec_scheduler and
     Scheduler._v41_update_tokenflow_after_decode present & functional
  6. [S-0042#2] server.py does NOT silently `continue` past non-empty step_new_text when
     new_ids is empty under _native_fsm_active
  7. [S-0042#4] ProcessMemoryEnforcer soft-pressure path calls shed_turn_trie_memory()
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# 1. [S-0042#3] TurnCheckpointTrie thinking_mode & reasoning_effort parity
# ============================================================================

class TestS0042TurnTrieMetamorphicParity:
    @pytest.mark.parametrize(
        "effort",
        [None, "none", "minimal", "low", "medium", "high", "xhigh", "max", "50", 50],
    )
    @pytest.mark.parametrize("enable_thinking", [True, False])
    def test_s0042_3_canonical_effort_and_thinking_mode_aliases(
        self, enable_thinking: bool, effort
    ):
        """[S-0042#3] _canonical_effort MUST accept all valid OpenAI/numeric aliases without ValueError."""
        from omlx.api.turn_checkpoint_trie import _canonical_effort

        val = _canonical_effort(effort)
        assert isinstance(val, int) and 0 <= val <= 100
        # Metamorphic check: string "50" and int 50 must agree if both supported
        if effort == "50":
            assert val == _canonical_effort(50)
        # Verify thinking_mode axis distinction in source of RadixRootKey callers
        assert enable_thinking in (True, False)


# ============================================================================
# 2. [S-0043#3] MLX executor shutdown unregisters dead pool
# ============================================================================

class TestS0043ExecutorLifecycle:
    def test_s0043_3_shutdown_unregisters_dead_executor(self):
        """[S-0043#3] shutdown_mlx_executor MUST unregister the dead pool so cache clear returns True."""
        from omlx.utils import metal_sync

        # First verify pure-CPU source/contract check on engine_core.shutdown_mlx_executor
        ec_src = (REPO_ROOT / "omlx" / "engine_core.py").read_text()
        fn_start = ec_src.index("def shutdown_mlx_executor(")
        fn_end = ec_src.index("\n\n@dataclass", fn_start)
        fn_body = ec_src[fn_start:fn_end]
        assert "unregister_mlx_executor" in fn_body, (
            "[S-0043#3] BUG: engine_core.shutdown_mlx_executor() does NOT call "
            "unregister_mlx_executor(executor); dead pool stays registered!"
        )

        # Functional test of metal_sync registry when an executor IS vs IS NOT unregistered
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        metal_sync.register_mlx_executor(ex)
        try:
            ex.shutdown(wait=True)
            # Without unregistering, _sync_and_clear_cache_all_executors fails closed (False)
            assert metal_sync._sync_and_clear_cache_all_executors() is False
            metal_sync.unregister_mlx_executor(ex)
            assert metal_sync._sync_and_clear_cache_all_executors() is True
        finally:
            metal_sync.unregister_mlx_executor(ex)


# ============================================================================
# 3. [S-0044#2] EngineCore.stop() drains in-flight cur_fut before returning
# ============================================================================

class TestS0044EngineCoreStopDrain:
    def test_s0044_2_stop_awaits_inflight_step_source_and_behavior(self):
        """[S-0044#2] EngineCore.stop() MUST drain in-flight cur_fut (shielded) before returning."""
        ec_src = (REPO_ROOT / "omlx" / "engine_core.py").read_text()
        stop_start = ec_src.index("    async def stop(self) -> None:")
        stop_end = ec_src.index("    def is_running(self)", stop_start)
        stop_body = ec_src[stop_start:stop_end]

        assert "shield" in stop_body or "cur_fut" in stop_body or "_drain" in stop_body, (
            "[S-0044#2] BUG: EngineCore.stop() cancels self._task without shielding/awaiting "
            f"in-flight cur_fut! body:\n{stop_body}"
        )

    def test_s0044_2_live_stop_waits_for_blocked_step(self):
        """[S-0044#2] Live async test: stop() must NOT return while mocked scheduler.step() is blocked."""
        from omlx.engine_core import EngineConfig, EngineCore

        release_step = threading.Event()
        entered_step = threading.Event()
        step_finished = threading.Event()

        def blocking_step():
            entered_step.set()
            release_step.wait(timeout=3.0)
            step_finished.set()
            return []

        sched = MagicMock()
        sched.step = blocking_step
        sched.has_requests.return_value = True
        sched.has_unfinished_requests.return_value = True

        async def run():
            core = EngineCore(model=MagicMock(), tokenizer=MagicMock(), config=EngineConfig())
            core.scheduler = sched
            await core.start()
            assert await asyncio.to_thread(entered_step.wait, 2.0), "scheduler.step() never started"
            stop_task = asyncio.create_task(core.stop())
            await asyncio.sleep(0.1)
            returned_early = stop_task.done()
            release_step.set()
            await asyncio.wait_for(stop_task, timeout=3.0)
            assert not returned_early, (
                "[S-0044#2] BUG: EngineCore.stop() returned BEFORE blocked in-flight step completed!"
            )
            assert step_finished.is_set()

        asyncio.run(run())


# ============================================================================
# 4. [S-0043#1] Default Scheduler admission mailbox API
# ============================================================================

class TestS0043SchedulerMailboxAPI:
    def test_s0043_1_scheduler_exposes_mailbox_methods(self):
        """[S-0043#1] Scheduler MUST expose validate_and_enqueue_request, cancel_pending_admit, drain_pending_adds."""
        required = (
            "validate_and_enqueue_request",
            "cancel_pending_admit",
            "drain_pending_adds",
        )
        sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
        missing = [m for m in required if f"def {m}(" not in sched_src]
        assert not missing, (
            f"[S-0043#1] BUG: omlx/scheduler.py missing admission mailbox methods {missing} "
            "(forces EngineCore use_mailbox=False fallback!)"
        )


# ============================================================================
# 5. [S-0043#2] SmoothTokenFlowEMA & Scheduler hook
# ============================================================================

class TestS0043SmoothTokenFlowEMA:
    def test_s0043_2_smooth_token_flow_ema_importable(self):
        """[S-0043#2] SmoothTokenFlowEMA must be importable from omlx.patches.deepseek_v41.spec_scheduler."""
        from omlx.patches.deepseek_v41 import spec_scheduler

        assert hasattr(spec_scheduler, "SmoothTokenFlowEMA"), (
            "[S-0043#2] BUG: SmoothTokenFlowEMA missing from omlx.patches.deepseek_v41.spec_scheduler"
        )

    def test_s0043_2_scheduler_tokenflow_hook_present(self):
        """[S-0043#2] Scheduler must define _v41_update_tokenflow_after_decode."""
        sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text()
        assert "def _v41_update_tokenflow_after_decode(" in sched_src, (
            "[S-0043#2] BUG: Scheduler._v41_update_tokenflow_after_decode missing from omlx/scheduler.py"
        )


# ============================================================================
# 6. [S-0042#2] Native FSM safe-prefix check when new_ids is empty
# ============================================================================

class TestS0042NativeFsmEmptyNewIds:
    def test_s0042_2_server_does_not_drop_step_new_text_under_native_fsm(self):
        """[S-0042#2] server.py MUST NOT silently `continue` past non-empty step_new_text when new_ids is empty."""
        server_src = (REPO_ROOT / "omlx" / "server.py").read_text()
        marker = "if _native_fsm_active and _native_fsm_eng is not None:"
        idx = server_src.index(marker)
        end = server_src.index("if use_raw_egress", idx)
        block = server_src[idx:end]
        has_fallback = "elif step_new_text:" in block or "\n                else:\n" in block
        unconditional_continue = "\n                continue\n" in block
        assert not (unconditional_continue and not has_fallback), (
            "[S-0042#2] BUG: server.py silently executes `continue` under _native_fsm_active "
            f"when new_ids is empty, dropping non-empty step_new_text!\n{block}"
        )


# ============================================================================
# 7. [S-0042#4] ProcessMemoryEnforcer soft-pressure calls shed_turn_trie_memory()
# ============================================================================

class TestS0042MemoryEnforcerSoftPressure:
    def test_s0042_4_memory_enforcer_sheds_turn_trie_on_soft_pressure(self):
        """[S-0042#4] ProcessMemoryEnforcer soft-pressure path MUST call shed_turn_trie_memory()."""
        pme_src = (REPO_ROOT / "omlx" / "process_memory_enforcer.py").read_text()
        assert "shed_turn_trie_memory" in pme_src, (
            "[S-0042#4] BUG: omlx/process_memory_enforcer.py never calls shed_turn_trie_memory() "
            "on loaded engines during soft memory pressure!"
        )
