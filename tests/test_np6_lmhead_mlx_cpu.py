# SPDX-License-Identifier: MIT
"""MLX/numpy CPU mock tests for Pillar NP-6 live `head.py` & `DeepSeekV41Metal41Engine` forwarding.

Separated from `tests/test_np6_lmhead_cpu.py` so bare-metal Linux `proof-fleet` runners
(stdlib + pytest only, no MLX/numpy) never fail collection or import.
Zero Metal GPU / ANE execution occurs in these tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_head_py_reexports_np6_policy_symbols():
    from omlx.patches.deepseek_v41 import head, head_np6_policy

    assert head.shortlist_head_mode() == "off"
    assert head.shortlist_head_k() == 32
    for name in (
        "SET12_HEAD_EXACT_SZ12_ONLY",
        "SET12_HEAD_OPTION_C_UNIFIED_G128",
        "SET12_HEAD_OPTION_B_UNIFIED_G64",
        "SET12_HEAD_OPTION_D_DUAL_G32_G128",
        "SET12_HEAD_OPTION_A_G32_MLE64",
        "shortlist_head_k",
        "resolve_set12_head_option",
        "set12_t0_group_size_for_option",
        "allow_t0_k32_shortlist",
        "select_sz12_exact_regime",
    ):
        assert getattr(head, name) is getattr(head_np6_policy, name)


def test_metal41_engine_np6_kwargs_forwarded_cpu_mock():
    """Pure-CPU mock test confirming live engine callers forward NP-6 Set 12 & Track A guard kwargs."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeIntegrated:
        def __init__(self) -> None:
            self._opt = 0
            self._tau = 2.0

        def is_ready(self) -> bool:
            return True

        def has_loaded_weights(self) -> bool:
            return True

        def set_set12_head_option(self, opt: int, tau: float) -> bool:
            self._opt = int(opt)
            self._tau = float(tau)
            calls.append(("set_set12_head_option", {"opt": opt, "tau": tau}))
            return True

        def load_checkpoint_option_a(self, model_dir: str, promote: bool, max_layers: int, strict_c4: bool):
            # Mirror fixed C++ contract: canonical_40l() preserves prior set_set12_head_option() values.
            preserved_opt, preserved_tau = self._opt, self._tau
            self._opt, self._tau = preserved_opt, preserved_tau
            calls.append(("load_checkpoint_option_a", {"model_dir": model_dir, "max_layers": max_layers}))
            return {"ok": True}

        def t0_shortlist_group_size(self) -> int:
            return {0: 0, 1: 128, 2: 64, 3: 128, 4: 32}[self._opt]

        def t0_shortlist_tau(self) -> float:
            return self._tau

        def step_verify_tree_batch(self, **kwargs: Any):
            calls.append(("step_verify_tree_batch", dict(kwargs)))
            return {"ok": True, "argmax_tokens": [7, 8], "argmax_vals": [5.0, 4.0], "lse_vals": [5.1, 4.1]}

        def forward_step(self, **kwargs: Any):
            calls.append(("forward_step", dict(kwargs)))
            return {
                "ok": True,
                "output_cols": 129280,
                "argmax_tokens": [7, 8],
                "argmax_vals": [5.0, 4.0],
                "lse_vals": [5.1, 4.1],
            }

    eng: Any = object.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated()
    eng.grow_kv_slab_if_needed = lambda: None

    res = eng.load_checkpoint_option_a(
        "/nonexistent",
        promote_engram_to_ram=False,
        max_layers=40,
        load_dspark_mtp=False,
        set12_head_option="d",
        t0_shortlist_tau=2.5,
    )
    assert res["set12_head_option"] == 3
    assert int(res["t0_shortlist_group_size"]) == 128
    assert float(res["t0_shortlist_tau"]) == 2.5
    assert calls[0] == ("set_set12_head_option", {"opt": 3, "tau": 2.5})

    # Verify step_verify_tree_batch forwards T=0 guard kwargs verbatim
    eng.step_verify_tree_batch(
        input_ids=[1, 2],
        seq_lens=[2],
        seq_start_pos=[0],
        seq_slot_ids=[0],
        allow_t0_k32_shortlist=True,
        sampling_temperature=0.0,
        sampling_top_p=1.0,
        sampling_min_p=0.0,
        sampling_top_k=16,
        request_prompt_logprobs=False,
        has_active_grammar=True,
    )
    tv_kw = calls[-1][1]
    assert tv_kw["allow_t0_k32_shortlist"] is True
    assert tv_kw["sampling_top_k"] == 16
    assert tv_kw["has_active_grammar"] is True

    # Verify forward_verify_batch forwards NP-6 kwargs on BOTH use_tree_verify=True and False paths
    class _FakeCache:
        def size(self) -> int:
            return 0

    eng._resolve_cache_slots = lambda rc, n: ([0], [0])
    eng._decode_dspark_hidden = lambda res, n, **kw: None
    eng._advance_cache_offsets = lambda rc, lens, slot_ids=None: None
    eng._decode_step_output = lambda res, shape: np.zeros(shape, dtype=np.float32)
    eng._v41_stoch_cache_sig = None
    eng._last_forward_telemetry = {}
    eng.forward_verify_batch(
        np.array([[10, 11]], dtype=np.int32),
        [[_FakeCache()]],
        fused_argmax_lse=True,
        transactional_verify=True,
        use_tree_verify=True,
        allow_t0_k32_shortlist=True,
        sampling_temperature=0.0,
        sampling_top_p=1.0,
        sampling_min_p=0.0,
        sampling_top_k=8,
        request_prompt_logprobs=False,
        has_active_grammar=False,
    )
    assert calls[-1][0] == "step_verify_tree_batch"
    assert calls[-1][1]["allow_t0_k32_shortlist"] is True
    assert calls[-1][1]["sampling_top_k"] == 8

    eng.forward_verify_batch(
        np.array([[10, 11]], dtype=np.int32),
        [[_FakeCache()]],
        fused_argmax_lse=False,
        transactional_verify=False,
        use_tree_verify=False,
        allow_t0_k32_shortlist=False,
        sampling_temperature=0.7,
        sampling_top_p=0.9,
        sampling_min_p=0.05,
        sampling_top_k=40,
        request_prompt_logprobs=True,
        has_active_grammar=True,
    )
    assert calls[-1][0] == "forward_step"
    assert calls[-1][1]["allow_t0_k32_shortlist"] is False
    assert calls[-1][1]["sampling_temperature"] == 0.7
    assert calls[-1][1]["sampling_top_p"] == 0.9
    assert calls[-1][1]["sampling_min_p"] == 0.05
    assert calls[-1][1]["sampling_top_k"] == 40
    assert calls[-1][1]["request_prompt_logprobs"] is True
    assert calls[-1][1]["has_active_grammar"] is True
