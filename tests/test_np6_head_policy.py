# SPDX-License-Identifier: MIT
"""Zero-MLX, zero-third-party-dep unit tests for NP-6 head policy (runs with --noconftest)."""

from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

_POLICY_PATH = Path(__file__).resolve().parents[1] / "omlx" / "patches" / "deepseek_v41" / "head_np6_policy.py"
_SPEC = importlib.util.spec_from_file_location("head_np6_policy", _POLICY_PATH)
assert _SPEC is not None and _SPEC.loader is not None
policy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(policy)


def test_option_resolution_and_safe_default_pending_w0_d4_4(monkeypatch):
    assert policy.shortlist_head_k() == 32
    monkeypatch.delenv("OMLX_V41_SET12_HEAD_OPTION", raising=False)
    assert policy.resolve_set12_head_option() == policy.SET12_HEAD_EXACT_SZ12_ONLY

    assert policy.resolve_set12_head_option(0) == 0
    assert policy.resolve_set12_head_option("off") == 0
    assert policy.resolve_set12_head_option("sz12") == 0
    assert policy.resolve_set12_head_option("c") == policy.SET12_HEAD_OPTION_C_UNIFIED_G128
    assert policy.resolve_set12_head_option("g128") == policy.SET12_HEAD_OPTION_C_UNIFIED_G128
    assert policy.resolve_set12_head_option("b") == policy.SET12_HEAD_OPTION_B_UNIFIED_G64
    assert policy.resolve_set12_head_option("g64") == policy.SET12_HEAD_OPTION_B_UNIFIED_G64
    assert policy.resolve_set12_head_option("d") == policy.SET12_HEAD_OPTION_D_DUAL_G32_G128
    assert policy.resolve_set12_head_option("dual_g32_g128") == policy.SET12_HEAD_OPTION_D_DUAL_G32_G128
    assert policy.resolve_set12_head_option("a") == policy.SET12_HEAD_OPTION_A_G32_MLE64
    assert policy.resolve_set12_head_option("g32_mle64") == policy.SET12_HEAD_OPTION_A_G32_MLE64

    with pytest.raises(ValueError):
        policy.resolve_set12_head_option("bogus")
    with pytest.raises(ValueError):
        policy.resolve_set12_head_option(99)
    with pytest.raises(ValueError):
        policy.resolve_set12_head_option(True)

    assert policy.set12_t0_group_size_for_option(0) == 0
    assert policy.set12_t0_group_size_for_option(1) == 128
    assert policy.set12_t0_group_size_for_option(2) == 64
    assert policy.set12_t0_group_size_for_option(3) == 128
    assert policy.set12_t0_group_size_for_option(4) == 32


def test_hard_track_a_quality_guard_and_exact_regimes():
    for opt in (1, 2, 3):
        assert policy.allow_t0_k32_shortlist(set12_option=opt, batch_m=1) is True
        assert policy.allow_t0_k32_shortlist(set12_option=opt, batch_m=256) is True
        assert policy.allow_t0_k32_shortlist(set12_option=opt, batch_m=257) is False
    assert policy.allow_t0_k32_shortlist(set12_option=4, batch_m=64) is True
    assert policy.allow_t0_k32_shortlist(set12_option=4, batch_m=65) is False
    assert policy.allow_t0_k32_shortlist(set12_option=0, batch_m=1) is False
    assert policy.allow_t0_k32_shortlist(set12_option=1, batch_m=0) is False

    for bad_kw in (
        {"temperature": 0.1},
        {"temperature": math.nan},
        {"temperature": math.inf},
        {"top_p": 0.95},
        {"top_p": 0.0},
        {"top_p": 1.0001},
        {"top_p": 1.5},
        {"top_p": -0.1},
        {"top_p": math.nan},
        {"top_p": math.inf},
        {"min_p": 0.05},
        {"min_p": -0.01},
        {"min_p": math.nan},
        {"top_k": 33},
        {"top_k": -1},
        {"prompt_logprobs": True},
        {"has_active_grammar": True},
    ):
        assert policy.allow_t0_k32_shortlist(set12_option=1, batch_m=4, **bad_kw) is False

    assert policy.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_k=32) is True
    assert policy.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=None) is True
    assert policy.allow_t0_k32_shortlist(set12_option=1, batch_m=4, top_p=1.0) is True

    assert policy.select_sz12_exact_regime(0, fused_argmax_lse=True) == "skip"
    assert policy.select_sz12_exact_regime(0, fused_argmax_lse=False) == "skip"
    for m in range(1, 9):
        assert policy.select_sz12_exact_regime(m, fused_argmax_lse=True) == f"gemv_b{m}_argmax_lse_rpsg2"
    for m in range(9, 13):
        assert policy.select_sz12_exact_regime(m, fused_argmax_lse=True) == f"gemv_b{m}_argmax_lse_rpsg1"
    for m in (13, 16, 32, 64):
        assert policy.select_sz12_exact_regime(m, fused_argmax_lse=True) == "bm64_8sg_mt1_fused"
    assert policy.select_sz12_exact_regime(128, fused_argmax_lse=True) == "bm128_8sg_1iter_fused"
    assert policy.select_sz12_exact_regime(192, fused_argmax_lse=True) == "bm128_64_asym_8sg_fused"
    assert policy.select_sz12_exact_regime(256, fused_argmax_lse=True) == "bm128_8sg_2iter_fused"
    assert policy.select_sz12_exact_regime(257, fused_argmax_lse=True) == "dram_wx2_or_nax"
    for m in (1, 8, 16):
        assert policy.select_sz12_exact_regime(m, fused_argmax_lse=False) == f"gemv_b{m}"
    for m in (17, 64, 128):
        assert policy.select_sz12_exact_regime(m, fused_argmax_lse=False) == "nax_inline"
    assert policy.select_sz12_exact_regime(192, fused_argmax_lse=False) == "bm128_64_asym_8sg_dram"
    assert policy.select_sz12_exact_regime(256, fused_argmax_lse=False) == "bm128_8sg_2iter_dram"
    assert policy.select_sz12_exact_regime(257, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert policy.select_sz12_exact_regime(288, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert policy.select_sz12_exact_regime(320, fused_argmax_lse=False) == "2dispatch_wx2_bm128_2iter_plus_64x64_tail256"
    assert policy.select_sz12_exact_regime(321, fused_argmax_lse=False) == "nax_inline_multi_y"


def test_head_reexports_and_load_checkpoint_option_a_pure_cpu(monkeypatch, tmp_path: Path):
    """Cover head.py NP-6 re-exports and metal41_engine.load_checkpoint_option_a without MLX/numpy."""
    class _FakeMx(types.ModuleType):
        array = object

    class _FakeMlx(types.ModuleType):
        core: types.ModuleType

    class _FakeNp(types.ModuleType):
        ndarray = object

    fake_mx = _FakeMx("mlx.core")
    fake_mlx_pkg = _FakeMlx("mlx")
    fake_mlx_pkg.core = fake_mx
    fake_np = _FakeNp("numpy")

    head_mod_name = "omlx.patches.deepseek_v41.head"
    prev_head_mod = sys.modules.get(head_mod_name)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    sys.modules.pop(head_mod_name, None)

    try:
        head_mod = importlib.import_module(head_mod_name)
        assert set(head_mod.__all__) == {
            "SET12_HEAD_EXACT_SZ12_ONLY",
            "SET12_HEAD_OPTION_A_G32_MLE64",
            "SET12_HEAD_OPTION_B_UNIFIED_G64",
            "SET12_HEAD_OPTION_C_UNIFIED_G128",
            "SET12_HEAD_OPTION_D_DUAL_G32_G128",
            "allow_t0_k32_shortlist",
            "resolve_set12_head_option",
            "select_sz12_exact_regime",
            "set12_t0_group_size_for_option",
            "shortlist_head_k",
            "shortlist_head_mode",
        }
        assert head_mod.shortlist_head_mode() == "off"
        assert head_mod.shortlist_head_k() == 32
    finally:
        if prev_head_mod is None:
            sys.modules.pop(head_mod_name, None)
        else:
            sys.modules[head_mod_name] = prev_head_mod

    class _FakeIntegrated:
        def __init__(self, accept_opt: bool) -> None:
            self.accept_opt = accept_opt
            self.configured: tuple[int, float] | None = None
            self.group_size = 64
            self.tau = 2.5

        def is_ready(self) -> bool:
            return True

        def set_set12_head_option(self, opt: int, tau: float) -> bool:
            self.configured = (opt, tau)
            return self.accept_opt

        def load_checkpoint_option_a(
            self, model_dir: str, promote_engram: bool, max_layers: int, strict_c4: bool
        ) -> dict[str, object]:
            return {
                "ok": True,
                "model_dir": model_dir,
                "promote_engram": promote_engram,
                "max_layers": max_layers,
                "strict_c4": strict_c4,
            }

        def t0_shortlist_group_size(self) -> int:
            return self.group_size

        def t0_shortlist_tau(self) -> float:
            return self.tau

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated(accept_opt=True)
    res = eng.load_checkpoint_option_a(
        str(tmp_path / "fake-model"),
        promote_engram_to_ram=False,
        max_layers=40,
        strict_dec1_exact_40l_c4=False,
        load_dspark_mtp=False,
        set12_head_option="b",
        t0_shortlist_tau=2.5,
    )
    assert eng._integrated.configured == (policy.SET12_HEAD_OPTION_B_UNIFIED_G64, 2.5)
    assert res["set12_head_option"] == policy.SET12_HEAD_OPTION_B_UNIFIED_G64
    assert res["t0_shortlist_group_size"] == 64
    assert res["t0_shortlist_tau"] == 2.5

    eng_reject = object.__new__(DeepSeekV41Metal41Engine)
    eng_reject._integrated = _FakeIntegrated(accept_opt=False)
    with pytest.raises(RuntimeError, match="rejected before checkpoint load"):
        eng_reject.load_checkpoint_option_a(
            str(tmp_path / "fake-model"),
            promote_engram_to_ram=False,
            max_layers=40,
            strict_dec1_exact_40l_c4=False,
            load_dspark_mtp=False,
            set12_head_option="c",
            t0_shortlist_tau=1.5,
        )


def test_forward_verify_batch_t0_shortlist_forwarding_pure_cpu(monkeypatch):
    """Verify forward_verify_batch forwards all NP-6 T=0 shortlist & sampling args on both paths."""
    captured: list[tuple[str, dict[str, object]]] = []

    class _FakeNpArr:
        def __init__(self, data: object, dtype: object = None) -> None:
            del dtype
            self.shape: tuple[int, ...]
            if isinstance(data, list) and data and isinstance(data[0], list):
                self._data = data
                self.shape = (len(data), len(data[0]))
                self.ndim = 2
                self.size = len(data) * len(data[0])
            else:
                flat = list(data) if isinstance(data, (list, tuple)) else [data]
                self._data = flat
                self.shape = (len(flat),)
                self.ndim = 1
                self.size = len(flat)

        def reshape(self, *shape: int) -> _FakeNpArr:
            if len(shape) == 1 and shape[0] == -1:
                flat = [x for r in self._data for x in r] if self.ndim == 2 else list(self._data)
                return _FakeNpArr(flat)
            return self

        def __getitem__(self, idx: object) -> object:
            return self._data[idx] if isinstance(idx, int) else _FakeNpArr(self._data)

    class _FakeNp(types.ModuleType):
        int32 = "int32"
        uint8 = "uint8"
        float32 = "float32"
        ndarray = _FakeNpArr

        @staticmethod
        def asarray(x: object, dtype: object = None) -> _FakeNpArr:
            return x if isinstance(x, _FakeNpArr) else _FakeNpArr(x, dtype=dtype)

        @staticmethod
        def ascontiguousarray(x: object, dtype: object = None) -> _FakeNpArr:
            return x if isinstance(x, _FakeNpArr) else _FakeNpArr(x, dtype=dtype)

        @staticmethod
        def empty(shape: tuple[int, ...], dtype: object = None) -> _FakeNpArr:
            del dtype
            return _FakeNpArr([] if shape == (0,) else [0])

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: object = None) -> _FakeNpArr:
            del dtype
            n = shape[0] if shape else 0
            return _FakeNpArr([0] * n)

        @staticmethod
        def concatenate(parts: list[_FakeNpArr], axis: int = 0) -> _FakeNpArr:
            del axis
            flat: list[object] = []
            for p in parts:
                flat.extend(p._data)
            return _FakeNpArr(flat)

    class _FakeMx(types.ModuleType):
        float32 = "float32"
        int32 = "int32"

        @staticmethod
        def array(x: object, dtype: object = None) -> object:
            return (x, dtype)

    class _FakeMlx(types.ModuleType):
        core: types.ModuleType

    fake_mx = _FakeMx("mlx.core")
    fake_mlx = _FakeMlx("mlx")
    fake_mlx.core = fake_mx
    fake_np = _FakeNp("numpy")
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    class _FakeIntegrated:
        def has_loaded_weights(self) -> bool:
            return True

        def step_verify_tree_batch(self, **kwargs: object) -> dict[str, object]:
            captured.append(("tree", dict(kwargs)))
            return {"ok": True, "skip_logits": True, "M_out": 0, "output_cols": 0}

        def forward_step(self, **kwargs: object) -> dict[str, object]:
            captured.append(("fwd", dict(kwargs)))
            return {"ok": True, "skip_logits": True, "M_out": 0, "output_cols": 0}

    class _FakeSlot:
        def size(self) -> int:
            return 4

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated()
    eng.grow_kv_slab_if_needed = lambda: None
    eng._resolve_cache_slots = lambda rc, n: ([int(rc[1])], None)
    eng._decode_dspark_hidden = lambda res, b, **kw: None
    eng._decode_step_output = lambda res, shape: None
    eng._advance_cache_offsets = lambda *a, **kw: None
    eng._v41_stoch_cache_sig = None

    # 1. Tree/fused path -> step_verify_tree_batch
    eng.forward_verify_batch(
        [[1, 2], [3, 4]],
        [[_FakeSlot(), 10], [_FakeSlot(), 11]],
        skip_logits=True,
        fused_argmax_lse=True,
        allow_t0_k32_shortlist=True,
        sampling_temperature=0.0,
        sampling_top_p=1.0,
        sampling_min_p=0.0,
        sampling_top_k=16,
        request_prompt_logprobs=False,
        has_active_grammar=False,
    )
    # 2. Non-tree path -> forward_step
    eng.forward_verify_batch(
        [[1, 2], [3, 4]],
        [[_FakeSlot(), 10], [_FakeSlot(), 11]],
        skip_logits=True,
        use_tree_verify=False,
        allow_t0_k32_shortlist=True,
        sampling_temperature=0.25,
        sampling_top_p=0.9,
        sampling_min_p=0.05,
        sampling_top_k=40,
        request_prompt_logprobs=True,
        has_active_grammar=True,
    )
    assert len(captured) == 2
    assert captured[0][0] == "tree"
    assert captured[0][1]["allow_t0_k32_shortlist"] is True
    assert captured[0][1]["sampling_temperature"] == 0.0
    assert captured[0][1]["sampling_top_p"] == 1.0
    assert captured[0][1]["sampling_min_p"] == 0.0
    assert captured[0][1]["sampling_top_k"] == 16
    assert captured[0][1]["request_prompt_logprobs"] is False
    assert captured[0][1]["has_active_grammar"] is False
    assert captured[1][0] == "fwd"
    assert captured[1][1]["allow_t0_k32_shortlist"] is True
    assert captured[1][1]["sampling_temperature"] == 0.25
    assert captured[1][1]["sampling_top_p"] == 0.9
    assert captured[1][1]["sampling_min_p"] == 0.05
    assert captured[1][1]["sampling_top_k"] == 40
    assert captured[1][1]["request_prompt_logprobs"] is True
    assert captured[1][1]["has_active_grammar"] is True
