# SPDX-License-Identifier: MIT
"""Pure-stdlib, zero-third-party-dep NP-8 static contract suite for Linux proof-fleet.

Runs cleanly with `pytest -q --noconftest tests/test_np8_static_cpu.py` with ZERO
numpy, mlx, native `.so`, or GPU dependencies.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import pathlib
import struct
import sys
import tempfile
import types
from typing import Any
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _read(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def _f32_to_ordered_u32(val: float) -> int:
    if not math.isfinite(val):
        val = float("-inf")
    elif val == 0.0:
        val = 0.0
    u = int(struct.unpack("<I", struct.pack("<f", val))[0])
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)


def test_np8_r22_audit_clean_and_catches_mutation() -> None:
    audit_path = REPO_ROOT / "formal/audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_real_code"] = audit_mod
    spec.loader.exec_module(audit_mod)
    assert audit_mod.check_r22_np8_invariants(REPO_ROOT) == []
    with tempfile.TemporaryDirectory(prefix="np8_static_r22_") as td:
        tmp_root = pathlib.Path(td)
        bad_p9 = tmp_root / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
        bad_p9.parent.mkdir(parents=True, exist_ok=True)
        bad_p9.write_text("ro->conf_logits[b] = conf_logits_step0[b];\n", encoding="utf-8")
        findings = audit_mod.check_r22_np8_invariants(tmp_root)
        assert any(f.rule == "R22_NP8_INVARIANTS" for f in findings)


def test_np8_shader_and_runtime_static_contracts() -> None:
    p1 = _read("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal")
    p9 = _read("omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal")
    dspark_h = _read("omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.h")
    dspark_mm = _read("omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm")
    exec_mm = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm")
    abi_h = _read("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h")

    # Q8 MarkovHead kept, Q6 pruned, buffer(10) renamed to conf_logits_unused_addr + dummy_addr
    assert "q8_markov_head_w" in abi_h
    assert "w0_mk_q6" not in p9 and "q6_markov" not in p9.lower()
    assert "conf_logits_step0[" not in p9
    assert "conf_logits_unused_addr" in dspark_h
    assert "conf_logits_unused_addr" in dspark_mm
    assert "dummy_addr, // NP-8: buffer(10) conf_logits_unused" in exec_mm

    # E4M3 NaN guard before FP8 fast path & safe type-only slice for decltype on ragged !full_m tails
    assert "nan_mask == 0u" in p9
    assert "tA_type.slice<BK, BM>(0, 0)" in p9

    # Fail-closed n_ind == 0u on BOTH encode_dspark_mxfp8_indirect call sites
    assert exec_mm.count("if (n_ind == 0u)") >= 2
    assert "encode_dspark_mxfp8_indirect failed (main_proj)" in exec_mm
    assert "encode_dspark_mxfp8_indirect failed (wkv)" in exec_mm

    # Alignment guards, indirect args, and R20 zero bfloat += (mlx#4603) via audit_real_code
    assert "out_indirect_args_ptr" in p1
    assert "vec4_ok = ((P.V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9
    assert "vec4_ok = ((V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9
    audit_path = REPO_ROOT / "formal/audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules["audit_real_code"] = audit_mod
    spec.loader.exec_module(audit_mod)
    assert audit_mod.check_r20_no_metal_bfloat_plus_eq(REPO_ROOT) == []


def test_np8_host_and_scheduler_static_contracts() -> None:
    spec_h = _read("omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h")
    spec_cpp = _read("omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp")
    sched_py = _read("omlx/patches/deepseek_v41/spec_scheduler.py")

    # 2D-RLS layout, Dinkelbach hysteresis/probe, and allow_fixed_m_swap default false
    assert "kRlsNumCells * sizeof(Rls2DCell) == 7040" in spec_h
    assert "kDefaultK0HysteresisLowEce = 1" in spec_h
    assert "kDefaultK0ProbeInterval = 8" in spec_h
    assert "|mean(y - p)| > 0.20" in spec_h
    assert "bool allow_fixed_m_swap = false" in spec_h

    # Finite guard in set_params, smooth ops_ece_ewma trigger, and single-cell reset without lut_epoch_++
    assert "if (std::isfinite(a))" in spec_cpp and "if (std::isfinite(b))" in spec_cpp
    assert "platt_.ops_ece(is_stochastic) > 0.15" in spec_cpp
    assert "platt_.rolling_abs_err(is_stochastic) > 0.15" not in spec_cpp
    assert spec_cpp.count("lut_epoch_++;") == 1

    # spec_scheduler preserves exact multi-depth indices (no filtering non-finite entries!)
    assert "if math.isfinite(float(c))" not in sched_py
    assert sched_py.count("cf = 0.70") >= 4


def test_np8_gpu_test_markers_and_linux_cpu_isolation() -> None:
    for rel in (
        "tests/test_np8_gpu_fifo.py",
        "tests/test_np8_dinkelbach_hierplatt_rls.py",
        "tests/test_o3b_wt2a_native_integration.py",
    ):
        src = _read(rel)
        tree = ast.parse(src, filename=rel)
        has_gpu_mark = False
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "pytestmark":
                        seg = ast.get_source_segment(src, node.value) or ""
                        if "pytest.mark.gpu" in seg:
                            has_gpu_mark = True
        assert has_gpu_mark, f"Missing top-level pytestmark = pytest.mark.gpu in {rel}"

    gpu_src = _read("tests/test_np8_gpu_fifo.py")
    assert 'assert payload["ind_cases"] == 6, payload' in gpu_src
    assert "pytest.mark.skip" not in gpu_src

    cpu_src = _read("tests/test_np8_dinkelbach_hierplatt_rls.py")
    assert "_v41_metal41_ext" not in cpu_src
    assert "load_v41_metal41_extension" not in cpu_src


def test_np8_stdlib_indirect_grid_and_ordered_key_math() -> None:
    # Verify total_acc indirect 8-slot dispatch grid math across ragged & empty cases
    dim, head_dim = 5120, 512
    for total_acc, m_bm, m_sk, w_bm, w_sk in (
        (0, 32, 1, 32, 1),
        (1, 32, 4, 32, 4),
        (7, 32, 1, 32, 1),
        (37, 32, 4, 32, 1),
        (65, 64, 4, 64, 4),
        (192, 64, 2, 32, 4),
    ):
        main_gy = (total_acc + m_bm - 1) // m_bm if total_acc > 0 else 0
        wkv_gy = (total_acc + w_bm - 1) // w_bm if total_acc > 0 else 0
        slots = [
            (total_acc, 1, 1),
            (((total_acc * ((3 * dim) >> 5)) + 7) >> 3, 1, 1),
            ((dim + 63) >> 6, main_gy, m_sk if total_acc > 0 else 0),
            ((((total_acc * dim) >> 2) + 255) >> 8 if (m_sk > 1 and total_acc > 0) else 0, 1, 1),
            (total_acc, 1, 1),
            (((total_acc * (dim >> 5)) + 7) >> 3, 1, 1),
            ((head_dim + 63) >> 6, wkv_gy, w_sk if total_acc > 0 else 0),
            ((((total_acc * head_dim) >> 2) + 255) >> 8 if (w_sk > 1 and total_acc > 0) else 0, 1, 1),
        ]
        if total_acc == 0:
            assert all(0 in g for g in slots)
        else:
            assert slots[2][1] == math.ceil(total_acc / m_bm)
            assert slots[6][1] == math.ceil(total_acc / w_bm)

    # Verify ordered IEEE-754 float->u32 key semantics (-0.0 == +0.0, NaN == -inf, monotonic)
    assert _f32_to_ordered_u32(-0.0) == _f32_to_ordered_u32(0.0)
    assert _f32_to_ordered_u32(float("nan")) == _f32_to_ordered_u32(float("-inf"))
    assert _f32_to_ordered_u32(float("inf")) == _f32_to_ordered_u32(float("-inf"))
    assert _f32_to_ordered_u32(-2.5) < _f32_to_ordered_u32(0.0) < _f32_to_ordered_u32(2.5)


class _FakeArr:
    """Minimal pure-stdlib 1D/2D numeric array matching numpy calls in mtp.py."""

    def __init__(self, data: object) -> None:
        self._data: object = data._data if isinstance(data, _FakeArr) else data
        self.shape: tuple[int, ...]
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            self.ndim = 2
            self.shape = (len(self._data), len(self._data[0]))
            self.size = self.shape[0] * self.shape[1]
        elif isinstance(self._data, list):
            self.ndim = 1
            self.shape = (len(self._data),)
            self.size = len(self._data)
        else:
            self.ndim = 0
            self.shape = ()
            self.size = 0

    def reshape(self, rows: int, cols: int) -> _FakeArr:
        flat: list[object] = []
        if self.ndim == 2 and isinstance(self._data, list):
            for r in self._data:
                if isinstance(r, list):
                    flat.extend(r)
        elif self.ndim == 1 and isinstance(self._data, list):
            flat = list(self._data)
        step = len(flat) // rows if cols == -1 else cols
        return _FakeArr([flat[i : i + step] for i in range(0, len(flat), step)])

    def __getitem__(self, key: object) -> object:
        if isinstance(key, tuple) and self.ndim == 2 and isinstance(self._data, list):
            r, sl = key
            row = self._data[int(r)]
            if isinstance(row, list) and isinstance(sl, slice):
                return _FakeArr(row[sl])
            return row
        if isinstance(self._data, list) and isinstance(key, int):
            return self._data[key]
        raise IndexError(key)

    def tolist(self) -> object:
        return self._data


def test_np8_spec_scheduler_runtime_contracts_stdlib() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    sched_mod = importlib.import_module("omlx.patches.deepseek_v41.spec_scheduler")

    calls: list[tuple[str, tuple[object, ...]]] = []

    class _FakePlatt:
        def __init__(self) -> None:
            self.ece_fb = False
            self.bad_pc = False

        def is_ece_fallback_active(self, is_stoch: bool) -> bool:
            calls.append(("ece_fb", (is_stoch,)))
            return self.ece_fb

        def calibrate(self, c: float, is_stoch: bool, depth_idx: int) -> float:
            calls.append(("cal", (c, is_stoch, depth_idx)))
            return float("nan") if self.bad_pc else max(0.05, min(0.98, c + 0.01 * depth_idx))

        def update(self, rc: float, acc: bool, is_stoch: bool, lr: float, depth: int) -> None:
            calls.append(("upd", (rc, acc, is_stoch, lr, depth)))

    fake_platt = _FakePlatt()

    class _FakeCtrl:
        def __init__(self, *, r_max: int, k0_hysteresis_cycles: int, k0_probe_interval: int) -> None:
            self.r_max = r_max
            self.k0_hysteresis_cycles = k0_hysteresis_cycles
            self.k0_probe_interval = k0_probe_interval

        def platt(self) -> _FakePlatt:
            return fake_platt

        def observe_verify_ms_2d(
            self, b: int, m: int, ctx: int, is_k0: bool, em: float
        ) -> None:
            calls.append(("obs_2d", (b, m, ctx, is_k0, em)))

        def observe_verify_ms(self, m: int, is_k0: bool, em: float) -> None:
            calls.append(("obs_1d", (m, is_k0, em)))

        def observe_cycle_reward(self, rt: float, cm: float, b: int, ctx: int) -> None:
            calls.append(("rew", (rt, cm, b, ctx)))

        def bump_lut_epoch(self) -> None:
            calls.append(("bump", ()))

        def plan_batch(
            self,
            alphas: list[float],
            *,
            is_stochastic: bool,
            use_m_tile_snap: bool,
            r_max_override: int,
            ctx_len: int,
            allow_fixed_m_swap: bool,
        ) -> types.SimpleNamespace:
            calls.append(("plan_batch", (list(alphas), ctx_len, allow_fixed_m_swap)))
            return types.SimpleNamespace(
                r_per_req=[2 for _ in alphas],
                k0_bypass=False,
                m_total=2 * len(alphas),
                m_padded=2 * len(alphas),
                selected_r_cap=r_max_override,
                predicted_tokens_per_ms=1.0,
                expected_tps=1.0,
            )

        def plan_from_confs(
            self,
            confs: list[list[float]],
            *,
            is_stochastic: bool,
            use_m_tile_snap: bool,
            r_max_override: int,
            ctx_len: int,
            allow_fixed_m_swap: bool,
        ) -> types.SimpleNamespace:
            calls.append(("plan_from_confs", ([list(r) for r in confs], ctx_len, allow_fixed_m_swap)))
            return types.SimpleNamespace(
                r_per_req=[2 for _ in confs],
                k0_bypass=False,
                m_total=2 * len(confs),
                m_padded=2 * len(confs),
                selected_r_cap=r_max_override,
                predicted_tokens_per_ms=1.0,
                expected_tps=1.0,
            )

        def select_treespark_policy(self, **_kw: object) -> types.SimpleNamespace:
            calls.append(("ts_pol", (_kw.get("confs"),)))
            return types.SimpleNamespace(
                mode=0,
                n_nodes=1,
                nodes=[],
                depths=[],
                tree_tokens=[],
                fixed_m_active=False,
            )

    class _FakePool:
        def __init__(self, *, max_slots: int, max_threads: int) -> None:
            self.max_slots = max_slots
            self.max_threads = max_threads

        def lookup_mode_a(self, _slot: int, _k: int) -> list[int]:
            return []

        def ingest_tokens(self, _slot: int, _toks: object) -> None:
            return None

        def select_tail(self, _slot: int, _tail: object) -> list[int]:
            return []

    fake_ext = types.SimpleNamespace(
        SASAMSpinPool=_FakePool,
        AdaptiveSpecController=_FakeCtrl,
        SignedContinuousDRR=lambda **_kw: types.SimpleNamespace(),
    )
    def _fake_ts_pol(*_a: object, **kw: object) -> object:
        calls.append(("ts_pol", (kw.get("conf_scores"),)))
        return sched_mod._pctree.TreeSparkPolicyDecision(
            mode="linear_chain",
            target_n=2,
            swap_tail_for_branch=False,
            branch_depth=0,
            realization_independent=True,
        )

    with (
        mock.patch.object(sched_mod, "load_o3b_spec_host", return_value=fake_ext),
        mock.patch.object(
            sched_mod._pctree,
            "select_treespark_policy",
            side_effect=_fake_ts_pol,
        ),
    ):
        sched = sched_mod.SpecBatchScheduler(
            max_slots=16,
            max_threads=4,
            r_max=6,
            k0_hysteresis_cycles=1,
            k0_probe_interval=8,
        )
        assert sched.k0_hysteresis_cycles == 1
        assert sched.k0_probe_interval == 8

        # effective_alphas_for_slots: multi-depth HierPlatt, invalid confs, ECE fallback, non-finite pc
        alphas_ok = sched.effective_alphas_for_slots(
            [0, 1],
            [[0.6, float("nan"), "bad"], []],
            is_stochastic=False,
        )
        assert len(alphas_ok) == 2 and 0.05 <= alphas_ok[0] <= 0.98
        assert any(c[0] == "cal" and c[1][2] == 0 for c in calls)

        fake_platt.ece_fb = True
        alphas_fb = sched.effective_alphas_for_slots([0], [[0.9]], is_stochastic=True)
        assert 0.05 <= alphas_fb[0] <= 0.98

        fake_platt.ece_fb = False
        fake_platt.bad_pc = True
        alphas_nan = sched.effective_alphas_for_slots([0], [[0.8]], is_stochastic=False)
        assert 0.05 <= alphas_nan[0] <= 0.98
        fake_platt.bad_pc = False

        # observe_confidence: valid forwards depth; non-finite skipped
        calls.clear()
        sched.observe_confidence(0.75, True, is_stochastic=False, lr=0.05, depth=3)
        sched.observe_confidence(float("nan"), True, is_stochastic=False, lr=0.05, depth=3)
        assert calls == [("upd", (0.75, True, False, 0.05, 3))]

        # observe_verify_ms: 2D with batch_size, 1D fallback without
        calls.clear()
        sched.observe_verify_ms(8, is_k0=False, elapsed_ms=12.5, batch_size=2, ctx_len=4096)
        sched.observe_verify_ms(8, is_k0=True, elapsed_ms=6.0)
        assert calls == [
            ("obs_2d", (2, 8, 4096, False, 12.5)),
            ("obs_1d", (8, True, 6.0)),
        ]

        # observe_cycle_reward + bump_lut_epoch
        calls.clear()
        sched.observe_cycle_reward(6.0, 10.0, batch_size=2, ctx_len=8192)
        sched.observe_cycle_reward(6.0, 0.2, batch_size=2, ctx_len=8192)
        sched.bump_lut_epoch()
        assert calls == [
            ("rew", (6.0, 10.0, 2, 8192)),
            ("bump", ()),
        ]

        # plan_decode_step: empty, explicit alphas + dirty raw_confs, raw_confs only, neither
        assert sched.plan_decode_step([]).r_per_req == []
        calls.clear()
        sched.plan_decode_step(
            [0],
            alphas=[0.8],
            per_req_raw_confs=[[0.6, float("nan"), "bad"]],
            ctx_len=16384,
            allow_fixed_m_swap=True,
        )
        assert any(c[0] == "plan_batch" and c[1][1] == 16384 and c[1][2] is True for c in calls)
        assert any(c[0] == "ts_pol" and c[1][0] == [0.6, 0.70, 0.70] for c in calls)

        calls.clear()
        sched.plan_decode_step(
            [0],
            per_req_raw_confs=[[0.5, float("inf"), "bad"]],
            ctx_len=4096,
            allow_fixed_m_swap=False,
        )
        assert any(c[0] == "plan_from_confs" and c[1][0] == [[0.5, 0.70, 0.70]] for c in calls)

        calls.clear()
        sched.plan_decode_step([0], ctx_len=0)
        assert any(c[0] == "plan_batch" and c[1][0] == [0.80] for c in calls)


def test_np8_mtp_dspark_mixin_step_contracts_stdlib() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    fake_mx = types.SimpleNamespace(
        int32="int32",
        array=lambda vals, _dtype=None: vals,
    )
    fake_np = types.SimpleNamespace(
        float64="float64",
        ndarray=_FakeArr,
        asarray=lambda x, dtype=None: _FakeArr(x),
        exp=lambda v: math.exp(float(v)),
        clip=lambda v, lo, hi: max(float(lo), min(float(hi), float(v))),
    )
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.__dict__["__path__"] = []
    fake_mlx_pkg.__dict__["core"] = fake_mx
    fake_v41_pkg = types.ModuleType("omlx.patches.deepseek_v41")
    fake_v41_pkg.__dict__["__path__"] = [str(REPO_ROOT / "omlx" / "patches" / "deepseek_v41")]

    stubs: dict[str, object] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "numpy": fake_np,
        "omlx.patches.deepseek_v41": fake_v41_pkg,
        "omlx.patches.deepseek_v41.decode_fused": types.SimpleNamespace(),
        "omlx.patches.deepseek_v41.growth": types.SimpleNamespace(),
        "omlx.patches.deepseek_v41.head": types.SimpleNamespace(
            project_logits=lambda *a, **kw: None,
            project_logits_coarse_q4=lambda *a, **kw: None,
        ),
    }

    with mock.patch.dict(sys.modules, stubs):
        saved_mtp = sys.modules.pop("omlx.patches.deepseek_v41.mtp", None)
        try:
            mtp_mod = importlib.import_module("omlx.patches.deepseek_v41.mtp")
        finally:
            if saved_mtp is not None:
                sys.modules["omlx.patches.deepseek_v41.mtp"] = saved_mtp
            else:
                sys.modules.pop("omlx.patches.deepseek_v41.mtp", None)

    obs_events: list[tuple[str, tuple[object, ...]]] = []

    class _FakeSched:
        def __init__(self, *, legacy_sigs: bool = False, treespark: bool = False) -> None:
            self.legacy_sigs = legacy_sigs
            self.treespark = treespark
            self.controller = types.SimpleNamespace(draft_q4_ms=lambda _b, _k: 1.0)

        def ensure_slot_alpha(self, _s: int) -> None:
            return None

        def plan_decode_step(self, slots: list[int], **kw: object) -> types.SimpleNamespace:
            if self.legacy_sigs and "ctx_len" in kw:
                raise TypeError("legacy plan_decode_step")
            obs_events.append(("plan", (kw.get("ctx_len"),)))
            if self.treespark:
                return types.SimpleNamespace(
                    r_per_req=[3 for _ in slots],
                    k0_bypass=False,
                    mode_a_draft_tokens=[[] for _ in slots],
                    treespark_plans=[types.SimpleNamespace(mode=1, tree_tokens=[10, 11, 12]) for _ in slots],
                )
            return types.SimpleNamespace(
                r_per_req=[3 for _ in slots],
                k0_bypass=False,
                mode_a_draft_tokens=[[] for _ in slots],
                treespark_plans=[None for _ in slots],
            )

        def observe_verify_ms(self, *args: object, **kw: object) -> None:
            if self.legacy_sigs and "batch_size" in kw:
                raise TypeError("legacy observe_verify_ms")
            obs_events.append(("obs_ms", (kw.get("batch_size"), kw.get("ctx_len"))))

        def observe_cycle_reward(
            self, rt: float, cyc_ms: float, *, batch_size: int, ctx_len: int
        ) -> None:
            obs_events.append(("rew", (rt, cyc_ms > 0.0, batch_size, ctx_len)))

        def observe_mode_a_outcome(self, s: int, k_u: int, acc_d: int, is_ma: bool) -> None:
            obs_events.append(("mode_a", (s, k_u, acc_d, is_ma)))

        def observe_acceptance_ema(self, s: int, k_u: int, acc_d: int) -> None:
            obs_events.append(("ema", (s, k_u, acc_d)))

        def observe_confidence(self, c: float, acc: bool, **kw: object) -> None:
            if self.legacy_sigs and "depth" in kw:
                raise TypeError("legacy observe_confidence")
            obs_events.append(("conf", (c, acc, kw.get("depth"))))

    class _FakeDrafter:
        max_draft_len = 5

        def __init__(self, confs: object) -> None:
            self._confs = confs

        def propose(self, *_a: object, **_kw: object) -> types.SimpleNamespace:
            return types.SimpleNamespace(tokens=[[101, 102]], confidences=self._confs)

    class _FakeEng:
        def __init__(self, sched: _FakeSched, confs: object, gpu_ms: float = 10.0) -> None:
            self._sched = sched
            self._drafter = _FakeDrafter(confs)
            self._gpu_ms = gpu_ms
            self._v41_stoch_cache_sig = ((0,), 0.7, 1.0, 0, 0.0, 1, 4, True)

        def dspark_has_native_mtp(self) -> bool:
            return True

        def get_spec_scheduler(self) -> _FakeSched:
            return self._sched

        def get_native_drafter(self) -> _FakeDrafter:
            return self._drafter

        def _resolve_cache_slots(self, _rc: object, _n: int) -> tuple[list[int], int]:
            return ([0], 0)

        def get_slot_pos(self, _s: int) -> int:
            return 100

        def step_treespark_verify_and_commit(self, *_a: object, **_kw: object) -> dict[str, object]:
            return {
                "emitted_tokens": [[10, 11]],
                "accepted_counts": [2],
                "last_accepted_hidden_u16": None,
            }

        def step_speculative_verify_and_draft(self, **kw: object) -> dict[str, object]:
            obs_events.append(("lin_lens", (kw["seq_lens"],)))
            return {
                "gpu_ms": self._gpu_ms,
                "accepted_counts": [2],
                "emitted_tokens": [[10, 11]],
                "next_draft_tokens": [[101, 102]],
                "conf_logits": [[1.0, float("nan")]],
            }

    class _Harness:
        def __init__(self, eng: _FakeEng) -> None:
            self._eng = eng

        def _native_m41_loaded(self) -> _FakeEng:
            return self._eng

        def _native_capture_targets(self) -> list[int]:
            return [39]

        def mtp_native_speculative_cycle(
            self, *args: object, **kwargs: object
        ) -> dict[str, Any]:
            fn: Any = mtp_mod.DSparkMixin.mtp_native_speculative_cycle
            return dict(fn(self, *args, **kwargs))

    class _FakeCache:
        def set_offset(self, _off: int, _arr: object) -> None:
            return None

    # 1. TreeSpark 2D conf_logits (finite + NaN), short 2D row, 1D conf_logits, and None
    for conf_in, expect_c in (
        ([[1.0, float("nan")]], 0.70),
        ([[0.0]], 0.5),
        ([0.0], 0.5),
        (None, 0.85),
    ):
        obs_events.clear()
        h = _Harness(_FakeEng(_FakeSched(treespark=True), conf_in))
        out = h.mtp_native_speculative_cycle(
            [[_FakeCache()]],
            [1],
            prev_drafts=[[10, 11]],
            prev_tree_plans=[([1, 10, 11], [-1, 0, 0])],
            prev_draft_confs=[[0.9, 0.8]],
        )
        assert out["mode"] == "treespark_branching"
        assert out["next_draft_confs"][0][-1] == expect_c
        assert any(e[0] == "plan" and e[1] == (101,) for e in obs_events)
        assert any(e[0] == "conf" and e[1][2] == 0 for e in obs_events)
        assert any(e[0] == "conf" and e[1][2] == 1 for e in obs_events)

    # 2. Stochastic linear path: cand_k_max (2) <= prev_k (4) keeps candidates (seq_len=3)
    obs_events.clear()
    h_lin = _Harness(_FakeEng(_FakeSched(legacy_sigs=False), [[1.0, 2.0]], gpu_ms=10.0))
    out_lin = h_lin.mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [1],
        prev_drafts=[[10, 11]],
        prev_draft_confs=[[0.9, 0.8]],
        temperatures=[0.7],
    )
    assert out_lin["mode"] == "linear_1cb"
    assert ("lin_lens", ([3],)) in obs_events
    assert ("obs_ms", (1, 101)) in obs_events
    assert ("rew", (2.0, True, 1, 101)) in obs_events

    # 3. Stochastic linear path: cand_k_max (2) > prev_k (1) flushes to K=0 (seq_len=1)
    obs_events.clear()
    eng_flush = _FakeEng(_FakeSched(legacy_sigs=True), [[1.0, 2.0]], gpu_ms=10.0)
    eng_flush._v41_stoch_cache_sig = ((0,), 0.7, 1.0, 0, 0.0, 1, 1, True)
    h_flush = _Harness(eng_flush)
    h_flush.mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [1],
        prev_drafts=[[10, 11]],
        prev_draft_confs=[[0.9, 0.8]],
        temperatures=[0.7],
    )
    assert ("lin_lens", ([1],)) in obs_events
    assert ("obs_ms", (None, None)) in obs_events

    # 4. Legacy TypeError fallback for observe_confidence(depth=...) when k_used > 0
    obs_events.clear()
    eng_leg = _FakeEng(_FakeSched(legacy_sigs=True), [[1.0, 2.0]], gpu_ms=10.0)
    h_leg = _Harness(eng_leg)
    h_leg.mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [1],
        prev_drafts=[[10, 11]],
        prev_draft_confs=[[0.9, 0.8]],
        temperatures=[0.0],
    )
    assert any(e[0] == "conf" and e[1][2] is None for e in obs_events)


def test_audit_real_code_r22_np8_invariants_structural(tmp_path: pathlib.Path) -> None:
    audit_path = REPO_ROOT / "formal/audit_real_code.py"
    spec = importlib.util.spec_from_file_location("_np8_audit_real_code", str(audit_path))
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules["_np8_audit_real_code"] = audit_mod
    try:
        spec.loader.exec_module(audit_mod)
    finally:
        sys.modules.pop("_np8_audit_real_code", None)

    # 1. Real repo passes 100% cleanly
    assert audit_mod.check_r22_np8_invariants(REPO_ROOT) == []

    # 2. Missing files MUST fail closed (never silently skip)
    miss_findings = audit_mod.check_r22_np8_invariants(tmp_path)
    assert len(miss_findings) == 8
    assert all(f.rule == "R22_NP8_INVARIANTS" and "Missing required" in f.message for f in miss_findings)

    # 3. _extract_struct_fields handles missing struct and comments/blank lines
    assert audit_mod._extract_struct_fields("int x = 0;", "NoSuchStruct") is None
    parsed = audit_mod._extract_struct_fields(
        "struct V41_ALIGNAS(64) Demo {\n  // comment\n\n  uint64_t a; // trailing\n  uint32_t b;\n};",
        "Demo",
    )
    assert parsed == [("uint64_t", "a"), ("uint32_t", "b")]

    # 4. Mutated files trigger every structural R22_NP8_INVARIANTS check
    def _write(rel: str, txt: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")

    _write(
        "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
        "conf_logits_step0[0];\nw0_mk_q6\nthreadgroup_barrier(mem_flags::mem_device);\n",
    )
    _write(
        "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
        "struct V41ActQuantArgs { uint64_t a; };\nstruct V41DsparkPrepMetaArgs { uint64_t a; };\n",
    )
    _write(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
        "struct V41ActQuantArgsHost { uint32_t a; };\nstruct V41DsparkPrepMetaArgsHost { uint32_t a; };\n",
    )
    _write("omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h", "// missing asserts\n")
    _write(
        "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
        "uint32_t DsparkQ4Dispatcher::encode_dspark_mxfp8_indirect() { dispatchThreadgroupsWithIndirectBuffer:gemm_indirect_addr; }\n",
    )
    _write(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "// missing guards and offsets\n",
    )
    _write("omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h", "// altered\n")
    _write("omlx/patches/deepseek_v41/mtp.py", "# altered\n")

    mut_findings = audit_mod.check_r22_np8_invariants(tmp_path)
    msgs = "\n".join(f.message for f in mut_findings)
    for expected in (
        "conf_logits_step0",
        "Q6 MarkovHead",
        "float4 alignment guard",
        "draft_stride_k/drf_stride",
        "thread_scope_threadgroup fence",
        "8-slot total_acc indirect",
        "V41ActQuantArgs and V41ActQuantArgsHost",
        "V41DsparkPrepMetaArgs and V41DsparkPrepMetaArgsHost",
        "P9DsparkMxfp8IndArgs 128 B",
        "encode_dspark_mxfp8_indirect",
        "main_splitk_fits or wkv_splitk_fits",
        "conf_logits_written",
        "8-slot indirect dispatch offset parity",
        "2D-RLS size",
        "P0 censoring fix",
    ):
        assert expected in msgs, f"missing finding containing {expected!r}"
