# SPDX-License-Identifier: MIT
"""Zero-MLX, zero-numpy, zero-third-party-dep pure-CPU Gate 1b tests for NP-9.

Covers diff lines & branches across all 6 NP-9 Python modules under `--noconftest`:
  1. formal/audit_real_code.py (check_r22_np9_dual_bos0_fail_closed + run_all_checks)
  2. scripts/verify_np9_gpu_fifo.py (_compile_harness + main() CLI/VM safety paths)
  3. omlx/patches/deepseek_v41/spec_scheduler.py (grammar drafting, bitmasks, rollback,
     CanonicalBpeSchemaDrafter, UnifiedVerifyNode, SpecBatchScheduler SAM/EMA/Platt guards)
  4. omlx/patches/mlx_lm_mtp/batch_generator.py (grammar extraction, tenant resolution,
     non-ejection, pending flush before step 0)
  5. omlx/patches/deepseek_v41/metal41_engine.py (vm_watchdog SAM eviction, grammar/filter
     Tree HSD validation & tie truncation, is_graft_det & draft_probs validation)
  6. omlx/patches/deepseek_v41/mtp.py (tenant isolation, grammar Tree HSD routing,
     linear/SAM/k0 bypass, overflow/empty_mask fail-closed, conf_logits, EMA isolation)
  7. Native public symbol contract for ChunkedEpochSAMManager::has_extra_history_for_slot.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import struct
import subprocess
import sys
import threading
import types
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeView:
    """Minimal byte-backed uint32/uint8 view sharing storage with _FakeArray."""

    def __init__(self, arr: _FakeArray, dtype: str, row: int | None = None) -> None:
        self._arr = arr
        self._dtype = dtype
        self._row = row

    def _row_slice(self) -> list[int]:
        if self._arr.ndim == 1 or self._row is None:
            return self._arr._flat
        ro = getattr(self._arr, "_row_offset", 0) + self._row
        r0 = ro * self._arr.shape[1]
        return self._arr._flat[r0 : r0 + self._arr.shape[1]]

    def __getitem__(self, idx: Any) -> Any:
        if self._arr.ndim == 2 and self._row is None:
            return _FakeView(self._arr, self._dtype, row=int(idx))
        if isinstance(idx, slice):
            vals = self.to_list()
            return vals[idx]
        if self._dtype == "uint32":
            ro = getattr(self._arr, "_row_offset", 0) + (self._row or 0)
            r0 = ro * self._arr.shape[1]
            return self._arr._flat[r0 + int(idx)] & 0xFFFFFFFF
        return self.to_list()[int(idx)]

    def __setitem__(self, idx: int, val: int) -> None:
        ro = getattr(self._arr, "_row_offset", 0) + (self._row or 0)
        r0 = ro * self._arr.shape[1]
        u = int(val) & 0xFFFFFFFF
        if u >= 0x80000000:
            u -= 0x100000000
        self._arr._flat[r0 + int(idx)] = u

    def __len__(self) -> int:
        if self._dtype == "uint8":
            return len(self._row_slice()) * 4
        return len(self._row_slice())

    def __iter__(self) -> Any:
        return iter(self.to_list())

    @property
    def size(self) -> int:
        return len(self)

    def to_list(self) -> list[int]:
        data = self._row_slice()
        if self._dtype == "uint32":
            return [int(x) & 0xFFFFFFFF for x in data]
        out: list[int] = []
        for x in data:
            out.extend(struct.pack("<I", int(x) & 0xFFFFFFFF))
        return out

    def view(self, dtype: str) -> _FakeView:
        return _FakeView(self._arr, dtype, row=self._row)


class _FakeArray:
    """Minimal pure-Python stand-in for numpy.ndarray covering NP-9 code paths."""

    def __init__(self, data: Any, shape: tuple[int, ...] | None = None, dtype: str = "float64") -> None:
        self.dtype = dtype
        self._row_offset: int = 0
        self._flat_start: int = 0
        self._flat_len: int | None = None
        if shape is not None:
            self.shape = shape
            self._flat = list(data)
        elif isinstance(data, list) and data and isinstance(data[0], list):
            self.shape = (len(data), len(data[0]))
            self._flat = [x for row in data for x in row]
        elif isinstance(data, (list, tuple)):
            self.shape = (len(data),)
            self._flat = list(data)
        else:
            self.shape = (1,)
            self._flat = [data]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self._flat)

    def __len__(self) -> int:
        if self._flat_len is not None:
            return int(self._flat_len)
        return self.shape[0]

    def copy(self) -> _FakeArray:
        return _FakeArray(list(self._flat), shape=self.shape, dtype=self.dtype)

    def reshape(self, *shape: int) -> _FakeArray:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if -1 in shape:
            known = 1
            for s in shape:
                if s != -1:
                    known *= int(s)
            new_shape = tuple(len(self._flat) // known if s == -1 else int(s) for s in shape)
        else:
            new_shape = tuple(int(s) for s in shape)
        return _FakeArray(list(self._flat), shape=new_shape, dtype=self.dtype)

    def fill(self, value: Any) -> None:
        ro = getattr(self, "_row_offset", 0)
        if ro or (self.ndim == 2 and len(self._flat) != self.shape[0] * self.shape[1]):
            w = self.shape[1]
            for i in range(ro * w, (ro + self.shape[0]) * w):
                self._flat[i] = value
        else:
            self._flat = [value] * len(self._flat)

    def view(self, dtype: str) -> _FakeView:
        return _FakeView(self, dtype, row=None if self.ndim == 2 else 0)

    def tolist(self) -> Any:
        if self.ndim == 2:
            w = self.shape[1]
            return [self._flat[r * w : (r + 1) * w] for r in range(self.shape[0])]
        return list(self._flat)

    def __iter__(self) -> Any:
        if self.ndim == 2:
            w = self.shape[1]
            for r in range(self.shape[0]):
                yield _FakeArray(self._flat[r * w : (r + 1) * w], shape=(w,), dtype=self.dtype)
        else:
            yield from self._flat

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, tuple) and len(idx) == 2 and self.ndim == 2:
            rsel, csel = idx
            w = self.shape[1]
            if isinstance(rsel, slice):
                rows = range(*rsel.indices(self.shape[0]))
                if isinstance(csel, slice):
                    sub = _FakeArray([], shape=(len(rows), w), dtype=self.dtype)
                    sub._flat = self._flat
                    sub._row_offset = rows.start
                    return sub
                return _FakeArray([self._flat[r * w + int(csel)] for r in rows], dtype=self.dtype)
            r = int(rsel)
            if isinstance(csel, slice):
                return _FakeArray(self._flat[r * w : (r + 1) * w][csel], dtype=self.dtype)
            return self._flat[r * w + int(csel)]
        if isinstance(idx, _FakeArray):
            if idx.dtype == "bool":
                return _FakeArray(
                    [v for v, m in zip(self._flat, idx._flat) if m],
                    dtype=self.dtype,
                )
            return _FakeArray([self._flat[int(i)] for i in idx._flat], dtype=self.dtype)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(len(self._flat))
            if step == 1:
                sub = _FakeArray([], shape=(max(0, stop - start),), dtype=self.dtype)
                sub._flat = self._flat
                sub._flat_start = start
                sub._flat_len = max(0, stop - start)
                return sub
            return _FakeArray(self._flat[idx], dtype=self.dtype)
        if self.ndim == 2:
            w = self.shape[1]
            r = int(idx)
            return _FakeArray(self._flat[r * w : (r + 1) * w], shape=(w,), dtype=self.dtype)
        return self._flat[int(idx)]

    def __setitem__(self, idx: Any, val: Any) -> None:
        base = self._flat_start
        length = self._flat_len if self._flat_len is not None else len(self._flat)
        if isinstance(idx, _FakeArray) and idx.dtype == "bool":
            if isinstance(val, _FakeArray):
                it = iter(val._flat)
                for i, m in enumerate(idx._flat[:length]):
                    if m:
                        self._flat[base + i] = next(it)
            else:
                for i, m in enumerate(idx._flat[:length]):
                    if m:
                        self._flat[base + i] = val
        elif isinstance(idx, _FakeArray):
            if isinstance(val, _FakeArray):
                for i, v in zip(idx._flat, val._flat):
                    self._flat[base + int(i)] = v
            else:
                for i in idx._flat:
                    self._flat[base + int(i)] = val
        elif isinstance(idx, slice):
            rng = range(*idx.indices(length))
            if isinstance(val, _FakeArray):
                for i, v in zip(rng, val._flat):
                    self._flat[base + i] = v
            elif isinstance(val, (list, tuple)):
                for i, v in zip(rng, val):
                    self._flat[base + i] = v
            else:
                for i in rng:
                    self._flat[base + i] = val
        else:
            self._flat[base + int(idx)] = val

    def _bin(self, other: Any, fn: Any, dtype: str | None = None) -> _FakeArray:
        base = self._flat_start
        length = self._flat_len if self._flat_len is not None else len(self._flat)
        lhs = self._flat[base : base + length]
        if isinstance(other, _FakeArray):
            obase = other._flat_start
            olen = other._flat_len if other._flat_len is not None else len(other._flat)
            rhs = other._flat[obase : obase + olen]
            vals = [fn(a, b) for a, b in zip(lhs, rhs)]
        else:
            vals = [fn(a, other) for a in lhs]
        return _FakeArray(vals, shape=self.shape, dtype=dtype or self.dtype)

    def __eq__(self, other: object) -> Any:
        return self._bin(other, lambda a, b: a == b, dtype="bool")

    def __lt__(self, other: Any) -> _FakeArray:
        return self._bin(other, lambda a, b: a < b, dtype="bool")

    def __ge__(self, other: Any) -> _FakeArray:
        return self._bin(other, lambda a, b: a >= b, dtype="bool")

    def __mul__(self, other: Any) -> _FakeArray:
        return self._bin(other, lambda a, b: a * b, dtype="float64")

    def __truediv__(self, other: Any) -> _FakeArray:
        return self._bin(other, lambda a, b: a / b, dtype="float64")

    def __sub__(self, other: Any) -> _FakeArray:
        return self._bin(other, lambda a, b: a - b, dtype="float64")

    def __neg__(self) -> _FakeArray:
        return _FakeArray([-a for a in self._flat], shape=self.shape, dtype=self.dtype)

    def astype(self, dtype: str) -> _FakeArray:
        if dtype == "int32":
            return _FakeArray([int(x) for x in self._flat], shape=self.shape, dtype="int32")
        if dtype == "int64":
            return _FakeArray([int(x) for x in self._flat], shape=self.shape, dtype="int64")
        return _FakeArray([float(x) for x in self._flat], shape=self.shape, dtype="float64")


class _Uint32Callable:
    def __call__(self, val: int) -> int:
        return int(val) & 0xFFFFFFFF

    def __eq__(self, other: object) -> bool:
        return other is self or other == "uint32"

    def __hash__(self) -> int:
        return hash("uint32")


class _FakeNpModule(types.ModuleType):
    ndarray = _FakeArray
    int32 = "int32"
    int64 = "int64"
    uint32 = _Uint32Callable()
    uint8 = "uint8"
    float64 = "float64"
    inf = math.inf
    random = SimpleNamespace(
        default_rng=lambda: SimpleNamespace(
            uniform=lambda lo, hi, size: _FakeArray([0.5] * int(size), dtype="float64")
        )
    )

    def asarray(self, obj: Any, dtype: str = "float64") -> _FakeArray:
        if isinstance(obj, _FakeArray):
            return obj.copy()
        if isinstance(obj, list) and obj and isinstance(obj[0], list):
            if dtype in ("int32", "int64"):
                return _FakeArray([[int(x) for x in r] for r in obj], dtype=dtype)
            return _FakeArray([[float(x) for x in r] for r in obj], dtype="float64")
        if dtype in ("int32", "int64"):
            return _FakeArray([int(x) for x in obj], dtype=dtype)
        return _FakeArray([float(x) for x in obj], dtype="float64")

    def ascontiguousarray(self, obj: Any, dtype: str = "float64") -> _FakeArray:
        return self.asarray(obj, dtype=dtype)

    def full(self, shape: Any, fill_value: Any, dtype: str = "float64") -> _FakeArray:
        if isinstance(shape, tuple):
            n = 1
            for s in shape:
                n *= int(s)
            return _FakeArray([fill_value] * n, shape=shape, dtype=dtype)
        return _FakeArray([fill_value] * int(shape), shape=(int(shape),), dtype=dtype)

    def arange(self, n: int, dtype: str = "int64") -> _FakeArray:
        return _FakeArray(list(range(int(n))), shape=(int(n),), dtype=dtype)

    def flatnonzero(self, arr: Any) -> _FakeArray:
        return _FakeArray([i for i, v in enumerate(arr) if int(v) != 0], dtype="int64")

    def unpackbits(self, data: Any, bitorder: str = "little") -> _FakeArray:
        bits: list[int] = []
        for byte in data:
            b = int(byte) & 0xFF
            if bitorder == "little":
                bits.extend((b >> k) & 1 for k in range(8))
            else:
                bits.extend((b >> (7 - k)) & 1 for k in range(8))
        return _FakeArray(bits, dtype="uint8")

    def isfinite(self, arr: _FakeArray) -> _FakeArray:
        return _FakeArray([math.isfinite(float(x)) for x in arr._flat], shape=arr.shape, dtype="bool")

    def any(self, arr: _FakeArray) -> bool:
        return any(bool(x) for x in arr._flat)

    def max(self, arr: _FakeArray) -> float:
        return float(max(arr._flat))

    def sum(self, arr: _FakeArray) -> float:
        return float(sum(arr._flat))

    def where(self, cond: _FakeArray, a: Any, b: Any) -> _FakeArray:
        out: list[Any] = []
        for i, m in enumerate(cond._flat):
            va = a._flat[i] if isinstance(a, _FakeArray) else a
            vb = b._flat[i] if isinstance(b, _FakeArray) else b
            out.append(va if m else vb)
        return _FakeArray(out, shape=cond.shape, dtype="float64")

    def lexsort(self, keys: tuple[_FakeArray, _FakeArray]) -> _FakeArray:
        secondary, primary = keys
        order = sorted(
            range(len(primary._flat)),
            key=lambda i: (primary._flat[i], secondary._flat[i]),
        )
        return _FakeArray(order, dtype="int64")

    def exp(self, x: Any) -> Any:
        if isinstance(x, _FakeArray):
            return _FakeArray(
                [0.0 if v == -math.inf else math.exp(min(float(v), 700.0)) for v in x._flat],
                shape=x.shape,
                dtype="float64",
            )
        return math.exp(min(float(x), 700.0))

    def clip(self, x: float, lo: float, hi: float) -> float:
        return max(float(lo), min(float(x), float(hi)))

    def cumsum(self, arr: _FakeArray) -> _FakeArray:
        out: list[float] = []
        acc = 0.0
        for v in arr._flat:
            acc += float(v)
            out.append(acc)
        return _FakeArray(out, dtype="float64")

    def concatenate(self, parts: tuple[Any, Any]) -> _FakeArray:
        vals: list[float] = []
        for p in parts:
            if isinstance(p, _FakeArray):
                vals.extend(float(x) for x in p._flat)
            else:
                vals.extend(float(x) for x in p)
        return _FakeArray(vals, dtype="float64")

    def argsort(self, arr: _FakeArray) -> _FakeArray:
        order = sorted(range(len(arr._flat)), key=lambda i: arr._flat[i])
        return _FakeArray(order, dtype="int64")


class _FakeMxModule(types.ModuleType):
    int32 = "int32"

    def array(self, vals: Any, dtype: Any = None) -> tuple[Any, Any]:
        return (list(vals), dtype)


class _FakeMlxPkg(types.ModuleType):
    core: types.ModuleType


def _install_fake_np_mx(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakeNpModule, _FakeMxModule]:
    fake_np = _FakeNpModule("numpy")
    fake_mx = _FakeMxModule("mlx.core")
    fake_mlx = _FakeMlxPkg("mlx")
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    return fake_np, fake_mx


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_np9_audit_r22_dual_bos0_fail_closed(tmp_path: Path) -> None:
    """Exercise all branches of check_r22_np9_dual_bos0_fail_closed and run_all_checks."""
    arc = _load_module("formal.audit_real_code", "formal/audit_real_code.py")
    live = arc.run_all_checks(REPO_ROOT, check_git=False)
    assert [f for f in live if f.rule == "R22_NP9_DUAL_BOS0_FAIL_CLOSED"] == []

    # Missing shader returns []
    assert arc.check_r22_np9_dual_bos0_fail_closed(tmp_path / "missing") == []

    def _write_p9(sub: str, text: str) -> Path:
        root = tmp_path / sub
        p = root / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return root

    clean_root = _write_p9(
        "clean",
        "sh_win[0] = (!isfinite(gm) || gi == 0xFFFFFFFFu) ? kP9InvalidTokenSentinel : int32_t(gi);\n"
        "if (!isfinite(z_max)) {\n"
        "    if (tid == 0u) { out_tok[r] = kP9InvalidTokenSentinel; status |= kP9ReadoutFlagEmptyMask; }\n"
        "}\n",
    )
    assert arc.check_r22_np9_dual_bos0_fail_closed(clean_root) == []

    bos0_root = _write_p9(
        "bos0",
        "// comment ignored\n"
        "sh_win[0] = (gi == 0xFFFFFFFFu) ? 0 : int32_t(gi);\n"
        "/* missing z_max guard */\n",
    )
    f_bos0 = arc.check_r22_np9_dual_bos0_fail_closed(bos0_root)
    assert len(f_bos0) == 2
    assert any("inverse_cdf" in f.message for f in f_bos0)
    assert any("guard missing" in f.message for f in f_bos0)

    miss_flag_root = _write_p9(
        "miss_flag",
        "if (!isfinite(z_max)) { out_tok[r] = 0; }\n",
    )
    f_mf = arc.check_r22_np9_dual_bos0_fail_closed(miss_flag_root)
    assert len(f_mf) == 1
    assert "kP9ReadoutFlagEmptyMask" in f_mf[0].message

    assign0_root = _write_p9(
        "assign0_live",
        "if (!isfinite(z_max)) {\n"
        "    const int x = kP9InvalidTokenSentinel;\n"
        "    status |= kP9ReadoutFlagEmptyMask;\n"
        "    out_tok[r] = 0;\n"
        "}\n",
    )
    f_a0 = arc.check_r22_np9_dual_bos0_fail_closed(assign0_root)
    assert len(f_a0) == 1
    assert "assigns silent BOS 0" in f_a0[0].message


def test_np9_verify_gpu_fifo_script_cpu_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise scripts/verify_np9_gpu_fifo.py CLI, compile-only, VAL=0/1 JSON & VM safety checks on CPU."""
    mod = _load_module("verify_np9_gpu_fifo", "scripts/verify_np9_gpu_fifo.py")

    cmds: list[list[str]] = []

    def _fake_run_ok(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        if _kw.get("capture_output"):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"all_pass": True}), stderr="")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", _fake_run_ok)
    monkeypatch.setattr(sys, "argv", ["verify_np9_gpu_fifo.py", "--compile-only"])
    assert mod.main() == 0
    assert "COMPILE_ONLY PASS" in capsys.readouterr().out
    assert cmds and cmds[0][0] == "clang++"

    class _FakeVmMod(types.ModuleType):
        read_vm_gib: Any

    fake_vm_mod = _FakeVmMod("formal.silicon.vm_watchdog")
    vm_seq = iter(
        [
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.2, "wired_gib": 12.0},
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.2, "wired_gib": 11.0},
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.3, "wired_gib": 13.0},
        ]
    )

    def _read_vm() -> dict[str, float]:
        return next(vm_seq)

    fake_vm_mod.read_vm_gib = _read_vm
    monkeypatch.setitem(sys.modules, "formal.silicon.vm_watchdog", fake_vm_mod)

    out_json = tmp_path / "sub" / "np9.json"
    monkeypatch.setattr(sys, "argv", ["verify_np9_gpu_fifo.py", "--out-json", str(out_json)])
    assert mod.main() == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["val_0"]["all_pass"] is True
    assert saved["val_1"]["peak_wired_gib"] == 13.0

    # Nonzero return code path
    vm_seq_rc2 = iter(
        [
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
        ]
    )
    fake_vm_mod.read_vm_gib = lambda: next(vm_seq_rc2)

    def _fake_run_rc2(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if _kw.get("capture_output"):
            return subprocess.CompletedProcess(cmd, 2, stdout="oops", stderr="bad")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", _fake_run_rc2)
    monkeypatch.setattr(sys, "argv", ["verify_np9_gpu_fifo.py"])
    assert mod.main() == 2

    # all_pass == False path
    def _fake_run_fail_pass(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if _kw.get("capture_output"):
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"all_pass": False}), stderr="")
        return subprocess.CompletedProcess(cmd, 0)

    vm_seq2 = iter(
        [
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
        ]
    )
    fake_vm_mod.read_vm_gib = lambda: next(vm_seq2)
    monkeypatch.setattr(mod.subprocess, "run", _fake_run_fail_pass)
    with pytest.raises(RuntimeError, match="verification failed"):
        mod.main()

    # VM safety violation path (pageouts_delta > 0)
    vm_seq3 = iter(
        [
            {"pageouts": 0, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
            {"pageouts": 1, "swapouts": 0, "compressor_gib": 1.0, "wired_gib": 10.0},
        ]
    )
    fake_vm_mod.read_vm_gib = lambda: next(vm_seq3)
    monkeypatch.setattr(mod.subprocess, "run", _fake_run_ok)
    with pytest.raises(RuntimeError, match="VM safety failed"):
        mod.main()


def test_np9_spec_scheduler_pure_cpu_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all NP-9 helpers & SpecBatchScheduler guards in spec_scheduler.py without numpy/MLX."""
    _install_fake_np_mx(monkeypatch)
    monkeypatch.delitem(sys.modules, "omlx.patches.deepseek_v41.spec_scheduler", raising=False)
    ss = importlib.import_module("omlx.patches.deepseek_v41.spec_scheduler")

    # Early exits
    assert ss.extract_grammar_forced_prefix_draft(None) == ([], [], True)
    assert ss.extract_grammar_forced_prefix_draft(SimpleNamespace(matcher=None)) == ([], [], True)
    term_m = SimpleNamespace(is_terminated=lambda: True)
    assert ss.extract_grammar_forced_prefix_draft(SimpleNamespace(matcher=term_m, is_terminated=False)) == ([], [], True)

    class _FakeMatcher:
        def __init__(self, masks: list[list[int]], *, stop_ids: tuple[int, ...] = (2,), accept_ok: bool = True) -> None:
            self._masks = masks
            self._pos = 0
            self.stop_token_ids = stop_ids
            self.rollbacks: list[int] = []
            self.accepted: list[int] = []
            self._accept_ok = accept_ok
            self._completed = False

        def is_terminated(self) -> bool:
            return self._pos >= len(self._masks)

        def is_completed(self) -> bool:
            return self._completed

        def fill_next_token_bitmask(self, bm: _FakeArray) -> None:
            row = self._masks[self._pos]
            for i, w in enumerate(row):
                bm._flat[i] = w

        def accept_token(self, tok: int) -> bool:
            if not self._accept_ok:
                return False
            self.accepted.append(int(tok))
            self._pos += 1
            return True

        def rollback(self, count: int) -> None:
            self.rollbacks.append(int(count))
            self._pos = max(0, self._pos - int(count))

    # Strict |L|=1, drafter object, callable, sequence, stop masking, and rollback
    m1 = _FakeMatcher([[1 << 5 | (1 << 2)], [1 << 7 | (1 << 9)], [1 << 11 | (1 << 12)]], stop_ids=(2,))
    gp1 = SimpleNamespace(matcher=m1, is_terminated=False)
    drafter = ss.CanonicalBpeSchemaDrafter({"a": 7, "b": 11, "x": 1}, schema_keys=["a", ""], extra_pieces=["b", "", "miss", "a"])
    toks, flags, all_l1 = ss.extract_grammar_forced_prefix_draft(
        gp1,
        canonical_bpe_tokens=drafter,
        max_tokens=4,
        vocab_size=30,
    )
    assert toks == [5, 7, 11]
    assert flags == [1, 1, 1]
    assert all_l1 is False
    assert m1.rollbacks == [3]

    # Callable + sequence + reject + empty mask
    m_call = _FakeMatcher([[0b11000]])
    t2, f2, _ = ss.extract_grammar_forced_prefix_draft(
        SimpleNamespace(matcher=m_call, is_terminated=False),
        canonical_bpe_tokens=lambda step, words, drafted: 3,
        max_tokens=2,
        vocab_size=32,
    )
    assert t2 == [3] and f2 == [1]

    m_seq = _FakeMatcher([[0b11000], [0b11000]])
    t3, _, _ = ss.extract_grammar_forced_prefix_draft(
        SimpleNamespace(matcher=m_seq, is_terminated=False),
        canonical_bpe_tokens=[4],
        max_tokens=2,
        vocab_size=32,
    )
    assert t3 == [4]

    m_empty = _FakeMatcher([[0]])
    assert ss.extract_grammar_forced_prefix_draft(
        SimpleNamespace(matcher=m_empty, is_terminated=False),
        max_tokens=2,
        vocab_size=32,
    ) == ([], [], True)

    m_rej = _FakeMatcher([[1 << 4]], accept_ok=False)
    assert ss.extract_grammar_forced_prefix_draft(
        SimpleNamespace(matcher=m_rej, is_terminated=False),
        max_tokens=2,
        vocab_size=32,
    ) == ([], [], True)

    m_no_cand = _FakeMatcher([[0b11000]])
    assert ss.extract_grammar_forced_prefix_draft(
        SimpleNamespace(matcher=m_no_cand, is_terminated=False),
        max_tokens=2,
        vocab_size=32,
    ) == ([], [], True)

    # build_speculative_grammar_bitmask_rows (active, inactive, dead branch, rollback)
    m_bm = _FakeMatcher([[0b111111], [0b111111], [0b111111]], stop_ids=(2,))
    bm_arr, row_act = ss.build_speculative_grammar_bitmask_rows(
        [SimpleNamespace(matcher=m_bm, is_terminated=False), None],
        [[1, 3, 4], [5]],
        vocab_size=30,
    )
    assert bm_arr.shape == (4, 1)
    assert row_act == [1, 1, 1, 0]
    assert m_bm.rollbacks == [2]

    m_dead = _FakeMatcher([[0b1111]], accept_ok=False)
    _, row_act_dead = ss.build_speculative_grammar_bitmask_rows(
        [SimpleNamespace(matcher=m_dead, is_terminated=False)],
        [[1, 2, 3]],
        vocab_size=32,
    )
    assert row_act_dead == [1, 0, 0]

    # sync_grammar_matcher_after_verify
    assert ss.sync_grammar_matcher_after_verify(None, [1]) is True
    m_sync = _FakeMatcher([[1], [1], [1]])
    gp_sync = SimpleNamespace(
        matcher=m_sync,
        _speculative=[(1, False), (2, True)],
        _committed=3,
        _pending=True,
        _terminated=False,
        is_terminated=False,
    )
    assert ss.sync_grammar_matcher_after_verify(gp_sync, [10], rollback_count=2) is True
    assert gp_sync._committed == 3
    assert gp_sync._pending is False
    assert ss.sync_grammar_matcher_after_verify(gp_sync, [-1]) is False
    m_bad = _FakeMatcher([[1]], accept_ok=False)
    assert ss.sync_grammar_matcher_after_verify(SimpleNamespace(matcher=m_bad, is_terminated=False), [9]) is False
    seen_fb: list[int] = []
    gp_fb = SimpleNamespace(matcher=None, is_terminated=False, accept_token=seen_fb.append)
    assert ss.sync_grammar_matcher_after_verify(gp_fb, [42]) is True
    assert seen_fb == [42]

    node = ss.UnifiedVerifyNode(token_id=7, parent=-1, is_spine_first=True, is_graft_det=True)
    assert node.is_graft_det is True

    # SpecBatchScheduler NP-9 methods
    class _FakePool:
        def __init__(self, max_slots: int, max_threads: int) -> None:
            self.slabs = 0
            self.prompts: dict[int, tuple[str, list[int]]] = {}
            self.evicted = 0

        def set_active_kv_slabs(self, n: int) -> None:
            self.slabs = n

        def set_slot_prompt(self, sid: int, tid: str, toks: list[int]) -> None:
            self.prompts[sid] = (tid, toks)

        def clear_slot(self, sid: int) -> None:
            self.prompts.pop(sid, None)

        def evict_sam_for_pressure(self, target_bytes: int) -> int:
            self.evicted = target_bytes
            return target_bytes

        def chunked_sam_stats(self) -> dict[str, int]:
            return {"slabs": self.slabs}

    class _FakeCtrl:
        def __init__(self, **kw: Any) -> None:
            self.platt = SimpleNamespace(update=lambda *a, **k: None)

    fake_ext = SimpleNamespace(
        SASAMSpinPool=_FakePool,
        AdaptiveSpecController=_FakeCtrl,
        ReservationFCFSQueue=lambda **kw: SimpleNamespace(**kw),
        SignedContinuousDRR=lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setattr(ss, "load_o3b_spec_host", lambda: fake_ext)
    sched = ss.SpecBatchScheduler(max_slots=4, active_kv_slabs=3)
    assert sched.chunked_sam_stats() == {"slabs": 3}
    sched.set_active_kv_slabs(4)
    assert sched.chunked_sam_stats() == {"slabs": 4}
    with pytest.raises(ValueError, match="non-empty authenticated tenant_id"):
        sched.register_slot(0, "   ", [1, 2])
    sched.register_slot(0, "tenant-a", [1, 2])
    assert sched.evict_sam_on_vm_pressure(math.nan, 10.0) == 0
    assert sched.evict_sam_on_vm_pressure(15.0, 10.0) == 0
    assert sched.evict_sam_on_vm_pressure(9.0, 10.0) > 0
    a0 = sched.ensure_slot_alpha(0)
    assert sched.observe_acceptance_ema(0, 4, 4, draft_source="GRAMMAR_FORCED") == a0
    assert sched.observe_acceptance_ema(0, 4, 4, draft_source="SA_SAM_WORKSPACE") == a0
    platt_calls: list[Any] = []
    sched.controller.platt.update = lambda *a, **k: platt_calls.append((a, k))
    sched.observe_confidence(0.9, True, is_stochastic=False, draft_source="GRAMMAR_FORCED")
    sched.observe_confidence(0.9, True, is_stochastic=False, draft_source="SA_SAM_WORKSPACE")
    assert platt_calls == []


def test_np9_batch_generator_pure_cpu_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise NP-9 grammar extraction, tenant isolation, non-ejection & flush in batch_generator.py."""
    _install_fake_np_mx(monkeypatch)

    class _FakeGrammarProc:
        def __init__(self, pending: bool = False) -> None:
            self.pending = pending
            self.accepted: list[int] = []

        def accept_token(self, tok: int) -> None:
            self.accepted.append(tok)
            self.pending = False

    class _FakeGramMod(types.ModuleType):
        GrammarConstraintProcessor = _FakeGrammarProc

    fake_gram_mod = _FakeGramMod("omlx.api.grammar")
    monkeypatch.setitem(sys.modules, "omlx.api.grammar", fake_gram_mod)
    monkeypatch.delitem(sys.modules, "omlx.patches.mlx_lm_mtp.batch_generator", raising=False)
    bg = importlib.import_module("omlx.patches.mlx_lm_mtp.batch_generator")

    assert bg._extract_grammar_processors_per_row(SimpleNamespace(fallback_logits_processors=[object()]), 2) == ([None, None], True)
    assert bg._extract_grammar_processors_per_row(SimpleNamespace(logits_processors=None), 2) == ([None, None], False)
    assert bg._extract_grammar_processors_per_row(SimpleNamespace(logits_processors=object()), 2) == ([None, None], True)

    gp0 = _FakeGrammarProc(pending=True)
    rows, has_other = bg._extract_grammar_processors_per_row(
        SimpleNamespace(logits_processors=[[gp0], None, [object()]]), 3
    )
    assert rows == [gp0, None, None]
    assert has_other is True

    _, has_dup = bg._extract_grammar_processors_per_row(
        SimpleNamespace(logits_processors=[[gp0, _FakeGrammarProc()]]), 1
    )
    assert has_dup is True

    assert bg._resolve_authenticated_tenant_ids(SimpleNamespace(tenant_ids=["t1", ""]), ["u1", "u2"]) == ["t1", "uid:u2"]
    assert bg._resolve_authenticated_tenant_ids(SimpleNamespace(user_ids={"u1": "u-1"}), ["u1", "u2"]) == ["u-1", "uid:u2"]
    assert bg._has_nonempty_logits_processors(SimpleNamespace(uids=(), fallback_logits_processors=[1])) is True
    assert bg._has_nonempty_logits_processors(SimpleNamespace(uids=("u1",), logits_processors=[[gp0]])) is False

    monkeypatch.setattr(bg, "_native_metal41_spec_host", lambda gb: (SimpleNamespace(), SimpleNamespace()))
    captured: dict[str, Any] = {}

    class _FakeHost:
        _omlx_dspark_decode_enabled = True

        def mtp_native_speculative_cycle(self, row_caches: Any, anchors: Any, **kw: Any) -> dict[str, Any]:
            captured.update(kw)
            return {
                "emitted_tokens": [[42]],
                "accepted_counts": [1],
                "next_drafts": [[]],
                "next_draft_confs": [[0.7]],
                "next_tree_plans": [None],
                "next_draft_ids": [None],
                "next_draft_probs": [None],
            }

    fake_host = _FakeHost()
    fake_eng = SimpleNamespace(
        _spec_scheduler=None,
        _resolve_cache_slots=lambda rc, n: ([0], None),
    )
    monkeypatch.setattr(bg, "_native_metal41_spec_host", lambda gb: (fake_host, fake_eng))
    monkeypatch.setattr(bg, "_sampler_filter_params_for_row", lambda gb, i: (0.0, 1.0, 0, 0.0, 1))
    monkeypatch.setattr(bg, "_sampler_temperature_for_row", lambda gb, i: 0.0)
    monkeypatch.setattr(bg, "_resolve_eos_token_id", lambda gb, h: 2)
    monkeypatch.setattr(bg, "_has_xtc_sampler", lambda gb: False)
    st = SimpleNamespace(
        last_tokens={10: 7},
        registered_slots={10: 0},
        queues={10: deque()},
        drafts={},
        tree_plans={},
        draft_confs={},
        draft_ids={},
        draft_probs={},
    )
    class _FakeGenBatch:
        Response = SimpleNamespace

    gb: Any = _FakeGenBatch()
    gb.uids = [10]
    gb.tenant_ids = ["acct-9"]
    gb.logits_processors = [[gp0]]
    gb.prompt_cache = [[SimpleNamespace(offset=1)]]
    gb._prompt_tokens = [[1, 2]]
    gb._next_tokens = None
    gb.tokens = [[7]]
    gb.max_tokens = [32]
    gb._num_tokens = [1]
    gb.eos_token_id = 2
    gb._omlx_native_spec_state = st
    gb.return_logprobs = False
    gb.progress_callback = None
    gb._has_finished = False
    gb.prompt_progress_callback = None
    gb._cache_mgr = None
    gb.filter_fn = None
    gb.uid_to_prompt_len = {}
    gb.samplers = None
    bg._try_native_metal41_speculative_next(gb)
    assert gp0.accepted == [7]
    assert captured["tenant_ids"] == ["acct-9"]
    assert captured["grammar_processors"] == [gp0]
    assert bg._has_nonempty_logits_processors(gb) is False


def test_np9_metal41_engine_pure_cpu_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise NP-9 vm_watchdog eviction, Tree HSD grammar/filter/tie-truncation & validation in metal41_engine.py."""
    fake_np, _ = _install_fake_np_mx(monkeypatch)
    eng_mod = importlib.import_module("omlx.patches.deepseek_v41.metal41_engine")
    eng = object.__new__(eng_mod.DeepSeekV41Metal41Engine)
    eng._state_lock = threading.Lock()
    eng._slot_generations = {}
    evict_calls: list[tuple[float, float]] = []
    slab_calls: list[int] = []
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._v41_stoch_cache_sig = None
    eng._spec_scheduler = SimpleNamespace(
        admission=SimpleNamespace(total_kv_pages=1024),
        evict_sam_on_vm_pressure=lambda free, floor: evict_calls.append((free, floor)),
        set_active_kv_slabs=lambda n: slab_calls.append(n),
    )
    eng._kv_slab_cache = (1, 4, 0, 0)
    eng._integrated = SimpleNamespace(
        is_ready=lambda: True,
        residency_summary=lambda: {"active_kv_slabs": 1, "max_kv_slabs": 4, "free_kv_pages": 0, "n_kv_pages_cap": 1024},
        reservation_fcfs_stats=lambda: {"active_kv_slabs": 1, "max_kv_slabs": 4, "free_kv_pages": 0, "n_kv_pages_cap": 1024},
        grow_kv_slab_if_needed=lambda: {"grew": True, "active_kv_slabs": 2, "n_kv_pages_cap": 2048},
        get_slot_pos=lambda s: 0,
        step_speculative_verify_and_draft=lambda **kw: {
            "ok": True,
            "emitted_tokens": [[1]],
            "accepted_counts": [1],
            "empty_mask": True,
            "readout_status_flags": 4,
        },
        step_verify_tree_batch=lambda **kw: {
            "ok": True,
            "logits": fake_np.asarray([[1.0, 1.0, 0.5, -2.0], [1.0, 0.8, 0.5, -2.0]], dtype="float64"),
            "output_array": fake_np.asarray([[1.0, 1.0, 0.5, -2.0], [1.0, 0.8, 0.5, -2.0]], dtype="float64"),
        },
        commit_verify_accepted=lambda *a, **k: {"ok": True},
        dspark_append_context=lambda *a, **k: {"ok": True},
    )
    monkeypatch.setattr(eng_mod, "query_system_free_ram_gib", lambda: 1.0)
    monkeypatch.setattr(eng_mod, "vm_watchdog_min_free_ram_gib", lambda s: 100.0)
    low_res = eng.grow_kv_slab_if_needed()
    assert low_res["grew"] is False
    assert low_res["reason"] == "vm_watchdog_floor"
    assert evict_calls == [(1.0, 100.0)]

    monkeypatch.setattr(eng_mod, "vm_watchdog_min_free_ram_gib", lambda s: 1.0)
    monkeypatch.setattr(eng_mod, "query_system_free_ram_gib", lambda: 500.0)
    high_res = eng.grow_kv_slab_if_needed()
    assert high_res["grew"] is True
    assert slab_calls == [2]

    # Exercise get_spec_scheduler active_kv_slabs wiring (line 1594)
    seen_ss_kw: dict[str, Any] = {}
    eng._spec_scheduler = None
    fake_ss_mod = types.ModuleType("omlx.patches.deepseek_v41.spec_scheduler")
    fake_ss_mod.__dict__["SpecBatchScheduler"] = lambda **kw: (seen_ss_kw.update(kw), SimpleNamespace(**kw))[1]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "omlx.patches.deepseek_v41.spec_scheduler", fake_ss_mod)
        eng.get_spec_scheduler()
    assert seen_ss_kw["active_kv_slabs"] == 1
    eng._spec_scheduler = SimpleNamespace(
        admission=SimpleNamespace(total_kv_pages=1024),
        evict_sam_on_vm_pressure=lambda free, floor: evict_calls.append((free, floor)),
        set_active_kv_slabs=lambda n: slab_calls.append(n),
    )

    s_res = eng.step_speculative_verify_and_draft(
        active_slots=[0],
        draft_tokens=[1],
        seq_lens=[1],
        seq_start_pos=[0],
        grammar_active=True,
        grammar_bitmask=[[1]],
        grammar_row_active=[1],
    )
    assert s_res["empty_mask"] is True
    assert s_res["readout_status_flags"] == 4

    class _FakeSpecExt:
        def tree_hsd_verify_step(self, **kw: Any) -> Any:
            return SimpleNamespace(accepted_nodes=[0, 1], bonus_token=2, graft_terminated=False)

    fake_spec_host_mod = types.ModuleType("omlx.patches.deepseek_v41.spec_scheduler")
    fake_spec_host_mod.__dict__["load_o3b_spec_host"] = lambda: _FakeSpecExt()
    monkeypatch.setitem(
        sys.modules, "omlx.patches.deepseek_v41.spec_scheduler", fake_spec_host_mod
    )

    # step_treespark_verify_and_commit validation & filtering branches
    vnode = SimpleNamespace(token_id=1, parent=-1, is_spine_first=True, is_graft_det=False)
    vnode2 = SimpleNamespace(token_id=2, parent=0, is_spine_first=True, is_graft_det=True)
    with pytest.raises(ValueError, match="verify_nodes batch length mismatch"):
        eng.step_treespark_verify_and_commit([0], verify_nodes=[])
    with pytest.raises(ValueError, match="requires non-optional is_graft_det"):
        eng.step_treespark_verify_and_commit([0], [[1, 2]], [[-1, 0]], temperature=1.0)
    with pytest.raises(ValueError, match="is_graft_det batch length mismatch"):
        eng.step_treespark_verify_and_commit([0], [[1, 2]], [[-1, 0]], temperature=1.0, is_graft_det=[])
    with pytest.raises(ValueError, match="grammar_row_active length"):
        eng.step_treespark_verify_and_commit(
            [0],
            verify_nodes=[[vnode, vnode2]],
            temperature=1.0,
            grammar_row_active=[1],
        )

    eng.step_treespark_verify_and_commit(
        [0],
        verify_nodes=[[vnode, vnode2]],
        temperature=1.0,
        top_p=0.5,
        top_k=2,
        min_p=0.1,
        min_tokens_to_keep=1,
        grammar_bitmask=[[0b1111], [0b1111]],
        grammar_row_active=[1, 1],
    )
    # Also exercise non-truncated top_p tie retention + draft_ids/draft_probs populated + valid normalized Q
    eng.step_treespark_verify_and_commit(
        [0],
        [[1, 2]],
        [[-1, 0]],
        temperature=1.0,
        top_p=0.4,
        top_k=0,
        min_p=0.0,
        min_tokens_to_keep=1,
        is_graft_det=[[0, 0]],
        draft_ids=[[[1], [2]]],
        draft_probs=[[[1.0], [1.0]]],
    )
    # Also exercise vocab_v > v_lim (short bitmask row truncated cleanly) and filtered empty
    eng._integrated.step_verify_tree_batch = lambda **kw: {
        "ok": True,
        "output_array": fake_np.asarray([[1.0] * 40, [0.5] * 40], dtype="float64"),
    }
    eng.step_treespark_verify_and_commit(
        [0],
        verify_nodes=[[vnode, vnode2]],
        temperature=1.0,
        top_p=0.4,
        top_k=0,
        min_p=0.5,
        grammar_bitmask=[[0b1111], [0b1111]],
        grammar_row_active=[1, 1],
    )
    eng._integrated.step_verify_tree_batch = lambda **kw: {
        "ok": True,
        "output_array": fake_np.asarray([[1.0, 1.0, 0.5, -2.0], [1.0, 0.8, 0.5, -2.0]], dtype="float64"),
    }
    # Empty grammar mask fail-closed
    with pytest.raises(RuntimeError, match="empty grammar mask"):
        eng.step_treespark_verify_and_commit(
            [0],
            verify_nodes=[[vnode, vnode2]],
            temperature=1.0,
            grammar_bitmask=[[0], [0]],
            grammar_row_active=[1, 1],
        )
    # draft_probs validation failures
    with pytest.raises(ValueError, match="row count mismatch"):
        eng.step_treespark_verify_and_commit(
            [0], [[1, 2]], [[-1, 0]], temperature=1.0, is_graft_det=[[0, 0]], draft_ids=[[[]]], draft_probs=[[]]
        )
    with pytest.raises(ValueError, match="length mismatch at row 0 node 0"):
        eng.step_treespark_verify_and_commit(
            [0], [[1, 2]], [[-1, 0]], temperature=1.0, is_graft_det=[[0, 0]], draft_ids=[[[1], []]], draft_probs=[[[], []]]
        )
    with pytest.raises(ValueError, match="invalid probability"):
        eng.step_treespark_verify_and_commit(
            [0], [[1, 2]], [[-1, 0]], temperature=1.0, is_graft_det=[[0, 0]], draft_ids=[[[1], []]], draft_probs=[[[-0.1], []]]
        )
    with pytest.raises(ValueError, match="normalized exact sampling distribution"):
        eng.step_treespark_verify_and_commit(
            [0], [[1, 2]], [[-1, 0]], temperature=1.0, is_graft_det=[[0, 0]], draft_ids=[[[1], []]], draft_probs=[[[0.5], []]]
        )


def test_np9_mtp_native_speculative_cycle_pure_cpu_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all NP-9 branches of DSparkMixin.mtp_native_speculative_cycle without MLX/numpy."""
    _install_fake_np_mx(monkeypatch)
    class _FakeHeadMod(types.ModuleType):
        project_logits = staticmethod(lambda *a, **k: None)
        project_logits_coarse_q4 = staticmethod(lambda *a, **k: None)

    fake_head = _FakeHeadMod("omlx.patches.deepseek_v41.head")
    fake_df = types.ModuleType("omlx.patches.deepseek_v41.decode_fused")
    fake_gr = types.ModuleType("omlx.patches.deepseek_v41.growth")
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.head", fake_head)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.decode_fused", fake_df)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.growth", fake_gr)
    monkeypatch.delitem(sys.modules, "omlx.patches.deepseek_v41.mtp", raising=False)
    mtp_mod = importlib.import_module("omlx.patches.deepseek_v41.mtp")

    class _FakeSched:
        def __init__(self) -> None:
            self.registered: list[tuple[int, str]] = []
            self.ema_calls: list[int] = []
            self.conf_calls: list[float] = []
            self.k0_calls = 0
            self.controller = SimpleNamespace(draft_q4_ms=lambda b, k: 0.5)

        def register_slot(self, s: int, tid: str, ptoks: list[int]) -> None:
            self.registered.append((s, tid))

        def ensure_slot_alpha(self, s: int) -> float:
            return 0.7

        def plan_decode_step(self, *a: Any, **k: Any) -> Any:
            return SimpleNamespace(r_per_req=[5, 5], k_per_req=[4, 4], mode_a_flags=[False, False], mode_a_draft_tokens=[[], []], k0_bypass=False)

        def observe_verify_ms(self, *a: Any, **k: Any) -> None:
            pass

        def observe_mode_a_outcome(self, *a: Any, **k: Any) -> None:
            pass

        def observe_acceptance_ema(self, s: int, k: int, acc: int) -> None:
            self.ema_calls.append(s)

        def observe_k0_bypass_step(self, s: int) -> None:
            self.k0_calls += 1

        def observe_confidence(self, c: float, ok: bool, **k: Any) -> None:
            self.conf_calls.append(c)

    class _FakeEng:
        def __init__(self, *, overflow: bool = False, empty_mask: bool = False) -> None:
            self.overflow = overflow
            self.empty_mask = empty_mask
            self._v41_stoch_cache_sig = None

        def dspark_has_native_mtp(self) -> bool:
            return True

        def get_spec_scheduler(self) -> Any:
            return sched

        def get_native_drafter(self) -> Any:
            return SimpleNamespace(
                max_draft_len=5,
                propose=lambda *a, **k: SimpleNamespace(tokens=[[10, 11, 12, 13]], confidences=[0.5, 0.5, 0.5, 0.5]),
            )

        def get_slot_pos(self, s: int) -> int:
            return 0

        def _resolve_cache_slots(self, rc: Any, n: int) -> tuple[list[int], Any]:
            return ([int(getattr(rc[0], "slot_id", 0))], None)

        def step_treespark_verify_and_commit(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {"emitted_tokens": [[1, 2], [3]], "accepted_counts": [2, 1]}

        def step_speculative_verify_and_draft(self, **k: Any) -> dict[str, Any]:
            return {
                "emitted_tokens": [[1, 2], [3]],
                "accepted_counts": [2, 1],
                "next_draft_tokens": [[10, 11], [12, 13]],
                "conf_logits": [[1.0, math.nan], 0.5],
                "gpu_ms": 5.0,
                "overflow": self.overflow,
                "empty_mask": self.empty_mask,
            }

    mixin = object.__new__(mtp_mod.DSparkMixin)
    mixin._native_capture_targets = lambda: (37, 38, 39)
    sched = _FakeSched()
    eng = _FakeEng()
    mixin._native_m41_loaded = lambda: eng
    mixin._dspark_drafter = SimpleNamespace(max_draft_len=5)
    mixin._get_or_init_dspark_drafter = lambda *a, **k: mixin._dspark_drafter

    class _Cache:
        def __init__(self, slot_id: int = 0) -> None:
            self.offset = 0
            self.slot_id = slot_id

        def set_offset(self, end: int, end_mx: Any) -> None:
            self.offset = end

    row_caches = [[_Cache(0)], [_Cache(1)]]

    class _GramMatcher:
        stop_token_ids = ()

        def is_terminated(self) -> bool:
            return False

        def is_completed(self) -> bool:
            return True

        def fill_next_token_bitmask(self, bm: _FakeArray) -> None:
            bm.fill(0)
            bm._flat[0] = 1 << 5

        def accept_token(self, tok: int) -> bool:
            return True

        def rollback(self, n: int) -> None:
            pass

    gp = SimpleNamespace(matcher=_GramMatcher(), is_terminated=False)

    # Branch 1: stochastic grammar Tree HSD + tenant fallbacks (explicit, req:, slot:)
    res_gram = mixin.mtp_native_speculative_cycle(
        row_caches,
        [1, 2],
        req_ids=["r1", ""],
        tenant_ids=["", ""],
        prompt_tokens_list=[[1], [2]],
        recent_tails=[[1], [2]],
        prev_drafts=[[9], [8]],
        prev_draft_confs=[[0.8], [math.nan]],
        temperatures=[0.8, 0.8],
        top_p=0.9,
        grammar_processors=[gp, None],
        canonical_bpe_drafts=[None, None],
    )
    assert res_gram["mode"] == "grammar_tree_hsd"
    assert sched.registered == [(0, "req:r1"), (1, "slot:1")]

    # Branch 1b: explicit tenant_id + greedy branching tree (default is_graft_det=[0]*n) + T>0 valid is_graft_det
    res_t0_tree = mixin.mtp_native_speculative_cycle(
        [[_Cache()]],
        [1],
        tenant_ids=["explicit-t"],
        prompt_tokens_list=[[1]],
        prev_tree_plans=[([1, 2, 3], [-1, 0, 0])],
        temperatures=[0.0],
    )
    assert res_t0_tree["mode"] == "treespark_branching"
    assert sched.registered[-1] == (0, "explicit-t")
    res_t1_tree = mixin.mtp_native_speculative_cycle(
        [[_Cache()]],
        [1],
        prev_tree_plans=[([1, 2, 3], [-1, 0, 0], None, [0, 0, 1])],
        temperatures=[0.8],
    )
    assert res_t1_tree["mode"] == "treespark_branching"

    # Branch 2: branching tree missing is_graft_det under T>0 fails closed
    with pytest.raises(ValueError, match="missing non-optional is_graft_det"):
        mixin.mtp_native_speculative_cycle(
            [[_Cache()]],
            [1],
            prev_tree_plans=[([1, 2, 3], [-1, 0, 0])],
            temperatures=[0.8],
        )
    with pytest.raises(ValueError, match="is_graft_det length mismatch"):
        mixin.mtp_native_speculative_cycle(
            [[_Cache()]],
            [1],
            prev_tree_plans=[([1, 2, 3], [-1, 0, 0], None, [0])],
            temperatures=[0.8],
        )

    # Branch 3: overflow AssertionError and empty_mask RuntimeError
    eng_ov = _FakeEng(overflow=True)
    mixin._native_m41_loaded = lambda: eng_ov
    with pytest.raises(AssertionError, match="overflow detected"):
        mixin.mtp_native_speculative_cycle(row_caches, [1, 2], prev_drafts=[[4], [5]])

    eng_em = _FakeEng(empty_mask=True)
    mixin._native_m41_loaded = lambda: eng_em
    with pytest.raises(RuntimeError, match="empty grammar mask"):
        mixin.mtp_native_speculative_cycle(row_caches, [1, 2], prev_drafts=[[4], [5]])

    # Branch 4: linear 1CB with 2D drafts + list/scalar/NaN conf_logits + stochastic cache sig update
    mixin._native_m41_loaded = lambda: eng
    res_lin = mixin.mtp_native_speculative_cycle(
        row_caches,
        [1, 2],
        prev_drafts=[[4, 5], [6, 7]],
        temperatures=[0.8, 0.8],
        grammar_processors=[None, None],
    )
    assert res_lin["mode"] == "linear_1cb"
    assert eng._v41_stoch_cache_sig is not None

    # Branch 5: greedy grammar_linear_1cb + k0_bypass + sam_linear_1cb + 1D drafts + len(nd_i)==0 decayed prior
    res_g_lin = mixin.mtp_native_speculative_cycle(
        row_caches,
        [1, 2],
        prev_drafts=[[4], [5]],
        temperatures=[0.0, 0.0],
        grammar_processors=[gp, None],
    )
    assert res_g_lin["mode"] == "grammar_linear_1cb"

    orig_plan = sched.plan_decode_step
    sched.plan_decode_step = lambda *a, **k: SimpleNamespace(
        r_per_req=[5, 5], k_per_req=[4, 4], mode_a_flags=[True, True], mode_a_draft_tokens=[[4], [5]], k0_bypass=False
    )
    res_sam = mixin.mtp_native_speculative_cycle(row_caches, [1, 2], temperatures=[0.0, 0.0])
    assert res_sam["mode"] == "sam_linear_1cb"

    sched.plan_decode_step = lambda *a, **k: SimpleNamespace(
        r_per_req=[1, 1], k_per_req=[0, 0], mode_a_flags=[False, False], mode_a_draft_tokens=[[], []], k0_bypass=True
    )
    res_k0 = mixin.mtp_native_speculative_cycle(row_caches, [1, 2], temperatures=[0.0, 0.0])
    assert res_k0["mode"] == "k0_bypass"
    sched.plan_decode_step = orig_plan

    # Branch 6: 1D next_draft_tokens + emitted_tokens=None bonus fallback + conf_logits=None + scalar NaN conf
    class _MockFallbackEng(_FakeEng):
        def step_speculative_verify_and_draft(self, **k: Any) -> dict[str, Any]:
            return {
                "emitted_tokens": None,
                "bonus_tokens": [99, 98],
                "accepted_counts": [2, 1],
                "next_draft_tokens": [10, 11, 12, 13, 14, 15, 16, 17],
                "conf_logits": [math.nan, [math.nan]],
                "gpu_ms": 5.0,
            }

    fb_eng = _MockFallbackEng()
    mixin._native_m41_loaded = lambda: fb_eng
    res_fb = mixin.mtp_native_speculative_cycle(
        row_caches, [1, 2], prev_drafts=[[4], [5]], temperatures=[0.0, 0.0]
    )
    assert res_fb["emitted_tokens"][0][-1] == 99
    assert len(res_fb["next_drafts"][0]) == 4

    class _MockNoConfEng(_FakeEng):
        def step_speculative_verify_and_draft(self, **k: Any) -> dict[str, Any]:
            return {
                "emitted_tokens": [[1], [2]],
                "accepted_counts": [1, 1],
                "next_draft_tokens": [[10], [11]],
                "conf_logits": None,
                "gpu_ms": 5.0,
            }

    nc_eng = _MockNoConfEng()
    mixin._native_m41_loaded = lambda: nc_eng
    res_nc = mixin.mtp_native_speculative_cycle(
        row_caches, [1, 2], prev_drafts=[[4], [5]], temperatures=[0.0, 0.0]
    )
    assert res_nc["next_draft_confs"] == [[0.85], [0.85]]


def test_np9_has_extra_history_for_slot_cpp_contract() -> None:
    """Non-comment contract check binding ChunkedEpochSAMManager::has_extra_history_for_slot."""
    h_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h").read_text(encoding="utf-8")
    cpp_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp").read_text(encoding="utf-8")
    assert "bool has_extra_history_for_slot(" in h_txt
    assert "bool ChunkedEpochSAMManager::has_extra_history_for_slot(" in cpp_txt
    assert "if (slot_total_tokens > 8192u)" in cpp_txt
    assert "ws->has_frozen_epochs.load(std::memory_order_acquire)" in cpp_txt
    assert "chunked_mgr_.has_extra_history_for_slot(st.tenant_id, st.slot_total_tokens)" in cpp_txt
