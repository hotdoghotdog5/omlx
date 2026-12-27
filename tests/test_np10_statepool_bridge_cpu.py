# SPDX-License-Identifier: MIT
"""Pure-CPU verification of NP-10 DEV-01: V41StatePoolBridge dynamic max_slots views & rebinding.

Uses real contiguous ctypes-backed NumPy allocations when NumPy is installed, and a pure-stdlib
ctypes-backed array backend on zero-third-party-dep CI runners (proxmox, kyle-desktop, macbook)
so this test runs cleanly under `--noconftest` everywhere with ZERO skips and ZERO GPU/MLX.
"""

from __future__ import annotations

import ctypes
import importlib
import math
import struct
import sys
import types
from pathlib import Path
from typing import Any

import pytest

_DTYPE_SPECS: dict[str, tuple[str, int]] = {
    "int32": ("<i", 4),
    "int64": ("<q", 8),
    "uint8": ("B", 1),
    "float32": ("<f", 4),
}


class _CtypesPtrInfo:
    def __init__(self, addr: int) -> None:
        self.data = addr


class _StdlibCtypesArray:
    """Minimal zero-copy C-contiguous array backed directly by a ctypes buffer."""

    def __init__(
        self,
        raw_buf: Any,
        base_addr: int,
        byte_offset: int,
        shape: tuple[int, ...],
        strides: tuple[int, ...],
        dtype_name: str,
    ) -> None:
        self._buf = raw_buf
        self._base_addr = base_addr
        self._byte_offset = byte_offset
        self.shape = shape
        self.strides = strides
        self.dtype = dtype_name
        self._fmt, self._itemsize = _DTYPE_SPECS[dtype_name]
        self.ctypes = _CtypesPtrInfo(base_addr + byte_offset)

    def _resolve(self, idx: Any) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        tup = idx if isinstance(idx, tuple) else (idx,)
        off = self._byte_offset
        new_shape: list[int] = []
        new_strides: list[int] = []
        for axis, sel in enumerate(tup):
            dim = self.shape[axis]
            st = self.strides[axis]
            if isinstance(sel, slice):
                start, stop, step = sel.indices(dim)
                off += start * st
                new_shape.append(len(range(start, stop, step)))
                new_strides.append(st * step)
            else:
                i = int(sel)
                if i < 0:
                    i += dim
                if i < 0 or i >= dim:
                    raise IndexError(f"index {sel} out of bounds for axis {axis} with size {dim}")
                off += i * st
        for axis in range(len(tup), len(self.shape)):
            new_shape.append(self.shape[axis])
            new_strides.append(self.strides[axis])
        return off, tuple(new_shape), tuple(new_strides)

    def _iter_offsets(self, base: int, shape: tuple[int, ...], strides: tuple[int, ...]) -> list[int]:
        if not shape:
            return [base]
        out: list[int] = []
        for i in range(shape[0]):
            out.extend(self._iter_offsets(base + i * strides[0], shape[1:], strides[1:]))
        return out

    def __getitem__(self, idx: Any) -> Any:
        off, nshape, nstrides = self._resolve(idx)
        if not nshape:
            return struct.unpack_from(self._fmt, self._buf, off)[0]
        return _StdlibCtypesArray(self._buf, self._base_addr, off, nshape, nstrides, self.dtype)

    def __setitem__(self, idx: Any, value: Any) -> None:
        if idx is Ellipsis:
            idx = ()
        off, nshape, nstrides = self._resolve(idx)
        if not nshape:
            struct.pack_into(self._fmt, self._buf, off, value)
            return
        if isinstance(value, _StdlibCtypesArray):
            c_strides = _c_strides(nshape, self._itemsize)
            if (
                self.dtype == value.dtype
                and nshape == value.shape
                and nstrides == c_strides
                and value.strides == c_strides
            ):
                ctypes.memmove(
                    self._base_addr + off,
                    value._base_addr + value._byte_offset,
                    math.prod(nshape) * self._itemsize,
                )
                return
            if (
                self.dtype == value.dtype
                and len(nshape) >= 2
                and nshape == value.shape
                and nstrides[1:] == _c_strides(nshape[1:], self._itemsize)
                and value.strides[1:] == _c_strides(value.shape[1:], value._itemsize)
            ):
                row_bytes = math.prod(nshape[1:]) * self._itemsize
                for i in range(nshape[0]):
                    ctypes.memmove(
                        self._base_addr + off + i * nstrides[0],
                        value._base_addr + value._byte_offset + i * value.strides[0],
                        row_bytes,
                    )
                return
            src_offs = value._iter_offsets(value._byte_offset, value.shape, value.strides)
            dst_offs = self._iter_offsets(off, nshape, nstrides)
            assert len(src_offs) == len(dst_offs)
            for s_off, d_off in zip(src_offs, dst_offs, strict=True):
                raw = struct.unpack_from(value._fmt, value._buf, s_off)[0]
                struct.pack_into(self._fmt, self._buf, d_off, raw)
            return
        if isinstance(value, list):
            flat: list[Any] = []

            def _flatten(x: Any) -> None:
                if isinstance(x, list):
                    for item in x:
                        _flatten(item)
                else:
                    flat.append(x)

            _flatten(value)
            dst_offs = self._iter_offsets(off, nshape, nstrides)
            assert len(flat) == len(dst_offs)
            for d_off, item in zip(dst_offs, flat, strict=True):
                struct.pack_into(self._fmt, self._buf, d_off, item)
            return
        for d_off in self._iter_offsets(off, nshape, nstrides):
            struct.pack_into(self._fmt, self._buf, d_off, value)

    def fill(self, value: Any) -> None:
        if value == 0:
            ctypes.memset(self._base_addr + self._byte_offset, 0, math.prod(self.shape) * self._itemsize)
            return
        pattern = struct.pack(self._fmt, value)
        total_elems = math.prod(self.shape)
        if self.strides == _c_strides(self.shape, self._itemsize):
            ctypes.memmove(self._base_addr + self._byte_offset, pattern * total_elems, total_elems * self._itemsize)
            return
        for d_off in self._iter_offsets(self._byte_offset, self.shape, self.strides):
            struct.pack_into(self._fmt, self._buf, d_off, value)

    def tolist(self) -> Any:
        if not self.shape:
            return struct.unpack_from(self._fmt, self._buf, self._byte_offset)[0]
        return [self[i].tolist() if len(self.shape) > 1 else self[i] for i in range(self.shape[0])]

    def copy(self) -> _StdlibCtypesArray:
        total = math.prod(self.shape) * self._itemsize
        new_buf = ctypes.create_string_buffer(total)
        strides = _c_strides(self.shape, self._itemsize)
        dst = _StdlibCtypesArray(new_buf, ctypes.addressof(new_buf), 0, self.shape, strides, self.dtype)
        dst[()] = self
        return dst


def _c_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    strides = [0] * len(shape)
    acc = itemsize
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _ctype_to_dtype(ptr_obj: Any) -> str:
    ctype_cls = type(ptr_obj)._type_
    mapping = {
        ctypes.c_int32: "int32",
        ctypes.c_int64: "int64",
        ctypes.c_uint8: "uint8",
        ctypes.c_float: "float32",
    }
    return mapping[ctype_cls]


def _make_stdlib_numpy_module() -> tuple[Any, dict[int, tuple[Any, int]]]:
    registry: dict[int, tuple[Any, int]] = {}

    def _alloc(shape: tuple[int, ...], dtype: str, fill: Any = 0) -> _StdlibCtypesArray:
        _, itemsize = _DTYPE_SPECS[dtype]
        total = math.prod(shape) * itemsize
        buf = ctypes.create_string_buffer(total)
        addr = ctypes.addressof(buf)
        registry[addr] = (buf, total)
        arr = _StdlibCtypesArray(buf, addr, 0, shape, _c_strides(shape, itemsize), dtype)
        if fill != 0:
            arr.fill(fill)
        return arr

    def _as_array(ptr: Any, shape: tuple[int, ...]) -> _StdlibCtypesArray:
        addr = ctypes.cast(ptr, ctypes.c_void_p).value
        assert addr is not None
        dtype = _ctype_to_dtype(ptr)
        _, itemsize = _DTYPE_SPECS[dtype]
        buf, total = registry[addr]
        needed = math.prod(shape) * itemsize
        assert needed <= total, f"view {shape} ({needed}B) exceeds allocation ({total}B)"
        return _StdlibCtypesArray(buf, addr, 0, shape, _c_strides(shape, itemsize), dtype)

    mod = types.SimpleNamespace(
        int32="int32",
        int64="int64",
        uint8="uint8",
        float32="float32",
        full=lambda shape, fill, dtype: _alloc(shape, dtype, fill),
        zeros=lambda shape, dtype: _alloc(shape, dtype, 0),
        ctypeslib=types.SimpleNamespace(as_array=_as_array),
    )
    return mod, registry


def _load_array_backend_and_bridge(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, bool]:
    try:
        real_np = importlib.import_module("numpy")
        spb = importlib.import_module("omlx.patches.deepseek_v41.statepool_bridge")
        return real_np, spb, True
    except ModuleNotFoundError:
        fake_np, _ = _make_stdlib_numpy_module()
        monkeypatch.setitem(sys.modules, "numpy", fake_np)
        sys.modules.pop("omlx.patches.deepseek_v41.statepool_bridge", None)
        spb = importlib.import_module("omlx.patches.deepseek_v41.statepool_bridge")
        return fake_np, spb, False


class _FakeNativeStatePool:
    """In-memory C-ABI stand-in allocating exact ms-sized buffers and repacking on resize."""

    def __init__(self, np_mod: Any, spb: Any, initial_ms: int = 32, *, is_real_np: bool = True) -> None:
        self.np = np_mod
        self.spb = spb
        self.is_real_np = is_real_np
        self.ms = initial_ms
        self.next_slot = 0
        self.destroyed = False
        self.fail_resize = False
        self._alloc_buffers(initial_ms)

    def _ptr(self, arr: Any, ctype: Any) -> Any:
        if self.is_real_np:
            return arr.ctypes.data_as(ctypes.POINTER(ctype))
        return ctypes.cast(ctypes.c_void_p(arr.ctypes.data), ctypes.POINTER(ctype))

    def _alloc_buffers(self, ms: int) -> None:
        spb = self.spb
        np_mod = self.np
        self.slot_pos = np_mod.full((ms,), -1, dtype=np_mod.int32)
        self.engram_hist = np_mod.full((ms, spb.ENGRAM_HISTORY_DEPTH), -1, dtype=np_mod.int64)
        self.win_ring = np_mod.zeros((spb.NUM_LAYERS, ms, spb.WIN_SIZE, spb.WIN_ROW_BYTES), dtype=np_mod.uint8)
        self.page_table = np_mod.full(
            (spb.NUM_KV_SRC_LAYERS, ms, spb.MAX_PAGES_PER_SEQ), -1, dtype=np_mod.int32
        )
        self.partial_kv = np_mod.zeros(
            (ms, spb.NUM_RATIO2_SRC_LAYERS, 2, spb.HEAD_DIM), dtype=np_mod.float32
        )
        self.partial_gate = np_mod.zeros(
            (ms, spb.NUM_RATIO2_SRC_LAYERS, 2, spb.HEAD_DIM), dtype=np_mod.float32
        )
        self.topk_idx = np_mod.full((ms, spb.IDX_TOPK), -1, dtype=np_mod.int32)

    def v41_p2_create_ex(self, *_args: Any) -> int:
        return 0x1234

    def v41_p2_destroy(self, _h: int) -> None:
        self.destroyed = True

    def v41_p2_max_slots(self, _h: int) -> int:
        return self.ms

    def v41_p2_resize_max_slots(self, _h: int, target: int, err_buf: Any, _err_len: int) -> int:
        if self.fail_resize or target <= 0 or target > self.spb.MAX_BATCH:
            err_buf.value = b"resize rejected"
            return -1
        copy_n = min(self.ms, target)
        old = (
            self.slot_pos,
            self.engram_hist,
            self.win_ring,
            self.page_table,
            self.partial_kv,
            self.partial_gate,
            self.topk_idx,
        )
        self._alloc_buffers(target)
        self.slot_pos[:copy_n] = old[0][:copy_n]
        self.engram_hist[:copy_n] = old[1][:copy_n]
        self.win_ring[:, :copy_n] = old[2][:, :copy_n]
        self.page_table[:, :copy_n] = old[3][:, :copy_n]
        self.partial_kv[:copy_n] = old[4][:copy_n]
        self.partial_gate[:copy_n] = old[5][:copy_n]
        self.topk_idx[:copy_n] = old[6][:copy_n]
        self.ms = target
        return 0

    def v41_p2_allocate_slot(self, _h: int) -> int:
        if self.next_slot >= self.ms:
            return -1
        s = self.next_slot
        self.next_slot += 1
        return s

    def v41_p2_reset_slot(self, _h: int, slot_id: int) -> int:
        if slot_id < 0 or slot_id >= self.ms:
            return -1
        self.slot_pos[slot_id] = -1
        return 0

    def v41_p2_get_page_table_entry(self, _h: int, kv_src: int, slot_id: int, lp: int) -> int:
        return int(self.page_table[kv_src, slot_id, lp])

    def v41_p2_slot_pos_ptr(self, _h: int) -> Any:
        return self._ptr(self.slot_pos, ctypes.c_int32)

    def v41_p2_engram_hist_ptr(self, _h: int) -> Any:
        return self._ptr(self.engram_hist, ctypes.c_int64)

    def v41_p2_win_ring_ptr(self, _h: int) -> Any:
        return self._ptr(self.win_ring, ctypes.c_uint8)

    def v41_p2_page_table_ptr(self, _h: int) -> Any:
        return self._ptr(self.page_table, ctypes.c_int32)

    def v41_p2_partial_kv_ptr(self, _h: int) -> Any:
        return self._ptr(self.partial_kv, ctypes.c_float)

    def v41_p2_partial_gate_ptr(self, _h: int) -> Any:
        return self._ptr(self.partial_gate, ctypes.c_float)

    def v41_p2_topk_idx_ptr(self, _h: int) -> Any:
        return self._ptr(self.topk_idx, ctypes.c_int32)


def _assert_all_7_views_match(bridge: Any, fake: _FakeNativeStatePool, spb: Any, ms: int) -> None:
    assert bridge.max_slots == ms
    assert bridge.slot_pos.shape == (ms,)
    assert bridge.engram_hist.shape == (ms, spb.ENGRAM_HISTORY_DEPTH)
    assert bridge.win_ring.shape == (spb.NUM_LAYERS, ms, spb.WIN_SIZE, spb.WIN_ROW_BYTES)
    assert bridge.page_table.shape == (spb.NUM_KV_SRC_LAYERS, ms, spb.MAX_PAGES_PER_SEQ)
    assert bridge.partial_kv_fp32.shape == (ms, spb.NUM_RATIO2_SRC_LAYERS, 2, spb.HEAD_DIM)
    assert bridge.partial_gate_fp32.shape == (ms, spb.NUM_RATIO2_SRC_LAYERS, 2, spb.HEAD_DIM)
    assert bridge.topk_idx.shape == (ms, spb.IDX_TOPK)

    # Exact byte strides match native contiguous layer-major buffers (zero MAX_BATCH=256 leakage).
    assert bridge.win_ring.strides == fake.win_ring.strides
    assert bridge.win_ring.strides[0] == ms * spb.WIN_SIZE * spb.WIN_ROW_BYTES
    assert bridge.page_table.strides == fake.page_table.strides
    assert bridge.page_table.strides[0] == ms * spb.MAX_PAGES_PER_SEQ * 4

    # Zero-copy pointer equality with backing buffers.
    assert bridge.slot_pos.ctypes.data == fake.slot_pos.ctypes.data
    assert bridge.engram_hist.ctypes.data == fake.engram_hist.ctypes.data
    assert bridge.win_ring.ctypes.data == fake.win_ring.ctypes.data
    assert bridge.page_table.ctypes.data == fake.page_table.ctypes.data
    assert bridge.partial_kv_fp32.ctypes.data == fake.partial_kv.ctypes.data
    assert bridge.partial_gate_fp32.ctypes.data == fake.partial_gate.ctypes.data
    assert bridge.topk_idx.ctypes.data == fake.topk_idx.ctypes.data


def test_statepool_bridge_ms32_views_and_32_to_256_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    np_mod, spb, is_real_np = _load_array_backend_and_bridge(monkeypatch)
    fake = _FakeNativeStatePool(np_mod, spb, initial_ms=32, is_real_np=is_real_np)
    monkeypatch.setattr(spb, "_load_lib", lambda: fake)

    with spb.V41StatePoolBridge() as bridge:
        _assert_all_7_views_match(bridge, fake, spb, ms=32)

        # Populate sentinel values at slot 7 across ALL 7 views (including layer 39 & kv_src 3!).
        bridge.slot_pos[7] = 42
        bridge.engram_hist[7] = [101, 202, 303]
        bridge.win_ring[39, 7, 13, 527] = 0xAB
        bridge.page_table[3, 7, 100] = 777
        bridge.partial_kv_fp32[7, 2, 1, 511] = 3.5
        bridge.partial_gate_fp32[7, 1, 0, 12] = -1.25
        bridge.topk_idx[7, 511] = 999

        # Backing ms=32 arrays see writes at the exact layer-major offset (zero OOB / wrong stride).
        assert int(fake.slot_pos[7]) == 42
        assert fake.engram_hist[7].tolist() == [101, 202, 303]
        assert int(fake.win_ring[39, 7, 13, 527]) == 0xAB
        assert int(fake.page_table[3, 7, 100]) == 777
        assert float(fake.partial_kv[7, 2, 1, 511]) == 3.5
        assert float(fake.partial_gate[7, 1, 0, 12]) == -1.25
        assert int(fake.topk_idx[7, 511]) == 999

        # ensure_capacity within 32 is a no-op (no reallocation).
        old_pt_ptr = bridge.page_table.ctypes.data
        assert bridge.ensure_capacity(32) == 32
        assert bridge.page_table.ctypes.data == old_pt_ptr

        # Invalid capacities and native resize failure fail closed.
        with pytest.raises(ValueError, match="target_slots"):
            bridge.resize_max_slots(0)
        with pytest.raises(ValueError, match="target_slots"):
            bridge.resize_max_slots(spb.MAX_BATCH + 1)
        with pytest.raises(ValueError, match="min_slots"):
            bridge.ensure_capacity(0)
        with pytest.raises(ValueError, match="min_slots"):
            bridge.ensure_capacity(spb.MAX_BATCH + 1)
        fake.fail_resize = True
        with pytest.raises(RuntimeError, match="v41_p2_resize_max_slots"):
            bridge.resize_max_slots(64)
        fake.fail_resize = False

        # allocate_slot OOM reports live max_slots=32 (not stale 256).
        fake.next_slot = 32
        with pytest.raises(RuntimeError, match="max_slots=32"):
            bridge.allocate_slot()
        fake.next_slot = 0
        assert bridge.allocate_slot() == 0

        # Lazy grow 32 -> 256 atomically rebinds ALL 7 views and preserves live slot 7 data.
        assert bridge.ensure_capacity(33) == 256
        _assert_all_7_views_match(bridge, fake, spb, ms=256)
        assert bridge.page_table.ctypes.data != old_pt_ptr
        assert int(bridge.slot_pos[7]) == 42
        assert fake.engram_hist[7].tolist() == [101, 202, 303]
        assert int(bridge.win_ring[39, 7, 13, 527]) == 0xAB
        assert int(bridge.page_table[3, 7, 100]) == 777
        assert float(bridge.partial_kv_fp32[7, 2, 1, 511]) == 3.5
        assert float(bridge.partial_gate_fp32[7, 1, 0, 12]) == -1.25
        assert int(bridge.topk_idx[7, 511]) == 999

        # Upper slot 255 is now safely writable and visible in backing ms=256 arrays.
        bridge.page_table[3, 255, spb.MAX_PAGES_PER_SEQ - 1] = 1234
        assert int(fake.page_table[3, 255, spb.MAX_PAGES_PER_SEQ - 1]) == 1234

        # External native resize back to 64 is detected by _sync_views_if_resized via export_slot_snapshot.
        assert fake.v41_p2_resize_max_slots(0x1234, 64, ctypes.create_string_buffer(64), 64) == 0
        snap = bridge.export_slot_snapshot(7)
        assert snap["slot_pos"] == 42
        _assert_all_7_views_match(bridge, fake, spb, ms=64)

        # import_from_deepseek_v41_caches also syncs views on external resize (128).
        assert fake.v41_p2_resize_max_slots(0x1234, 128, ctypes.create_string_buffer(64), 64) == 0
        empty_caches = [[None] * 7 for _ in range(spb.NUM_LAYERS)]
        if is_real_np:
            assert bridge.import_from_deepseek_v41_caches(empty_caches, slot_id=8) == 0
        _assert_all_7_views_match(bridge, fake, spb, ms=128)

    assert fake.destroyed is True


def test_statepool_bridge_fails_closed_on_invalid_native_max_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    np_mod, spb, is_real_np = _load_array_backend_and_bridge(monkeypatch)
    for bad_ms in (0, spb.MAX_BATCH + 1):
        fake = _FakeNativeStatePool(np_mod, spb, initial_ms=32, is_real_np=is_real_np)
        fake.ms = bad_ms
        monkeypatch.setattr(spb, "_load_lib", lambda f=fake: f)
        with pytest.raises(RuntimeError, match="invalid slot capacity"):
            spb.V41StatePoolBridge()


def test_statepool_bridge_and_dispatch_source_contract() -> None:
    repo = Path(__file__).resolve().parents[1]
    spb_src = (repo / "omlx/patches/deepseek_v41/statepool_bridge.py").read_text(encoding="utf-8")
    assert "shape=(MAX_BATCH" not in spb_src
    assert "shape=(NUM_LAYERS, MAX_BATCH" not in spb_src
    assert "shape=(NUM_KV_SRC_LAYERS, MAX_BATCH" not in spb_src
    assert "v41_p2_max_slots" in spb_src
    assert "v41_p2_resize_max_slots" in spb_src

    mm_src = (repo / "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.mm").read_text(
        encoding="utf-8"
    )
    assert "a.max_batch      = sp_abi.max_batch;" in mm_src
    assert "args.max_batch    = impl_->pool->abi().max_batch;" in mm_src
    assert "uint32_t v41_p2_max_slots(" in mm_src
    assert "int v41_p2_resize_max_slots(" in mm_src

    sp_src = (repo / "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm").read_text(
        encoding="utf-8"
    )
    isa_body = sp_src.split("bool StatePoolManager::is_slot_active(", 1)[1].split("\n}", 1)[0]
    assert isa_body.index("std::lock_guard<std::mutex> lk(impl_->mu);") < isa_body.index(
        "impl_->max_slots_locked()"
    )
    etr_body = sp_src.split("bool StatePoolManager::ensure_slot_tokens_range(", 1)[1].split(
        "\n}", 1
    )[0]
    assert etr_body.index("std::lock_guard<std::mutex> lk(impl_->mu);") < etr_body.index(
        "impl_->max_slots_locked()"
    )
    rsz_body = sp_src.split(
        "bool StatePoolManager::resize_max_slots_with_external_residency(", 1
    )[1].split("\n}", 1)[0]
    drain_pos = rsz_body.index("drain_in_flight_gpu_unlocked(")
    pre_scan = rsz_body.index("has_bound_pages_in_shrink_tail_locked(")
    post_scan = rsz_body.index("has_bound_pages_in_shrink_tail_locked(", drain_pos)
    assert pre_scan < drain_pos < post_scan
    assert "if (impl_->cfg.create_private_residency_sets)" in rsz_body
    assert "[impl_->rsStatePool commit];" in rsz_body
    assert "[impl_->rsScratch commit];" in rsz_body

    # All win_ring_byte_offset / page_table_offset calls in runtime/statepool .mm must pass
    # an explicit 4th runtime max_slots/max_batch argument (never default to kMaxBatch = 256).
    import re

    call_re = re.compile(r"\b(?:win_ring_byte_offset|page_table_offset)\s*\(([^;()]*)\)")
    for sub in (
        "omlx/native/deepseek_v41_metal41/runtime",
        "omlx/native/deepseek_v41_metal41/statepool",
    ):
        for mm in sorted((repo / sub).glob("*.mm")):
            txt = mm.read_text(encoding="utf-8", errors="replace")
            for m in call_re.finditer(txt):
                args = [a.strip() for a in m.group(1).split(",") if a.strip()]
                assert len(args) == 4, (
                    f"{mm.name}: {m.group(0)} missing explicit 4th max_slots argument"
                )


def test_np10_qeng_split_cb_mtl4_queue_barriers_and_teardown() -> None:
    """Metal 4.1 MTL4CommandQueue executes committed CBs concurrently unless explicit
    producer/consumer queue barriers with MTL4VisibilityOptionDevice are encoded."""
    repo = Path(__file__).resolve().parents[1]
    exec_src = (
        repo / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "barrierAfterStages:stages" in exec_src
    assert "beforeQueueStages:stages" in exec_src
    assert "barrierAfterQueueStages:stages" in exec_src
    assert "beforeStages:stages" in exec_src
    assert "visibilityOptions:MTL4VisibilityOptionDevice" in exec_src

    qeng_blk = exec_src.split("if (use_q_eng_overlap) {", 1)[1].split("} else {", 1)[0]
    assert "emit_queue_producer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" in qeng_blk
    assert "emit_queue_producer_barrier(e1, MTLStageDispatch);" in qeng_blk
    assert "emit_queue_producer_barrier(e14, MTLStageDispatch);" in qeng_blk
    assert "emit_queue_consumer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" in qeng_blk

    split_sig = (
        "if (q_eng_stage >= 0 && ((l == 1u && q_eng_stage < 1) || (l == 14u && q_eng_stage < 2))) {"
    )
    split_blk = exec_src.split(split_sig, 1)[1].split("} else if (", 1)[0]
    assert "emit_queue_producer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" in split_blk
    assert "emit_queue_consumer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" in split_blk
    assert "if (q_eng_stage >= 0 && q_eng_stage < 2)" in exec_src
    assert "[impl_->runtime->queue4() waitForEvent:impl_->ev_eng_l14 value:q_eng_ev_val];" in exec_src
    assert "drain_q_eng_if_pending();" in exec_src

    ra_src = (repo / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm").read_text(
        encoding="utf-8"
    )
    assert "[mirror_queue4 addResidencySet:s.residency_set];" in ra_src
    assert "[mirror_queue4 removeResidencySet:s.residency_set];" in ra_src


def test_np10_formal_audit_r24_and_r27_direct_checks(tmp_path: Path) -> None:
    """Directly exercise formal/audit_real_code.py R24 and R27 on real repo and bad fixtures."""
    from formal import audit_real_code as arc

    repo = Path(__file__).resolve().parents[1]
    assert arc.check_r27_np10_qeng_mtl4_queue_barriers(repo) == []
    assert arc.check_r24_np10_dspark_setmu12_maxslots(repo) == []

    # R27: missing file & file without use_q_eng_overlap return empty.
    assert arc.check_r27_np10_qeng_mtl4_queue_barriers(tmp_path) == []
    exec_rel = Path("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm")
    bad_exec = tmp_path / exec_rel
    bad_exec.parent.mkdir(parents=True, exist_ok=True)
    bad_exec.write_text("// no overlap\n", encoding="utf-8")
    assert arc.check_r27_np10_qeng_mtl4_queue_barriers(tmp_path) == []

    # R27: broken file triggers helper, 4 q_eng barriers, L1/L14 split barrier, and ev_eng_l14 wait.
    split_sig = (
        "if (q_eng_stage >= 0 && ((l == 1u && q_eng_stage < 1) || (l == 14u && q_eng_stage < 2))) {"
    )
    bad_exec.write_text(
        f"if (use_q_eng_overlap) {{\n    // missing barriers\n}} else {{\n}}\n"
        f"{split_sig}\n    // missing split barriers\n}} else if (false) {{\n}}\n",
        encoding="utf-8",
    )
    r27_findings = arc.check_r27_np10_qeng_mtl4_queue_barriers(tmp_path)
    assert len(r27_findings) == 7
    assert {f.rule for f in r27_findings} == {"R27_NP10_QENG_MTL4_QUEUE_BARRIERS"}

    # R24: broken state_pool.mm + 3-arg win_ring_byte_offset trigger all 4 new R24 findings.
    sp_rel = Path("omlx/native/deepseek_v41_metal41/statepool/state_pool.mm")
    bad_sp = tmp_path / sp_rel
    bad_sp.parent.mkdir(parents=True, exist_ok=True)
    bad_sp.write_text(
        "bool StatePoolManager::is_slot_active(uint32_t slot) {\n"
        "  if (slot >= impl_->max_slots_locked()) return false;\n"
        "  std::lock_guard<std::mutex> lk(impl_->mu);\n"
        "  return true;\n"
        "\n}\n"
        "bool StatePoolManager::resize_max_slots_with_external_residency(uint32_t n) {\n"
        "  drain_in_flight_gpu_unlocked(n);\n"
        "  return true;\n"
        "\n}\n",
        encoding="utf-8",
    )
    bad_exec.write_text("size_t x = win_ring_byte_offset(l, s, pos);\n", encoding="utf-8")
    r24_findings = arc.check_r24_np10_dspark_setmu12_maxslots(tmp_path)
    assert len(r24_findings) == 4
    assert {f.rule for f in r24_findings} == {"R24_NP10_DSPARK_SETMU12_MAXSLOTS"}
    assert any("win_ring_byte_offset(l, s, pos)" in f.message for f in r24_findings)

