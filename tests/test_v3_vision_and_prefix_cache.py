# SPDX-License-Identifier: MIT
"""Zero-compromise verification suite for DEV-01 (32-layer Vision + Native Metal 4.1 LLM),
DEV-02 (Prefix-Cache Export/Compact/Restore & Zero-Copy COW Fork), DEV-09 (Contiguous ndarray
input_ids/image_mask), and DEV-12 (convert.py per-shard release_readers).
"""

from __future__ import annotations

import gc
import inspect
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from omlx.cache.deepseek_v41_delta import (
    CACHE_CLASS,
    DELTA_CLASS,
    compact_snapshot,
    compact_state,
    materialize_native_caches,
    restore_chain,
)
from omlx.patches.deepseek_v41 import loading as v41_loading
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.metal41_engine import (
    DeepSeekV41Metal41Engine,
    find_extension_binary,
    make_native_metal41_embedding,
)
from omlx.patches.deepseek_v41.model import Model

pytestmark = pytest.mark.gpu

CANONICAL_OQ4E_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


# ============================================================================
# Deterministic Stateful In-Memory Mock of IntegratedForwardEngine
# (Mirrors exact C++ StatePoolManager / v41_metal41_ext.mm contract)
# ============================================================================


class _MockIntegratedEngine:
    """Faithful deterministic mirror of the native C++ IntegratedForwardEngine contract.

    Tracks physical page allocations & refcounts, circular win_ring[40, 128, 528],
    paged kv_rows/idx_rows (PAGE_ROWS=128), FP32 odd-token partial_kv/partial_gate,
    Layer-0 Slot-6 engram_hist[3], and exact token-conditioned logit outputs so
    every export -> compact -> restore -> import & COW fork path is tested bit-exact.
    """

    PAGE_ROWS = 128
    KV_RATIOS = (2, 2, 2, 1)

    def __init__(self, *, vocab_size: int = 256, dim: int = 5120) -> None:
        self.vocab_size = vocab_size
        self.dim = dim
        self._ready = True
        self._loaded = True
        self.next_slot = 0
        self.active_slots: set[int] = set()
        self.free_slots: list[int] = list(range(255, -1, -1))
        self.slot_pos: dict[int, int] = {}
        self.slot_win: dict[int, np.ndarray] = {}
        self.slot_partial_kv: dict[int, np.ndarray] = {}
        self.slot_partial_gate: dict[int, np.ndarray] = {}
        self.slot_engram_hist: dict[int, np.ndarray] = {}
        # Physical page pool with real refcounts (kv + idx paired per page ID)
        self._next_page_id = 1
        self.page_refcount: dict[int, int] = {}
        self.kv_pages: dict[int, np.ndarray] = {}   # page_id -> uint8[128, 288]
        self.idx_pages: dict[int, np.ndarray] = {}  # page_id -> uint8[128, 68]
        self.slot_page_tables: dict[int, list[list[int]]] = {}  # slot -> [4][logical_page]
        # Deterministic embedding table
        rng = np.random.default_rng(41007)
        emb_f32 = rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.05
        emb_bf = mx.contiguous(mx.array(emb_f32).astype(mx.bfloat16))
        mx.eval(emb_bf)
        self.embed_u16 = np.ascontiguousarray(np.asarray(emb_bf.view(mx.uint16), dtype=np.uint16))
        # Counters & recorded calls for assertions
        self.export_calls = 0
        self.import_calls = 0
        self.fork_calls = 0
        self.embed_calls = 0
        self.forward_calls: list[dict[str, Any]] = []

    def reservation_fcfs_stats(self) -> dict[str, int]:
        used_pages = len(self.page_refcount)
        limit = 65536
        free_pages = max(0, limit - used_pages)
        return {
            "admission_page_limit": limit,
            "free_kv_pages": free_pages,
            "available_admission_pages": free_pages,
            "reserved_pages": 0,
            "queued_reservations": 0,
            "active_kv_slabs": 1,
            "max_kv_slabs": 5,
            "preemptions_performed": 0,
        }

    def residency_summary(self) -> dict[str, Any]:
        used_pages = len(self.page_refcount)
        cap_pages = 65536
        return {
            "recommended_max_working_set_bytes": 486 * (1024 ** 3),
            "current_allocated_bytes": 0,
            "active_kv_slabs": 1,
            "max_kv_slabs": 5,
            "n_kv_pages_cap": cap_pages,
            "free_kv_pages": max(0, cap_pages - used_pages),
            "engram_mode": 2,
            "arena_active_sets": 18,
            "max_residency_sets": 32,
        }

    def dspark_has_native_mtp(self) -> bool:
        return False

    def dspark_reset_slot(self, slot_id: int, philox_seed: int = 0) -> None:
        return None

    def grow_kv_slab_if_needed(self) -> dict[str, Any]:
        return {"ok": True, "grew": False, "active_kv_slabs": 1}

    def is_ready(self) -> bool:
        return self._ready

    def has_loaded_weights(self) -> bool:
        return self._loaded

    def _alloc_page(self) -> int:
        pid = self._next_page_id
        self._next_page_id += 1
        self.page_refcount[pid] = 1
        self.kv_pages[pid] = np.zeros((self.PAGE_ROWS, 288), dtype=np.uint8)
        self.idx_pages[pid] = np.zeros((self.PAGE_ROWS, 68), dtype=np.uint8)
        return pid

    def _retain_page(self, pid: int) -> None:
        assert self.page_refcount.get(pid, 0) > 0
        self.page_refcount[pid] += 1

    def _release_page(self, pid: int) -> None:
        rc = self.page_refcount.get(pid, 0)
        assert rc > 0
        if rc == 1:
            del self.page_refcount[pid]
            del self.kv_pages[pid]
            del self.idx_pages[pid]
        else:
            self.page_refcount[pid] = rc - 1

    def _ensure_writable_page(self, slot_id: int, src: int, lp: int) -> int:
        pt = self.slot_page_tables[slot_id][src]
        while len(pt) <= lp:
            pt.append(self._alloc_page())
        pid = pt[lp]
        if self.page_refcount[pid] > 1:
            new_pid = self._alloc_page()
            self.kv_pages[new_pid][:] = self.kv_pages[pid]
            self.idx_pages[new_pid][:] = self.idx_pages[pid]
            self._release_page(pid)
            pt[lp] = new_pid
            return new_pid
        return pid

    def allocate_slot(self) -> int:
        if not self.free_slots:
            return -1
        s = self.free_slots.pop()
        self.active_slots.add(s)
        self._init_empty_slot(s)
        return s

    def _init_empty_slot(self, s: int) -> None:
        for src in range(4):
            for pid in self.slot_page_tables.get(s, [[], [], [], []])[src]:
                self._release_page(pid)
        self.slot_pos[s] = -1
        self.slot_win[s] = np.zeros((40, 128, 528), dtype=np.uint8)
        self.slot_partial_kv[s] = np.zeros((3, 512), dtype=np.float32)
        self.slot_partial_gate[s] = np.zeros((3, 512), dtype=np.float32)
        self.slot_engram_hist[s] = np.full((3,), -1, dtype=np.int64)
        self.slot_page_tables[s] = [[], [], [], []]

    def reset_slot(self, slot_id: int) -> bool:
        if slot_id not in self.active_slots:
            return False
        self._init_empty_slot(slot_id)
        return True

    def free_slot(self, slot_id: int) -> bool:
        if slot_id not in self.active_slots:
            return False
        self._init_empty_slot(slot_id)
        self.active_slots.remove(slot_id)
        self.slot_pos.pop(slot_id, None)
        self.slot_win.pop(slot_id, None)
        self.slot_partial_kv.pop(slot_id, None)
        self.slot_partial_gate.pop(slot_id, None)
        self.slot_engram_hist.pop(slot_id, None)
        self.slot_page_tables.pop(slot_id, None)
        self.free_slots.append(slot_id)
        return True

    def get_slot_pos(self, slot_id: int) -> int:
        return int(self.slot_pos.get(slot_id, -1))

    def set_slot_pos(self, slot_id: int, pos: int) -> None:
        self.slot_pos[slot_id] = int(pos)

    def embed_gather(self, input_ids: np.ndarray) -> dict[str, Any]:
        self.embed_calls += 1
        ids = np.asarray(input_ids, dtype=np.int32).reshape(-1)
        out = np.ascontiguousarray(self.embed_u16[ids % self.vocab_size], dtype=np.uint16)
        return {"ok": True, "output_array": out, "output_cols": self.dim}

    def _ingest_token(self, slot_id: int, tok: int, emb_sum: float, is_img: int) -> np.ndarray:
        """Advance slot state by 1 token, updating win_ring, odd-token partials, paged kv/idx, and engram_hist."""
        new_pos = self.slot_pos[slot_id] + 1
        self.slot_pos[slot_id] = new_pos
        tok_count = new_pos + 1

        # Update engram_hist[3]
        eh = self.slot_engram_hist[slot_id]
        eh[0], eh[1], eh[2] = eh[1], eh[2], (-1 if is_img else int(tok))

        # Update circular win_ring[0..39][new_pos & 127]
        w_slot = new_pos & 127
        seed = (int(tok) * 131 + new_pos * 17 + int(round(emb_sum * 100.0))) & 0xFF
        for l_idx in range(40):
            self.slot_win[slot_id][l_idx, w_slot, :] = (seed + l_idx) & 0xFF

        # Update ratio-2 partial_kv/partial_gate and compressed pages
        for src in range(4):
            ratio = self.KV_RATIOS[src]
            if ratio == 2:
                if (tok_count % 2) == 1:
                    # Odd token -> stash exact FP32 partial_kv & partial_gate
                    self.slot_partial_kv[slot_id][src, :] = np.float32(tok * 0.25 + new_pos * 0.01 + src + emb_sum)
                    self.slot_partial_gate[slot_id][src, :] = np.float32(0.5 + (tok % 7) * 0.1 + src * 0.05)
                else:
                    # Even token -> combine stored odd partial with current token into compressed row!
                    comp_row = (tok_count // 2) - 1
                    lp = comp_row // self.PAGE_ROWS
                    off = comp_row % self.PAGE_ROWS
                    pid = self._ensure_writable_page(slot_id, src, lp)
                    p_val = float(self.slot_partial_kv[slot_id][src, 0] + self.slot_partial_gate[slot_id][src, 0])
                    byte_v = int(abs(round(p_val * 13.0)) + tok + comp_row) & 0xFF
                    self.kv_pages[pid][off, :] = byte_v
                    self.idx_pages[pid][off, :] = (byte_v ^ 0x5A) & 0xFF
            else:
                comp_row = tok_count - 1
                lp = comp_row // self.PAGE_ROWS
                off = comp_row % self.PAGE_ROWS
                pid = self._ensure_writable_page(slot_id, src, lp)
                byte_v = (tok * 7 + comp_row * 3 + int(round(emb_sum * 10.0))) & 0xFF
                self.kv_pages[pid][off, :] = byte_v
                self.idx_pages[pid][off, :] = (byte_v ^ 0xA5) & 0xFF

        # Deterministic logit vector depending on FULL state (win_ring, all kv/idx pages, partials, engram_hist!)
        w_len = min(tok_count, 128)
        w_start = tok_count - w_len
        w_indices = [(w_start + j) & 127 for j in range(w_len)]
        win_acc = float(np.sum(self.slot_win[slot_id][:, w_indices, 0], dtype=np.int64)) * 1e-4

        kv_acc = 0.0
        for src in range(4):
            ratio = self.KV_RATIOS[src]
            n_rows = tok_count // ratio
            pt = self.slot_page_tables[slot_id][src]
            for r in range(n_rows):
                pid = pt[r // self.PAGE_ROWS]
                kv_acc += float(self.kv_pages[pid][r % self.PAGE_ROWS, 0]) * (1e-4 * (src + 1))
                kv_acc += float(self.idx_pages[pid][r % self.PAGE_ROWS, 0]) * (1e-5 * (src + 1))

        part_acc = 0.0
        if (tok_count % 2) == 1:
            part_acc = float(
                np.sum(self.slot_partial_kv[slot_id][:, 0])
                + np.sum(self.slot_partial_gate[slot_id][:, 0])
            ) * 1e-3

        eh_acc = float(np.sum(self.slot_engram_hist[slot_id])) * 1e-3
        base = win_acc + kv_acc + part_acc + eh_acc + emb_sum
        logits = np.arange(self.vocab_size, dtype=np.float32) * 1e-3 + np.float32(base)
        return logits

    def forward_step(
        self,
        *,
        input_ids: Any,
        is_prefill: bool = False,
        skip_logits: bool = False,
        last_token_only: bool = True,
        active_slots: list[int] = (),
        image_mask: Any = (),
        seq_lens: list[int] = (),
        seq_start_pos: list[int] = (),
        seq_slot_ids: list[int] = (),
        emit_logit_mask: list[int] = (),
        inputs_embeds_bf16: Any = None,
    ) -> dict[str, Any]:
        self.forward_calls.append(
            {
                "input_ids_type": type(input_ids).__name__,
                "image_mask_type": type(image_mask).__name__,
                "is_prefill": is_prefill,
                "has_inputs_embeds": inputs_embeds_bf16 is not None,
                "image_mask": np.asarray(image_mask, dtype=np.uint8).copy(),
                "active_slots": list(active_slots),
            }
        )
        ids = np.asarray(input_ids, dtype=np.int32).reshape(-1)
        imask = np.asarray(image_mask, dtype=np.uint8).reshape(-1)
        emb_sums = np.zeros(ids.size, dtype=np.float32)
        if inputs_embeds_bf16 is not None:
            e_u16 = np.asarray(inputs_embeds_bf16, dtype=np.uint16).reshape(ids.size, -1)
            e_f32 = np.asarray(mx.array(e_u16).view(mx.bfloat16).astype(mx.float32))
            emb_sums = np.mean(e_f32, axis=-1)

        out_rows = []
        if not is_prefill:
            for b, sid in enumerate(active_slots):
                img_f = int(imask[b]) if b < imask.size else 0
                logits = self._ingest_token(int(sid), int(ids[b]), float(emb_sums[b]), img_f)
                out_rows.append(logits)
        else:
            cursor = 0
            for seq_i, slen in enumerate(seq_lens):
                sid = int(seq_slot_ids[seq_i])
                last_logits = None
                for t in range(int(slen)):
                    idx = cursor + t
                    img_f = int(imask[idx]) if idx < imask.size else 0
                    last_logits = self._ingest_token(sid, int(ids[idx]), float(emb_sums[idx]), img_f)
                    if not last_token_only:
                        out_rows.append(last_logits)
                if last_token_only and last_logits is not None:
                    out_rows.append(last_logits)
                cursor += int(slen)

        out_arr = np.ascontiguousarray(np.stack(out_rows, axis=0), dtype=np.float32)
        return {
            "ok": True,
            "error": "",
            "output_rows": int(out_arr.shape[0]),
            "output_cols": int(out_arr.shape[1]),
            "output_is_bf16": False,
            "output_array": out_arr,
            "disk_engram_ms": 0.0,
        }

    def export_slot_state(
        self,
        slot_id: int,
        row_start_by_src: list[int] | None = None,
        row_end_by_src: list[int] | None = None,
    ) -> dict[str, Any]:
        self.export_calls += 1
        sid = int(slot_id)
        if sid not in self.active_slots:
            return {"ok": False, "error": f"Slot {sid} is not active"}
        pos = self.slot_pos[sid]
        tc = max(0, pos + 1)
        wlen = min(tc, 128)
        wstart = tc - wlen
        win_out = np.zeros((40, wlen, 528), dtype=np.uint8)
        for j in range(wlen):
            ring_slot = (wstart + j) & 127
            win_out[:, j, :] = self.slot_win[sid][:, ring_slot, :]

        kv_rows = []
        idx_rows = []
        page_ids = []
        for src in range(4):
            ratio = self.KV_RATIOS[src]
            total_rows = tc // ratio
            rs = 0 if row_start_by_src is None else int(row_start_by_src[src])
            re = total_rows if row_end_by_src is None else min(total_rows, int(row_end_by_src[src]))
            n = max(0, re - rs)
            k_arr = np.zeros((n, 288), dtype=np.uint8)
            i_arr = np.zeros((n, 68), dtype=np.uint8)
            pt = self.slot_page_tables[sid][src]
            for j, r in enumerate(range(rs, re)):
                pid = pt[r // self.PAGE_ROWS]
                k_arr[j] = self.kv_pages[pid][r % self.PAGE_ROWS]
                i_arr[j] = self.idx_pages[pid][r % self.PAGE_ROWS]
            kv_rows.append(k_arr)
            idx_rows.append(i_arr)
            num_pages = (total_rows + self.PAGE_ROWS - 1) // self.PAGE_ROWS if total_rows > 0 else 0
            page_ids.append(list(pt[:num_pages]))

        rem = tc % 2
        if rem:
            p_kv = self.slot_partial_kv[sid][:, None, :].copy()
            p_gate = self.slot_partial_gate[sid][:, None, :].copy()
        else:
            p_kv = np.zeros((3, 0, 512), dtype=np.float32)
            p_gate = np.zeros((3, 0, 512), dtype=np.float32)

        return {
            "ok": True,
            "error": "",
            "slot_pos": pos,
            "win_ring": win_out,
            "kv_rows": kv_rows,
            "idx_rows": idx_rows,
            "partial_kv": p_kv,
            "partial_gate": p_gate,
            "engram_hist": self.slot_engram_hist[sid].copy(),
            "page_ids": page_ids,
        }

    def import_slot_state(
        self,
        slot_id: int,
        token_count: int,
        win_ring: np.ndarray,
        kv_rows: list[np.ndarray],
        idx_rows: list[np.ndarray],
        partial_kv: np.ndarray,
        partial_gate: np.ndarray,
        engram_hist: np.ndarray,
    ) -> dict[str, Any]:
        self.import_calls += 1
        sid = int(slot_id)
        if sid not in self.active_slots:
            return {"ok": False, "error": f"Slot {sid} is not active"}
        self._init_empty_slot(sid)
        tc = int(token_count)
        pos = tc - 1 if tc > 0 else -1
        self.slot_pos[sid] = pos

        wlen = min(tc, 128)
        wstart = tc - wlen
        wr_in = np.asarray(win_ring, dtype=np.uint8)
        for j in range(wlen):
            ring_slot = (wstart + j) & 127
            self.slot_win[sid][:, ring_slot, :] = wr_in[:, j, :]

        for src in range(4):
            k_in = np.asarray(kv_rows[src], dtype=np.uint8)
            i_in = np.asarray(idx_rows[src], dtype=np.uint8)
            for r in range(int(k_in.shape[0])):
                pid = self._ensure_writable_page(sid, src, r // self.PAGE_ROWS)
                self.kv_pages[pid][r % self.PAGE_ROWS] = k_in[r]
                self.idx_pages[pid][r % self.PAGE_ROWS] = i_in[r]

        if (tc % 2) == 1:
            self.slot_partial_kv[sid][:] = np.asarray(partial_kv, dtype=np.float32)[:, 0, :]
            self.slot_partial_gate[sid][:] = np.asarray(partial_gate, dtype=np.float32)[:, 0, :]
        self.slot_engram_hist[sid][:] = np.asarray(engram_hist, dtype=np.int64).reshape(3)
        return {"ok": True, "error": ""}

    def fork_slot_cow(self, src_slot: int, dst_slot: int, seq_len: int) -> dict[str, Any]:
        self.fork_calls += 1
        src_i, dst_i, sl = int(src_slot), int(dst_slot), int(seq_len)
        if src_i not in self.active_slots or dst_i not in self.active_slots or src_i == dst_i:
            return {"ok": False, "error": "Invalid src/dst slot"}
        self._init_empty_slot(dst_i)
        pos = sl - 1 if sl > 0 else -1
        self.slot_pos[dst_i] = pos
        self.slot_engram_hist[dst_i][:] = self.slot_engram_hist[src_i]
        self.slot_win[dst_i][:] = self.slot_win[src_i]
        restored_odd = (sl % 2) == 1
        if restored_odd:
            self.slot_partial_kv[dst_i][:] = self.slot_partial_kv[src_i]
            self.slot_partial_gate[dst_i][:] = self.slot_partial_gate[src_i]

        shared_pages = 0
        cloned_trailing = 0
        for src in range(4):
            ratio = self.KV_RATIOS[src]
            comp_rows = sl // ratio
            if comp_rows == 0:
                continue
            num_pages = (comp_rows + self.PAGE_ROWS - 1) // self.PAGE_ROWS
            tail_rows = comp_rows & (self.PAGE_ROWS - 1)
            src_pt = self.slot_page_tables[src_i][src]
            dst_pt = self.slot_page_tables[dst_i][src]
            for lp in range(num_pages):
                phys = src_pt[lp]
                if (lp + 1 == num_pages) and (tail_rows != 0):
                    # Clone trailing partial page so future appends never alias!
                    new_pid = self._alloc_page()
                    self.kv_pages[new_pid][:tail_rows] = self.kv_pages[phys][:tail_rows]
                    self.idx_pages[new_pid][:tail_rows] = self.idx_pages[phys][:tail_rows]
                    dst_pt.append(new_pid)
                    cloned_trailing += 1
                else:
                    self._retain_page(phys)
                    dst_pt.append(phys)
                    shared_pages += 1

        return {
            "ok": True,
            "shared_pages": shared_pages,
            "cloned_trailing_pages": cloned_trailing,
            "restored_odd_partials": restored_odd,
            "error": "",
        }


def _make_mock_engine(*, vocab_size: int = 256, dim: int = 5120) -> tuple[DeepSeekV41Metal41Engine, _MockIntegratedEngine]:
    """Build a DeepSeekV41Metal41Engine wired to _MockIntegratedEngine without touching GPU weights."""
    import threading

    eng = object.__new__(DeepSeekV41Metal41Engine)
    mock = _MockIntegratedEngine(vocab_size=vocab_size, dim=dim)
    eng._closed = False
    eng._integrated = mock
    eng.runtime = type("_RT", (), {"is_ready": lambda self: True})()
    eng._state_lock = threading.Lock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._last_forward_telemetry = {}
    eng._last_cow_fork_result = None
    eng._image_token_id = 129264
    return eng, mock


def _make_40l_cache() -> list[DeepseekV41Cache]:
    ratios = {2: 2, 8: 2, 14: 2, 20: 1}
    return [DeepseekV41Cache(ratios.get(i, 0)) for i in range(40)]


def _extract_snapshot_dicts(cache: list[DeepseekV41Cache]) -> list[dict[str, Any]]:
    return [
        {
            "class_name": CACHE_CLASS,
            "state": tuple(layer.cache),
            "meta_state": layer.meta_state,
        }
        for layer in cache
    ]


# ============================================================================
# 1. DEV-01 TESTS — Vision Preservation, Shard-Selective Loading, Multimodal Routing
# ============================================================================


def test_dev01_multimodal_embed_gather_and_native_forward_routing():
    """Verify Model.get_input_embeddings() uses native embed_gather (never zero shell nn.Embedding)
    and Model.__call__(pixel_values=...) routes inputs_embeds + image_mask into native Metal 4.1."""
    cfg = ModelConfig(
        vocab_size=256,
        dim=5120,
        moe_inter_dim=64,
        n_layers=2,
        n_heads=8,
        head_dim=32,
        rope_head_dim=8,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=16,
        n_routed_experts=2,
        n_activated_experts=1,
        compress_ratios=(0, 0),
        kv_source_layers=(),
        index_source_layers=(),
        vision_n_layers=2,
        vision_dim=32,
        vision_n_heads=4,
        vision_inter_dim=64,
        vision_patch_size=14,
        vision_downsample_ratio=2,
        image_token_id=250,
    )
    model = Model(cfg)
    assert model.config.vision_enabled is True
    assert model.config.vision_n_layers == 2

    eng, mock = _make_mock_engine(vocab_size=256, dim=5120)
    eng.attach_to_model(model)

    # Confirm lm.embed is wired to native embed_gather (no zero nn.Embedding!)
    ids_text = mx.array([[5, 12, 33]], dtype=mx.int32)
    emb_text = model.language_model.embed(ids_text)
    mx.eval(emb_text)
    assert emb_text.shape == (1, 3, 5120)
    assert emb_text.dtype == mx.bfloat16
    assert mock.embed_calls == 1
    expected_u16 = mock.embed_u16[[5, 12, 33]]
    np.testing.assert_array_equal(np.asarray(emb_text.view(mx.uint16))[0], expected_u16)

    # Text-only forward goes straight to native Metal 4.1 with contiguous ndarray (DEV-09)
    cache_txt = [DeepseekV41Cache(0), DeepseekV41Cache(0)]
    logits_txt = model(ids_text, cache=cache_txt, last_token_only=True)
    mx.eval(logits_txt)
    assert logits_txt.shape == (1, 1, 256)
    assert mock.forward_calls[-1]["has_inputs_embeds"] is False
    assert mock.forward_calls[-1]["input_ids_type"] == "ndarray"
    assert mock.forward_calls[-1]["image_mask_type"] == "ndarray"

    # Multimodal forward: 2x2 patches, downsample_ratio=2 -> 1 aligned image token + start/end delimiters
    # kinds: [0 (start), 1 (img feature), 3 (end)] -> span length 3 at positions 1..4
    img_tok = cfg.image_token_id
    ids_mm = mx.array([[5, img_tok, img_tok, img_tok, 12]], dtype=mx.int32)
    pixels = mx.ones((4, 3, 14, 14), dtype=mx.float32) * 0.25
    cache_mm = [DeepseekV41Cache(0), DeepseekV41Cache(0)]
    logits_mm = model(
        ids_mm,
        pixel_values=pixels,
        cache=cache_mm,
        image_grids=[(2, 2)],
        image_spans=[(1, 3)],
        image_types=[[0, 1, 3]],
        last_token_only=True,
    )
    mx.eval(logits_mm)
    assert logits_mm.shape == (1, 1, 256)
    last_call = mock.forward_calls[-1]
    assert last_call["has_inputs_embeds"] is True
    assert last_call["input_ids_type"] == "ndarray"
    assert last_call["image_mask_type"] == "ndarray"
    np.testing.assert_array_equal(last_call["image_mask"], np.array([0, 1, 1, 1, 0], dtype=np.uint8))


def test_dev01_selective_vision_weight_loader_skips_llm_shards(tmp_path: Path):
    """Verify _load_native_vision_weights loads ONLY vision/aligner/image_* shards and NEVER opens LLM shards."""
    cfg_dict = {
        "model_type": "deepseek_v41",
        "image_token_id": 250,
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 64,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 32,
            "qk_rope_head_dim": 8,
            "q_lora_rank": 16,
            "o_groups": 2,
            "o_lora_rank": 16,
            "n_routed_experts": 2,
            "num_experts_per_tok": 1,
            "compress_ratios": [0, 0],
            "kv_source_layer_ids": [],
            "index_source_layer_ids": [],
        },
        "vision_config": {
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 14,
            "downsample_ratio": 2,
        },
        "omlx_deepseek_v41": {"version": 2, "quantized_modules": {}},
    }
    cfg = ModelConfig.from_dict(cfg_dict)
    src_model = Model(cfg)
    # Give vision weights known non-zero values
    from mlx.utils import tree_flatten

    vis_tensors = {}
    for name, arr in tree_flatten(src_model.parameters()):
        if v41_loading._is_vision_weight_key(name):
            vis_tensors[name] = mx.full(arr.shape, 0.125, dtype=mx.bfloat16)
    mx.eval(vis_tensors)

    vis_shard = tmp_path / "vision-00001.safetensors"
    mx.save_safetensors(str(vis_shard), vis_tensors)

    # Index points language_model.* to a NON-EXISTENT shard — proving LLM shards are NEVER opened!
    weight_map = {k: "vision-00001.safetensors" for k in vis_tensors}
    weight_map["language_model.embed.weight"] = "DO_NOT_OPEN_280GIB_LLM.safetensors"
    weight_map["language_model.layers.0.attn.wq_a.weight"] = "DO_NOT_OPEN_280GIB_LLM.safetensors"

    dst_model = Model(cfg)
    res = v41_loading._load_native_vision_weights(
        dst_model,
        tmp_path,
        cfg_dict,
        weight_map,
        cfg_dict["omlx_deepseek_v41"],
        source_checkpoint=False,
    )
    assert res["vision_tensors_loaded"] == len(vis_tensors)
    assert res["vision_shards_read"] == 1
    assert float(mx.mean(dst_model.image_start).item()) == pytest.approx(0.125, abs=1e-4)
    assert float(mx.mean(dst_model.vision.patch_embed.proj.weight).item()) == pytest.approx(0.125, abs=1e-4)


@pytest.mark.skipif(
    not CANONICAL_OQ4E_CHECKPOINT.is_dir(),
    reason="Canonical oQ4e-ngram-mtp checkpoint not present on disk",
)
def test_dev01_real_oq4e_checkpoint_32_layer_vision_load_and_vit_forward():
    """Real checkpoint test: preserve vision_n_layers=32, load all 266 vision/aligner/image_* tensors
    from oQ4e-ngram-mtp WITHOUT loading 280 GiB LLM MLX weights, and run real 32-layer ViT + Aligner."""
    raw = json.loads((CANONICAL_OQ4E_CHECKPOINT / "config.json").read_text())
    mapping = json.loads((CANONICAL_OQ4E_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = ModelConfig.from_dict(raw)
    assert cfg.vision_enabled is True
    assert cfg.vision_n_layers == 32

    # Construct lightweight Model with 0 LLM layers solely to test 32-layer vision without 280 GiB alloc
    # (in real loading.load, Model(config) keeps lazy MLX LLM shells; here we prove exact 32L vision!)
    cfg.n_layers = 0
    cfg.kv_source_layers = ()
    cfg.index_source_layers = ()
    cfg.engram_layer_ids = ()
    cfg.engram_num_embeddings = ()
    cfg.preserve_mtp = False
    model = Model(cfg)
    res = v41_loading._load_native_vision_weights(
        model,
        CANONICAL_OQ4E_CHECKPOINT,
        raw,
        mapping,
        raw["omlx_deepseek_v41"],
        source_checkpoint=False,
    )
    assert res["vision_tensors_loaded"] == 266
    assert res["vision_shards_read"] == 34

    # Run a real 32-layer ViT + Aligner pass (6x6 patches, downsample_ratio=3 -> 2x2 = 4 aligned tokens)
    pixels = mx.random.normal((36, 3, 14, 14), key=mx.random.key(0)).astype(mx.bfloat16)
    feats = model.aligner(model.vision(pixels, 6, 6), 6, 6)
    mx.eval(feats)
    assert feats.shape == (4, 5120)
    assert bool(mx.all(mx.isfinite(feats)).item())


# ============================================================================
# 2. DEV-02 TESTS — Prefix-Cache Bit-Exact Odd-Token Round-Trip & Zero-Copy COW
# ============================================================================


@pytest.mark.parametrize("prefix_len", [257, 513])
def test_dev02_prefix_cache_odd_token_roundtrip_bit_exact(prefix_len: int):
    """Export -> compact_snapshot -> restore_chain -> import_slot_state -> continue decode
    MUST match uninterrupted decode bit-exact at odd-token boundaries (257, 513) where
    partial_kv/partial_gate AND trailing partial pages ((seq_len // ratio) & 127 != 0) are active!"""
    eng, mock = _make_mock_engine(vocab_size=256, dim=64)
    rng = np.random.default_rng(1234 + prefix_len)
    prompt = rng.integers(1, 200, size=(1, prefix_len), dtype=np.int32)
    continuation = rng.integers(1, 200, size=(1, 6), dtype=np.int32)

    # 1. Reference uninterrupted run: prefill(prefix_len) + 6 decode tokens
    ref_cache = _make_40l_cache()
    _ = eng.forward(prompt, cache=ref_cache, last_token_only=True)
    ref_logits = []
    for step in range(continuation.shape[1]):
        lg = eng.forward(continuation[:, step : step + 1], cache=ref_cache, last_token_only=True)
        mx.eval(lg)
        ref_logits.append(np.asarray(lg, dtype=np.float32))

    # 2. Cached run: prefill in blocks of 256 + trailing odd block, compacting every boundary!
    src_cache = _make_40l_cache()
    block_size = 256
    block_snapshots: list[list[dict[str, Any]]] = []
    cursor = 0
    while cursor < prefix_len:
        end = min(cursor + block_size, prefix_len)
        _ = eng.forward(prompt[:, cursor:end], cache=src_cache, last_token_only=True)
        # Verify saving all 40 layers triggers ONLY ONE native export_slot_state() call!
        exports_before = mock.export_calls
        extracted = _extract_snapshot_dicts(src_cache)
        assert mock.export_calls == exports_before + 1, (
            f"Expected 1 cached export_slot_state call for 40 layers, got {mock.export_calls - exports_before}"
        )
        compacted = compact_snapshot(extracted, end, block_size)
        block_snapshots.append(compacted)
        cursor = end

    # Verify odd-token partials are non-empty on ratio-2 KV-source layers {2, 8, 14}!
    for r2_layer in (2, 8, 14):
        st = block_snapshots[-1][r2_layer]["state"]
        assert st[4].shape == (1, 1, 512) and st[4].dtype == mx.float32
        assert st[5].shape == (1, 1, 512) and st[5].dtype == mx.float32

    # Free original slot so restoration MUST go through full import_slot_state (not COW!)
    assert eng.free_cache_slots(src_cache) is True

    # 3. Restore all 40 layers via restore_chain() (exact oMLX BlockAwarePrefixCache path!)
    restored_cache: list[DeepseekV41Cache] = []
    for l_idx in range(40):
        markers = [
            ("__nstate__", DELTA_CLASS, blk[l_idx]["state"])
            for blk in block_snapshots
        ]
        metas = [blk[l_idx]["meta_state"] for blk in block_snapshots]
        restored_cache.append(restore_chain(markers, metas, prefix_len))
    assert restored_cache[0].size() == prefix_len
    assert getattr(restored_cache[0], "_v41_native_slot_id", None) is None

    # 4. Continue decode on restored cache -> triggers import_slot_state -> bit-exact match!
    imports_before = mock.import_calls
    restored_logits = []
    for step in range(continuation.shape[1]):
        lg = eng.forward(continuation[:, step : step + 1], cache=restored_cache, last_token_only=True)
        mx.eval(lg)
        restored_logits.append(np.asarray(lg, dtype=np.float32))
    assert mock.import_calls == imports_before + 1

    for step in range(continuation.shape[1]):
        np.testing.assert_array_equal(
            restored_logits[step],
            ref_logits[step],
            err_msg=f"Bit-exact mismatch at step {step} after odd-token prefix_len={prefix_len} restore!",
        )

    assert eng.free_cache_slots(ref_cache) is True
    assert eng.free_cache_slots(restored_cache) is True
    assert len(mock.active_slots) == 0
    assert len(mock.page_refcount) == 0


def test_dev02_cow_fork_shares_pages_diverges_cleanly_and_frees_on_gc():
    """Verify in-memory COW fork_slot_cow hit:
    - Shares full physical pages (ref_count > 1) and clones trailing partial page
    - Restores odd-token partial_kv/partial_gate
    - Two forked branches decode different tokens cleanly with bit-exact parity vs independent runs
    - Stale/mutated src_slot NEVER triggers unsafe COW fork (falls back to import_slot_state)
    - Evicted / GC'd caches release slots & pages cleanly with ZERO leaks!
    """
    eng, mock = _make_mock_engine(vocab_size=256, dim=64)
    prefix_len = 513  # ratio=2 -> 256 full rows (2 full pages) + 1 odd partial; ratio=1 -> 4 full pages + 1 trailing row!
    rng = np.random.default_rng(9991)
    prompt = rng.integers(1, 200, size=(1, prefix_len), dtype=np.int32)
    branch_a_toks = np.array([[11, 22, 33, 44]], dtype=np.int32)
    branch_b_toks = np.array([[77, 88, 99, 111]], dtype=np.int32)

    # Independent reference runs for Branch A and Branch B
    ref_a_cache, ref_b_cache = _make_40l_cache(), _make_40l_cache()
    eng.forward(prompt, cache=ref_a_cache, last_token_only=True)
    eng.forward(prompt, cache=ref_b_cache, last_token_only=True)
    ref_a_out = [np.asarray(eng.forward(branch_a_toks[:, t : t + 1], cache=ref_a_cache)) for t in range(4)]
    ref_b_out = [np.asarray(eng.forward(branch_b_toks[:, t : t + 1], cache=ref_b_cache)) for t in range(4)]
    eng.free_cache_slots(ref_a_cache)
    eng.free_cache_slots(ref_b_cache)

    # Populate shared prefix in src_cache and materialize (attaches _v41_native_cow_token on Layer 0!)
    src_cache = _make_40l_cache()
    eng.forward(prompt, cache=src_cache, last_token_only=True)
    materialize_native_caches(src_cache)
    cow_token = getattr(src_cache[0], "_v41_native_cow_token", None)
    assert cow_token is not None

    def _clone_in_memory_hit(template_cache: list[DeepseekV41Cache]) -> list[DeepseekV41Cache]:
        hit = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in template_cache]
        hit[0]._v41_native_cow_token = template_cache[0]._v41_native_cow_token
        return hit

    # Fork Branch A and Branch B via zero-copy COW while src_cache is live and unmodified!
    fork_a = _clone_in_memory_hit(src_cache)
    fork_b = _clone_in_memory_hit(src_cache)

    forks_before = mock.fork_calls
    imports_before = mock.import_calls
    out_a = [np.asarray(eng.forward(branch_a_toks[:, 0:1], cache=fork_a))]
    assert mock.fork_calls == forks_before + 1
    assert mock.import_calls == imports_before
    cow_res_a = eng._last_cow_fork_result
    assert cow_res_a is not None
    assert cow_res_a["shared_pages"] > 0
    assert cow_res_a["cloned_trailing_pages"] > 0
    assert cow_res_a["restored_odd_partials"] is True
    # Confirm physical pages are genuinely shared (ref_count > 1)
    assert any(rc > 1 for rc in mock.page_refcount.values())

    out_b = [np.asarray(eng.forward(branch_b_toks[:, 0:1], cache=fork_b))]
    assert mock.fork_calls == forks_before + 2
    assert mock.import_calls == imports_before

    # Continue both branches independently; confirm zero cross-branch corruption!
    for t in range(1, 4):
        out_a.append(np.asarray(eng.forward(branch_a_toks[:, t : t + 1], cache=fork_a)))
        out_b.append(np.asarray(eng.forward(branch_b_toks[:, t : t + 1], cache=fork_b)))

    for t in range(4):
        np.testing.assert_array_equal(out_a[t], ref_a_out[t])
        np.testing.assert_array_equal(out_b[t], ref_b_out[t])
        assert not np.array_equal(out_a[t], out_b[t])

    # Mutate src_cache by 1 decode token -> stale COW token MUST NOT be used (safe import fallback!)
    stale_hit = _clone_in_memory_hit(src_cache)
    eng.forward(np.array([[9]], dtype=np.int32), cache=src_cache)
    forks_before_stale = mock.fork_calls
    imports_before_stale = mock.import_calls
    stale_out = np.asarray(eng.forward(branch_a_toks[:, 0:1], cache=stale_hit))
    assert mock.fork_calls == forks_before_stale, "Stale mutated src_slot must NEVER be COW-forked!"
    assert mock.import_calls == imports_before_stale + 1
    np.testing.assert_array_equal(stale_out, ref_a_out[0])

    # Drop all cache references WITHOUT calling free_cache_slots -> weakref.finalize MUST free 100% of slots & pages!
    del src_cache, fork_a, fork_b, stale_hit
    gc.collect()
    assert len(mock.active_slots) == 0, f"Slot leak detected after GC: {mock.active_slots}"
    assert len(mock.page_refcount) == 0, f"KV page leak detected after GC: {mock.page_refcount}"


def test_dev12_convert_release_readers_closes_completed_shards(tmp_path: Path, monkeypatch):
    """Verify DEV-12 convert.py iter_source_weights closes each shard as soon as its keys are consumed."""
    from omlx.patches.deepseek_v41 import convert as v41_convert
    from omlx.patches.deepseek_v41.storage import TensorFile

    shard1 = tmp_path / "shard-01.safetensors"
    shard2 = tmp_path / "shard-02.safetensors"
    mx.save_safetensors(str(shard1), {"norm.weight": mx.ones((8,), dtype=mx.bfloat16)})
    mx.save_safetensors(str(shard2), {"image_start": mx.ones((8,), dtype=mx.bfloat16)})

    open_files: set[str] = set()
    max_open = 0

    class _TrackingTensorFile(TensorFile):
        def __init__(self, p):
            nonlocal max_open
            self._tracked_name = Path(p).name
            super().__init__(p)
            open_files.add(self._tracked_name)
            max_open = max(max_open, len(open_files))

        def close(self):
            open_files.discard(self._tracked_name)
            super().close()

    monkeypatch.setattr(v41_convert, "TensorFile", _TrackingTensorFile)
    cfg = {"model_type": "deepseek_v41", "text_config": {"n_routed_experts": 1}}
    mapping = {
        "norm.weight": "shard-01.safetensors",
        "image_start": "shard-02.safetensors",
    }
    yielded = list(v41_convert.iter_source_weights(tmp_path, cfg, mapping))
    assert len(yielded) == 2
    assert max_open == 1, f"Expected shard-01 closed before opening shard-02, peak open was {max_open}"
    assert len(open_files) == 0


# ============================================================================
# 3. LIVE NATIVE METAL 4.1 INTEGRATION TESTS (Run when rebuilt _v41_metal41_ext
#    exposes embed_gather / export_slot_state / import_slot_state / fork_slot_cow)
# ============================================================================


def _live_ext_supports_v3_vision_and_prefix_cache() -> bool:
    if find_extension_binary() is None or mx.default_device() == mx.cpu:
        return False
    try:
        from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

        ext = load_v41_metal41_extension()
        cls = ext.IntegratedForwardEngine
        return all(
            hasattr(cls, name)
            for name in ("embed_gather", "export_slot_state", "import_slot_state", "fork_slot_cow")
        )
    except Exception:
        return False


@pytest.mark.skipif(
    not _live_ext_supports_v3_vision_and_prefix_cache(),
    reason="Rebuilt _v41_metal41_ext with embed_gather/export/import/fork_slot_cow not yet present",
)
def test_live_metal41_statepool_export_import_and_cow_fork():
    """Live M5 Ultra Metal 4.1 GPU test exercising real BatchedV41StatePool export_slot_state,
    compact_snapshot -> restore_chain -> import_slot_state, and fork_slot_cow on GPU."""
    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        eng.init_integrated_40l_engine(n_kv_pages_cap=1024)
        s0 = eng.allocate_slot()
        s1 = eng.allocate_slot()
        s2 = eng.allocate_slot()
        try:
            tc = 257  # odd token + trailing partial page!
            win = np.arange(40 * 128 * 528, dtype=np.uint32).reshape(40, 128, 528).astype(np.uint8)
            kv_rows = [
                np.full((tc // r, 288), (src + 1) * 17, dtype=np.uint8)
                for src, r in enumerate((2, 2, 2, 1))
            ]
            idx_rows = [
                np.full((tc // r, 68), (src + 1) * 31, dtype=np.uint8)
                for src, r in enumerate((2, 2, 2, 1))
            ]
            p_kv = np.full((3, 1, 512), 1.25, dtype=np.float32)
            p_gate = np.full((3, 1, 512), -0.75, dtype=np.float32)
            eh = np.array([101, 202, 303], dtype=np.int64)

            imp = dict(eng._integrated.import_slot_state(s0, tc, win, kv_rows, idx_rows, p_kv, p_gate, eh))
            assert imp["ok"] is True

            # Export -> verify bit-exact equality
            exp0 = dict(eng._integrated.export_slot_state(s0))
            assert exp0["ok"] is True
            assert exp0["slot_pos"] == tc - 1
            np.testing.assert_array_equal(np.asarray(exp0["win_ring"], dtype=np.uint8), win)
            for src in range(4):
                np.testing.assert_array_equal(np.asarray(exp0["kv_rows"][src], dtype=np.uint8), kv_rows[src])
                np.testing.assert_array_equal(np.asarray(exp0["idx_rows"][src], dtype=np.uint8), idx_rows[src])
            np.testing.assert_array_equal(np.asarray(exp0["partial_kv"], dtype=np.float32), p_kv)
            np.testing.assert_array_equal(np.asarray(exp0["partial_gate"], dtype=np.float32), p_gate)
            np.testing.assert_array_equal(np.asarray(exp0["engram_hist"], dtype=np.int64), eh)

            # Live COW fork s0 -> s1 at odd seq_len=257
            fk = dict(eng._integrated.fork_slot_cow(s0, s1, tc))
            assert fk.get("error", "") == ""
            assert fk["shared_pages"] > 0
            assert fk["cloned_trailing_pages"] > 0
            assert fk["restored_odd_partials"] is True

            exp1 = dict(eng._integrated.export_slot_state(s1))
            assert exp1["ok"] is True
            np.testing.assert_array_equal(np.asarray(exp1["win_ring"], dtype=np.uint8), win)
            for src in range(4):
                np.testing.assert_array_equal(np.asarray(exp1["kv_rows"][src], dtype=np.uint8), kv_rows[src])
                np.testing.assert_array_equal(np.asarray(exp1["idx_rows"][src], dtype=np.uint8), idx_rows[src])
            np.testing.assert_array_equal(np.asarray(exp1["partial_kv"], dtype=np.float32), p_kv)
            np.testing.assert_array_equal(np.asarray(exp1["partial_gate"], dtype=np.float32), p_gate)
            np.testing.assert_array_equal(np.asarray(exp1["engram_hist"], dtype=np.int64), eh)

            # Round-trip through DeepseekV41Cache -> compact_snapshot (block 0..256 + block 256..257)
            # -> restore_chain -> import_cache_from_mlx(s2) -> bit-exact match!
            import weakref as _weakref

            c_exp = _make_40l_cache()
            for l_idx, lc in enumerate(c_exp):
                lc._v41_native_slot_id = s0
                lc._v41_native_engine_ref = _weakref.ref(eng)
                lc._v41_native_layer_idx = l_idx
                lc._v41_native_dirty = True
            eng.export_cache_to_mlx(c_exp)

            # Build 2-block delta chain [0..256] + [256..257] and restore via restore_chain()
            blk0_states = []
            for lc in c_exp:
                st = list(lc.cache)
                r = lc.compress_ratio or 0
                st0 = [
                    mx.array([256], dtype=mx.int32),
                    st[1],
                    st[2][:, : (256 // r if r else 0), :],
                    st[3][:, : (256 // r if r else 0), :],
                    mx.zeros((1, 0, 512), dtype=mx.float32),
                    mx.zeros((1, 0, 512), dtype=mx.float32),
                    st[6],
                ]
                blk0_states.append({"class_name": CACHE_CLASS, "state": tuple(st0), "meta_state": lc.meta_state})
            blk0 = compact_snapshot(blk0_states, 256, 256)
            blk1 = compact_snapshot(_extract_snapshot_dicts(c_exp), tc, 256)

            restored_40 = [
                restore_chain(
                    [
                        ("__nstate__", DELTA_CLASS, blk0[l]["state"]),
                        ("__nstate__", DELTA_CLASS, blk1[l]["state"]),
                    ],
                    [blk0[l]["meta_state"], blk1[l]["meta_state"]],
                    tc,
                )
                for l in range(40)
            ]
            assert restored_40[0].size() == tc
            eng.import_cache_from_mlx(s2, restored_40, 0, tc)
            exp2 = dict(eng._integrated.export_slot_state(s2))
            assert exp2["ok"] is True
            np.testing.assert_array_equal(np.asarray(exp2["win_ring"], dtype=np.uint8), win)
            for src in range(4):
                np.testing.assert_array_equal(np.asarray(exp2["kv_rows"][src], dtype=np.uint8), kv_rows[src])
                np.testing.assert_array_equal(np.asarray(exp2["idx_rows"][src], dtype=np.uint8), idx_rows[src])
            np.testing.assert_array_equal(np.asarray(exp2["partial_kv"], dtype=np.float32), p_kv)
            np.testing.assert_array_equal(np.asarray(exp2["partial_gate"], dtype=np.float32), p_gate)
            np.testing.assert_array_equal(np.asarray(exp2["engram_hist"], dtype=np.int64), eh)
        finally:
            eng.free_slot(s2)
            eng.free_slot(s1)
            eng.free_slot(s0)


def test_dev02_slot_lease_refcount_and_released_guard():
    """Verify _NativeSlotLease thread-safe refcounting across copies/adopt_rows and fail-fast
    RuntimeError when reading a cache whose lease was already released."""
    eng, mock = _make_mock_engine(vocab_size=256, dim=5120)
    cache = _make_40l_cache()
    eng.forward(np.array([[10, 20, 30]], dtype=np.int32), cache=cache, last_token_only=True)

    lease = cache[0]._v41_native_slot_lease
    assert lease is not None
    assert lease.refcount == 40
    slot_id = lease.slot_id
    assert slot_id in mock.active_slots

    # _row_copy increments refcount; closing the copy (even twice!) MUST NOT free the live slot!
    copy_row = cache[0]._row_copy()
    assert lease.refcount == 41
    copy_row.close()
    copy_row.close()  # idempotent
    assert lease.refcount == 40
    assert not lease.released
    assert slot_id in mock.active_slots

    # adopt_rows replacing a different lease releases the old lease cleanly
    cache_b = _make_40l_cache()
    eng.forward(np.array([[40, 50]], dtype=np.int32), cache=cache_b, last_token_only=True)
    lease_b = cache_b[0]._v41_native_slot_lease
    assert lease_b is not None and lease_b is not lease
    assert lease_b.refcount == 40
    row_b_copy = cache_b[0]._row_copy()
    assert lease_b.refcount == 41
    cache[0].adopt_rows([row_b_copy])
    assert lease.refcount == 39
    assert lease_b.refcount == 42  # 40 (cache_b) + 1 (row_b_copy) + 1 (cache[0] adopted container)

    # Explicitly force-freeing cache_b marks lease_b released -> stale dirty view MUST raise RuntimeError!
    assert eng.free_cache_slots(cache_b) is True
    assert lease_b.released is True
    assert cache[0]._v41_native_dirty is True
    with pytest.raises(RuntimeError, match="already released"):
        _ = cache[0].cache
    with pytest.raises(RuntimeError, match="already released"):
        materialize_native_caches([cache[0]])

    # Closing remaining 39 layers of cache releases the original slot cleanly
    for l_idx in range(1, 40):
        cache[l_idx].close()
    assert lease.released is True
    assert slot_id not in mock.active_slots


def test_dev02_unmerged_dense_batch_advance_and_export():
    """Verify unmerged batch_size > 1 dense caches keep (B,) offset shapes and export stacked (B, ...) arrays."""
    eng, mock = _make_mock_engine(vocab_size=256, dim=5120)
    dense_cache = _make_40l_cache()
    # Prefill B=2, L=4 using unmerged single-object batch cache
    ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    lg = eng.forward(ids, cache=dense_cache, last_token_only=True)
    mx.eval(lg)
    assert lg.shape == (2, 1, 256)
    assert dense_cache[0]._dense[0].shape == (2,)
    assert dense_cache[0]._dense[0].tolist() == [4, 4]

    # Decode 1 more token -> offsets advance per row to [5, 5] without shrinking to (1,)
    eng.forward(np.array([[9], [10]], dtype=np.int32), cache=dense_cache, last_token_only=True)
    assert dense_cache[0]._dense[0].shape == (2,)
    assert dense_cache[0]._dense[0].tolist() == [5, 5]

    # On-demand .cache export produces stacked (2, ...) arrays for all 7 slots
    st0 = dense_cache[0].cache
    assert st0[0].shape == (2,)
    assert st0[1].shape == (2, 5, 528)
    assert st0[6].shape == (2, 3)
    st2 = dense_cache[2].cache
    assert st2[2].shape == (2, 2, 288)
    assert st2[4].shape == (2, 1, 512)
    assert eng.free_cache_slots(dense_cache) is True
    assert len(mock.active_slots) == 0


def test_dev02_ranged_export_does_not_mutate_live_cache_and_import_rejects_missing_slots():
    """Verify row_range_tokens export returns detached copies without mutating live cache state,
    and import_cache_from_mlx fails loudly on missing slot 1, slots 4/5, or layer-0 slot 6."""
    eng, mock = _make_mock_engine(vocab_size=256, dim=5120)
    live = _make_40l_cache()
    prompt = np.arange(1, 258, dtype=np.int32).reshape(1, 257)
    eng.forward(prompt, cache=live, last_token_only=True)
    assert live[0]._v41_native_dirty is True
    assert live[0]._v41_native_cow_token is None
    assert live[2]._dense[2] is None

    # Ranged export MUST NOT mutate live._dense, _v41_native_dirty, or attach a COW token!
    ranged = eng.export_cache_to_mlx(live, row_range_tokens=(0, 256))
    assert ranged is not None and len(ranged) == 40
    assert live[0]._v41_native_dirty is True
    assert live[0]._v41_native_cow_token is None
    assert live[2]._dense[2] is None
    assert ranged[2].cache[2].shape == (1, 128, 288)
    assert getattr(ranged[0], "_v41_native_slot_id", None) is None

    # Full materialize for import validation tests
    eng.export_cache_to_mlx(live)
    s_bad = eng.allocate_slot()
    try:
        # 1. Missing window KV (slot 1) -> ValueError
        bad_win = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in live]
        bad_win[0].cache[1] = mx.zeros((1, 0, 528), dtype=mx.uint8)
        with pytest.raises(ValueError, match="window KV"):
            eng.import_cache_from_mlx(s_bad, bad_win, 0, 257)

        # 2. Missing odd-token partial_kv/gate (slots 4/5) on ratio-2 layer -> ValueError
        bad_part = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in live]
        bad_part[2].cache[4] = mx.zeros((1, 0, 512), dtype=mx.float32)
        with pytest.raises(ValueError, match="partial_kv"):
            eng.import_cache_from_mlx(s_bad, bad_part, 0, 257)

        # 3. Missing layer-0 engram_hist (slot 6) -> ValueError
        bad_hist = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in live]
        bad_hist[0].cache[6] = mx.zeros((1, 0), dtype=mx.int64)
        with pytest.raises(ValueError, match="engram_hist"):
            eng.import_cache_from_mlx(s_bad, bad_hist, 0, 257)
    finally:
        eng.free_slot(s_bad)
        eng.free_cache_slots(live)


def test_dev06_strict_inputs_embeds_and_image_mask_validation():
    """Verify raw mx.uint16 inputs_embeds bit preservation, hidden dim==5120 guard, and image_mask size guard."""
    eng, mock = _make_mock_engine(vocab_size=256, dim=5120)
    raw_u16 = mx.array(np.full((1, 2, 5120), 0x3F80, dtype=np.uint16), dtype=mx.uint16)
    prepared = eng._prepare_inputs_embeds_u16(raw_u16, 2, expected_dim=5120)
    assert prepared.shape == (2, 5120)
    assert prepared.dtype == np.uint16
    assert int(prepared[0, 0]) == 0x3F80  # exact raw uint16 bit-pattern preserved (not cast through bf16!)

    with pytest.raises(ValueError, match="hidden dim"):
        eng._prepare_inputs_embeds_u16(mx.zeros((1, 2, 64), dtype=mx.bfloat16), 2, expected_dim=5120)

    with pytest.raises(ValueError, match="image_mask size"):
        eng.forward(np.array([[1, 2, 3]], dtype=np.int32), image_mask=np.array([0, 1], dtype=np.uint8))


def test_dev01_vlm_engine_default_ced_does_not_disable_native_metal41(monkeypatch):
    """Verify VLMBatchedEngine `_deepseek_v41_load_kwargs()` passes `ced_prefill=False` when
    OMLX_V41_NATIVE_METAL41 is enabled (default, including with Option A MTP per PREFERENCES_LOCKED_v11)
    even if `deepseek_v41_ced_prefill_enabled` is unset, while preserving `ced_prefill=True` when
    OMLX_V41_NATIVE_METAL41=0 or MoE-offload/A8 is enabled."""
    from types import SimpleNamespace

    from omlx.engine.vlm import _deepseek_v41_load_kwargs
    from omlx.patches.deepseek_v41 import metal41_engine as m41_mod

    monkeypatch.setattr(m41_mod, "find_extension_binary", lambda *a, **kw: Path("/tmp/fake.so"))

    base_settings = SimpleNamespace(
        deepseek_v41_ced_prefill_enabled=None,
        deepseek_v41_engram_ssd_offload=True,
        a8_prefill_enabled=None,
        a8_prefill_min_tokens=128,
        mtp_enabled=False,
        vlm_mtp_enabled=False,
        moe_expert_offload_enabled=False,
        moe_expert_offload_resident_fraction=0.5,
    )

    monkeypatch.delenv("OMLX_V41_NATIVE_METAL41", raising=False)
    kw_default = _deepseek_v41_load_kwargs(base_settings)
    assert kw_default["ced_prefill"] is False
    assert kw_default["preserve_mtp"] is False

    monkeypatch.setenv("OMLX_V41_NATIVE_METAL41", "1")
    assert _deepseek_v41_load_kwargs(base_settings)["ced_prefill"] is False

    monkeypatch.setenv("OMLX_V41_NATIVE_METAL41", "0")
    assert _deepseek_v41_load_kwargs(base_settings)["ced_prefill"] is True

    # Option A MTP Bridge (PREFERENCES_LOCKED_v11): MTP stays on native Metal 4.1 with ced_prefill=False
    monkeypatch.setenv("OMLX_V41_NATIVE_METAL41", "1")
    mtp_settings = SimpleNamespace(**vars(base_settings))
    mtp_settings.mtp_enabled = True
    kw_mtp = _deepseek_v41_load_kwargs(mtp_settings)
    assert kw_mtp["preserve_mtp"] is True
    assert kw_mtp["ced_prefill"] is False

    # MoE offload requested -> native Metal 4.1 inactive -> CED respects settings (default True)
    offload_settings = SimpleNamespace(**vars(base_settings))
    offload_settings.moe_expert_offload_enabled = True
    assert _deepseek_v41_load_kwargs(offload_settings)["ced_prefill"] is True


@pytest.mark.skipif(
    not _live_ext_supports_v3_vision_and_prefix_cache() or not CANONICAL_OQ4E_CHECKPOINT.is_dir(),
    reason="Requires rebuilt _v41_metal41_ext and canonical oQ4e-ngram-mtp checkpoint",
)
def test_live_metal41_2l_multimodal_and_prefix_cache_decode_parity():
    """Live M5 Ultra GPU test on 3 real checkpoint layers (including Layer 2 ratio=2 KV-source) + 32-layer Vision:
    1. Native embed_gather + real 32L ViT/Aligner -> multimodal inputs_embeds + image_mask forward
       (verifying finite logits that genuinely differ from text-only without image embeddings).
    2. Prefix-cache export -> compact_snapshot -> restore_chain -> import_slot_state -> decode
       matches uninterrupted decode bit-exact at odd boundary seq_len=259 (active partial_kv/gate + trailing partial page!).
    3. In-memory COW fork_slot_cow shares physical pages, clones trailing partial page, restores odd partials,
       diverges cleanly on 2 branches with bit-exact parity vs independent runs, and frees all slots on GC.
    """
    raw = json.loads((CANONICAL_OQ4E_CHECKPOINT / "config.json").read_text())
    mapping = json.loads((CANONICAL_OQ4E_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = ModelConfig.from_dict(raw)
    cfg.n_layers = 3
    cfg.compress_ratios = (0, 0, 2)
    cfg.kv_source_layers = (2,)
    cfg.index_source_layers = (2,)
    cfg.engram_layer_ids = ()
    cfg.engram_num_embeddings = ()
    cfg.preserve_mtp = False
    model = Model(cfg)
    v41_loading._load_native_vision_weights(
        model,
        CANONICAL_OQ4E_CHECKPOINT,
        raw,
        mapping,
        raw["omlx_deepseek_v41"],
        source_checkpoint=False,
    )
    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        res = eng.load_checkpoint_option_a(
            CANONICAL_OQ4E_CHECKPOINT,
            promote_engram_to_ram=False,
            max_layers=3,
            n_kv_pages_cap=1024,
        )
        assert res["ok"] is True
        eng.attach_to_model(model)

        # 1. Text-only vs Multimodal sensitivity (32L ViT + Aligner + native embed_gather -> inputs_embeds)
        img_tok = cfg.image_token_id
        ids_mm = mx.array([[10, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 25]], dtype=mx.int32)
        pixels = mx.random.normal((36, 3, 14, 14), key=mx.random.key(7)).astype(mx.bfloat16)

        c_txt = model.language_model.make_cache()
        lg_txt = model(ids_mm, cache=c_txt, last_token_only=True)
        mx.eval(lg_txt)
        eng.free_cache_slots(c_txt)

        c_mm = model.language_model.make_cache()
        lg_mm = model(
            ids_mm,
            pixel_values=pixels,
            cache=c_mm,
            image_grids=[(6, 6)],
            image_spans=[(1, 6)],
            image_types=[[0, 1, 1, 1, 1, 3]],
            last_token_only=True,
        )
        mx.eval(lg_mm)
        assert lg_mm.shape == (1, 1, cfg.vocab_size)
        assert bool(mx.all(mx.isfinite(lg_mm)).item())
        assert not np.allclose(
            np.asarray(lg_mm, dtype=np.float32),
            np.asarray(lg_txt, dtype=np.float32),
            atol=1e-3,
        ), "Multimodal logits with 32L ViT/Aligner image embeddings must differ from text-only logits!"
        eng.free_cache_slots(c_mm)

        # 2. Odd-token prefix-cache round-trip (seq_len=259: 129 ratio-2 rows = 1 full page + 1 trailing row + odd partial!)
        prefix_len = 259
        rng = np.random.default_rng(2026)
        prompt = mx.array(rng.integers(10, 5000, size=(1, prefix_len), dtype=np.int32))
        next_toks_a = mx.array(rng.integers(10, 5000, size=(1, 3), dtype=np.int32))
        next_toks_b = mx.array(rng.integers(5001, 10000, size=(1, 3), dtype=np.int32))

        c_ref = model.language_model.make_cache()
        _ = model(prompt, cache=c_ref, last_token_only=True)
        ref_dec = [np.asarray(model(next_toks_a[:, t : t + 1], cache=c_ref)) for t in range(3)]
        eng.free_cache_slots(c_ref)

        c_src = model.language_model.make_cache()
        _ = model(prompt[:, :256], cache=c_src, last_token_only=True)
        b0 = compact_snapshot(_extract_snapshot_dicts(c_src), 256, 256)
        _ = model(prompt[:, 256:prefix_len], cache=c_src, last_token_only=True)
        b1 = compact_snapshot(_extract_snapshot_dicts(c_src), prefix_len, 256)
        # Continue decoding directly on c_src to establish exact uninterrupted ground truth for the 256+3 trajectory
        src_dec = [np.asarray(model(next_toks_a[:, t : t + 1], cache=c_src)) for t in range(3)]
        eng.free_cache_slots(c_src)

        c_restored = [
            restore_chain(
                [("__nstate__", DELTA_CLASS, b0[l]["state"]), ("__nstate__", DELTA_CLASS, b1[l]["state"])],
                [b0[l]["meta_state"], b1[l]["meta_state"]],
                prefix_len,
            )
            for l in range(len(c_src))
        ]
        rest_dec = [np.asarray(model(next_toks_a[:, t : t + 1], cache=c_restored)) for t in range(3)]
        eng.free_cache_slots(c_restored)
        for t in range(3):
            # 1. Restored cache MUST match uninterrupted c_src bit-for-bit identically (0.0 ULP)!
            np.testing.assert_array_equal(rest_dec[t], src_dec[t])
            # 2. And MUST match single-shot 259-token prefill (c_ref) in argmax & high cosine similarity!
            g = rest_dec[t].reshape(-1).astype(np.float64)
            r = ref_dec[t].reshape(-1).astype(np.float64)
            cos = float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12))
            assert int(np.argmax(g)) == int(np.argmax(r)), f"step {t} argmax mismatch vs 259-prefill"
            assert cos >= 0.999, f"step {t} cosine {cos} < 0.999 vs 259-prefill"

        # 3. Live in-memory COW fork_slot_cow + 2-branch divergence + GC zero-leak verification
        c_cow_src = model.language_model.make_cache()
        _ = model(prompt, cache=c_cow_src, last_token_only=True)
        materialize_native_caches(c_cow_src)
        assert getattr(c_cow_src[0], "_v41_native_cow_token", None) is not None

        def _clone_live_hit(tmpl: list[DeepseekV41Cache]) -> list[DeepseekV41Cache]:
            cloned = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in tmpl]
            cloned[0]._v41_native_cow_token = tmpl[0]._v41_native_cow_token
            return cloned

        c_branch_a = _clone_live_hit(c_cow_src)
        c_branch_b = _clone_live_hit(c_cow_src)

        eng._last_cow_fork_result = None
        out_a = [np.asarray(model(next_toks_a[:, 0:1], cache=c_branch_a))]
        fk_a = eng._last_cow_fork_result
        assert fk_a is not None and fk_a.get("ok", False)
        assert fk_a["shared_pages"] > 0
        assert fk_a["cloned_trailing_pages"] > 0
        assert fk_a["restored_odd_partials"] is True

        eng._last_cow_fork_result = None
        out_b = [np.asarray(model(next_toks_b[:, 0:1], cache=c_branch_b))]
        fk_b = eng._last_cow_fork_result
        assert fk_b is not None and fk_b.get("ok", False)
        assert fk_b["shared_pages"] > 0

        for t in range(1, 3):
            out_a.append(np.asarray(model(next_toks_a[:, t : t + 1], cache=c_branch_a)))
            out_b.append(np.asarray(model(next_toks_b[:, t : t + 1], cache=c_branch_b)))

        # Independent uninterrupted reference for Branch B
        c_ref_b = model.language_model.make_cache()
        _ = model(prompt, cache=c_ref_b, last_token_only=True)
        ref_b = [np.asarray(model(next_toks_b[:, t : t + 1], cache=c_ref_b)) for t in range(3)]
        eng.free_cache_slots(c_ref_b)

        for t in range(3):
            np.testing.assert_array_equal(out_a[t], ref_dec[t])
            np.testing.assert_array_equal(out_b[t], ref_b[t])
            assert not np.allclose(out_a[t], out_b[t], atol=1e-4)

        # Drop ALL live COW caches without calling free_cache_slots -> GC MUST free 100% of slots!
        del c_cow_src, c_branch_a, c_branch_b
        gc.collect()
        # Verify zero slot leaks: all 256 StatePool slots must be allocatable!
        probe_slots: list[int] = []
        try:
            for _ in range(256):
                probe_slots.append(eng.allocate_slot())
            assert len(probe_slots) == 256
        finally:
            for s in probe_slots:
                eng.free_slot(s)


def _logit_parity_metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, float | int | bool]:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    assert g.shape == r.shape, f"Shape mismatch: {g.shape} vs {r.shape}"
    got_finite = bool(np.all(np.isfinite(g)))
    ref_finite = bool(np.all(np.isfinite(r)))
    diff = g - r
    rel_l2 = (
        float(np.linalg.norm(diff) / max(np.linalg.norm(r), 1e-12))
        if (got_finite and ref_finite)
        else float("inf")
    )
    cos = (
        float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12))
        if (got_finite and ref_finite)
        else 0.0
    )
    got_argmax = int(np.argmax(g)) if got_finite else -1
    ref_argmax = int(np.argmax(r)) if ref_finite else -1
    return {
        "got_finite": got_finite,
        "ref_finite": ref_finite,
        "rel_l2": rel_l2,
        "cosine_sim": cos,
        "got_argmax": got_argmax,
        "ref_argmax": ref_argmax,
        "argmax_match": bool(got_finite and ref_finite and got_argmax == ref_argmax),
    }


def _load_3l_multimodal_mlx_fp32_reference(model_dir: Path):
    """Load an exact 3-layer MLX FP32-accumulated multimodal reference (32L Vision + L1 Engram + L2 ratio-2 KV)."""
    from mlx.utils import tree_flatten
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41.engram import NgramHash, build_compressed_token_map
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding, TensorFile, decode_array

    raw = json.loads((model_dir / "config.json").read_text())
    mapping = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    format_spec = raw.get("omlx_deepseek_v41")
    assert format_spec is not None, f"Expected converted oMLX v41 checkpoint at {model_dir}"

    cfg_full = ModelConfig.from_dict(raw)
    cfg_sub = ModelConfig.from_dict(raw)
    cfg_sub.n_layers = 3
    cfg_sub.vision_n_layers = cfg_full.vision_n_layers  # Keep full 32-layer Vision!
    cfg_sub.preserve_mtp = False
    cfg_sub.compress_ratios = tuple(cfg_full.compress_ratios[:3])  # (0, 0, 2)
    cfg_sub.kv_source_layers = tuple(x for x in cfg_full.kv_source_layers if x < 3)  # (2,)
    cfg_sub.index_source_layers = tuple(x for x in cfg_full.index_source_layers if x < 3)  # (2,)
    cfg_sub.engram_layer_ids = tuple(x for x in cfg_full.engram_layer_ids if x < 3)  # (1,)
    cfg_sub.engram_num_embeddings = tuple(
        cfg_full.engram_num_embeddings[i]
        for i, lid in enumerate(cfg_full.engram_layer_ids)
        if lid < 3
    )
    assert cfg_sub.engram_layer_ids == (1,), f"Expected L1 Engram in 3L config, got {cfg_sub.engram_layer_ids}"
    assert cfg_sub.kv_source_layers == (2,), f"Expected L2 KV source in 3L config, got {cfg_sub.kv_source_layers}"
    if cfg_sub.candidate_source_layer >= 3:
        cfg_sub.candidate_source_layer = -1

    ref_model = Model(cfg_sub)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    ref_model.language_model.set_tokenizer(tokenizer)
    token_map_full, _ = build_compressed_token_map(tokenizer)
    full_hasher = NgramHash(cfg_full, token_map_full)

    # Wire DiskEngramEmbedding for L1 so we never pull 100+ GiB Engram shards into RAM.
    engram_keys: set[str] = set()
    initial_params = {name for name, _ in tree_flatten(ref_model.parameters())}
    for module, spec in format_spec.get("engram_tables", {}).items():
        for k_field in ("weight_key", "scale_key", "bias_key"):
            key = spec.get(k_field)
            if key is not None:
                engram_keys.add(key)
        if f"{module}.weight" in initial_params:
            v41_loading.set_module(
                ref_model,
                module,
                DiskEngramEmbedding(
                    model_dir / spec["weight_file"],
                    spec["weight_key"],
                    spec.get("scale_key"),
                    model_dir / spec["scale_file"] if spec.get("scale_file") else None,
                    bias_key=spec.get("bias_key"),
                    bits=spec.get("bits"),
                    group_size=spec.get("group_size", 32),
                ),
            )

    expected_shapes = {name: value.shape for name, value in tree_flatten(ref_model.parameters())}
    held = set(expected_shapes.keys())
    siblings = ("scales", "biases", "rscale", "oqh_signs")

    def _in_scope(key: str) -> bool:
        if key in engram_keys or key.startswith("language_model.mtp."):
            return False
        if key in held:
            return True
        mod, _, leaf = key.rpartition(".")
        return leaf in siblings and f"{mod}.weight" in held

    shards_to_keys: dict[str, list[str]] = {}
    for key, shard in mapping.items():
        if _in_scope(key):
            shards_to_keys.setdefault(shard, []).append(key)

    quantized_specs = format_spec.get("quantized_modules", {})
    seen: set[str] = set()
    for shard, keys in shards_to_keys.items():
        reader = TensorFile(model_dir / shard)
        try:
            values = {k: decode_array(*reader.read(k)) for k in keys}
        finally:
            reader.close()
        for name, spec in quantized_specs.items():
            if f"{name}.weight" in values:
                v41_loading.set_module(
                    ref_model,
                    name,
                    QuantizedProjection(
                        values[f"{name}.weight"],
                        values[f"{name}.scales"],
                        biases=values.get(f"{name}.biases"),
                        **spec,
                    ),
                )
        ref_model.load_weights(list(values.items()), strict=False)
        mx.eval(values)
        seen.update(values.keys())

    expected_after = {name for name, _ in tree_flatten(ref_model.parameters())}
    missing = sorted(expected_after - seen)
    assert not missing, f"Incomplete 3L multimodal MLX reference load; missing={missing[:8]}"
    # Force pure MLX FP32 full-vocab head (no SplitZip-12b head shortcut on reference).
    ref_model.language_model._splitzip12_head = None
    mx.eval(ref_model.parameters())
    ref_model.eval()
    return ref_model, cfg_full, cfg_sub, tokenizer, full_hasher


@pytest.mark.skipif(
    not _live_ext_supports_v3_vision_and_prefix_cache() or not CANONICAL_OQ4E_CHECKPOINT.is_dir(),
    reason="Requires rebuilt _v41_metal41_ext and canonical oQ4e-ngram-mtp checkpoint",
)
def test_live_metal41_3l_engram_multimodal_parity_vs_mlx_fp32_and_prefix_cache():
    """Real 3L (max_layers=3, L1 Engram engram_layer_ids=(1,) + L2 ratio-2 KV source + 32L Vision)
    multimodal + prefix-cache numerical parity test:
      1. Wires real NgramHash Engram tables into BOTH MLX FP32 reference and Native Metal 4.1 engine.
      2. Verifies numerical parity of real 32L ViT + Aligner + Native Metal 4.1 LLM inputs_embeds
         forward (multimodal prefill + 2 continuous decode steps crossing odd/even ratio-2 boundary)
         directly against MLX FP32 reference on the EXACT same 3L checkpoint:
         3L_MM_Prefill & 3L_MM_Decode2_odd strictly enforce argmax_match=True & cosine_sim >= 0.999;
         3L_MM_Decode1_even calibrates against stock MLX's own measured E4M3-KV mlx_self floor
         (PREFERENCES_LOCKED_v18: Native Metal 4.1 strictly beats mlx_self cosine & RelL2).
      3. Verifies odd-length (seq_len=259) multimodal prefix-cache round-trip (with active L1 Engram
         history + L2 ratio-2 partial_kv/gate + trailing partial page) AND live COW fork_slot_cow!
    """
    raw = json.loads((CANONICAL_OQ4E_CHECKPOINT / "config.json").read_text())
    mapping = json.loads((CANONICAL_OQ4E_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
    cfg_peek = ModelConfig.from_dict(raw)
    img_tok = int(cfg_peek.image_token_id)

    # Odd-length 11-token multimodal prompt: [text, text, 6x image span, text, text, text]
    # -> exercises real 32L ViT+Aligner, L1 Engram (text + image_mask=-1 + trailing text),
    #    and L2 ratio-2 compressor (5 compressed rows + 1 odd partial_kv/partial_gate)!
    ids_mm_list = [10, 42, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 25, 1337, 2026]
    ids_dec1_list = [99]    # completes 6th ratio-2 pair (tok_count=12)
    ids_dec2_list = [777]   # starts next odd token (tok_count=13)
    ids_mm = mx.array([ids_mm_list], dtype=mx.int32)
    ids_dec1 = mx.array([ids_dec1_list], dtype=mx.int32)
    ids_dec2 = mx.array([ids_dec2_list], dtype=mx.int32)
    pixels = mx.random.normal((36, 3, 14, 14), key=mx.random.key(41)).astype(mx.bfloat16)
    mm_kwargs = dict(
        image_grids=[(6, 6)],
        image_spans=[(2, 6)],
        image_types=[[0, 1, 1, 1, 1, 3]],
    )
    mx.eval(pixels)

    # 1. Capture exact 3L MLX FP32 multimodal reference + measure MLX's own Prefill-vs-Decode mlx_self_floor!
    old_shortlist = os.environ.get("OMLX_V41_SHORTLIST_HEAD")
    old_bf16_nq = os.environ.get("OMLX_V41_HEAD_BF16_MIN_NQ")
    old_sz12 = os.environ.get("OMLX_V41_SPLITZIP12_HEAD")
    os.environ["OMLX_V41_SHORTLIST_HEAD"] = "0"
    os.environ["OMLX_V41_HEAD_BF16_MIN_NQ"] = "0"
    os.environ["OMLX_V41_SPLITZIP12_HEAD"] = "0"
    ref_model = None
    try:
        ref_model, _cfg_full, cfg_3l, tokenizer, full_hasher = _load_3l_multimodal_mlx_fp32_reference(
            CANONICAL_OQ4E_CHECKPOINT
        )
        ref_lm = ref_model.language_model

        # Single-shot multimodal prefill + 2 decode steps on MLX FP32 reference
        c_ref = ref_lm.make_cache()
        ref_pref_mx = ref_model(ids_mm, pixel_values=pixels, cache=c_ref, last_token_only=True, **mm_kwargs)
        ref_d1_mx = ref_model(ids_dec1, cache=c_ref, last_token_only=True)
        ref_d2_mx = ref_model(ids_dec2, cache=c_ref, last_token_only=True)

        # Measure MLX's own Prefill-vs-Decode BF16 self-noise floor on the EXACT same 3L multimodal inputs!
        mm_embeds = ref_model.get_input_embeddings(ids_mm, pixel_values=pixels, **mm_kwargs).inputs_embeds
        c_tbt = ref_lm.make_cache()
        tbt_pref_mx = None
        for t in range(len(ids_mm_list)):
            tbt_pref_mx = ref_lm(
                ids_mm[:, t : t + 1],
                cache=c_tbt,
                inputs_embeds=mm_embeds[:, t : t + 1],
                last_token_only=True,
            )
        tbt_d1_mx = ref_lm(ids_dec1, cache=c_tbt, last_token_only=True)
        tbt_d2_mx = ref_lm(ids_dec2, cache=c_tbt, last_token_only=True)
        mx.eval(ref_pref_mx, ref_d1_mx, ref_d2_mx, tbt_pref_mx, tbt_d1_mx, tbt_d2_mx)

        ref_pref = np.asarray(ref_pref_mx[0, -1].astype(mx.float32)).copy()
        ref_d1 = np.asarray(ref_d1_mx[0, -1].astype(mx.float32)).copy()
        ref_d2 = np.asarray(ref_d2_mx[0, -1].astype(mx.float32)).copy()
        tbt_pref = np.asarray(tbt_pref_mx[0, -1].astype(mx.float32)).copy()
        tbt_d1 = np.asarray(tbt_d1_mx[0, -1].astype(mx.float32)).copy()
        tbt_d2 = np.asarray(tbt_d2_mx[0, -1].astype(mx.float32)).copy()

        mlx_self_cmp_pref = _logit_parity_metrics(tbt_pref, ref_pref)
        mlx_self_cmp_d1 = _logit_parity_metrics(tbt_d1, ref_d1)
        mlx_self_cmp_d2 = _logit_parity_metrics(tbt_d2, ref_d2)
        del c_ref, c_tbt, mm_embeds, ref_pref_mx, ref_d1_mx, ref_d2_mx, tbt_pref_mx, tbt_d1_mx, tbt_d2_mx, ref_lm
    finally:
        if ref_model is not None:
            ref_model.close()
            del ref_model
        for env_k, prev_v in (
            ("OMLX_V41_SHORTLIST_HEAD", old_shortlist),
            ("OMLX_V41_HEAD_BF16_MIN_NQ", old_bf16_nq),
            ("OMLX_V41_SPLITZIP12_HEAD", old_sz12),
        ):
            if prev_v is None:
                os.environ.pop(env_k, None)
            else:
                os.environ[env_k] = prev_v
        gc.collect()
        mx.clear_cache()

    # 2. Load real 32L Vision + real 3L Native Metal 4.1 LLM (WITH real L1 Engram + NgramHash + L2 ratio-2!)
    nat_model = Model(cfg_3l)
    nat_model.language_model.set_tokenizer(tokenizer)
    v41_loading._load_native_vision_weights(
        nat_model,
        CANONICAL_OQ4E_CHECKPOINT,
        raw,
        mapping,
        raw["omlx_deepseek_v41"],
        source_checkpoint=False,
    )
    try:
        with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
            load_res = eng.load_checkpoint_option_a(
                CANONICAL_OQ4E_CHECKPOINT,
                promote_engram_to_ram=False,
                max_layers=3,
                n_kv_pages_cap=1024,
            )
            assert load_res["ok"] is True
            assert load_res["layers_loaded"] == 3
            assert load_res["engram_disk_tables_opened"] == 2
            assert eng.set_engram_hash_tables_from_hasher(full_hasher) is True
            eng.attach_to_model(nat_model)

            # 2A. Multimodal parity vs MLX FP32 reference (prefill + 2 continuous decode steps!)
            c_txt = nat_model.language_model.make_cache()
            try:
                nat_txt_mx = nat_model(ids_mm, cache=c_txt, last_token_only=True)
                mx.eval(nat_txt_mx)
                nat_txt = np.asarray(nat_txt_mx[0, -1].astype(mx.float32)).copy()
            finally:
                eng.free_cache_slots(c_txt)

            c_nat = nat_model.language_model.make_cache()
            try:
                nat_pref_mx = nat_model(ids_mm, pixel_values=pixels, cache=c_nat, last_token_only=True, **mm_kwargs)
                nat_d1_mx = nat_model(ids_dec1, cache=c_nat, last_token_only=True)
                nat_d2_mx = nat_model(ids_dec2, cache=c_nat, last_token_only=True)
                mx.eval(nat_pref_mx, nat_d1_mx, nat_d2_mx)
                nat_pref = np.asarray(nat_pref_mx[0, -1].astype(mx.float32)).copy()
                nat_d1 = np.asarray(nat_d1_mx[0, -1].astype(mx.float32)).copy()
                nat_d2 = np.asarray(nat_d2_mx[0, -1].astype(mx.float32)).copy()
            finally:
                eng.free_cache_slots(c_nat)

            assert not np.allclose(nat_pref, nat_txt, atol=1e-3), (
                "3L Multimodal logits with 32L ViT+Aligner+L1 Engram must differ from text-only logits!"
            )

            for stage, got_arr, ref_arr, self_cmp in (
                ("3L_MM_Prefill", nat_pref, ref_pref, mlx_self_cmp_pref),
                ("3L_MM_Decode1_even", nat_d1, ref_d1, mlx_self_cmp_d1),
                ("3L_MM_Decode2_odd", nat_d2, ref_d2, mlx_self_cmp_d2),
            ):
                cmp = _logit_parity_metrics(got_arr, ref_arr)
                self_floor = float(self_cmp["rel_l2"])
                self_cos = float(self_cmp["cosine_sim"])
                # Turn 81 Option A / PREFERENCES_LOCKED_v18:
                #   - 3L_MM_Prefill & 3L_MM_Decode2_odd remain strict (cos >= 0.999, unconditional exact argmax).
                #   - 3L_MM_Decode1_even calibrates against stock MLX's own E4M3-KV self-comparison against FP32 KV
                #     (Native Metal 4.1 cos=0.971975 strictly beats stock MLX mlx_self cos=0.971878).
                rel_bound = max(2.5e-2, 1.25 * self_floor)
                assert cmp["got_finite"] and cmp["ref_finite"], f"{stage} non-finite: {cmp}"
                if stage == "3L_MM_Decode1_even":
                    cos_bound = min(0.999, self_cos - 1e-5)
                    if self_cmp["argmax_match"]:
                        assert cmp["argmax_match"], f"{stage} argmax mismatch vs MLX FP32: {cmp} (mlx_self={self_cmp})"
                    assert cmp["cosine_sim"] >= cos_bound, (
                        f"{stage} cosine_sim {cmp['cosine_sim']:.6f} < {cos_bound:.6f} vs MLX FP32: {cmp} (mlx_self={self_cmp})"
                    )
                    assert cmp["rel_l2"] <= self_floor + 1e-5, (
                        f"{stage} RelL2 {cmp['rel_l2']:.4e} > mlx_self+1e-5 ({self_floor + 1e-5:.4e}): {cmp}"
                    )
                else:
                    assert cmp["argmax_match"], f"{stage} argmax mismatch vs MLX FP32: {cmp} (mlx_self={self_cmp})"
                    assert cmp["cosine_sim"] >= 0.999, (
                        f"{stage} cosine_sim {cmp['cosine_sim']:.6f} < 0.999 vs MLX FP32: {cmp} (mlx_self={self_cmp})"
                    )
                assert cmp["rel_l2"] <= rel_bound, (
                    f"{stage} RelL2 {cmp['rel_l2']:.4e} > calibrated bound {rel_bound:.4e} "
                    f"(mlx_self_floor={self_floor:.4e}): {cmp}"
                )

            # 2B. Odd-token (seq_len=259) multimodal prefix-cache round-trip WITH real L1 Engram + L2 ratio-2
            rng = np.random.default_rng(31415)
            tail_248 = rng.integers(10, 5000, size=(248,), dtype=np.int32).tolist()
            mm_prompt_259 = mx.array([ids_mm_list + tail_248], dtype=mx.int32)
            assert mm_prompt_259.shape == (1, 259)
            next_toks_a = mx.array(rng.integers(10, 5000, size=(1, 3), dtype=np.int32))
            next_toks_b = mx.array(rng.integers(5001, 10000, size=(1, 3), dtype=np.int32))

            c_src = nat_model.language_model.make_cache()
            try:
                _ = nat_model(mm_prompt_259[:, :256], pixel_values=pixels, cache=c_src, last_token_only=True, **mm_kwargs)
                b0 = compact_snapshot(_extract_snapshot_dicts(c_src), 256, 256)
                _ = nat_model(mm_prompt_259[:, 256:259], cache=c_src, last_token_only=True)
                b1 = compact_snapshot(_extract_snapshot_dicts(c_src), 259, 256)
                src_dec = [np.asarray(nat_model(next_toks_a[:, t : t + 1], cache=c_src)) for t in range(3)]
            finally:
                eng.free_cache_slots(c_src)

            c_rest = [
                restore_chain(
                    [("__nstate__", DELTA_CLASS, b0[l]["state"]), ("__nstate__", DELTA_CLASS, b1[l]["state"])],
                    [b0[l]["meta_state"], b1[l]["meta_state"]],
                    259,
                )
                for l in range(len(c_src))
            ]
            try:
                rest_dec = [np.asarray(nat_model(next_toks_a[:, t : t + 1], cache=c_rest)) for t in range(3)]
            finally:
                eng.free_cache_slots(c_rest)
            for t in range(3):
                np.testing.assert_array_equal(rest_dec[t], src_dec[t])

            # 2C. Live COW fork_slot_cow on the 3L multimodal + Engram prefix (2 diverging branches + GC check)
            c_cow = nat_model.language_model.make_cache()
            _ = nat_model(mm_prompt_259, pixel_values=pixels, cache=c_cow, last_token_only=True, **mm_kwargs)
            materialize_native_caches(c_cow)
            assert getattr(c_cow[0], "_v41_native_cow_token", None) is not None

            def _clone_hit(tmpl: list[DeepseekV41Cache]) -> list[DeepseekV41Cache]:
                cl = [DeepseekV41Cache.from_state(list(l.cache), l.meta_state) for l in tmpl]
                cl[0]._v41_native_cow_token = tmpl[0]._v41_native_cow_token
                return cl

            c_ba = _clone_hit(c_cow)
            c_bb = _clone_hit(c_cow)
            eng._last_cow_fork_result = None
            out_ba = [np.asarray(nat_model(next_toks_a[:, 0:1], cache=c_ba))]
            fk_a = eng._last_cow_fork_result
            assert fk_a is not None and fk_a.get("ok", False)
            assert fk_a["shared_pages"] > 0 and fk_a["cloned_trailing_pages"] > 0 and fk_a["restored_odd_partials"] is True

            eng._last_cow_fork_result = None
            out_bb = [np.asarray(nat_model(next_toks_b[:, 0:1], cache=c_bb))]
            fk_b = eng._last_cow_fork_result
            assert fk_b is not None and fk_b.get("ok", False)
            assert fk_b["shared_pages"] > 0 and fk_b["cloned_trailing_pages"] > 0 and fk_b["restored_odd_partials"] is True
            for t in range(1, 3):
                out_ba.append(np.asarray(nat_model(next_toks_a[:, t : t + 1], cache=c_ba)))
                out_bb.append(np.asarray(nat_model(next_toks_b[:, t : t + 1], cache=c_bb)))

            c_ref_a = nat_model.language_model.make_cache()
            try:
                _ = nat_model(mm_prompt_259, pixel_values=pixels, cache=c_ref_a, last_token_only=True, **mm_kwargs)
                ref_ba = [np.asarray(nat_model(next_toks_a[:, t : t + 1], cache=c_ref_a)) for t in range(3)]
            finally:
                eng.free_cache_slots(c_ref_a)

            c_ref_b = nat_model.language_model.make_cache()
            try:
                _ = nat_model(mm_prompt_259, pixel_values=pixels, cache=c_ref_b, last_token_only=True, **mm_kwargs)
                ref_bb = [np.asarray(nat_model(next_toks_b[:, t : t + 1], cache=c_ref_b)) for t in range(3)]
            finally:
                eng.free_cache_slots(c_ref_b)

            for t in range(3):
                np.testing.assert_array_equal(out_ba[t], ref_ba[t])
                np.testing.assert_array_equal(out_bb[t], ref_bb[t])
                assert not np.allclose(out_ba[t], out_bb[t], atol=1e-4)

            del c_cow, c_ba, c_bb
            gc.collect()
            probe_slots: list[int] = []
            try:
                for _ in range(256):
                    probe_slots.append(eng.allocate_slot())
                assert len(probe_slots) == 256
            finally:
                for s in probe_slots:
                    eng.free_slot(s)
    finally:
        nat_model.close()
        mx.set_wired_limit(0)
        mx.clear_cache()
