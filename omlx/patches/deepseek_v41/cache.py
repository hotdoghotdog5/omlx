# SPDX-License-Identifier: MIT
"""Request-local CSA2 state, including compressor tails and Engram lookback."""

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache

from ...cache.type_handlers import ArraysCacheHandler, CacheType


_NATIVE_META_ATTRS = (
    "_v41_native_engine_ref",
    "_v41_native_layer_idx",
    "_v41_native_slot_id",
    "_v41_native_slot_ids",
    "_v41_native_dirty",
    "_v41_native_cow_token",
)


def _copy_native_meta(src, dst) -> None:
    src_dirty = bool(getattr(src, "_v41_native_dirty", False))
    new_lease = getattr(src, "_v41_native_slot_lease", None)
    old_lease = getattr(dst, "_v41_native_slot_lease", None)
    if new_lease is not old_lease:
        if new_lease is not None:
            if new_lease.released:
                if src_dirty:
                    raise RuntimeError(
                        f"Native StatePool slot lease already released (slot={new_lease.slot_id})"
                    )
                new_lease = None
            else:
                new_lease.acquire()
        dst._v41_native_slot_lease = new_lease
        if old_lease is not None:
            old_lease.release()

    new_leases = getattr(src, "_v41_native_slot_leases", None)
    old_leases = getattr(dst, "_v41_native_slot_leases", None)
    if new_leases is not old_leases:
        acquired_new = None
        if new_leases is not None:
            if any(ls.released for ls in new_leases):
                if src_dirty:
                    raise RuntimeError("Native StatePool slot lease already released")
                acquired_new = None
            else:
                acquired_new = []
                try:
                    for ls in new_leases:
                        ls.acquire()
                        acquired_new.append(ls)
                except Exception:
                    for ls in acquired_new:
                        ls.release()
                    raise
        dst._v41_native_slot_leases = acquired_new
        if old_leases is not None:
            for ls in old_leases:
                ls.release()

    for attr in _NATIVE_META_ATTRS:
        val = getattr(src, attr, None)
        if attr == "_v41_native_slot_id" and getattr(dst, "_v41_native_slot_lease", None) is None and getattr(src, "_v41_native_slot_lease", None) is not None:
            dst._v41_native_slot_id = None
            continue
        if attr == "_v41_native_slot_ids" and getattr(dst, "_v41_native_slot_leases", None) is None and getattr(src, "_v41_native_slot_leases", None) is not None:
            dst._v41_native_slot_ids = None
            continue
        setattr(dst, attr, val)


class DeepseekV41Cache(ArraysCache):
    """Per-layer V4.1 state.

    A batch (B > 1) keeps its requests as a list of single-request caches ("rows") instead
    of padded, concatenated arrays. The model's forward runs every request on its own row
    (Language._forward), so with rows a decode step neither slices the batch apart nor
    re-concatenates it -- which cost B - 1 successive concatenations of every slot in every
    layer per step, a host sync per layer and row to trim the padding, and dropped each
    row's in-place growth buffers. Padding / lengths are mirrored on the host so masks need
    no GPU round trip. The padded dense arrays are still produced on demand (``cache`` /
    ``state``) for code that reads a batch as arrays.
    """

    # offset, window KV, compressed KV, index K, partial KV, partial gates, history.
    # After a CED chunk that skipped its decoder tail, the midpoint layer also holds
    # the decoder replay input in slots 7-10 (see pending()).
    def __init__(self, compress_ratio=0):
        self._rows = None
        self._dense = None
        self._lp = None    # host mirror of left_padding (row-backed batches)
        self._len = None   # host mirror of lengths (row-backed batches)
        self._win_batched = None  # Wave 42E: deferred (buf [B,W,WROW], row_idx) to skip B*40 Slice nodes/step
        self._v41_native_engine_ref = None
        self._v41_native_layer_idx = None
        self._v41_native_slot_id = None
        self._v41_native_slot_ids = None
        self._v41_native_slot_lease = None
        self._v41_native_slot_leases = None
        self._v41_native_dirty = False
        self._v41_native_cow_token = None
        super().__init__(7)
        self.compress_ratio = compress_ratio
        self.ced_block_tag = "CED_FULL"
        self.image_mask_digest = ""

    def _sync_from_native(self):
        """Materialize real 7-slot GPU StatePool tensors on demand before exposing slots 1..6."""
        if not getattr(self, "_v41_native_dirty", False):
            return
        slot_id = getattr(self, "_v41_native_slot_id", None)
        slot_ids = getattr(self, "_v41_native_slot_ids", None)
        eng_ref = getattr(self, "_v41_native_engine_ref", None)
        layer_idx = getattr(self, "_v41_native_layer_idx", None)
        lease = getattr(self, "_v41_native_slot_lease", None)
        if lease is not None and lease.released:
            raise RuntimeError(
                f"Native StatePool slot lease already released (layer={layer_idx}, slot={slot_id})"
            )
        leases = getattr(self, "_v41_native_slot_leases", None)
        if leases is not None and any(ls.released for ls in leases):
            raise RuntimeError(
                f"Native StatePool slot lease already released (layer={layer_idx}, slots={slot_ids})"
            )
        if (slot_id is None and not slot_ids) or eng_ref is None or layer_idx is None:
            self._v41_native_dirty = False
            return
        eng = eng_ref()
        if eng is None or not eng.is_ready():
            raise RuntimeError(
                f"Cannot materialize native DeepseekV41Cache (layer={layer_idx}, slot={slot_id if slot_id is not None else slot_ids}): "
                "Metal 4.1 engine is closed or unavailable"
            )
        eng.sync_cache_row_from_native(int(layer_idx), self)

    def close(self):
        """Release any native Metal 4.1 StatePool slot lease held by this cache (idempotent)."""
        if self._rows is not None:
            for row in self._rows:
                row.close()
        lease = getattr(self, "_v41_native_slot_lease", None)
        if lease is not None:
            self._v41_native_slot_lease = None
            self._v41_native_slot_id = None
            self._v41_native_dirty = False
            lease.release()
        leases = getattr(self, "_v41_native_slot_leases", None)
        if leases is not None:
            self._v41_native_slot_leases = None
            self._v41_native_slot_ids = None
            self._v41_native_dirty = False
            for ls in leases:
                ls.release()

    def _resolve_win(self):
        wb = getattr(self, "_win_batched", None)
        if wb is not None:
            buf, row_idx = wb
            self._dense[1] = buf[row_idx : row_idx + 1]
            self._win_batched = None

    def set_batched_win(self, buf, row_idx: int, gen: int) -> None:
        """Deferred batched window slot: eliminates B*40 lazy MLX Slice graph nodes/step."""
        if self._rows is not None:
            self[1] = buf[row_idx : row_idx + 1]
            self._win_gen = gen
            return
        self._win_batched = (buf, row_idx)
        self._win_gen = gen
        self._dense[1] = None

    def win_len(self) -> int:
        wb = getattr(self, "_win_batched", None)
        if wb is not None:
            return int(wb[0].shape[1])
        w_arr = self._dense[1] if self._rows is None else self[1]
        return 0 if w_arr is None else int(w_arr.shape[1])

    # -- storage: dense arrays or rows ------------------------------------------------
    @property
    def cache(self):
        if self._rows is not None and self._dense is None:
            self._dense = self._materialize()
        elif self._rows is None:
            if getattr(self, "_lazy_offset_pending", False):
                self._resolve_offset()
            if getattr(self, "_v41_native_dirty", False):
                self._sync_from_native()
            if getattr(self, "_win_batched", None) is not None:
                self._resolve_win()
        return self._dense

    @cache.setter
    def cache(self, value):
        self._rows = None
        self._dense = value
        self._win_batched = None
        self._lazy_offset_pending = False
        self._v41_native_dirty = False

    def __getitem__(self, idx):
        if self._rows is None:
            if idx == 0 and getattr(self, "_lazy_offset_pending", False):
                self._resolve_offset()
            if idx != 0 and getattr(self, "_v41_native_dirty", False):
                self._sync_from_native()
            if idx == 1 and getattr(self, "_win_batched", None) is not None:
                self._resolve_win()
            return self._dense[idx]
        return self.cache[idx]

    def __setitem__(self, idx, value):
        if self._rows is not None:
            if any(row.has_pending() for row in self._rows) and len(self._rows) > 1:
                # The dense layout has no per-row replay slots.
                raise ValueError("A pending V4.1 decoder replay cannot be batched")
            dense = self.cache
            self._rows = None
            self._dense = dense
        if idx == 0:
            self._lazy_offset_pending = False
        if idx == 1:
            self._win_batched = None
        self._dense[idx] = value

    def _materialize(self):
        """Padded dense arrays of a row-backed batch (same layout extend() builds).
        A single row keeps its replay slots."""
        if len(self._rows) == 1:
            return list(self._rows[0].cache)
        states = []
        for slot in range(7):
            values = [row.cache[slot] for row in self._rows]
            template = next((v for v in values if v is not None), None)
            if template is None:
                states.append(None)
                continue
            fill = -1 if slot == 6 else 0
            width = max(v.shape[1] for v in values if v is not None) if template.ndim > 1 else None
            parts = []
            for v in values:
                if v is None:
                    shape = (1, *template.shape[1:]) if width is None else (1, width, *template.shape[2:])
                    v = mx.full(shape, fill, template.dtype)
                elif width is not None and v.shape[1] != width:
                    v = mx.pad(v, [(0, 0), (0, width - v.shape[1])] + [(0, 0)] * (v.ndim - 2), constant_values=fill)
                parts.append(v)
            states.append(mx.concatenate(parts, 0))
        return states

    def _row_copy(self):
        """A single-request cache sharing this one's arrays and growth registry."""
        row = type(self)(self.compress_ratio)
        if getattr(self, "_ds41_buffers", None) is None:
            self._ds41_buffers = {}
        if self._rows is None and getattr(self, "_v41_native_dirty", False):
            # Keep lazy GPU residency across merge/extend/extract without triggering
            # an immediate GPU-to-CPU export; accessing row.cache/.state syncs on demand.
            row._rows = None
            row._dense = list(self._dense)
            row._win_batched = self._win_batched
        else:
            row.cache = list(self.cache)
        row._ds41_buffers = self._ds41_buffers
        _copy_native_meta(self, row)
        if getattr(self, "_engram_hist_np", None) is not None:
            row._engram_hist_np = self._engram_hist_np
            row._engram_hist_ref = getattr(self, "_engram_hist_ref", None)
        if getattr(self, "_dfly_top_idx", None) is not None:
            row._dfly_top_idx = self._dfly_top_idx
        if getattr(self, "_dfly_anchor_top", None) is not None:
            row._dfly_anchor_top = self._dfly_anchor_top
        if getattr(self, "_lazy_offset_pending", False):
            row._lazy_offset_pending = True
            row._size_int = self._size_int
            row._size_ref = None
        elif getattr(self, "_size_ref", None) is not None and row._dense and row._dense[0] is self._size_ref:
            row._size_ref = self._size_ref
            row._size_int = self._size_int
        return row

    def _as_rows(self):
        if self._rows is not None:
            return list(self._rows)
        if self.empty() or self.batch_size == 1:
            return [self._row_copy()]
        return [self._dense_extract(i) for i in range(self.batch_size)]

    def _set_rows(self, rows, left_padding=None):
        if self._rows is None:
            direct_lease = getattr(self, "_v41_native_slot_lease", None)
            if direct_lease is not None:
                direct_lease.release()
                self._v41_native_slot_lease = None
            direct_leases = getattr(self, "_v41_native_slot_leases", None)
            if direct_leases is not None:
                for ls in direct_leases:
                    ls.release()
                self._v41_native_slot_leases = None
            self._v41_native_slot_id = None
            self._v41_native_slot_ids = None
            self._v41_native_cow_token = None
            self._v41_native_dirty = False
        self._rows, self._dense = list(rows), None
        self._lp = None if left_padding is None else [int(v) for v in left_padding]
        self._len = None
        self._sync_padding()

    def _sync_padding(self):
        self.left_padding = None if self._lp is None else mx.array(self._lp, mx.int32)
        self.lengths = None if self._len is None else mx.array(self._len, mx.int32)

    def adopt_rows(self, rows):
        """Take back the rows a forward pass ran on (the rows extract() handed out)."""
        if self._rows is None and len(rows) == 1:
            r0 = rows[0]
            if r0._rows is None and getattr(r0, "_v41_native_dirty", False):
                self._rows = None
                self._dense = list(r0._dense)
                self._win_batched = r0._win_batched
            else:
                self.cache = list(r0.cache)
            _copy_native_meta(r0, self)
            if getattr(r0, "_lazy_offset_pending", False):
                self._lazy_offset_pending = True
                self._size_int = r0._size_int
                self._size_ref = None
            elif getattr(r0, "_size_ref", None) is not None and self._dense and self._dense[0] is r0._size_ref:
                self._size_ref = r0._size_ref
                self._size_int = r0._size_int
            if getattr(r0, "_ds41_buffers", None) is not None:
                self._ds41_buffers = r0._ds41_buffers
            if getattr(r0, "_engram_hist_np", None) is not None:
                self._engram_hist_np = r0._engram_hist_np
                self._engram_hist_ref = getattr(r0, "_engram_hist_ref", None)
            if getattr(r0, "_verify_engram_ctx", None) is not None:
                self._verify_engram_ctx = r0._verify_engram_ctx
                r0._verify_engram_ctx = None
            if getattr(r0, "_dfly_top_idx", None) is not None:
                self._dfly_top_idx = r0._dfly_top_idx
            if getattr(r0, "_dfly_anchor_top", None) is not None:
                self._dfly_anchor_top = r0._dfly_anchor_top
            return
        if self._rows is None:
            direct_lease = getattr(self, "_v41_native_slot_lease", None)
            if direct_lease is not None:
                direct_lease.release()
                self._v41_native_slot_lease = None
            direct_leases = getattr(self, "_v41_native_slot_leases", None)
            if direct_leases is not None:
                for ls in direct_leases:
                    ls.release()
                self._v41_native_slot_leases = None
            self._v41_native_slot_id = None
            self._v41_native_slot_ids = None
            self._v41_native_cow_token = None
            self._v41_native_dirty = False
        self._rows, self._dense = list(rows), None

    @property
    def batch_size(self):
        if self._rows is not None:
            return len(self._rows)
        return super().batch_size

    def empty(self):
        if self._rows is not None:
            return all(row.empty() for row in self._rows)
        return self._dense[0] is None and not getattr(self, "_lazy_offset_pending", False)

    @classmethod
    def from_state(cls, state, meta_state):
        obj = cls()
        obj.cache = list(state)
        obj.meta_state = meta_state
        return obj

    def has_pending(self):
        if self._rows is not None:
            return any(row.has_pending() for row in self._rows)
        return self._dense is not None and len(self._dense) > 7

    def pending(self):
        """The decoder replay input: midpoint output hidden, pre weights, top-k
        ids and candidate blocks of the last window, or None."""
        if not self.has_pending():
            return None
        if self._rows is not None and len(self._rows) > 1:
            raise ValueError("A batch holds its decoder replay inputs per row")
        return tuple(self.cache[7:])

    def set_pending(self, values):
        self.cache = list(self.cache[:7]) + ([] if values is None else list(values))

    @property
    def offset(self):
        if self._rows is not None:
            vals = [
                row.offset if row._rows is not None or getattr(row, "_lazy_offset_pending", False) else row._dense[0]
                for row in self._rows
            ]
            if not vals or any(v is None for v in vals):
                return 0
            return mx.concatenate(vals, 0)
        if getattr(self, "_lazy_offset_pending", False):
            self._resolve_offset()
        return self._dense[0] if self._dense[0] is not None else 0

    def _resolve_offset(self) -> None:
        if getattr(self, "_lazy_offset_pending", False):
            val = int(self._size_int)
            arr = mx.array([val], mx.int32)
            self._dense[0] = arr
            self._size_ref = arr
            self._lazy_offset_pending = False

    def set_offset_lazy(self, value: int) -> None:
        """UP2-P9: Host-mirrored lazy offset update — defers mx.array allocation until .offset/.cache[0] read!"""
        if self._rows is not None:
            if len(self._rows) == 1:
                self._rows[0].set_offset_lazy(value)
            else:
                self[0] = mx.array([int(value)], mx.int32)
            return
        self._size_int = int(value)
        self._size_ref = None
        self._lazy_offset_pending = True

    def set_offset(self, value: int, arr) -> None:
        """Fast host-mirrored offset update: avoids synchronous `offsets.item()` on next size()."""
        if self._rows is not None:
            self[0] = arr
            return
        self._dense[0] = arr
        self._size_ref = arr
        self._size_int = int(value)
        self._lazy_offset_pending = False

    def size(self):
        if self._rows is not None:
            return max(row.size() for row in self._rows)
        if getattr(self, "_lazy_offset_pending", False):
            return int(self._size_int)
        offsets = self._dense[0]
        if offsets is None:
            return 0
        if offsets is getattr(self, "_size_ref", None):
            return self._size_int
        # A single row already contains its maximum; avoid a GPU reduction.
        val = int(offsets.item() if offsets.size == 1 else mx.max(offsets).item())
        if offsets.size == 1:
            self._size_ref = offsets
            self._size_int = val
        return val

    @property
    def meta_state(self):
        if self.compress_ratio is None:
            return ("deepseek_v41", "2")
        # Version 4 marks the replay slots, which older readers must reject.
        version = "4" if self.has_pending() else "3"
        base = ("deepseek_v41", version, str(self.compress_ratio))
        tag = getattr(self, "ced_block_tag", "CED_FULL") or "CED_FULL"
        img_dig = getattr(self, "image_mask_digest", "") or ""
        if tag != "CED_FULL" or img_dig:
            return (*base, str(tag), str(img_dig))
        return base

    @meta_state.setter
    def meta_state(self, value):
        val = tuple(value)
        if val == ("deepseek_v41", "2"):
            self.compress_ratio = None
            self.ced_block_tag = "CED_FULL"
            self.image_mask_digest = ""
        elif len(val) == 3 and val[:2] in (
            ("deepseek_v41", "3"),
            ("deepseek_v41", "4"),
        ):
            self.compress_ratio = int(val[2])
            if self.compress_ratio < 0:
                raise ValueError("Invalid DeepSeek V4.1 compression ratio")
            self.ced_block_tag = "CED_FULL"
            self.image_mask_digest = ""
        elif len(val) == 5 and val[:2] in (
            ("deepseek_v41", "3"),
            ("deepseek_v41", "4"),
        ):
            self.compress_ratio = int(val[2])
            if self.compress_ratio < 0:
                raise ValueError("Invalid DeepSeek V4.1 compression ratio")
            if val[3] not in ("CED_FULL", "CED_PARTIAL"):
                raise ValueError(f"Unknown DeepSeek V4.1 CED block tag: {val[3]!r}")
            self.ced_block_tag = str(val[3])
            self.image_mask_digest = str(val[4])
        else:
            raise ValueError("Unknown DeepSeek V4.1 cache format")

    def prepare(self, lengths=None, **kwargs):
        if self._rows is not None:
            self._lp, self._len = None, None if lengths is None else [int(v) for v in lengths]
            self._sync_padding()
            return
        self.left_padding = None
        self.lengths = mx.array(lengths) if lengths is not None else None

    def finalize(self):
        if self._rows is not None:
            self._lp = self._len = None
        self.left_padding = None
        self.lengths = None

    def advance(self, N):
        if self._rows is not None:
            self._lp = None if self._lp is None else [v - N for v in self._lp]
            self._len = None if self._len is None else [v - N for v in self._len]
            self._sync_padding()
            return
        super().advance(N)

    def make_mask(self, N):
        if self._rows is None:
            return super().make_mask(N)
        import numpy as np

        pos, mask = np.arange(N), None
        if self._lp is not None:
            mask = pos >= np.asarray(self._lp)[:, None]
        if self._len is not None:
            within = pos < np.asarray(self._len)[:, None]
            mask = within if mask is None else mask & within
        return mask

    def filter(self, batch_indices):
        if self._rows is None:
            return super().filter(batch_indices)
        keep = batch_indices.tolist() if hasattr(batch_indices, "tolist") else list(batch_indices)
        keep = [int(i) for i in keep]
        self._rows = [self._rows[i] for i in keep]
        self._dense = None
        self._lp = None if self._lp is None else [self._lp[i] for i in keep]
        self._len = None if self._len is None else [self._len[i] for i in keep]
        self._sync_padding()

    @property
    def state(self):
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v
        self._lp = self._len = None

    def extract(self, idx):
        if self._rows is not None:
            return self._rows[idx]._row_copy()
        return self._dense_extract(idx)

    def _dense_extract(self, idx):
        result = type(self)(self.compress_ratio)
        if self.batch_size == 1 and idx in (0, -1):
            # Forward passes run on extracted rows. Share the arrays and the
            # growth registry so appends keep extending the same storage.
            if getattr(self, "_ds41_buffers", None) is None:
                self._ds41_buffers = {}
            if self._rows is None and getattr(self, "_v41_native_dirty", False):
                result._rows = None
                result._dense = list(self._dense)
                result._win_batched = self._win_batched
                result._ds41_buffers = self._ds41_buffers
                _copy_native_meta(self, result)
                if getattr(self, "_lazy_offset_pending", False):
                    result._lazy_offset_pending = True
                    result._size_int = self._size_int
                    result._size_ref = None
                elif getattr(self, "_size_ref", None) is not None and result._dense and result._dense[0] is self._size_ref:
                    result._size_ref = self._size_ref
                    result._size_int = self._size_int
                return result
            result.cache = list(self.cache)
            result._ds41_buffers = self._ds41_buffers
            _copy_native_meta(self, result)
        else:
            result.cache = [
                x[idx : idx + 1] if x is not None else None for x in self.cache
            ]
        ratio = self.compress_ratio
        if result.cache[0] is None or ratio is None:
            return result
        # extend() pads every slot to the widest row; a padded row fails the
        # cumulative-state checks in the prefix cache, so trim to this row's
        # own offset. The window keeps min(offset, width) rows.
        offset = int(result.cache[0].item())
        limits = {
            1: offset,
            2: offset // ratio if ratio else 0,
            3: offset // ratio if ratio else 0,
            4: offset % ratio if ratio > 1 else 0,
            5: offset % ratio if ratio > 1 else 0,
        }
        for slot, limit in limits.items():
            value = result.cache[slot]
            if value is not None and value.ndim > 1 and value.shape[1] > limit:
                result.cache[slot] = value[:, :limit]
        return result

    @classmethod
    def merge(cls, caches):
        result = cls(caches[0].compress_ratio if caches else 0)
        rows = [row for other in caches for row in other._as_rows()]
        result._set_rows(rows, left_padding=[0] * len(rows))
        return result

    def extend(self, other):
        if self.compress_ratio != other.compress_ratio:
            raise ValueError("Cannot batch different V4.1 compression ratios")
        a, b = self._as_rows(), other._as_rows()
        lp_a = self._lp if self._rows is not None else (
            None if self.left_padding is None else [int(v) for v in self.left_padding.tolist()])
        lp_b = other._lp if other._rows is not None else (
            None if other.left_padding is None else [int(v) for v in other.left_padding.tolist()])
        self._set_rows(a + b, left_padding=(lp_a or [0] * len(a)) + (lp_b or [0] * len(b)))


class DeepseekV41CacheHandler(ArraysCacheHandler):
    @property
    def cache_type(self):
        return CacheType.DEEPSEEK_V41

    def reconstruct_cache(self, state, meta_state=None, token_count=0):
        states = state.get("states", [])
        if len(states) not in (7, 11):
            raise ValueError("V4.1 delta requires its complete block chain")
        return DeepseekV41Cache.from_state(states, meta_state)
