# SPDX-License-Identifier: Apache-2.0
"""Storage-only block deltas for DeepSeek V4.1's packed cumulative state."""

try:
    import mlx.core as mx
except ImportError:
    mx = None

DELTA_CLASS = "DeepseekV41Delta"
CACHE_CLASS = "DeepseekV41Cache"
V41_KV_SOURCE_LAYER_IDS = frozenset({2, 8, 14, 20})


CED_TAG_FULL = "CED_FULL"
CED_TAG_PARTIAL = "CED_PARTIAL"


def _meta_tag(meta):
    """Extract backward-compatible (ced_block_tag, image_mask_digest) from meta_state."""
    t = tuple(meta)
    if len(t) == 5:
        if t[3] not in (CED_TAG_FULL, CED_TAG_PARTIAL):
            raise ValueError(f"Unknown V4.1 CED block tag: {t[3]!r}")
        return str(t[3]), str(t[4])
    return CED_TAG_FULL, ""


def _ratio(meta):
    t = tuple(meta)
    if t == ("deepseek_v41", "2"):
        return None  # Legacy full snapshots remain readable without compaction.
    if t[:2] not in _SLOTS or len(t) not in (3, 5):
        raise ValueError("Unknown V4.1 cache metadata")
    if len(t) == 5:
        _meta_tag(t)
    ratio = int(t[2])
    if ratio < 0:
        raise ValueError("Invalid V4.1 compression ratio")
    return ratio


# Cache slots per format version; version 4 adds the decoder replay input.
_SLOTS = {("deepseek_v41", "3"): 7, ("deepseek_v41", "4"): 11}


def is_delta(state):
    """Whether ``state`` is a compacted block (cache slots plus a range record)."""
    return len(state) - 1 in _SLOTS.values()


def full_snapshot_slots(state):
    """Slot count of a full V4.1 state, or None for a compacted block."""
    return len(state) if len(state) in _SLOTS.values() else None


def materialize_native_caches(caches, *, row_range_tokens=None):
    """Trigger one batched native Metal 4.1 export_slot_state() across all 40 layers.

    Safe no-op for non-native MLX caches or already-synchronized native caches.
    When ``row_range_tokens`` is provided, returns detached ranged caches without mutating
    live cache state, dirty flags, or COW tokens.
    """
    if not caches:
        return caches
    eng = None
    needs_sync = False
    for item in caches:
        rows = getattr(item, "_rows", None)
        check_rows = rows if rows is not None else [item]
        for r in check_rows:
            lease = getattr(r, "_v41_native_slot_lease", None)
            if lease is not None and lease.released:
                raise RuntimeError(
                    f"Native StatePool slot lease already released (slot={lease.slot_id})"
                )
            leases = getattr(r, "_v41_native_slot_leases", None)
            if leases is not None and any(ls.released for ls in leases):
                raise RuntimeError("Native StatePool slot lease already released")
            has_slot = (
                getattr(r, "_v41_native_slot_id", None) is not None
                or bool(getattr(r, "_v41_native_slot_ids", None))
            )
            if has_slot and (getattr(r, "_v41_native_dirty", False) or row_range_tokens is not None):
                needs_sync = True
                if eng is None:
                    eng_ref = getattr(r, "_v41_native_engine_ref", None)
                    if eng_ref is not None:
                        eng = eng_ref()
    if needs_sync:
        if eng is not None and eng.is_ready() and hasattr(eng, "export_cache_to_mlx"):
            out = eng.export_cache_to_mlx(caches, row_range_tokens=row_range_tokens)
            if row_range_tokens is not None and out is not None:
                return out
        elif row_range_tokens is not None:
            raise RuntimeError(
                "materialize_native_caches(row_range_tokens=...) requires a live ready Metal 4.1 engine"
            )
    return caches


def prefix_cache_block_key(token_ids, meta=()):
    """Return canonical NP-7 C2 prefix-cache key incorporating (ced_block_tag, image_mask_digest).

    Accepts canonical 5-tuple metadata or legacy (0, 2, 3)-tuple metadata (defaulting to
    ("CED_FULL", "")). Fails closed with ValueError on any malformed metadata length.
    """
    t = tuple(meta)
    if len(t) == 5:
        tag, img_dig = _meta_tag(t)
    elif len(t) in (0, 2, 3):
        tag, img_dig = CED_TAG_FULL, ""
    else:
        raise ValueError(
            f"Invalid V4.1 prefix cache metadata length {len(t)} (expected 0, 2, 3, or 5)"
        )
    return (tuple(int(tok) for tok in token_ids), tag, img_dig)


def _materialize_extracted_native_layers(extracted, *, row_range_tokens=None):
    """Materialize any live native DeepseekV41Cache objects referenced inside an extracted snapshot.

    When ``row_range_tokens=(tok_start, tok_end)`` (EXCLUSIVE end!) is provided,
    reads the detached ranged caches returned by ``materialize_native_caches()``
    into ``layer["state"]`` WITHOUT mutating the live cache objects or their
    ``_v41_native_dirty`` flags.
    """
    if not extracted:
        return
    native_objs = []
    obj_indices = []
    for idx, layer in enumerate(extracted):
        if not isinstance(layer, dict):
            if type(layer).__name__ == CACHE_CLASS:
                native_objs.append(layer)
                obj_indices.append(idx)
            continue
        if layer.get("class_name") != CACHE_CLASS:
            continue
        cache_obj = layer.get("cache_obj") or layer.get("_native_cache")
        if cache_obj is not None:
            native_objs.append(cache_obj)
            obj_indices.append(idx)
    if not native_objs:
        return
    materialized = materialize_native_caches(
        native_objs, row_range_tokens=row_range_tokens
    )
    source_objs = materialized if (row_range_tokens is not None and materialized is not None) else native_objs
    for idx, cache_obj, live_obj in zip(obj_indices, source_objs, native_objs):
        layer = extracted[idx]
        if isinstance(layer, dict):
            layer["state"] = tuple(cache_obj.cache)
            if row_range_tokens is not None:
                layer["_pre_sliced_range_tokens"] = (
                    int(row_range_tokens[0]),
                    int(row_range_tokens[1]),
                )
            if "meta_state" not in layer or not layer["meta_state"]:
                layer["meta_state"] = cache_obj.meta_state
            cow_token = getattr(live_obj, "_v41_native_cow_token", None)
            if cow_token is not None:
                layer["_v41_native_cow_token"] = cow_token


def compact_state(state, meta, start, end, *, pre_sliced_range=None):
    """Return bounded state plus one block's rows and an absolute range record.

    When ``pre_sliced_range=(r_start, r_end)`` matches ``(row_start, row_end)``,
    accepts detached ranged exports of shape ``(1, row_end - row_start, width)``
    directly without raising ValueError or running a redundant ``mx.take``.
    """
    ratio = _ratio(meta)
    if ratio is None:
        return state
    if not 0 <= start < end:
        raise ValueError("Invalid V4.1 snapshot token range")
    row_start, row_end = (start // ratio, end // ratio) if ratio else (0, 0)
    record = [1, start, end, row_start, row_end, ratio]
    slots = _SLOTS[tuple(meta[:2])]
    if len(state) == slots + 1:
        if state[slots].tolist() != record:
            raise ValueError("V4.1 delta belongs to another boundary")
        return state
    if len(state) != slots or state[0] is None or state[0].tolist() != [end]:
        raise ValueError("V4.1 snapshot offset does not match its boundary")
    if any(elem is None for elem in state[:slots]):
        raise ValueError("Unmaterialized None slot in V4.1 cache state")
    expected_sliced_rows = row_end - row_start
    is_pre_sliced = (
        pre_sliced_range is not None
        and tuple(int(x) for x in pre_sliced_range) == (row_start, row_end)
    )
    result = list(state)
    for slot in (2, 3):
        value = state[slot]
        if is_pre_sliced and value.ndim == 3 and value.shape[:2] == (1, expected_sliced_rows) and value.dtype == mx.uint8:
            result[slot] = value
            continue
        if (
            value.ndim != 3
            or value.shape[:2] != (1, row_end)
            or value.dtype != mx.uint8
        ):
            raise ValueError("Invalid cumulative V4.1 packed state")
        # Gather materializes only the delta; a contiguous slice may retain
        # the entire cumulative allocation in an in-memory snapshot.
        result[slot] = (
            mx.take(value, mx.arange(row_start, row_end), axis=1)
            if row_end > row_start
            else mx.zeros((1, 0, value.shape[2]), value.dtype)
        )
    result.append(mx.array(record, mx.int64))
    return tuple(result)


def compact_snapshot(extracted, token_count, block_size):
    """Compact temporary boundary files and in-memory boundary snapshots alike.

    Passes EXCLUSIVE ``(start, token_count)`` (NOT ``(start, count)``!) to
    ``materialize_native_caches(row_range_tokens=...)`` so only the single
    boundary block is exported from GPU StatePool (47.3x less export traffic).
    """
    if token_count <= 0 or block_size <= 0:
        return extracted
    start = ((token_count - 1) // block_size) * block_size
    _materialize_extracted_native_layers(
        extracted, row_range_tokens=(start, token_count)
    )
    for layer in extracted:
        if isinstance(layer, dict) and layer.get("class_name") == CACHE_CLASS:
            meta = layer.get("meta_state", ())
            cache_obj = layer.get("cache_obj") or layer.get("_native_cache")
            if cache_obj is not None and not meta:
                meta = getattr(cache_obj, "meta_state", ())
            layer["meta_state"] = meta
            ratio = _ratio(meta)
            ps_range = None
            tok_range = layer.pop("_pre_sliced_range_tokens", None)
            if tok_range is not None and ratio is not None:
                ps_range = (tok_range[0] // ratio, tok_range[1] // ratio) if ratio else (0, 0)
            layer["state"] = compact_state(
                layer["state"], meta, start, token_count, pre_sliced_range=ps_range
            )
    return extracted


def restore_chain(markers, metas, token_count):
    """Validate every absolute range before joining packed rows; reject gaps."""
    from ..patches.deepseek_v41.cache import DeepseekV41Cache

    parts = {2: [], 3: []}
    cursor = rows = 0
    last = last_meta = None
    for marker, meta in zip(markers, metas, strict=True):
        if (
            not isinstance(marker, tuple)
            or len(marker) != 3
            or marker[0] != "__nstate__"
        ):
            raise ValueError("Missing V4.1 boundary state")
        name, state = marker[1:]
        if name == CACHE_CLASS and full_snapshot_slots(state):
            # A legacy full checkpoint can anchor a subsequent delta chain.
            last, last_meta = list(state), meta
            cursor = int(state[0].item())
            ratio = _ratio(meta)
            if cursor <= 0 or state[0].shape != (1,):
                raise ValueError("Invalid V4.1 full snapshot offset")
            for slot in (2, 3):
                if (
                    state[slot].ndim != 3
                    or state[slot].shape[0] != 1
                    or state[slot].dtype != mx.uint8
                ):
                    raise ValueError("Invalid V4.1 full packed state")
            rows = state[2].shape[1]
            if state[3].shape[1] != rows or (
                ratio is not None and rows != (cursor // ratio if ratio else 0)
            ):
                raise ValueError("V4.1 KV/index lengths diverge")
            parts = {slot: [state[slot]] for slot in (2, 3)}
            continue
        if name != DELTA_CLASS or not is_delta(state):
            raise ValueError("Unknown V4.1 persisted state")
        slots = len(state) - 1
        if _ratio(meta) is None or _SLOTS[tuple(meta[:2])] != slots:
            raise ValueError("V4.1 delta does not match its metadata")
        record = state[slots]
        if record.shape != (6,) or record.dtype != mx.int64:
            raise ValueError("Invalid V4.1 delta range record")
        version, start, end, first, stop, ratio = record.tolist()
        if (
            version != 1
            or ratio != _ratio(meta)
            or start != cursor
            or end <= start
            or first != rows
            or (first, stop) != ((start // ratio, end // ratio) if ratio else (0, 0))
            or state[0].tolist() != [end]
        ):
            raise ValueError("Incomplete or out-of-order V4.1 delta chain")
        if last_meta is not None and _ratio(last_meta) not in (None, ratio):
            raise ValueError("V4.1 compression ratio changed across blocks")
        if last_meta is not None:
            _, prev_img = _meta_tag(last_meta)
            _, cur_img = _meta_tag(meta)
            if prev_img != cur_img:
                raise ValueError("V4.1 image_mask_digest changed across prefix-cache blocks")
        for slot in (2, 3):
            value = state[slot]
            if (
                value.ndim != 3
                or value.shape[:2] != (1, stop - first)
                or value.dtype != mx.uint8
                or (parts[slot] and value.shape[2:] != parts[slot][-1].shape[2:])
            ):
                raise ValueError("V4.1 packed delta shape mismatch")
            parts[slot].append(value)
        cursor, rows, last, last_meta = end, stop, list(state[:slots]), meta
    if last is None or cursor != token_count:
        raise ValueError("V4.1 restored offset does not match the cache hit")
    for slot in (2, 3):
        last[slot] = mx.concatenate(parts[slot], axis=1)
    if any(elem is None for elem in last[:7]):
        raise ValueError("V4.1 restored state contains an unmaterialized None slot")
    return DeepseekV41Cache.from_state(last, last_meta)
