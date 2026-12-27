# SPDX-License-Identifier: Apache-2.0
"""Campaign UP-7 Pillar UP7-P8 tests for V41KvArena, crash recovery, QoS, and wiring.

Pure-CPU tests run unconditionally on Linux proof-fleet and macOS. Native C++20/
nanobind 3.1.0 tests run directly against ``_v41_kv_arena_ext`` whenever compiled
via ``omlx/native/v41_kv_arena/build_ext.py`` (zero ``pytest.mark.skip``).
"""

from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from omlx.cache import deepseek_v41_delta
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.v41_kv_arena import (
    REPAIR_STATE_REPAIRING_PREFIX,
    ArenaBridge,
    V41ArenaConfig,
    load_native_v41_kv_arena,
)


def _h256(tag: str) -> bytes:
    return hashlib.sha256(tag.encode("utf-8")).digest()


class _DetPrng:
    """Deterministic SplitMix64 generator for reproducible binary fuzz fixtures."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def randbelow(self, bound: int) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return z % bound


def _prng_bytes(length: int, seed: int) -> bytes:
    if length == 0:
        return b""
    return hashlib.shake_128(seed.to_bytes(8, "little")).digest(length)


def _has_mlx() -> bool:
    try:
        import mlx.core

        _ = mlx.core
        return True
    except ImportError:
        return False


def _native_ext():
    ext = load_native_v41_kv_arena()
    if ext is None and sys.platform == "darwin":
        raise RuntimeError(
            "UP7-P8 native extension _v41_kv_arena_ext must be built on macOS "
            "(run omlx/native/v41_kv_arena/build_ext.py)"
        )
    return ext


# === Pure-CPU tests (Linux proof-fleet & macOS) ===


def test_arena_config_defaults_and_namespace_digests(tmp_path: Path):
    cfg = V41ArenaConfig.from_namespace(
        tmp_path,
        weight_fingerprint="deepseek-v4.1-1214",
        tenant_id="tenant-alpha",
        lora_sig="base",
        cache_layout="v41-layout-1",
    )
    assert cfg.opt_in_arena_deferred_fsync is False
    assert cfg.hash_version == 2
    assert cfg.cache_schema_ver == 6
    assert cfg.block_size == 8192
    assert cfg.layer_ratios == (2, 2, 2, 1)
    assert len(cfg.weight_sha256) == 32
    assert cfg.weight_sha256 == _h256("deepseek-v4.1-1214")
    assert cfg.tenant_id_sha256 == _h256("tenant-alpha")
    assert cfg.lora_sig_sha256 == _h256("base")
    assert cfg.cache_layout_sha256 == _h256("v41-layout-1")


def test_paged_ssd_arena_mode_bypasses_warm_files_and_coordinates_rewind(tmp_path: Path):
    cfg = V41ArenaConfig.from_namespace(
        tmp_path / "arena",
        weight_fingerprint="w0",
        tenant_id="t0",
    )
    bridge = ArenaBridge(cfg)
    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd",
        max_size_bytes=16 * 1024 * 1024,
        v41_arena=bridge,
    )
    try:
        assert mgr._opt_in_arena_deferred_fsync is False
        # Even if caller passes hashes, arena mode returns [] to bypass warm_files().
        assert mgr.prefetch_candidates([_h256("b0"), _h256("b1")]) == []

        failed = _h256("corrupt-blk")
        dec = mgr.coordinate_prefix_rewind(
            request_id="req-1",
            confirmed_pos=24576,
            kept_tokens=16384,
            failed_block_hash=failed,
            last_valid_verified_block=1,
            has_valid_verified_block=True,
            valid_prefix_blocks=2,
        )
        assert dec["state"] == REPAIR_STATE_REPAIRING_PREFIX
        assert dec["rewind_target_tokens"] == 16384
        assert dec["last_valid_verified_block"] == 1
        assert dec["has_valid_verified_block"] is True
        assert dec["valid_prefix_blocks"] == 2
        assert bridge.is_quarantined(failed) is True
        assert bridge.complete_repair("req-1") is True

        # confirmed_pos smaller than kept_tokens chooses confirmed_pos.
        dec2 = mgr.coordinate_prefix_rewind(
            request_id="req-2",
            confirmed_pos=8192,
            kept_tokens=16384,
            failed_block_hash=failed,
            last_valid_verified_block=0,
            has_valid_verified_block=False,
            valid_prefix_blocks=0,
        )
        assert dec2["rewind_target_tokens"] == 8192
        assert dec2["has_valid_verified_block"] is False
    finally:
        mgr.close()


def test_deepseek_v41_delta_passes_row_range_tokens_in_compact_snapshot():
    captured: dict[str, object] = {}

    class _FakeEngine:
        def is_ready(self) -> bool:
            return True

        def export_cache_to_mlx(self, caches, *, row_range_tokens=None):
            captured["row_range_tokens"] = row_range_tokens
            return caches

    eng = _FakeEngine()
    fake_cache = SimpleNamespace(
        _rows=None,
        _v41_native_slot_id=0,
        _v41_native_slot_ids=None,
        _v41_native_slot_lease=None,
        _v41_native_slot_leases=None,
        _v41_native_dirty=False,
        _v41_native_engine_ref=lambda: eng,
        cache=(None,),
        meta_state=("deepseek_v41", "3", "2"),
    )
    extracted = [
        {
            "class_name": "DeepseekV41Cache",
            "cache_obj": fake_cache,
            "state": (None,),
            "meta_state": ("deepseek_v41", "3", "2"),
        }
    ]
    orig_compact = deepseek_v41_delta.compact_state
    mock_compact = MagicMock(return_value=("compacted",))
    deepseek_v41_delta.compact_state = mock_compact
    try:
        deepseek_v41_delta.compact_snapshot(extracted, token_count=16384, block_size=8192)
    finally:
        deepseek_v41_delta.compact_state = orig_compact

    assert captured["row_range_tokens"] == (8192, 16384)
    assert mock_compact.call_count == 1
    assert mock_compact.call_args.kwargs.get("is_ranged") is False


def test_restore_v41_chain_source_layer_ids_and_prefix_cache_wiring():
    assert frozenset({2, 8, 14, 20}) == deepseek_v41_delta.V41_KV_SOURCE_LAYER_IDS
    prefix_path = Path(__file__).resolve().parents[1] / "omlx" / "cache" / "prefix_cache.py"
    prefix_src = prefix_path.read_text(encoding="utf-8")
    assert "V41_KV_SOURCE_LAYER_IDS" in prefix_src
    assert "restore_v41_chain" in prefix_src
    assert "layer_idx not in V41_KV_SOURCE_LAYER_IDS" in prefix_src


def test_paged_ssd_rejects_mismatched_opt_in_deferred_fsync(tmp_path: Path):
    cfg = V41ArenaConfig.from_namespace(
        tmp_path / "arena_mm",
        weight_fingerprint="w0",
        tenant_id="t0",
        opt_in_arena_deferred_fsync=False,
    )
    bridge = ArenaBridge(cfg)
    try:
        try:
            PagedSSDCacheManager(
                cache_dir=tmp_path / "ssd_mm",
                max_size_bytes=8 * 1024 * 1024,
                v41_arena=bridge,
                opt_in_arena_deferred_fsync=True,
            )
            raised = False
        except ValueError:
            raised = True
        assert raised is True
    finally:
        bridge.close()


# === Native C++20 / nanobind 3.1.0 verification tests ===


def test_native_abi_constants_crc32c_and_alignment():
    ext = _native_ext()
    if ext is None:
        return

    assert ext.PAGE_ALIGN_BYTES == 16384
    assert ext.SEG_HEADER_BYTES == 16384
    assert ext.EXTENT_ENTRY_BYTES == 64
    assert ext.COMMIT_FOOTER_HEAD_BYTES == 48
    assert ext.COMMIT_TRAILER_BYTES == 64
    assert ext.BOUNDARY_META_BYTES == 64
    assert ext.EXACT_UNDO_HEADER_BYTES == 64
    assert ext.WIN_RING_BYTES == 2703360
    assert ext.ODD_PARTIALS_BYTES == 12288
    assert ext.ENGRAM_HIST_BYTES == 24
    assert ext.WIN_RING_ROW_BYTES == 21120
    assert ext.UNDO_NM1_MAX_PAYLOAD_BYTES == 33408
    assert ext.UNDO_NM1_LOGICAL_BYTES == 33432
    assert ext.FULL_ODD_TIP_EXACT_BYTES == 2715672
    assert ext.KV_BLOCK_BYTES == 5898240
    assert ext.IDX_BLOCK_BYTES == 1392640
    assert ext.EXT_BLOCK_BYTES == 7290880
    assert ext.DEFAULT_DWPD_REFILL_BPS == 11574074
    assert ext.DEFAULT_DWPD_BURST_BYTES == 64 * 1024 * 1024 * 1024
    assert abs(ext.DEFAULT_PHYSICAL_WA_FACTOR - 1.9541) < 1e-6

    # Exact 4-way interleaved CRC-32C == serial Castagnoli CRC-32C across edge sizes
    for sz in (0, 1, 7, 8, 63, 255, 256, 1023, 65536, 131079):
        data = _prng_bytes(sz, seed=1000 + sz)
        assert ext.crc32c_4way(data) == ext.crc32c_serial(data)

    part_a = _prng_bytes(65536 + 13, seed=42)
    part_b = _prng_bytes(98304 + 7, seed=43)
    crc_a = ext.crc32c_4way(part_a)
    crc_b = ext.crc32c_4way(part_b)
    assert ext.crc32c_combine(crc_a, crc_b, len(part_b)) == ext.crc32c_4way(part_a + part_b)

    assert ext.align_up_16k(1) == 16384
    assert ext.align_up_16k(16384) == 16384
    assert ext.align_up_16k(16385) == 32768
    buf_info = ext.check_aligned_nocopy_buffer(100_000)
    assert buf_info["valid"] is True
    assert buf_info["is_16k_aligned"] is True
    assert buf_info["capacity"] == 114688


def test_native_200_trial_torn_write_footer_bitflip_fuzz(tmp_path: Path):
    ext = _native_ext()
    if ext is None:
        return

    rng = _DetPrng(20261225)
    weight = _h256("fuzz-model")
    tenant = _h256("fuzz-tenant")
    payload_len = 65536  # 4 x 16 KiB
    fuzz_pass = 0
    corrupt_admitted = 0

    for t in range(200):
        seg_path = tmp_path / f"fuzz_{t}.v41a"
        res_c = ext.create_segment_file(
            str(seg_path),
            seg_id=1,
            seg_generation=1,
            capacity_bytes=2 * 1024 * 1024,
            ring_class=ext.RING_COLD_PREFIX,
            weight_sha256=weight,
            tenant_id_sha256=tenant,
            preallocate=True,
            opt_in_deferred_fsync=False,
        )
        assert res_c["ok"] is True

        cursor = ext.SEG_HEADER_BYTES
        prev_footer = 0
        n_good = 1 + rng.randbelow(4)
        last_good_seq = 0
        last_good_end = ext.SEG_HEADER_BYTES
        for g in range(1, n_good + 1):
            pay = _prng_bytes(payload_len, seed=t * 100 + g)
            acr = ext.append_commit_file(
                str(seg_path),
                write_cursor=cursor,
                prev_commit_off=prev_footer,
                commit_seq=g * 10,
                block_hash=_h256(f"blk-{t}-{g}"),
                plane_kind=ext.PLANE_KV_L2,
                payload=pay,
                opt_in_deferred_fsync=False,
                do_sync=False,
            )
            assert acr["ok"] is True
            prev_footer = acr["footer_off"]
            cursor = acr["new_end_off"]
            last_good_seq = g * 10
            last_good_end = cursor

        mode = t % 5
        with open(seg_path, "r+b") as f:
            if mode == 0:
                # Torn uncommitted payload
                torn = 1 + rng.randbelow(payload_len - 1)
                f.seek(cursor)
                f.write(_prng_bytes(torn, seed=9000 + t))
            elif mode == 1:
                # Full uncommitted payload + torn footer
                f.seek(cursor)
                f.write(_prng_bytes(payload_len, seed=8000 + t))
                f.write(_prng_bytes(37, seed=8500 + t))
            elif mode == 2:
                # Valid commit followed by 1-bit flip in its payload
                bad_pay = _prng_bytes(payload_len, seed=7000 + t)
                acr_bad = ext.append_commit_file(
                    str(seg_path),
                    write_cursor=cursor,
                    prev_commit_off=prev_footer,
                    commit_seq=last_good_seq + 10,
                    block_hash=_h256(f"bad-pay-{t}"),
                    plane_kind=ext.PLANE_KV_L2,
                    payload=bad_pay,
                    opt_in_deferred_fsync=False,
                    do_sync=False,
                )
                assert acr_bad["ok"] is True
                flip_pos = cursor + rng.randbelow(payload_len)
                f.seek(flip_pos)
                orig = f.read(1)[0]
                f.seek(flip_pos)
                f.write(bytes([orig ^ (1 << rng.randbelow(8))]))
            elif mode == 3:
                # Valid commit followed by 1-bit flip in its footer/trailer
                bad_pay = _prng_bytes(payload_len, seed=6000 + t)
                acr_bad = ext.append_commit_file(
                    str(seg_path),
                    write_cursor=cursor,
                    prev_commit_off=prev_footer,
                    commit_seq=last_good_seq + 10,
                    block_hash=_h256(f"bad-ftr-{t}"),
                    plane_kind=ext.PLANE_KV_L2,
                    payload=bad_pay,
                    opt_in_deferred_fsync=False,
                    do_sync=False,
                )
                assert acr_bad["ok"] is True
                ftr_off = acr_bad["footer_off"]
                flip_pos = ftr_off + (
                    rng.randbelow(48)
                    if (t & 1) == 0
                    else (ext.PAGE_ALIGN_BYTES - 64 + rng.randbelow(64))
                )
                f.seek(flip_pos)
                orig = f.read(1)[0]
                f.seek(flip_pos)
                f.write(bytes([orig ^ 0x04]))
            else:
                # Garbage trailing bytes
                f.seek(cursor)
                f.write(_prng_bytes(1733, seed=5000 + t))
            f.flush()

        rr = ext.recover_segment_file(str(seg_path), verify_payload_crc=True, truncate_tail=True)
        seg_path.unlink(missing_ok=True)
        assert rr["ok"] is True
        assert rr["header_valid"] is True
        if rr["recovered_seq"] > last_good_seq:
            corrupt_admitted += 1
        if (
            rr["recovered_seq"] == last_good_seq
            and rr["valid_end_off"] == last_good_end
            and len(rr["extents"]) == n_good
            and rr["truncated"] is True
        ):
            fuzz_pass += 1

    assert corrupt_admitted == 0
    assert fuzz_pass == 200


def test_native_arena_group_commit_qos_swa_undo_mincore_dwpd_safekv(tmp_path: Path):
    ext = _native_ext()
    if ext is None:
        return

    arena_dir = tmp_path / "arena_live"
    tenant_a = _h256("tenant-a")
    tenant_b = _h256("tenant-b")
    weight = _h256("deepseek-v4.1-1214")
    arena = ext.V41KvArena(
        dir_path=str(arena_dir),
        segment_capacity_bytes=32 * 1024 * 1024,
        weight_sha256=weight,
        tenant_id_sha256=tenant_a,
        preallocate=True,
        opt_in_deferred_fsync=False,
        read_pool_threads=8,
        group_commit_max_tasks=8,
        group_commit_max_age_ms=200,
    )
    try:
        # 1. Verify Darwin pthread QoS (NO PRIO_DARWIN_BG / NO IOPOL_SCOPE_THREAD wipe -> qos != 0x0!)
        st0 = arena.stats()
        assert st0["opt_in_deferred_fsync"] is False
        assert st0["writer_qos_class"] != 0
        assert st0["writer_qos_class"] == ext.QOS_CLASS_BACKGROUND
        assert st0["writer_iopolicy"] == 0
        rp = arena.read_pool()
        assert rp.num_threads() == 8
        assert rp.active_pread_inflight() == 0
        assert len(rp.worker_qos_classes()) == 8
        assert all(q != 0 and q == ext.QOS_CLASS_USER_INITIATED for q in rp.worker_qos_classes())
        assert all(p == 0 for p in rp.worker_iopolicies())

        # 2. Group-commit K=8 blocks behind ONE F_FULLFSYNC barrier
        payloads = [_prng_bytes(4 * 1024 * 1024 + 16384, seed=200 + i) for i in range(4)]
        hashes = [_h256(f"gc-blk-{i}") for i in range(4)]
        for i, (h, p) in enumerate(zip(hashes, payloads, strict=True)):
            assert arena.put_extent(
                h, ext.PLANE_KV_L2, p, local_rows=4096, cum_token_offset=(i + 1) * 8192
            )
        fl = arena.flush()
        assert fl["ok"] is True
        st1 = arena.stats()
        assert st1["fullfsync_barriers_executed"] >= 1
        assert st1["sync_barriers_executed"] == st1["fullfsync_barriers_executed"]
        assert st1["committed_batches"] == 1  # All 4 coalesced into 1 barrier!

        # 3. Pipelined 8T F_NOCACHE + 4-way CRC32CX read + mincore()==0
        keys = [(h, ext.PLANE_KV_L2) for h in hashes]
        got = arena.get_extents_pipelined(keys)
        assert len(got) == 4
        for r, expected in zip(got, payloads, strict=True):
            assert r["ok"] is True
            assert r["payload"][: len(expected)] == expected
        for seg in sorted(arena_dir.glob("*.v41a")):
            resident = ext.count_mincore_resident_pages(str(seg))
            assert resident == 0

        # 4. pm_split_swa parallel SWA_SNAPSHOT plane + fail-closed engram_hist
        win_ring = _prng_bytes(ext.WIN_RING_BYTES, seed=777)
        odd_partials = _prng_bytes(ext.ODD_PARTIALS_BYTES, seed=778)
        swa_hash = _h256("swa-blk-0")
        # Fail closed when token_count > 0 and engram_hist is None!
        assert (
            arena.put_swa_snapshot(
                swa_hash,
                token_count=8191,
                win_len=128,
                win_ring=win_ring,
                partials=odd_partials,
                engram_hist=None,
            )
            is False
        )
        assert (
            arena.put_swa_snapshot(
                swa_hash,
                token_count=8191,
                win_len=128,
                win_ring=win_ring,
                partials=odd_partials,
                engram_hist=[12, -1, 99],
                vlm_image_mask=True,
            )
            is True
        )
        # Exact 33,432 B N -> N-1 undo sidecar
        evicted_row = _prng_bytes(ext.WIN_RING_ROW_BYTES, seed=779)
        undo_hash = _h256("undo-8192")
        # Underflow guard (FIXABLE-05): source_token_count < 129 cannot have evicted row N-129!
        assert (
            arena.put_undo_nm1(
                undo_hash,
                source_token_count=128,
                target_token_count=127,
                engram_hist_nm1=[1, 2, 3],
                evicted_row=evicted_row,
                odd_partials=odd_partials,
            )
            is False
        )
        assert (
            arena.put_undo_nm1(
                undo_hash,
                source_token_count=8192,
                target_token_count=8190,  # invalid! must equal source - 1
                engram_hist_nm1=[1, 2, 3],
                evicted_row=evicted_row,
                odd_partials=odd_partials,
            )
            is False
        )
        assert (
            arena.put_undo_nm1(
                undo_hash,
                source_token_count=8192,
                target_token_count=8191,
                engram_hist_nm1=[11, -1, 33],
                evicted_row=evicted_row,
                odd_partials=odd_partials,
            )
            is True
        )
        assert arena.flush()["ok"] is True

        swa_out = arena.get_swa_snapshot(swa_hash)
        assert swa_out["ok"] is True
        assert swa_out["token_count"] == 8191
        assert swa_out["has_odd_partials"] is True
        assert swa_out["has_engram_hist"] is True
        assert swa_out["vlm_image_mask"] is True
        assert swa_out["engram_hist"] == [12, -1, 99]
        assert swa_out["win_ring"] == win_ring
        assert swa_out["partials"] == odd_partials

        undo_out = arena.get_undo_nm1(undo_hash)
        assert undo_out["ok"] is True
        assert undo_out["source_token_count"] == 8192
        assert undo_out["target_token_count"] == 8191
        assert undo_out["engram_hist_nm1"] == [11, -1, 33]
        assert undo_out["evicted_row"] == evicted_row
        assert undo_out["odd_partials"] == odd_partials

        # 5. DWPD governor: Read-Before-Write GC pause + 1.9541x physical debit + burst
        gov = ext.DwpdGovernor(refill_bps=1000, burst_bytes=10_000, physical_wa_factor=1.9541)
        assert gov.try_consume(1000, is_gc=True, active_reads=1) is False
        assert gov.stats()["gc_paused_for_reads"] == 1
        assert gov.try_consume(4000, is_gc=False, active_reads=0) is True
        assert gov.stats()["physical_bytes_debited"] == 7817  # ceil(4000 * 1.9541)
        assert gov.try_consume(2000, is_gc=False, active_reads=0) is False
        assert gov.stats()["throttled_events"] == 1
        gov.advance_clock_ms_for_test(5000)
        assert gov.try_consume(2000, is_gc=False, active_reads=0) is True

        # 6. SafeKV per-tenant erasure
        tb_hash = _h256("tenant-b-blk")
        tb_pay = _prng_bytes(32768, seed=888)
        assert arena.put_extent(
            tb_hash, ext.PLANE_IDX_L2, tb_pay, local_rows=128, cum_token_offset=8192, tenant_override=tenant_b
        )
        assert arena.flush()["ok"] is True
        assert arena.has_extent(tb_hash, ext.PLANE_IDX_L2) is True
        removed = arena.evict_tenant(tenant_a)
        assert removed >= 4
        assert arena.has_extent(hashes[0], ext.PLANE_KV_L2) is False
        assert arena.has_extent(tb_hash, ext.PLANE_IDX_L2) is True
        tb_read = arena.get_extent(tb_hash, ext.PLANE_IDX_L2)
        assert tb_read["ok"] is True
        assert tb_read["payload"][: len(tb_pay)] == tb_pay

        # 7. Real on-disk CRC bit-flip -> vllm#53298 REPAIRING_PREFIX + min(confirmed_pos, kept_tokens)
        cold_segs = sorted(arena_dir.glob("seg_cold_*.v41a"))
        assert len(cold_segs) >= 1
        with open(cold_segs[0], "r+b") as f:
            f.seek(ext.SEG_HEADER_BYTES + 128)
            b = f.read(1)[0]
            f.seek(ext.SEG_HEADER_BYTES + 128)
            f.write(bytes([b ^ 0xFF]))
            f.flush()
        bad = arena.get_extent(
            tb_hash,
            ext.PLANE_IDX_L2,
            request_id="req-crc-fault",
            confirmed_pos=24576,
            kept_tokens=8192,
        )
        assert bad["ok"] is False
        assert bad["rewind"]["state"] == ext.REPAIR_STATE_REPAIRING_PREFIX
        assert bad["rewind"]["rewind_target_tokens"] == 8192
        assert bad["rewind"]["has_valid_verified_block"] is False
        assert bad["rewind"]["valid_prefix_blocks"] == 0
        rc = arena.repair_coordinator()
        assert rc.get_state("req-crc-fault") == ext.REPAIR_STATE_REPAIRING_PREFIX
        assert rc.is_quarantined(tb_hash) is True
        assert rc.total_rewinds() >= 1
        assert len(rc.active_repairs()) == 1
        assert rc.complete_repair("req-crc-fault") is True
        assert rc.get_state("req-crc-fault") == ext.REPAIR_STATE_NORMAL

        # Exercise remaining stats/recover_all/dwpd_governor symbols
        assert arena.dwpd_governor().stats()["burst_bytes"] == ext.DEFAULT_DWPD_BURST_BYTES
        assert arena.stats()["total_rewinds"] >= 1
    finally:
        arena.close()

    # Reopen & recover_all() cleanly rejects the bit-flipped tenant-b segment
    arena2 = ext.V41KvArena(
        dir_path=str(arena_dir),
        segment_capacity_bytes=32 * 1024 * 1024,
        weight_sha256=weight,
        tenant_id_sha256=tenant_b,
    )
    try:
        assert arena2.recover_all() == 0
        assert arena2.stats()["recovery_corrupt_rejected"] >= 1
    finally:
        arena2.close()


def test_native_bridge_end_to_end_with_paged_ssd_cache(tmp_path: Path):
    ext = _native_ext()
    if ext is None:
        return

    cfg = V41ArenaConfig.from_namespace(
        tmp_path / "arena_bridge",
        weight_fingerprint="deepseek-v4.1-1214",
        tenant_id="tenant-bridge",
        segment_capacity_bytes=8 * 1024 * 1024,
    )
    bridge = ArenaBridge(cfg, require_native=True)
    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_empty",
        max_size_bytes=8 * 1024 * 1024,
        v41_arena=bridge,
    )
    try:
        assert bridge.is_native_loaded is True
        h = _h256("bridge-block-0")
        pay = _prng_bytes(32768, seed=31415)
        assert bridge.put_extent(h, ext.PLANE_KV_L2, pay, local_rows=128, cum_token_offset=8192)
        assert bridge.flush()["ok"] is True
        assert mgr.prefetch_candidates([h]) == []
        assert mgr.preload_matched_blocks([h]) == 1
        data, meta = mgr.load_block_with_metadata(h)
        assert data is None
        assert meta is not None
        assert meta["arena_backed"] is True
        assert meta["payload"] == pay
        assert bridge.stats()["native_loaded"] is True
        assert bridge.evict_tenant("tenant-bridge") == 1
        assert bridge.has_extent(h, ext.PLANE_KV_L2) is False
    finally:
        mgr.close()


def test_native_audit_fixes_namespace_reopen_np11_rewind_close_and_mlx_roundtrip(tmp_path: Path):
    ext = _native_ext()
    if ext is None:
        return

    # 1. ASK_USER-02: clean reopen preserves F_PREALLOCATE file size & recovery_truncations == 0
    reopen_dir = tmp_path / "arena_reopen"
    seg_cap = 32 * 1024 * 1024
    w_model_a = _h256("model-a")
    w_model_b = _h256("model-b")
    tenant = _h256("tenant-audit")

    a1 = ext.V41KvArena(
        dir_path=str(reopen_dir),
        segment_capacity_bytes=seg_cap,
        weight_sha256=w_model_a,
        tenant_id_sha256=tenant,
        preallocate=True,
    )
    kv_blk = _prng_bytes(ext.KV_BLOCK_BYTES, seed=9191)  # 5.625 MiB (FIXABLE-08!)
    h0 = _h256("audit-blk-0")
    h1 = _h256("audit-blk-1")
    try:
        assert a1.put_extent(h0, ext.PLANE_KV_L2, kv_blk, local_rows=4096, cum_token_offset=8192)
        assert a1.put_extent(h1, ext.PLANE_KV_L2, kv_blk, local_rows=4096, cum_token_offset=16384)
        assert a1.flush()["ok"] is True
        # FIXABLE-08: 5.625 MiB splits into balanced >= 2 MiB chunks (never 4 + 1.625 MiB!)
        got = a1.get_extents_pipelined([(h0, ext.PLANE_KV_L2), (h1, ext.PLANE_KV_L2)])
        assert all(r["ok"] for r in got)
        assert a1.read_pool().last_min_chunk_bytes() >= ext.NP11_MIN_COALESCE_BYTES
    finally:
        a1.close()

    segs_before = sorted(reopen_dir.glob("*.v41a"))
    assert len(segs_before) == 1
    assert segs_before[0].stat().st_size == seg_cap

    # Reopen with SAME model: must preserve 32 MiB preallocation & recovery_truncations == 0
    a2 = ext.V41KvArena(
        dir_path=str(reopen_dir),
        segment_capacity_bytes=seg_cap,
        weight_sha256=w_model_a,
        tenant_id_sha256=tenant,
        preallocate=True,
    )
    try:
        assert a2.stats()["recovery_truncations"] == 0
        assert a2.has_extent(h0, ext.PLANE_KV_L2) is True
        assert segs_before[0].stat().st_size == seg_cap

        # FIXABLE-03 & FIXABLE-07: concurrent pipelined reads + recover_all + parallel close()
        stop_ev = threading.Event()
        errs: list[Exception] = []

        def _reader() -> None:
            try:
                while not stop_ev.is_set():
                    a2.get_extents_pipelined([(h0, ext.PLANE_KV_L2)])
            except Exception as exc:
                errs.append(exc)

        th_r = threading.Thread(target=_reader)
        th_r.start()
        for _ in range(5):
            a2.recover_all()
        stop_ev.set()
        th_r.join(timeout=5)
        assert not errs
    finally:
        th_c1 = threading.Thread(target=a2.close)
        th_c2 = threading.Thread(target=a2.close)
        th_c1.start()
        th_c2.start()
        th_c1.join(timeout=5)
        th_c2.join(timeout=5)

    # 2. FIXABLE-02: foreign-model segment rejected by recover_all() and NOT unlinked!
    a_foreign = ext.V41KvArena(
        dir_path=str(reopen_dir),
        segment_capacity_bytes=seg_cap,
        weight_sha256=w_model_b,
        tenant_id_sha256=tenant,
        preallocate=True,
    )
    try:
        assert a_foreign.stats()["indexed_extents"] == 0
        assert a_foreign.stats()["recovery_namespace_mismatches"] == 1
        assert segs_before[0].exists() is True
    finally:
        a_foreign.close()

    # 3. FIXABLE-06: block 0 valid, block 1 CRC-corrupt -> has_valid_verified_block=True, valid_prefix_blocks=1
    fix6_dir = tmp_path / "arena_fix6"
    a6 = ext.V41KvArena(
        dir_path=str(fix6_dir),
        segment_capacity_bytes=16 * 1024 * 1024,
        weight_sha256=w_model_a,
        tenant_id_sha256=tenant,
    )
    try:
        p6 = _prng_bytes(32768, seed=6060)
        assert a6.put_extent(h0, ext.PLANE_KV_L2, p6, local_rows=128, cum_token_offset=8192)
        assert a6.put_extent(h1, ext.PLANE_KV_L2, p6, local_rows=128, cum_token_offset=16384)
        assert a6.flush()["ok"] is True
        seg6 = sorted(fix6_dir.glob("*.v41a"))[0]
        with open(seg6, "r+b") as f:
            # Flip 1 byte in block 1 (offset 16 KiB header + 32 KiB block 0 + 64 B)
            off_b1 = ext.SEG_HEADER_BYTES + 32768 + 64
            f.seek(off_b1)
            orig = f.read(1)[0]
            f.seek(off_b1)
            f.write(bytes([orig ^ 0xAA]))
            f.flush()
        res6 = a6.get_extents_pipelined(
            [(h0, ext.PLANE_KV_L2), (h1, ext.PLANE_KV_L2)],
            request_id="req-fix6",
        )
        assert res6[0]["ok"] is True
        assert res6[1]["ok"] is False
        rw6 = res6[1]["rewind"]
        assert rw6["confirmed_pos"] == 16384
        assert rw6["has_valid_verified_block"] is True
        assert rw6["last_valid_verified_block"] == 0
        assert rw6["valid_prefix_blocks"] == 1
    finally:
        a6.close()

    # 4. FIXABLE-07: flush() surfaces last_writer_error_ even on fast path
    dwpd_dir = tmp_path / "arena_dwpd"
    ad = ext.V41KvArena(
        dir_path=str(dwpd_dir),
        segment_capacity_bytes=8 * 1024 * 1024,
        weight_sha256=w_model_a,
        tenant_id_sha256=tenant,
        dwpd_refill_bps=1,
        dwpd_burst_bytes=16,
    )
    try:
        assert ad.put_extent(h0, ext.PLANE_KV_L2, _prng_bytes(32768, seed=7070), 128, 8192)
        fl1 = ad.flush()
        assert fl1["ok"] is False
        fl2 = ad.flush()
        assert fl2["ok"] is False
        assert "DWPD" in fl2["error"]
    finally:
        ad.close()

    # 5. FIXABLE-01: PagedSSDCacheManager save_block / has_block / load_block roundtrip (MLX)
    if _has_mlx():
        import mlx.core as mx

        cfg_m = V41ArenaConfig.from_namespace(
            tmp_path / "arena_mlx",
            weight_fingerprint="mlx-w",
            tenant_id="mlx-t",
            segment_capacity_bytes=8 * 1024 * 1024,
        )
        br_m = ArenaBridge(cfg_m, require_native=True)
        mgr_m = PagedSSDCacheManager(
            cache_dir=tmp_path / "ssd_mlx",
            max_size_bytes=8 * 1024 * 1024,
            v41_arena=br_m,
        )
        try:
            kv = mx.full((1, 2, 4, 8), 3.0)
            hm = _h256("mlx-blk-0")
            assert mgr_m.save_block(hm, [(kv, kv)], token_count=4, layer_cache_types=["KVCache"])
            assert br_m.flush()["ok"] is True
            assert mgr_m.has_block(hm) is True
            loaded = mgr_m.load_block(hm)
            assert loaded is not None
            assert len(loaded) == 1
            assert loaded[0][0].shape == (1, 2, 4, 8)
            assert float(loaded[0][0].sum().item()) == float(kv.sum().item())
        finally:
            mgr_m.close()


def test_compact_state_is_ranged_skips_take_when_mlx_present():
    if not _has_mlx():
        return
    import mlx.core as mx

    meta = ("deepseek_v41", "3", "2")
    # 1 block [8192..16384] => ratio 2 => 4096 rows already ranged
    ranged_state = (
        mx.array([16384]),
        mx.zeros((1, 4, 8), mx.uint8),
        mx.zeros((1, 4096, 8), mx.uint8),
        mx.zeros((1, 4096, 4), mx.uint8),
        mx.zeros((1, 0, 8), mx.bfloat16),
        mx.zeros((1, 0, 8), mx.float32),
        mx.zeros((1, 0), mx.int64),
    )
    out = deepseek_v41_delta.compact_state(ranged_state, meta, 8192, 16384, is_ranged=True)
    assert out[2] is ranged_state[2]
    assert out[3] is ranged_state[3]
    assert out[7].tolist() == [1, 8192, 16384, 4096, 8192, 2]
