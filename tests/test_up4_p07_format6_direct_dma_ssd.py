# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for UP4-P7 (0 pytest.skip, Linux proof-fleet safe).

Covers:
  1. Format "6" range-separated 16 KiB-aligned layout & b_last-only win_ring+meta read
     (plus 512 B skew rejection, BackgroundCpuBudget permit parking, warm_files skip).
  2. Canonical length-framed binary <i4 SHA-256 zero-collision tests (clip_ambiguity,
     multi-range spanning bs=8192, tuple/type framing, parent None vs b"", cache_salt,
     is_tail) + paged_cache.cache_full_blocks extra_key_ranges preservation.
  3. TokenSpan v2 integration in prefix_cache.py (get/store, extra_key_ranges at
     _find_best_prefix_match / _update_prefix_index) + Scheduler._common_prefix_len.
  4. Zero-starvation pressure guard: BOTH _consume_pressure_clear() sites use
     blocking=False on _mx_buffer_access_lock and re-arm _pending_pressure_clear.
  5. PagedSSDCacheIndex: GIL-atomic get(), 1.0 s deadband touch() coalescing & drain,
     remove_if_same(), dual-lock canonical ordering, FileNotFoundError recovery.
  6. BoundarySnapshotSSDStore: synchronous gen-scoped (request_id, gen_uuid) tombstone
     rename before async rmtree, same-request_id requeue isolation, dead-PID startup
     sweep, and zero _dec_cancelled leaks on early return paths.
  7. HOST_VM_INFO64_REV6_COUNT=104 (416 B) exact offsets (344 / 352), zero-page
     conservation law, comp_delta <= 2.0 GiB AND comp_abs <= 16.0 GiB watchdog.
  8. Static contract assertions for v41_ssd_ring_scatter_pages (max_slabs=8u, uint4),
     V41SsdScatterRecord (16 B), CC_SHA256 + gil_scoped_release, Format "6" != "5".
"""

from __future__ import annotations

import ast
import ctypes
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import (
    CacheBlock,
    PagedCacheManager,
    compute_block_hash,
    resolve_block_extra_key_ranges,
)
from omlx.cache.paged_ssd_cache import (
    _CACHE_FORMAT_VERSION,
    _FORMAT6_CACHE_VERSION,
    _READABLE_CACHE_FORMAT_VERSIONS,
    FORMAT6_ALIGN_BYTES,
    FORMAT6_HEADER_BYTES,
    FORMAT6_IDX_BYTES,
    FORMAT6_KV_BYTES,
    FORMAT6_MAGIC,
    FORMAT6_WIN_META_BYTES_MAX,
    FORMAT6_WIN_META_BYTES_MIN,
    PagedSSDBlockMetadata,
    PagedSSDCacheIndex,
    PagedSSDCacheManager,
    _is_format6_file,
    _pack_tensors_raw_format6,
    _read_format6_header_nocache,
    read_format6_block,
    read_format6_chain,
    write_format6_block,
)
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.token_span import TokenSpan
from omlx.process_memory_enforcer import ProcessMemoryEnforcer
from omlx.scheduler import Scheduler
from omlx.utils import metal_sync, psutil_compat
from omlx.utils.bg_cpu_budget import BackgroundCpuBudget, BgCpuBudgetConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# 1. Format "6" Range-Separated Direct-DMA Layout & b_last-Only Read
# ----------------------------------------------------------------------------


def test_format6_constants_and_never_reuses_5() -> None:
    assert _FORMAT6_CACHE_VERSION == "6"
    assert _FORMAT6_CACHE_VERSION != "5"
    assert _CACHE_FORMAT_VERSION != "5"
    assert "5" in _READABLE_CACHE_FORMAT_VERSIONS
    assert "6" in _READABLE_CACHE_FORMAT_VERSIONS
    assert FORMAT6_ALIGN_BYTES == 16384
    assert FORMAT6_HEADER_BYTES == 16384
    assert FORMAT6_KV_BYTES == 360 * 16384
    assert FORMAT6_IDX_BYTES == 85 * 16384
    assert FORMAT6_WIN_META_BYTES_MIN == 166 * 16384
    assert FORMAT6_WIN_META_BYTES_MAX == 167 * 16384


def test_format6_roundtrip_reads_win_meta_only_from_b_last(tmp_path: Path) -> None:
    # Use 16 KiB-aligned miniature sections for fast pure-CPU verification
    kv_len = 32 * 1024
    idx_len = 16 * 1024
    win_len = 48 * 1024
    paths: list[Path] = []
    expected = []

    for i in range(4):
        kv = (bytes([0x10 + i]) * kv_len)
        idx = (bytes([0x20 + i]) * idx_len)
        win = (bytes([0x30 + i]) * win_len)
        p = tmp_path / f"blk_{i}.omlxf6"
        manifest = write_format6_block(
            p, kv, idx, win, metadata={"block_index": i}, num_threads=4
        )
        assert manifest["omlx_cache_format_version"] == "6"
        assert manifest["kv_off"] % 16384 == 0
        assert manifest["idx_off"] % 16384 == 0
        assert manifest["win_off"] % 16384 == 0
        paths.append(p)
        expected.append((kv, idx, win))

    observed: list[tuple[str, str, int, int]] = []

    def _obs(path: Path, section: str, off: int, length: int) -> None:
        observed.append((path.name, section, off, length))

    budget = BackgroundCpuBudget(
        BgCpuBudgetConfig(
            max_compute_permits=4,
            throttled_compute_permits=3,
            critical_compute_permits=2,
            reserved_p9_permits=2,
        )
    )
    with budget.acquire_bg(timeout_s=1.0) as lease:
        chain = read_format6_chain(
            paths, num_threads=4, budget=lease, read_observer=_obs
        )
        assert budget.snapshot().active_io_parked == 0

    assert len(chain) == 4
    for i in range(3):
        assert chain[i]["kv"] == expected[i][0]
        assert chain[i]["idx"] == expected[i][1]
        assert chain[i]["win_meta"] is None
    assert chain[3]["kv"] == expected[3][0]
    assert chain[3]["idx"] == expected[3][1]
    assert chain[3]["win_meta"] == expected[3][2]

    win_reads = [entry for entry in observed if entry[1] == "win_meta"]
    assert len(win_reads) == 1
    assert win_reads[0][0] == "blk_3.omlxf6"
    assert win_reads[0][2] % 16384 == 0
    assert win_reads[0][3] == win_len


def test_format6_rejects_512b_skew_and_warm_files_skips_format6(tmp_path: Path) -> None:
    p = tmp_path / "skew.omlxf6"
    try:
        write_format6_block(p, b"\x00" * 512, b"\x00" * 16384, b"\x00" * 16384)
        raise AssertionError("Expected ValueError on 512 B unaligned Format 6 write")
    except ValueError as exc:
        assert "16 KiB" in str(exc)

    good = tmp_path / "good.omlxf6"
    write_format6_block(good, b"\xaa" * 16384, b"\xbb" * 16384, b"\xcc" * 16384)
    raw = good.read_bytes()
    assert raw[:8] == FORMAT6_MAGIC
    n_files, n_bytes = PagedSSDCacheManager.warm_files(
        [(good, len(raw))], threading.Event()
    )
    assert n_files == 0
    assert n_bytes == 0

    # Canonical read validation passes cleanly
    blk = read_format6_block(good, include_win_meta=True, num_threads=1)
    assert blk["win_meta"] == b"\xcc" * 16384


def test_is_format6_file_zero_ubc_nocache_probe_and_fd_leak_guards(tmp_path: Path) -> None:
    import os as _os

    good = tmp_path / "f6_probe.omlxf6"
    write_format6_block(good, b"\xaa" * 16384, b"\xbb" * 16384, b"\xcc" * 16384)
    short_file = tmp_path / "tiny.st"
    short_file.write_bytes(b"hi")
    non_f6 = tmp_path / "legacy.st"
    non_f6.write_bytes(b"LEGACY!!" * 4096)

    seen_configure: list[int] = []
    seen_preadv: list[int] = []
    orig_configure = __import__(
        "omlx.cache.paged_ssd_cache", fromlist=["_configure_nocache_fd"]
    )._configure_nocache_fd
    orig_preadv = _os.preadv

    def _spy_configure(fd: int) -> None:
        seen_configure.append(fd)
        orig_configure(fd)

    def _spy_preadv(fd: int, buffers: list, offset: int) -> int:
        assert len(buffers) == 1
        assert len(buffers[0]) == FORMAT6_HEADER_BYTES
        assert offset == 0
        seen_preadv.append(fd)
        return orig_preadv(fd, buffers, offset)

    with (
        patch("omlx.cache.paged_ssd_cache._configure_nocache_fd", side_effect=_spy_configure),
        patch("omlx.cache.paged_ssd_cache.os.preadv", side_effect=_spy_preadv),
        patch("builtins.open", side_effect=AssertionError("buffered open() forbidden in _is_format6_file")),
    ):
        assert _is_format6_file(good) is True
        assert _is_format6_file(short_file) is False
        assert _is_format6_file(non_f6) is False
        assert _is_format6_file(tmp_path / "missing.omlxf6") is False
        # warm_files MUST skip Format 6 files via zero-UBC _is_format6_file probe
        n_files, n_bytes = PagedSSDCacheManager.warm_files(
            [(good, good.stat().st_size)], threading.Event()
        )
        assert n_files == 0 and n_bytes == 0

    assert len(seen_configure) == 4
    assert len(seen_preadv) == 4
    assert seen_configure == seen_preadv

    # Confirm _get_worker_fd and _get_read_fd close fd if _configure_nocache_fd fails
    closed_fds: list[int] = []
    orig_close = _os.close

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    # First call configures create_fd cleanly, 2nd call fails inside _get_worker_fd
    w_calls = {"n": 0}

    def _fail_worker_configure(fd: int) -> None:
        w_calls["n"] += 1
        if w_calls["n"] >= 2:
            raise OSError("synthetic write F_NOCACHE failure")
        orig_configure(fd)

    with (
        patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
        patch("omlx.cache.paged_ssd_cache._configure_nocache_fd", side_effect=_fail_worker_configure),
        patch("omlx.cache.paged_ssd_cache.os.close", side_effect=_spy_close),
    ):
        try:
            write_format6_block(
                tmp_path / "fail_w.omlxf6",
                b"\x11" * (4 * 1024 * 1024),
                b"\x22" * (2 * 1024 * 1024),
                b"\x33" * (2 * 1024 * 1024),
                num_threads=2,
            )
            raise AssertionError("Expected OSError from _configure_nocache_fd during write")
        except OSError:
            pass
    assert w_calls["n"] >= 2
    assert len(closed_fds) >= 2

    closed_read_fds: list[int] = []

    def _spy_close_read(fd: int) -> None:
        closed_read_fds.append(fd)
        orig_close(fd)

    # First read header cleanly, then fail _configure_nocache_fd on worker fd open
    calls = {"n": 0}

    def _fail_second_configure(fd: int) -> None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("synthetic read F_NOCACHE failure")
        orig_configure(fd)

    with (
        patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
        patch("omlx.cache.paged_ssd_cache._configure_nocache_fd", side_effect=_fail_second_configure),
        patch("omlx.cache.paged_ssd_cache.os.close", side_effect=_spy_close_read),
    ):
        try:
            read_format6_block(good, include_win_meta=True, num_threads=2)
            raise AssertionError("Expected OSError from _configure_nocache_fd during read")
        except OSError:
            pass
    assert len(closed_read_fds) >= 2


def test_format6_preadv_pwritev_oserror_not_masked_by_buffer_error(tmp_path: Path) -> None:
    import errno as _errno
    import os as _os

    good = tmp_path / "good_ioerr.omlxf6"
    write_format6_block(
        good,
        b"\x11" * (32 * 1024),
        b"\x22" * (16 * 1024),
        b"\x33" * (16 * 1024),
        num_threads=1,
    )

    # 1. Injected OSError from os.preadv propagates out of read_format6_block as OSError
    orig_preadv = _os.preadv
    read_calls = {"n": 0}

    def _fail_body_preadv(fd: int, buffers: list, offset: int) -> int:
        read_calls["n"] += 1
        # Let the header read (call 1) succeed so failure happens inside _pread_exact_nocache_into
        if read_calls["n"] >= 2:
            raise OSError(_errno.EIO, "synthetic preadv EIO")
        return orig_preadv(fd, buffers, offset)

    with (
        patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
        patch("omlx.cache.paged_ssd_cache.os.preadv", side_effect=_fail_body_preadv),
    ):
        try:
            read_format6_block(good, include_win_meta=True, num_threads=1)
            raise AssertionError("Expected OSError from os.preadv")
        except OSError as exc:
            assert exc.errno == _errno.EIO
            assert "synthetic preadv EIO" in str(exc)

    # Also verify EOFError from os.preadv returning 0 is not masked by BufferError
    eof_calls = {"n": 0}

    def _eof_body_preadv(fd: int, buffers: list, offset: int) -> int:
        eof_calls["n"] += 1
        if eof_calls["n"] >= 2:
            return 0
        return orig_preadv(fd, buffers, offset)

    with (
        patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
        patch("omlx.cache.paged_ssd_cache.os.preadv", side_effect=_eof_body_preadv),
    ):
        try:
            read_format6_block(good, include_win_meta=True, num_threads=1)
            raise AssertionError("Expected EOFError from os.preadv returning 0")
        except EOFError:
            pass

    # 2. Injected OSError from os.pwritev propagates out of write_format6_block as OSError
    for n_thr in (1, 2):
        dest = tmp_path / f"fail_pwritev_{n_thr}.omlxf6"

        def _fail_pwritev(fd: int, buffers: list, offset: int) -> int:
            raise OSError(_errno.ENOSPC, "synthetic pwritev ENOSPC")

        with (
            patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
            patch("omlx.cache.paged_ssd_cache.os.pwritev", side_effect=_fail_pwritev),
        ):
            try:
                write_format6_block(
                    dest,
                    b"\x11" * (32 * 1024),
                    b"\x22" * (16 * 1024),
                    b"\x33" * (16 * 1024),
                    num_threads=n_thr,
                )
                raise AssertionError(f"Expected OSError from os.pwritev (num_threads={n_thr})")
            except OSError as exc:
                assert exc.errno == _errno.ENOSPC
                assert "synthetic pwritev ENOSPC" in str(exc)
        assert not dest.exists()

    # 3. Injected OSError from os.open propagates out of write_format6_block as OSError (not BufferError)
    open_dest = tmp_path / "fail_open.omlxf6"

    def _fail_open(*_args, **_kwargs) -> int:
        raise OSError(_errno.ENOSPC, "disk full")

    with (
        patch("omlx.cache.paged_ssd_cache._get_v41_ext_format6_fn", return_value=None),
        patch("omlx.cache.paged_ssd_cache.os.open", side_effect=_fail_open),
    ):
        try:
            write_format6_block(
                open_dest,
                b"\x11" * (32 * 1024),
                b"\x22" * (16 * 1024),
                b"\x33" * (16 * 1024),
                num_threads=2,
            )
            raise AssertionError("Expected OSError from os.open")
        except OSError as exc:
            assert exc.errno == _errno.ENOSPC
            assert "disk full" in str(exc)
    assert not open_dest.exists()


def test_paged_ssd_cache_imports_without_mlx_linux_proof_fleet_simulation() -> None:
    import subprocess

    script = (
        "import importlib.util, pathlib, sys, types\n"
        "class _BlockMLX:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('mlx', 'mlx_lm') or fullname.startswith(('mlx.', 'mlx_lm.')):\n"
        "            raise ImportError(f'blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMLX())\n"
        f"root = pathlib.Path({str(REPO_ROOT)!r})\n"
        "sys.path.insert(0, str(root))\n"
        "pkg = types.ModuleType('omlx.cache')\n"
        "pkg.__path__ = [str(root / 'omlx' / 'cache')]\n"
        "pkg.__package__ = 'omlx.cache'\n"
        "sys.modules['omlx.cache'] = pkg\n"
        "spec = importlib.util.spec_from_file_location("
        "'omlx.cache.paged_ssd_cache', root / 'omlx' / 'cache' / 'paged_ssd_cache.py')\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['omlx.cache.paged_ssd_cache'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "assert mod.HAS_MLX is False\n"
        "with mod._mx_buffer_access_lock:\n"
        "    pass\n"
        "assert mod._FORMAT6_CACHE_VERSION == '6'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_format6_canonical_sizes_and_paged_ssd_manager_wiring(tmp_path: Path) -> None:
    # 1. Canonical-size layout validation: 360x16K / 85x16K / 166..167x16K
    kv = b"\x11" * FORMAT6_KV_BYTES
    idx = b"\x22" * FORMAT6_IDX_BYTES
    win_min = b"\x33" * FORMAT6_WIN_META_BYTES_MIN
    win_max = b"\x44" * FORMAT6_WIN_META_BYTES_MAX

    p_min = tmp_path / "canon_min.omlxf6"
    m_min = write_format6_block(p_min, kv, idx, win_min, validate_canonical_sizes=True)
    assert m_min["kv_len"] == 360 * 16384
    assert m_min["idx_len"] == 85 * 16384
    assert m_min["win_len"] == 166 * 16384
    assert m_min["total_bytes"] == (1 + 360 + 85 + 166) * 16384

    p_max = tmp_path / "canon_max.omlxf6"
    m_max = write_format6_block(p_max, kv, idx, win_max, validate_canonical_sizes=True)
    assert m_max["win_len"] == 167 * 16384
    assert m_max["total_bytes"] == (1 + 360 + 85 + 167) * 16384

    # Reject non-canonical section lengths when validate_canonical_sizes=True
    for bad_kv, bad_idx, bad_win in (
        (b"\x00" * (359 * 16384), idx, win_min),
        (kv, b"\x00" * (84 * 16384), win_min),
        (kv, idx, b"\x00" * (165 * 16384)),
        (kv, idx, b"\x00" * (168 * 16384)),
    ):
        try:
            write_format6_block(
                tmp_path / "bad_canon.omlxf6",
                bad_kv,
                bad_idx,
                bad_win,
                validate_canonical_sizes=True,
            )
            raise AssertionError("Expected ValueError for non-canonical Format 6 size")
        except ValueError:
            pass

    # 2. Wire Format "6" through PagedSSDCacheManager (_read_file_metadata +
    #    _write_block_file + load_block_with_metadata + restore_chain) pure-CPU.
    mgr = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_f6",
        max_size_bytes=64 * 1024 * 1024,
        format6_enabled=True,
    )
    try:
        assert mgr._format6_enabled is True
        hashes = [bytes([0xA0 + i]) * 32 for i in range(3)]
        for i, bh in enumerate(hashes):
            fp = mgr._get_file_path(bh)
            meta = PagedSSDBlockMetadata(
                block_hash=bh,
                file_path=fp,
                file_size=0,
                token_count=8192,
                created_at=time.time(),
                last_access=time.time(),
                num_layers=1,
                model_name="v41",
                block_size=8192,
                cache_signature="sig-f6",
                tail_terminal=(i == 2),
            )
            entry = {
                "tensors_raw": {
                    "layer_0_kv": (bytes([1 + i]) * 64, "U8", [64]),
                    "layer_0_idx": (bytes([2 + i]) * 64, "U8", [64]),
                    "layer_0_win": (bytes([3 + i]) * 64, "U8", [64]),
                },
                "file_metadata": {
                    "omlx_cache_format_version": "6",
                    "block_hash": bh.hex(),
                    "token_count": "8192",
                    "num_layers": "1",
                    "model_name": "v41",
                    "block_size": "8192",
                    "cache_signature": "sig-f6",
                    "tail_terminal": "1" if i == 2 else "0",
                },
                "block_metadata": meta,
            }
            mgr._index.add(meta)
            with mgr._pending_write_hashes_lock:
                mgr._pending_write_buffers[bh] = entry
            assert mgr._write_block_file(bh, entry, source="test") is True
            with mgr._pending_write_hashes_lock:
                mgr._pending_write_buffers.pop(bh, None)
            assert _is_format6_file(fp) is True
            hdr = _read_format6_header_nocache(fp)
            assert hdr["omlx_cache_format_version"] == "6"

        # Restore chain and confirm win_ring+meta is read ONLY from b_last!
        observed: list[tuple[str, str]] = []

        def _obs(path: Path, section: str, _off: int, _len: int) -> None:
            observed.append((path.name, section))

        def _fake_unpack(blk: dict) -> tuple[dict, dict]:
            manifest = blk["metadata"]
            out_arrays = {
                name: (int(desc[0]), blk[["kv", "idx", "win_meta"][int(desc[0])]])
                for name, desc in manifest["tensors"].items()
                if blk[["kv", "idx", "win_meta"][int(desc[0])]] is not None
            }
            return out_arrays, {"omlx_cache_format_version": "6"}

        with (
            patch("omlx.cache.paged_ssd_cache.HAS_MLX", True),
            patch("omlx.cache.paged_ssd_cache._unpack_format6_block", side_effect=_fake_unpack),
            patch.object(
                mgr,
                "_reconstruct_cache_data",
                side_effect=lambda arrs, *_a: list(arrs.keys()),
            ),
        ):
            results = mgr.restore_chain(
                hashes, promote_to_hot_cache=False, read_observer=_obs
            )
        assert len(results) == 3
        assert "layer_0_win" not in results[0][0]
        assert "layer_0_win" not in results[1][0]
        assert "layer_0_win" in results[2][0]
        win_reads = [p for p, sec in observed if sec == "win_meta"]
        assert win_reads == [mgr._get_file_path(hashes[2]).name]

        # Test _read_file_metadata handles Format "6" without calling mx.load
        with (
            patch("omlx.cache.paged_ssd_cache.HAS_MLX", True),
            patch(
                "omlx.cache.paged_ssd_cache.mx",
                SimpleNamespace(load=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("mx.load must not be called on Format 6"))),
            ),
        ):
            scanned_meta = mgr._read_file_metadata(mgr._get_file_path(hashes[2]))
        assert scanned_meta is not None
        assert scanned_meta.block_hash == hashes[2]
        assert scanned_meta.tail_terminal is True
    finally:
        mgr.close()


def test_format6_pack_tensors_section_separation() -> None:
    kv_b, idx_b, win_b, manifest = _pack_tensors_raw_format6(
        {
            "layer_0_kv": (b"\x01" * 32, "U8", [32]),
            "layer_0_indexer": (b"\x02" * 32, "U8", [32]),
            "layer_0_win_ring": (b"\x03" * 32, "U8", [32]),
        },
        {"block_hash": "ab" * 32},
    )
    assert len(kv_b) % FORMAT6_ALIGN_BYTES == 0
    assert len(idx_b) % FORMAT6_ALIGN_BYTES == 0
    assert len(win_b) % FORMAT6_ALIGN_BYTES == 0
    assert manifest["tensors"]["layer_0_kv"][0] == 0
    assert manifest["tensors"]["layer_0_indexer"][0] == 1
    assert manifest["tensors"]["layer_0_win_ring"][0] == 2


# ----------------------------------------------------------------------------
# 2. Canonical Length-Framed <i4 SHA-256 Zero-Collision Tests
# ----------------------------------------------------------------------------


def test_compute_block_hash_zero_collision_vectors() -> None:
    toks = [1, 2, 3, 4]
    span = TokenSpan.from_sequence(toks)
    h_list = compute_block_hash(None, toks, model_name="m")
    h_span = compute_block_hash(None, span, model_name="m")
    assert h_list == h_span
    assert len(h_list) == 32

    # 1. parent=None vs parent=b"" must differ
    assert compute_block_hash(None, toks, model_name="m") != compute_block_hash(
        b"", toks, model_name="m"
    )
    # 2. ("ab", "c") vs ("a", "bc") must differ
    assert compute_block_hash(
        None, toks, extra_keys=("ab", "c"), model_name="m"
    ) != compute_block_hash(None, toks, extra_keys=("a", "bc"), model_name="m")
    # 3. (1,) vs ("1",) vs (True,) must all differ
    h_int = compute_block_hash(None, toks, extra_keys=(1,), model_name="m")
    h_str = compute_block_hash(None, toks, extra_keys=("1",), model_name="m")
    h_bool = compute_block_hash(None, toks, extra_keys=(True,), model_name="m")
    assert len({h_int, h_str, h_bool}) == 3
    # 4. clip_ambiguity: (2, 6, "img") vs (2, 4, "img") clipped to [0, 4)
    h_r6 = compute_block_hash(
        None, toks, model_name="m", block_start=0, extra_key_ranges=[(2, 6, ("img",))]
    )
    h_r4 = compute_block_hash(
        None, toks, model_name="m", block_start=0, extra_key_ranges=[(2, 4, ("img",))]
    )
    assert h_r6 != h_r4
    # 5. Multi-range spanning bs=8192 block: both ranges MUST participate in hash!
    h_both = compute_block_hash(
        None,
        toks,
        model_name="m",
        block_size=8192,
        block_start=0,
        extra_key_ranges=[(0, 2, ("imgA",)), (2, 4, ("imgB",))],
    )
    h_only_b = compute_block_hash(
        None,
        toks,
        model_name="m",
        block_size=8192,
        block_start=0,
        extra_key_ranges=[(2, 4, ("imgB",))],
    )
    assert h_both != h_only_b
    overlaps = resolve_block_extra_key_ranges(
        0, 8192, extra_key_ranges=[(0, 100, ("a",)), (5000, 6000, ("b",))]
    )
    assert len(overlaps) == 2
    assert overlaps[0] == (0, 100, 0, 100, ("a",))
    assert overlaps[1] == (5000, 6000, 5000, 6000, ("b",))
    # 6. cache_salt isolation
    assert compute_block_hash(
        None, toks, model_name="m", cache_salt="tenant-a"
    ) != compute_block_hash(None, toks, model_name="m", cache_salt="tenant-b")
    # 7. full vs tail domain separation
    assert compute_block_hash(
        None, toks, model_name="m", block_size=8192, is_tail=False
    ) != compute_block_hash(
        None, toks, model_name="m", block_size=8192, is_tail=True
    )
    # 8. All 5 RT2-D5-09 canonical header fields differentiate hashes!
    base_h = compute_block_hash(None, toks, model_name="m", block_size=8192)
    for field_name in (
        "tokenizer_fp",
        "numerics_rev",
        "payload_layout",
        "quant_cfg",
        "ced_mode",
    ):
        alt_h = compute_block_hash(
            None, toks, model_name="m", block_size=8192, **{field_name: "v2"}
        )
        assert alt_h != base_h, f"{field_name} must participate in canonical hash"


def test_paged_cache_full_blocks_preserves_extra_key_ranges() -> None:
    mgr = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        enable_caching=True,
        model_name="v41",
        initial_blocks=16,
    )
    tokens = TokenSpan.from_sequence([10, 11, 12, 13, 14, 15, 16, 17])
    blocks_a = [mgr.allocate_block(), mgr.allocate_block()]
    blocks_b = [mgr.allocate_block(), mgr.allocate_block()]
    assert all(b is not None for b in blocks_a + blocks_b)

    mgr.cache_full_blocks(
        blocks_a, tokens, 0, 2, extra_key_ranges=[(0, 2, ("imgA",)), (2, 4, ("imgB",))]
    )
    mgr.cache_full_blocks(
        blocks_b, tokens, 0, 2, extra_key_ranges=[(2, 4, ("imgB",))]
    )
    assert blocks_a[0].block_hash != blocks_b[0].block_hash
    assert blocks_a[1].block_hash != blocks_b[1].block_hash


# ----------------------------------------------------------------------------
# 3. TokenSpan v2 Integration in prefix_cache.py & Scheduler._common_prefix_len
# ----------------------------------------------------------------------------


def test_prefix_cache_accepts_tokenspan_and_preserves_extra_key_ranges() -> None:
    mgr = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        enable_caching=True,
        model_name="v41-test",
        initial_blocks=16,
    )
    pc = BlockAwarePrefixCache(model=None, paged_cache_manager=mgr)
    span = TokenSpan.from_sequence([1, 2, 3, 4, 5, 6, 7, 8])
    blk = CacheBlock(block_id=0, token_count=4)
    pc.paged_cache.allocated_blocks[0] = blk
    pc._update_prefix_index(
        span,
        [0],
        extra_key_ranges=[(0, 2, ("img0",)), (2, 4, ("img1",))],
    )
    hit = pc._find_best_prefix_match(
        span, extra_key_ranges=[(0, 2, ("img0",)), (2, 4, ("img1",))]
    )
    miss = pc._find_best_prefix_match(span, extra_key_ranges=[(2, 4, ("img1",))])
    assert hit is not None and hit[0] == 4
    assert miss is None

    # Verify prefix_cache.fetch() / store() accept TokenSpan (lines 5817, 5840)
    with patch.object(pc, "fetch_cache", return_value=(object(), [])) as mock_fetch:
        val, ok = pc.fetch(("req-1", span))
        assert ok is True and val is not None
        mock_fetch.assert_called_once()
    with patch.object(pc, "store_cache", return_value=object()) as mock_store:
        assert pc.store(("req-1", span), []) is True
        mock_store.assert_called_once()

    # Verify Scheduler._common_prefix_len fast path with TokenSpan
    a = TokenSpan.from_sequence(list(range(2000)) + [999])
    b = TokenSpan.from_sequence(list(range(2000)) + [888])
    assert Scheduler._common_prefix_len(a, b) == 2000
    assert Scheduler._common_prefix_len(list(range(10)), b) == 10


# ----------------------------------------------------------------------------
# 4. Zero-Starvation Pressure Guard (BOTH _consume_pressure_clear sites)
# ----------------------------------------------------------------------------


def test_scheduler_clear_cache_nonblocking_rearms_when_lock_held() -> None:
    fake = SimpleNamespace(
        _prefill_transient_tracker=None,
        _stream=None,
        _prefill_chunk_pool="pool",
        _pending_pressure_clear=True,
    )
    locked = threading.Event()
    release = threading.Event()

    def _holder() -> None:
        with metal_sync._mx_buffer_access_lock:
            locked.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=_holder)
    t.start()
    try:
        assert locked.wait(timeout=1.0)
        cleared = Scheduler._clear_cache(fake, blocking=False)
        assert cleared is False
        assert fake._prefill_chunk_pool == "pool"
    finally:
        release.set()
        t.join(timeout=2.0)

    # Confirm BOTH _consume_pressure_clear sites in scheduler.py execute with
    # blocking=False and re-arm _pending_pressure_clear when lock is held.
    sched_src = (REPO_ROOT / "omlx/scheduler.py").read_text(encoding="utf-8")
    tree = ast.parse(sched_src)
    site_nodes: list[ast.stmt] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.Assign)):
            seg = ast.get_source_segment(sched_src, node) or ""
            if "_consume_pressure_clear()" in seg and (
                isinstance(node, ast.If) or "pressure_clear_requested =" in seg
            ):
                site_nodes.append(node)
    # Match the two distinct site patterns: chunk-boundary `if` & step-boundary `if`
    chunk_if = next(
        n for n in site_nodes
        if isinstance(n, ast.If) and "self._consume_pressure_clear()" in (ast.get_source_segment(sched_src, n) or "")
    )
    # Collect step-boundary sequence: pressure_clear_requested assignment + both ifs
    step_body: list[ast.stmt] = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for idx, stmt in enumerate(body):
            if not isinstance(stmt, ast.Assign):
                continue
            seg = ast.get_source_segment(sched_src, stmt) or ""
            if "pressure_clear_requested = self._consume_pressure_clear()" in seg:
                step_body = body[idx : idx + 3]
                break
        if step_body:
            break
    assert len(step_body) == 3

    chunk_code = compile(ast.Module(body=[chunk_if], type_ignores=[]), "scheduler_chunk", "exec")
    step_code = compile(ast.Module(body=step_body, type_ignores=[]), "scheduler_step", "exec")

    for label, code_obj in (("chunk_boundary", chunk_code), ("step_boundary", step_code)):
        sched = SimpleNamespace(
            _pending_pressure_clear=True,
            _prefill_transient_tracker=None,
            _stream=None,
            _prefill_chunk_pool="pool",
            _consume_pressure_clear=lambda: Scheduler._consume_pressure_clear(sched),
            _current_usage_bytes=lambda: 0,
        )
        ns = {
            "self": sched,
            "Scheduler": Scheduler,
            "should_clear": False,
        }
        held = threading.Event()
        rel = threading.Event()

        def _hold_lock() -> None:
            with metal_sync._mx_buffer_access_lock:
                held.set()
                rel.wait(timeout=2.0)

        t2 = threading.Thread(target=_hold_lock)
        t2.start()
        try:
            assert held.wait(timeout=1.0)
            exec(code_obj, ns)
            assert sched._pending_pressure_clear is True, f"{label} must re-arm when lock held"
            assert sched._prefill_chunk_pool == "pool"
        finally:
            rel.set()
            t2.join(timeout=2.0)

        # Once lock is released, running the exact same site clears & retires flag
        ns["should_clear"] = False
        exec(code_obj, ns)
        assert sched._pending_pressure_clear is False, f"{label} must clear when lock free"


# ----------------------------------------------------------------------------
# 5. PagedSSDCacheIndex: GIL-atomic get, 1.0 s deadband touch, remove_if_same
# ----------------------------------------------------------------------------


def test_paged_ssd_cache_index_atomic_get_deadband_touch_and_remove_if_same(
    tmp_path: Path,
) -> None:
    idx = PagedSSDCacheIndex(max_size_bytes=1024 * 1024)
    now = time.time()
    h1, h2 = b"\x01" * 32, b"\x02" * 32
    m1 = PagedSSDBlockMetadata(
        block_hash=h1,
        file_path=tmp_path / "1.st",
        file_size=100,
        token_count=4,
        created_at=now - 5.0,
        last_access=now - 5.0,
        num_layers=1,
    )
    m2 = PagedSSDBlockMetadata(
        block_hash=h2,
        file_path=tmp_path / "2.st",
        file_size=100,
        token_count=4,
        created_at=now - 2.0,
        last_access=now - 2.0,
        num_layers=1,
    )
    idx.add(m1)
    idx.add(m2)

    # GIL-atomic lock-free get & contains
    assert idx.get(h1) is m1
    assert idx.contains(h2) is True

    # Touch m1 (older than 1.0 s deadband) -> queued in pending touches & drained on LRU read
    idx.touch(h1)
    assert len(idx._pending_touches) == 1
    t_first = m1.last_access
    # Immediate second touch within 1.0 s deadband is coalesced (skipped!)
    idx.touch(h1)
    assert m1.last_access == t_first
    assert len(idx._pending_touches) == 1

    # get_lru_entries drains pending touches so h2 is now LRU, not h1!
    lru = idx.get_lru_entries(2)
    assert [e.block_hash for e in lru] == [h2, h1]
    assert len(idx._pending_touches) == 0

    # Alternating reads across 2+ hot blocks within 1.0 s MUST honor per-hash deadband
    # and NOT flood _pending_touches!
    h3 = b"\x03" * 32
    m3 = PagedSSDBlockMetadata(
        block_hash=h3,
        file_path=tmp_path / "3.st",
        file_size=100,
        token_count=4,
        created_at=now - 10.0,
        last_access=now - 10.0,
        num_layers=1,
    )
    idx.add(m3)
    for _ in range(20):
        idx.touch(h1)
        idx.touch(h2)
        idx.touch(h3)
    # Only h2 and h3 were older than the 1.0 s deadband (h1 was just touched above)!
    assert len(idx._pending_touches) == 2
    assert {entry[0] for entry in idx._pending_touches} == {h2, h3}

    # remove_if_same ignores stale metadata snapshot
    stale = PagedSSDBlockMetadata(
        block_hash=h1,
        file_path=tmp_path / "old.st",
        file_size=100,
        token_count=4,
        created_at=now - 10.0,
        last_access=now - 10.0,
        num_layers=1,
    )
    assert idx.remove_if_same(h1, stale) is None
    assert idx.contains(h1) is True
    assert idx.remove_if_same(h1, m1) is m1
    assert idx.contains(h1) is False

    # Verify FileNotFoundError handler & canonical dual-lock in paged_ssd_cache.py
    src = (REPO_ROOT / "omlx/cache/paged_ssd_cache.py").read_text(encoding="utf-8")
    assert "except FileNotFoundError:" in src
    assert "with self._directory_index._lock, self._gdn_sidecar_index._lock:" in src


# ----------------------------------------------------------------------------
# 6. BoundarySnapshotSSDStore: Gen-Scoped Tombstone Reaper & Dead-PID Sweep
# ----------------------------------------------------------------------------


def test_boundary_snapshot_tombstone_reaper_and_dead_pid_sweep(tmp_path: Path) -> None:
    snap_root = tmp_path / "_boundary_snapshots"
    dead_dir = snap_root / "9999999-deadbeef"
    dead_dir.mkdir(parents=True)
    (dead_dir / "stale.txt").write_text("orphan", encoding="utf-8")
    trash_dir = snap_root / ".trash.startup123"
    trash_dir.mkdir(parents=True)
    (trash_dir / "old.txt").write_text("trash", encoding="utf-8")

    store = BoundarySnapshotSSDStore(base_dir=tmp_path)
    try:
        # Dead-PID session dir & leftover .trash.* swept on startup
        assert not dead_dir.exists()
        assert not trash_dir.exists()

        # Generation 1 dir + pending write
        gen1 = store._get_or_create_gen("req-reuse")
        dir1 = store._request_dir("req-reuse", gen_uuid=gen1)
        dir1.mkdir(parents=True, exist_ok=True)
        (dir1 / "16.safetensors").write_bytes(b"gen1")
        with store._pending_cond:
            store._pending_writes[("req-reuse", 16)] = {
                "tensors_raw": {},
                "metadata": {},
                "raw_size": 0,
                "gen_uuid": gen1,
                "reservation_released": True,
            }

        # Synchronous tombstone rename moves dir1 away immediately & cancels ONLY gen1
        store.cleanup_request("req-reuse")
        assert not dir1.exists()
        assert store._is_cancelled("req-reuse", gen1) is True

        # Requeue same request_id gets a fresh isolated gen2!
        gen2 = store._get_or_create_gen("req-reuse")
        assert gen2 != gen1
        assert store._is_cancelled("req-reuse", gen2) is False

        # Wait for async reaper to drain tombstones
        store._drain_reaper(timeout_s=2.0)
        leftovers = [p for p in store._snapshot_dir.iterdir() if p.name.startswith(".trash.")]
        assert leftovers == []

        # Early-return symlink refusal in _write_inline decrements cancelled count cleanly
        bad_path = Path("/tmp/not-inside-snapshot-root/16.safetensors")
        ok = store._write_inline(
            ("req-reuse", 16),
            {"tensors_raw": {}, "metadata": {}, "gen_uuid": gen1},
            bad_path,
        )
        assert ok is False
        assert store._is_cancelled("req-reuse", gen1) is False

        # Legacy request (gen_uuid is None, legacy_count > 0) MUST keep its
        # _cancelled_requests counter so the in-flight writer observes cancellation!
        legacy_rid = "req-legacy-cancel"
        with store._pending_cond:
            store._pending_writes[(legacy_rid, 32)] = {
                "tensors_raw": {},
                "metadata": {},
                "raw_size": 0,
                "reservation_released": True,
            }
        store.cleanup_request(legacy_rid)
        with store._cancelled_lock:
            assert store._cancelled_requests.get(legacy_rid) == 1
        # A subsequent cleanup with legacy_count == 0 clears the stale entry cleanly
        store.cleanup_request(legacy_rid)
        with store._cancelled_lock:
            assert legacy_rid not in store._cancelled_requests
    finally:
        store.shutdown()


# ----------------------------------------------------------------------------
# 7. HOST_VM_INFO64_REV6_COUNT=104 (416 B) Watchdog & Conservation Laws
# ----------------------------------------------------------------------------


def test_vm_statistics64_rev6_layout_conservation_and_compressor_watchdog() -> None:
    assert psutil_compat.HOST_VM_INFO64_REV6_COUNT == 104
    assert psutil_compat.HOST_VM_INFO64_REV6_BYTES == 416
    assert ctypes.sizeof(psutil_compat.VmStatistics64Rev6) == 416
    assert psutil_compat.VmStatistics64Rev6.secluded_count.offset == 304
    assert psutil_compat.VmStatistics64Rev6.active_internal_count.offset == 312
    assert psutil_compat.VmStatistics64Rev6.inactive_internal_count.offset == 320
    assert psutil_compat.VmStatistics64Rev6.active_external_count.offset == 328
    assert psutil_compat.VmStatistics64Rev6.inactive_external_count.offset == 336
    assert psutil_compat.VmStatistics64Rev6.purgeable_pageable_count.offset == 344
    assert psutil_compat.VmStatistics64Rev6.purgeable_wired_count.offset == 352
    assert psutil_compat.VmStatistics64Rev6.max_mem_count.offset == 392

    vm = psutil_compat.VmStatistics64Rev6()
    ps = 16384
    vm.free_count = 1000
    vm.speculative_count = 200
    vm.active_internal_count = 300
    vm.inactive_internal_count = 100
    vm.internal_page_count = 400
    vm.active_external_count = 500
    vm.inactive_external_count = 250
    vm.external_page_count = 950  # 500 + 250 + 200
    vm.secluded_count = 50
    vm.purgeable_pageable_count = 80
    vm.purgeable_wired_count = 20
    vm.compressor_page_count = (15 * (1 << 30)) // ps

    decoded = psutil_compat.decode_vm_statistics64_rev6(bytes(vm), page_size=ps)
    ok, int_err, ext_err = psutil_compat.verify_rev6_conservation_pages(
        internal_pages=decoded["internal"] // ps,
        active_internal_pages=decoded["active_internal"] // ps,
        inactive_internal_pages=decoded["inactive_internal"] // ps,
        external_pages=decoded["external"] // ps,
        active_external_pages=decoded["active_external"] // ps,
        inactive_external_pages=decoded["inactive_external"] // ps,
        speculative_pages=decoded["speculative"] // ps,
    )
    assert ok is True and int_err == 0 and ext_err == 0

    avail = psutil_compat.compute_available_bytes_rev6(decoded)
    expected_avail = ((1000 - 200) + (950 - 50) + 80) * ps
    assert avail == expected_avail
    assert decoded["secluded"] == 50 * ps
    assert decoded["purgeable_wired"] == 20 * ps
    assert decoded["purgeable_pageable"] == 80 * ps
    # Verify purgeable_wired is strictly EXCLUDED and secluded is subtracted!
    assert avail == expected_avail != expected_avail + 20 * ps
    assert avail != expected_avail + 50 * ps

    # Both comp_delta <= 2.0 GiB AND comp_abs <= 16.0 GiB enforced
    res_ok = psutil_compat.check_compressor_watchdog(decoded, 14 * (1 << 30))
    assert res_ok["ok"] is True
    assert res_ok["purgeable_pageable_bytes"] == 80 * ps
    assert res_ok["purgeable_wired_bytes"] == 20 * ps

    res_delta_fail = psutil_compat.check_compressor_watchdog(decoded, 12 * (1 << 30))
    assert res_delta_fail["ok"] is False and res_delta_fail["delta_ok"] is False

    decoded_high = dict(decoded, compressed=17 * (1 << 30))
    res_abs_fail = psutil_compat.check_compressor_watchdog(decoded_high, 16 * (1 << 30))
    assert res_abs_fail["ok"] is False and res_abs_fail["abs_ok"] is False

    # ProcessMemoryEnforcer exposes the wired watchdog method
    enforcer = object.__new__(ProcessMemoryEnforcer)
    enforcer._compressor_baseline_bytes = 14 * (1 << 30)
    assert enforcer.check_compressor_watchdog(decoded)["ok"] is True
    assert enforcer.check_compressor_watchdog(decoded_high)["ok"] is False

    if sys.platform == "darwin":
        live = psutil_compat.get_macos_vm_stats()
        assert live is not None
        assert live["count_words"] >= 104
        live_ps = live["page_size"]
        ok_live, i_err, e_err = psutil_compat.verify_rev6_conservation_pages(
            internal_pages=live["internal"] // live_ps,
            active_internal_pages=live["active_internal"] // live_ps,
            inactive_internal_pages=live["inactive_internal"] // live_ps,
            external_pages=live["external"] // live_ps,
            active_external_pages=live["active_external"] // live_ps,
            inactive_external_pages=live["inactive_external"] // live_ps,
            speculative_pages=live["speculative"] // live_ps,
        )
        assert ok_live is True and i_err == 0 and e_err == 0


# ----------------------------------------------------------------------------
# 8. Static Contract Assertions (Scatter Kernel, ABI, CC_SHA256)
# ----------------------------------------------------------------------------


def test_static_contracts_scatter_kernel_abi_and_cc_sha256() -> None:
    abi = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"
    ).read_text(encoding="utf-8")
    assert "kUp4SsdScatterMaxSlabs       = 8u;" in abi
    assert "kUp4SsdRingBytes             = (256ULL << 20);" in abi
    assert "sizeof(V41SsdScatterRecord) == 16" in abi
    assert "sizeof(V41SsdRingScatterArgs) == 192" in abi

    metal = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
    ).read_text(encoding="utf-8")
    assert "kernel void v41_ssd_ring_scatter_pages(" in metal
    assert "if (slab_id >= kUp4SsdScatterMaxSlabs) return;" in metal
    assert "device const uint4*" in metal and "device uint4*" in metal

    exec_mm = (
        REPO_ROOT
        / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "CC_SHA256_Init(&ctx);" in exec_mm
    assert "ssd_format6_read_nocache_4t" in exec_mm
    assert "ssd_ring_read_nocache_4t" in exec_mm
    assert "F_NOCACHE" in exec_mm and "F_RDAHEAD" in exec_mm
    assert "dispatch_ssd_ring_scatter" in exec_mm
    assert "if (ev_val == 0ULL)" in exec_mm
    assert "ensure_ssd_ring_locked" in exec_mm
    assert "release_ssd_ring_locked" in exec_mm
    assert "buf_ssd_ring" in exec_mm and "rs_ssd_ring_slot28" in exec_mm
    assert "tmp_rs" not in exec_mm[exec_mm.index("dispatch_ssd_ring_scatter(") :]
    # Round 2 guards: ssd_ring_buffer_bytes null check strictly before lock_guard,
    # and ensure_ssd_ring_locked drains queue4 strictly before release_external_set_slot.
    srb_body = exec_mm[exec_mm.index("IntegratedForwardEngine::ssd_ring_buffer_bytes()") :]
    assert srb_body.index("if (!impl_) return 0ULL;") < srb_body.index(
        "std::lock_guard<std::mutex> lk(impl_->forward_mu);"
    )
    esr_body = exec_mm[exec_mm.index("IntegratedForwardEngine::Impl::ensure_ssd_ring_locked(") :]
    esr_grow = esr_body[esr_body.index("needed_recs > ssd_ring_recs_cap_bytes") :]
    assert esr_grow.index("runtime->wait_for_queue4_idle(5000ULL, &drain_err)") < esr_grow.index(
        "runtime->arena().release_external_set_slot(rs_ssd_ring_slot28, rs_ssd_ring_bytes);"
    )
    for hdr_field in (
        "tokenizer_fp",
        "numerics_rev",
        "payload_layout",
        "quant_cfg",
        "ced_mode",
    ):
        assert hdr_field in exec_mm

    ext_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"
    ).read_text(encoding="utf-8")
    assert "compute_block_hash_v6_cc_sha256" in ext_mm
    assert "ssd_format6_read_nocache_4t" in ext_mm
    assert "ssd_format6_write_nocache_4t" in ext_mm
    assert "dispatch_ssd_ring_scatter" in ext_mm
    assert "ssd_ring_read_nocache_4t" in ext_mm
    assert "PyObject_GetBuffer" in ext_mm
    assert "nb::gil_scoped_release release;" in ext_mm

    fwd_mm = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm"
    ).read_text(encoding="utf-8")
    assert "// 17u (131,072 pg/slab;" in fwd_mm
    assert "// 18u (" not in fwd_mm

    # Confirm zero pytest.skip calls in this test module
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "skip":
            raise AssertionError("pytest.skip is forbidden in UP4-P7 test suite")
