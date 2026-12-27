# SPDX-License-Identifier: MIT
"""NP-11 Pure-Python Stdlib Unit Test Suite (Linux `proof-fleet` safe, zero third-party deps).

Registered in `ci/cpu_unit_tests.json` and executes under `pytest -q -x -m "not gpu" --noconftest`
with ZERO imports of `numpy`, `mlx`, `mlx_vlm`, `mlx_lm`, or `transformers` (direct or transitive).

Covers pure-stdlib contracts of locked v3 Pillar NP-11 (RT1-D1-22..28):
  1. Hardened `M5PACKV3` atomic 7-step versioned manifest (streaming, atomic `COMMITTED.tmp -> COMMITTED`,
     strict `int`/`type` checks including codec bool-vs-int rejection, required SHAs, traversal/overlap guards).
  2. `formal/audit_real_code.py` R2 & R11 checks (including synthetic `tmp_path` fixtures),
     `residency_arena.mm` ordering, static 3-caller `sysctl` checks, and C++/ObjC++ symbol contracts.

Tests importing `numpy`/`mlx`/`transformers` or macOS `.so`/82-shard checkpoint live in
`tests/test_np11_native_mac_cpu.py` (`pytestmark = pytest.mark.gpu`, zero skipped tests).
"""

from __future__ import annotations

import ctypes
import errno
import importlib
import importlib.util
import io
import json
import os
import struct
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from omlx.patches.deepseek_v41 import m5pack_manifest as mp

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_np11_m5pack_v3_atomic_streaming_and_hardened_validation(tmp_path: Path) -> None:
    assert mp.crc32c_bytes(b"123456789") == 0xE3069283

    # Live 468.83 GB free gate blocks all 4 codecs
    live_free_vfs = SimpleNamespace(f_frsize=4096, f_bsize=4096, f_bavail=468_831_780_864 // 4096)
    for codec_name, sz in mp.M5PACK_EXACT_CODEC_SIZES_BYTES.items():
        ok, info = mp.check_m5pack_disk_gate(
            tmp_path,
            sz,
            allow_co_resident_internal=True,
            statvfs_fn=lambda _p: live_free_vfs,
            is_external_fn=lambda _p: False,
        )
        assert ok is False, f"Expected live 468.83 GB free to block {codec_name}"
        assert info["deficit_bytes"] > 50_000_000_000

    # External SSD gate & bad args
    big_vfs = SimpleNamespace(f_frsize=4096, f_bsize=4096, f_bavail=(200 * (1 << 30)) // 4096)
    ok_int, info_int = mp.check_m5pack_disk_gate(
        tmp_path,
        1024 * 1024,
        allow_co_resident_internal=False,
        statvfs_fn=lambda _p: big_vfs,
        is_external_fn=lambda _p: False,
    )
    assert ok_int is False and "external SSD" in info_int["reason"]
    assert mp.check_m5pack_disk_gate(tmp_path, -5)[0] is False
    bad_bool: bool = True
    assert mp.check_m5pack_disk_gate(tmp_path, bad_bool)[0] is False
    with pytest.raises(ValueError, match="non-negative int"):
        mp._align_up(-1)
    with pytest.raises(OSError):
        mp._fsync_dir(tmp_path / "missing_dir_for_fsync")
    assert mp.is_external_ssd_path(Path("/Volumes/nonexistent_ext_vol/pack")) is False
    # Positive external SSD volume detection when mounted device differs from "/"
    fake_ext_root = Path("/Volumes/ExtSSD/pack")
    with (
        patch.object(Path, "resolve", return_value=fake_ext_root),
        patch.object(Path, "exists", return_value=True),
        patch.object(
            os,
            "stat",
            side_effect=lambda p: SimpleNamespace(st_dev=1 if str(p) == "/" else 42),
        ),
    ):
        assert mp.is_external_ssd_path(fake_ext_root) is True

    # Build source checkpoint fixture
    src_dir = tmp_path / "src_ckpt"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"dim": 5120}\n', encoding="utf-8")
    (src_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}\n', encoding="utf-8")
    shard0 = src_dir / "model-00001-of-00082.safetensors"
    shard0.write_bytes(b"\x11\x22\x33\x44" * 1024)

    sec_file = tmp_path / "sec_from_path.bin"
    sec_file.write_bytes(b"C" * 19000)

    shard0_fp = mp.compute_shard_fingerprint(shard0)
    src_meta: dict[str, object] = {
        "model_id": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
        "shard_count": 1,
        "source_index_sha256": mp.compute_file_sha256(src_dir / "model.safetensors.index.json"),
        "source_config_sha256": mp.compute_file_sha256(src_dir / "config.json"),
        "shards": [shard0_fp],
    }
    codecs = {
        "moe_codec_id": "36b1_m2_o1_4b2_m2_o1",
        "engram_codec_id": "ecf4_meta3_4s_trimmed",
        "engram_scale_lo": 119,
        "engram_scale_hi": 120,
    }
    sections = [
        {"section_id": "moe_bytes", "payload": b"A" * 20000, "residency_set_hint": 0},
        {"section_id": "engram_path", "payload": sec_file, "residency_set_hint": 13},
        {"section_id": "engram_bio", "payload": io.BytesIO(b"B" * 33333), "residency_set_hint": 14},
        {
            "section_id": "engram_iter",
            "payload": iter([b"D" * 1000, b"E" * 2000]),
            "byte_length": 3000,
            "residency_set_hint": 15,
        },
    ]

    pack_dir = tmp_path / "ext_pack"
    manifest = mp.write_m5pack_v3_atomic(
        pack_dir,
        sections,
        src_meta,
        codecs,
        statvfs_fn=lambda _p: big_vfs,
        is_external_fn=lambda _p: True,
    )
    assert manifest["magic"] == "M5PACKV3"
    assert (pack_dir / "COMMITTED").read_text(encoding="utf-8").strip() == "COMMITTED"
    assert not (pack_dir / "COMMITTED.tmp").exists()
    assert all(s["file_offset"] % 16384 == 0 for s in manifest["sections"])
    assert all(s["padded_length"] % 16384 == 0 for s in manifest["sections"])

    # Reject existing directory or dangling symlink target
    with pytest.raises(FileExistsError):
        mp.write_m5pack_v3_atomic(
            pack_dir, sections[:1], src_meta, codecs, statvfs_fn=lambda _p: big_vfs, is_external_fn=lambda _p: True
        )
    dangling = tmp_path / "dangling_pack"
    dangling.symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(FileExistsError):
        mp.write_m5pack_v3_atomic(
            dangling, sections[:1], src_meta, codecs, statvfs_fn=lambda _p: big_vfs, is_external_fn=lambda _p: True
        )

    # Full fail-closed validation passes
    ok, reason, parsed = mp.validate_m5pack_v3(
        pack_dir, expected_source_dir=src_dir, expected_codecs=codecs, verify_sections=True
    )
    assert ok is True, reason
    assert parsed is not None

    # Codec mismatch, CRC corruption, missing COMMITTED
    assert mp.validate_m5pack_v3(pack_dir, expected_codecs={**codecs, "engram_scale_hi": 121})[0] is False
    # Reject bool-vs-int codec equality (e.g. True vs 1)
    bool_pack = tmp_path / "bool_codec_pack"
    mp.write_m5pack_v3_atomic(
        bool_pack,
        sections[:1],
        src_meta,
        {**codecs, "ver": 1},
        statvfs_fn=lambda _p: big_vfs,
        is_external_fn=lambda _p: True,
    )
    assert mp.validate_m5pack_v3(bool_pack, expected_codecs={**codecs, "ver": True})[0] is False
    data_file = pack_dir / "data.m5pack"
    orig_data = data_file.read_bytes()
    bad_data = bytearray(orig_data)
    bad_data[100] ^= 0xFF
    data_file.write_bytes(bytes(bad_data))
    ok_d, reason_d, _ = mp.validate_m5pack_v3(pack_dir, verify_sections=True)
    assert ok_d is False and "crc32c" in reason_d
    data_file.write_bytes(orig_data)

    (pack_dir / "COMMITTED").unlink()
    assert mp.validate_m5pack_v3(pack_dir)[0] is False

    # Hardening validation matrix (missing SHAs, shard traversal/dups, strict ints, overlaps, dup section_ids)
    assert mp.validate_m5pack_v3(tmp_path / "missing_pack_dir")[0] is False
    pdir = tmp_path / "bad_pack"
    pdir.mkdir()
    (pdir / "COMMITTED").write_text("WRONG\n", encoding="utf-8")
    assert mp.validate_m5pack_v3(pdir)[0] is False
    (pdir / "COMMITTED").write_text("COMMITTED\n", encoding="utf-8")
    assert mp.validate_m5pack_v3(pdir)[0] is False
    (pdir / "data.m5pack").write_bytes(b"\x00" * 32768)
    (pdir / "manifest.json").write_text("{bad", encoding="utf-8")
    assert mp.validate_m5pack_v3(pdir)[0] is False
    (pdir / "manifest.json").write_text("[]", encoding="utf-8")
    assert mp.validate_m5pack_v3(pdir)[0] is False

    base_m: dict[str, object] = {
        "magic": mp.M5PACK_MAGIC,
        "format_version": mp.M5PACK_FORMAT_VERSION,
        "abi_version": mp.M5PACK_ABI_VERSION,
        "page_align_bytes": mp.M5PACK_PAGE_ALIGN_BYTES,
        "codecs": {},
        "source_checkpoint": dict(src_meta),
        "sections": [
            {"section_id": "s0", "file_offset": 0, "byte_length": 16, "padded_length": 16384},
            {"section_id": "s1", "file_offset": 16384, "byte_length": 16, "padded_length": 16384},
        ],
    }
    bad_patches: tuple[dict[str, object], ...] = (
        {"magic": "BAD"},
        {"format_version": True},  # bool rejected!
        {"format_version": 99},
        {"abi_version": "bad"},
        {"page_align_bytes": 16384.0},  # float rejected!
        {"sections": []},
        {"sections": [{"section_id": "s0", "file_offset": 0, "byte_length": 16, "padded_length": 16384},
                      {"section_id": "s0", "file_offset": 16384, "byte_length": 16, "padded_length": 16384}]},  # dup id
        {"sections": [{"section_id": "s0", "file_offset": 0, "byte_length": 16, "padded_length": 32768},
                      {"section_id": "s1", "file_offset": 16384, "byte_length": 16, "padded_length": 16384}]},  # overlap
        {"sections": [{"section_id": "s0", "file_offset": 123, "byte_length": 16, "padded_length": 16384}]},
        {"sections": [{"section_id": "s0", "file_offset": 0, "byte_length": True, "padded_length": 16384}]},
        {"source_checkpoint": {**src_meta, "source_index_sha256": ""}},  # required SHA
        {"source_checkpoint": {**src_meta, "source_config_sha256": ""}},  # required SHA
        {"source_checkpoint": {**src_meta, "shards": []}},  # empty shards
        {"source_checkpoint": {**src_meta, "shard_count": 2}},  # count mismatch
        {"source_checkpoint": {**src_meta, "shards": [dict(shard0_fp), dict(shard0_fp)], "shard_count": 2}},  # dup shard
        {"source_checkpoint": {**src_meta, "shards": [{**shard0_fp, "filename": "../escape.safetensors"}]}},  # traversal
    )
    for patch_d in bad_patches:
        (pdir / "manifest.json").write_text(json.dumps({**base_m, **patch_d}), encoding="utf-8")
        assert mp.validate_m5pack_v3(pdir, expected_source_dir=src_dir)[0] is False, f"Failed to reject {patch_d}"

    # Verify duplicate section_id rejected by writer and streaming byte_length mismatch rejected
    with pytest.raises(ValueError, match="duplicate section_id"):
        mp.write_m5pack_v3_atomic(
            tmp_path / "dup_sec",
            [
                {"section_id": "dup", "payload": b"A", "residency_set_hint": 0},
                {"section_id": "dup", "payload": b"B", "residency_set_hint": 0},
            ],
            src_meta,
            codecs,
            statvfs_fn=lambda _p: big_vfs,
            is_external_fn=lambda _p: True,
        )
    with pytest.raises(ValueError, match="streamed"):
        mp.write_m5pack_v3_atomic(
            tmp_path / "mismatch_sec",
            [{"section_id": "m", "payload": iter([b"AB"]), "byte_length": 5, "residency_set_hint": 0}],
            src_meta,
            codecs,
            statvfs_fn=lambda _p: big_vfs,
            is_external_fn=lambda _p: True,
        )


# ============================================================================
# 3. Targeted OS/UBC Hygiene (RT1-D1-27 & RT1-D1-28)
# ============================================================================


def test_np11_formal_audit_residency_order_and_native_symbol_contracts(tmp_path: Path) -> None:
    audit_mod = importlib.import_module("formal.audit_real_code")
    assert audit_mod.check_r2_pack_threads_cap(REPO_ROOT) == []
    assert audit_mod.check_r11_aligned_16k_direct_pread(REPO_ROOT) == []

    # Exercise R11 tail_dst + sp.read_len_roundup exemption, unaligned failure, and P7 streaming check
    rdir = tmp_path / "omlx/native/deepseek_v41_metal41/runtime"
    cdir = tmp_path / "omlx/native/deepseek_v41_metal41/codecs"
    rdir.mkdir(parents=True)
    cdir.mkdir(parents=True)
    (rdir / "ok_tail.mm").write_text(
        "auto n = sp.read_len_roundup;\n::pread(fd, tail_dst, sp.read_len_roundup, off);\n",
        encoding="utf-8",
    )
    assert audit_mod.check_r11_aligned_16k_direct_pread(tmp_path) == []
    (rdir / "bad_pread.mm").write_text(
        "::pread(fd, raw_buf, raw_len, off);\n",
        encoding="utf-8",
    )
    (cdir / "head_embed_engram_dispatch.mm").write_text(
        "bool upload_streaming_slab_from_disk(int fd)\n{\n    return fd >= 0;\n}\n",
        encoding="utf-8",
    )
    r11_findings = audit_mod.check_r11_aligned_16k_direct_pread(tmp_path)
    assert len(r11_findings) == 2
    assert all(f.rule == "R11_ALIGNED_16K_DIRECT_PREAD" for f in r11_findings)
    assert any("upload_streaming_slab_from_disk" in f.message for f in r11_findings)
    assert any("bad_pread.mm" in f.path for f in r11_findings)

    # Real R2 thread-cap violation (> 32u) inside ecf4_engram_pack.cpp (not a missing-file error)
    (cdir / "ecf4_engram_pack.cpp").write_text(
        "uint32_t eff = std::min(36u, std::thread::hardware_concurrency());\n",
        encoding="utf-8",
    )
    r2_findings = audit_mod.check_r2_pack_threads_cap(tmp_path)
    assert len(r2_findings) == 2
    assert all(f.rule == "R2_PACK_THREADS_WATCHDOG_CAP" for f in r2_findings)
    assert any(
        "head_embed_engram_dispatch.mm" in f.path and "Missing explicit eff_pack_threads <= 32u" in f.message
        for f in r2_findings
    )
    assert any(
        "ecf4_engram_pack.cpp" in f.path and "36 (> 32)" in f.message
        for f in r2_findings
    )

    # Verify residency_arena.mm consistent addResidencySet -> requestResidency ordering
    ra_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm").read_text(
        encoding="utf-8"
    )
    idx_add = ra_src.index("[impl_->queue4 addResidencySet:rs];")
    idx_req = ra_src.index("[rs requestResidency];", idx_add)
    assert idx_req > idx_add and (idx_req - idx_add) < 120

    # Verify 100% of touched C++/ObjC++ public symbols are wired in production sources
    ecf4_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/codecs/ecf4_engram_pack.cpp").read_text(encoding="utf-8")
    p7_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm").read_text(encoding="utf-8")
    ml_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm").read_text(encoding="utf-8")
    for sym in (
        "build_optimal_engram_huff_table",
        "global_ecf4_pack_pool",
        "ecf4_pack_pool_spawn_count",
        "ecf4_pack_pool_dispatch_count",
        "pack_ecf4_direct_to_slab_neon_u64",
        "pack_ecf_engram_rows",
        "unpack_ecf_engram_row_bf16",
    ):
        assert sym in ecf4_src, f"Missing symbol {sym} in ecf4_engram_pack.cpp"
    for sym in (
        "alloc_engram_nocopy_buf",
        "upload_from_host_chunked",
        "prepare_streaming_from_disk",
    ):
        assert sym in p7_src, f"Missing symbol {sym} in head_embed_engram_dispatch.mm"
    for sym in (
        "global_io_pool_8t",
        "ensure_aligned_stripe_buf",
        "io_pool_spawn_count",
        "io_pool_dispatch_count",
        "check_m5pack_disk_headroom",
        "crc32c_arm64",
        "pread_nocache_8t_eof_safe",
        "load_safetensors_nocache_to_handle",
        "load_safetensors_nocache_anon_nocopy",
    ):
        assert sym in ml_src, f"Missing symbol {sym} in mmap_arena_loader.mm"
    assert "reserve_external_set_slot" in ra_src
    assert "QOS_CLASS_USER_INITIATED" in ecf4_src
    # Static source checks (zero third-party imports) across sysctl, loading, and vision cache wiring
    for rel, must_contain, must_omit in (
        ("omlx/process_memory_enforcer.py", "libc.sysctlbyname", "/usr/sbin/sysctl"),
        ("omlx/admin/routes.py", "get_effective_metal_cap_bytes", "/usr/sbin/sysctl"),
        ("omlx/admin/model_recommender.py", "get_iogpu_wired_limit_bytes", "/usr/sbin/sysctl"),
        ("omlx/cache/vision_feature_cache.py", "_read_safetensors_metadata_only(", ""),
        ("omlx/cache/vision_feature_cache.py", "_load_safetensors_with_nocache_gate(", ""),
        ("omlx/patches/deepseek_v41/loading.py", "model.language_model.mtp = None", ""),
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert must_contain in txt, f"Missing {must_contain!r} in {rel}"
        if must_omit:
            assert must_omit not in txt, f"Forbidden {must_omit!r} in {rel}"


def _make_stub_module(name: str, **attrs: object) -> ModuleType:
    mod = ModuleType(name)
    for k, v in attrs.items():
        mod.__dict__[k] = v
    return mod


def _load_isolated_module(
    monkeypatch: pytest.MonkeyPatch,
    rel_path: str,
    pkg_name: str,
    stubs: dict[str, ModuleType],
) -> Any:
    for mod_name, mod_obj in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    path = REPO_ROOT / rel_path
    mod_name = f"{pkg_name}._np11_iso_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_np11_vlm_batchgen_promptpriming_native_mtp_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise has_native_mtp, _has_native_m41_mtp, _model_has_mtp_module, _host_has_native_mtp, _host_eligible."""
    # 1. omlx/models/vlm.py
    class _FakeModule:
        pass

    mlx_nn = _make_stub_module("mlx.nn", Module=_FakeModule)
    mlx_mod = _make_stub_module("mlx", core=_make_stub_module("mlx.core", array=object), nn=mlx_nn)
    vlm_stubs = {
        "mlx": mlx_mod,
        "mlx.core": mlx_mod.core,
        "mlx.nn": mlx_nn,
        "numpy": _make_stub_module("numpy"),
        "mlx_vlm": _make_stub_module("mlx_vlm"),
        "mlx_vlm.models": _make_stub_module("mlx_vlm.models"),
        "mlx_vlm.models.cache": _make_stub_module("mlx_vlm.models.cache", RotatingKVCache=object),
        "omlx.model_settings": _make_stub_module(
            "omlx.model_settings",
            QWEN4_EXP_MODEL_TYPES=frozenset(),
            is_qwen4_exp_model_type=lambda _t: False,
            MAX_LIGHTNING_MTP_DRAFT_TOKENS=16,
        ),
    }
    vlm_mod = _load_isolated_module(monkeypatch, "omlx/models/vlm.py", "omlx.models", vlm_stubs)

    def _adapter(lm: Any) -> Any:
        obj: Any = object.__new__(vlm_mod.VLMModelAdapter)
        obj._language_model = lm
        return obj

    assert _adapter(None).has_native_mtp is False
    assert _adapter(SimpleNamespace()).has_native_mtp is False
    assert _adapter(
        SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: False))
    ).has_native_mtp is False
    assert _adapter(
        SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True))
    ).has_native_mtp is True
    assert _adapter(
        SimpleNamespace(
            _native_metal41_engine=SimpleNamespace(has_loaded_weights=True, dspark_has_native_mtp=lambda: True)
        )
    ).has_native_mtp is True
    assert _adapter(
        SimpleNamespace(
            _native_metal41_engine=SimpleNamespace(has_loaded_weights=False, dspark_has_native_mtp=lambda: True)
        )
    ).has_native_mtp is False
    assert _adapter(SimpleNamespace(get_mtp_module=lambda: "m")).mtp == "m"
    assert _adapter(SimpleNamespace(mtp="m2")).mtp == "m2"

    # 2. omlx/patches/mlx_lm_mtp/batch_generator.py
    bg_stubs = {
        "omlx.model_settings": vlm_stubs["omlx.model_settings"],
        "omlx.prefill_progress": _make_stub_module("omlx.prefill_progress", get_prefill_tracker=lambda: None),
        "omlx.utils.sampling": _make_stub_module("omlx.utils.sampling", fused_topk_logprobs=None),
        "omlx.patches.mlx_lm_mtp.cache_rollback": _make_stub_module("omlx.patches.mlx_lm_mtp.cache_rollback"),
        "omlx.patches.mlx_lm_mtp.context_copy": _make_stub_module("omlx.patches.mlx_lm_mtp.context_copy"),
        "omlx.patches.mlx_lm_mtp.prompt_priming": _make_stub_module(
            "omlx.patches.mlx_lm_mtp.prompt_priming", HEAD_HIDDEN_POST_NORM=True
        ),
    }
    bg_mod = _load_isolated_module(
        monkeypatch, "omlx/patches/mlx_lm_mtp/batch_generator.py", "omlx.patches.mlx_lm_mtp", bg_stubs
    )
    assert bg_mod._has_native_m41_mtp(SimpleNamespace(language_model=None)) is False
    assert bg_mod._has_native_m41_mtp(
        SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True))
    ) is True
    assert bg_mod._has_native_m41_mtp(
        SimpleNamespace(
            language_model=SimpleNamespace(
                _native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: False),
                _native_metal41_engine=SimpleNamespace(has_loaded_weights=True, dspark_has_native_mtp=lambda: True),
            )
        )
    ) is True
    assert bg_mod._model_has_mtp_module(SimpleNamespace(mtp="mlx_mtp")) is True
    assert bg_mod._model_has_mtp_module(
        SimpleNamespace(
            language_model=SimpleNamespace(
                mtp=None,
                _native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True),
            )
        )
    ) is True
    monkeypatch.setattr(bg_mod, "_cluster_mtp", lambda _m: SimpleNamespace(is_leader=False))
    assert bg_mod._model_has_mtp_module(SimpleNamespace(mtp=None)) is True
    monkeypatch.setattr(bg_mod, "_cluster_mtp", lambda _m: None)
    assert bg_mod._model_has_mtp_module(SimpleNamespace(mtp=None)) is False

    # 3. omlx/patches/mlx_lm_mtp/prompt_priming.py
    pp_stubs = {
        "omlx.prefill": _make_stub_module("omlx.prefill"),
        "omlx.prefill.packed": _make_stub_module(
            "omlx.prefill.packed", PackedBatch=object, packed_batch_of=lambda _x: None
        ),
    }
    pp_mod = _load_isolated_module(
        monkeypatch, "omlx/patches/mlx_lm_mtp/prompt_priming.py", "omlx.patches.mlx_lm_mtp", pp_stubs
    )
    assert pp_mod._host_has_native_mtp(SimpleNamespace()) is False
    assert pp_mod._host_has_native_mtp(
        SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True))
    ) is True
    assert pp_mod._host_has_native_mtp(
        SimpleNamespace(
            _native_m41_loaded=lambda: None,
            _native_metal41_engine=SimpleNamespace(has_loaded_weights=True, dspark_has_native_mtp=lambda: True),
        )
    ) is True
    assert pp_mod._host_eligible(
        SimpleNamespace(
            _omlx_mtp_decode_enabled=True,
            _omlx_mtp_chain=True,
            mtp=None,
            _native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True),
            _omlx_drafter=None,
        )
    ) is True
    assert pp_mod._host_eligible(
        SimpleNamespace(
            _omlx_mtp_decode_enabled=True,
            _omlx_mtp_chain=True,
            get_mtp_module=lambda: None,
            _omlx_drafter=None,
        )
    ) is False


def test_np11_dfly2_dspark_mtp_loading_fail_closed_stdlib(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise DFly2Model.from_pretrained nocache gate, dspark/mtp fail-closed guards, and loading.py."""
    class _FakeModule:
        def load_weights(self, _items: object, strict: bool = True) -> None:
            self._loaded_strict = strict

        def parameters(self) -> dict[str, object]:
            return {}

        def eval(self) -> None:
            pass

    mlx_core = _make_stub_module("mlx.core", eval=lambda _x: None, cpu="cpu", default_device=lambda: "gpu")
    mlx_nn = _make_stub_module("mlx.nn", Module=_FakeModule)
    mlx_mod = _make_stub_module("mlx", core=mlx_core, nn=mlx_nn)
    mlx_utils = _make_stub_module("mlx.utils", tree_flatten=lambda _x: [])
    pkg = "omlx.patches.deepseek_v41"

    base_stubs: dict[str, ModuleType] = {
        "mlx": mlx_mod,
        "mlx.core": mlx_core,
        "mlx.nn": mlx_nn,
        "mlx.utils": mlx_utils,
        "numpy": _make_stub_module("numpy"),
        f"{pkg}.decode_fused": _make_stub_module(f"{pkg}.decode_fused"),
        f"{pkg}.decode_moe": _make_stub_module(f"{pkg}.decode_moe"),
        f"{pkg}.growth": _make_stub_module(f"{pkg}.growth"),
        f"{pkg}.head": _make_stub_module(
            f"{pkg}.head",
            project_logits=None,
            project_logits_coarse_q4=None,
            project_logits_coarse_q8=None,
        ),
        f"{pkg}.quantization": _make_stub_module(
            f"{pkg}.quantization",
            unpack_activation=None,
            QuantizedProjection=object,
            quantize_activation=None,
        ),
        f"{pkg}.language": _make_stub_module(
            f"{pkg}.language",
            Attention=object,
            Block=object,
            RMSNorm=object,
            hc_mixes=None,
            hc_post=None,
            hc_pre=None,
            rope=None,
        ),
        "omlx.patches.mlx_lm_mtp.deepseek_v4_dspark": _make_stub_module(
            "omlx.patches.mlx_lm_mtp.deepseek_v4_dspark", DSparkContextCache=object
        ),
    }

    # 1. omlx/patches/deepseek_v41/dspark.py fail-closed guards when model.mtp is None
    dspark_mod = _load_isolated_module(monkeypatch, "omlx/patches/deepseek_v41/dspark.py", pkg, base_stubs)
    no_mtp_model = SimpleNamespace(
        _config=SimpleNamespace(preserve_mtp=True, dspark_block_size=4),
        mtp=None,
    )
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*forward_spec"):
        dspark_mod.forward_spec(no_mtp_model, None, None, [])
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*proposal_forward"):
        dspark_mod.proposal_forward(no_mtp_model, None, [])
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*proposal_hidden"):
        dspark_mod.proposal_hidden(no_mtp_model, None, [])
    adapter = dspark_mod.DSparkDrafterAdapter(no_mtp_model)
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*append_context"):
        adapter.append_context(object(), [])
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*propose"):
        adapter.propose(object(), object(), [], batch_size=1)

    # Exercise False branches of every dspark.py `if not getattr(..., "mtp", None)` guard
    class _StopAfterGuardError(RuntimeError):
        pass

    def _stop(*_a: object, **_kw: object) -> object:
        raise _StopAfterGuardError("passed_guard")

    fake_stage = SimpleNamespace(main_norm=lambda x: x, main_proj=lambda x: x)
    with_mtp_model = SimpleNamespace(
        _config=SimpleNamespace(preserve_mtp=True, dspark_block_size=4),
        mtp=[fake_stage],
        _native_metal41_engine=SimpleNamespace(has_loaded_weights=True),
        dspark_logits=lambda h: ("logits", h),
    )
    with pytest.raises(ValueError, match="DSpark stage cache offsets differ"):
        dspark_mod.forward_spec(with_mtp_model, None, None, [])
    with monkeypatch.context() as mp:
        mp.setattr(dspark_mod, "proposal_hidden", lambda *_a, **_kw: "hid")
        assert dspark_mod.proposal_forward(with_mtp_model, None, []) == (("logits", "hid"), "hid")
    with pytest.raises(_StopAfterGuardError):
        dspark_mod.proposal_hidden(with_mtp_model, SimpleNamespace(shape=(1, 1), reshape=_stop), [])
    adapter_ok = dspark_mod.DSparkDrafterAdapter(with_mtp_model)
    adapter_ok.append_context("h", [])
    with monkeypatch.context() as mp:
        mp.setattr(dspark_mod, "proposal_hidden", _stop)
        with pytest.raises(_StopAfterGuardError):
            adapter_ok.propose(object(), None, [], batch_size=1)

    # 2. omlx/patches/deepseek_v41/dfly2.py from_pretrained routes through _load_safetensors_with_nocache_gate
    seen_sfs: list[tuple[Path, bool]] = []

    def _fake_gate(sf: Path, return_metadata: bool = False) -> dict[str, object]:
        seen_sfs.append((sf, return_metadata))
        return {"w": 1}

    dfly_stubs = dict(base_stubs)
    dfly_stubs[f"{pkg}.dspark"] = dspark_mod
    dfly_stubs["omlx.cache"] = _make_stub_module("omlx.cache")
    dfly_stubs["omlx.cache.paged_ssd_cache"] = _make_stub_module(
        "omlx.cache.paged_ssd_cache", _load_safetensors_with_nocache_gate=_fake_gate
    )
    dfly_mod = _load_isolated_module(monkeypatch, "omlx/patches/deepseek_v41/dfly2.py", pkg, dfly_stubs)
    dfly_dir = tmp_path / "dfly2"
    dfly_dir.mkdir()
    (dfly_dir / "config.json").write_text("{}", encoding="utf-8")
    sf_path = dfly_dir / "model.safetensors"
    sf_path.write_bytes(b"")
    monkeypatch.setattr(
        dfly_mod.DFly2Config, "from_json", classmethod(lambda _cls, _raw, _tc: SimpleNamespace())
    )
    monkeypatch.setattr(dfly_mod.DFly2Model, "__init__", lambda _self, _tc, _dc, _qm: None)
    dfly_mod.DFly2Model.from_pretrained(str(dfly_dir), SimpleNamespace())
    assert seen_sfs == [(sf_path, False)]

    # 3. omlx/patches/deepseek_v41/mtp.py fail-closed guards when self.mtp is None
    mtp_stubs = dict(base_stubs)
    mtp_stubs[f"{pkg}.dspark"] = dspark_mod
    mtp_mod = _load_isolated_module(monkeypatch, "omlx/patches/deepseek_v41/mtp.py", pkg, mtp_stubs)
    m_obj: Any = object.__new__(mtp_mod.DSparkMixin)
    m_obj.mtp = None
    m_obj._native_m41_loaded = lambda: None
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_append_context"):
        m_obj.dspark_append_context(None, [])
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_hidden_rows"):
        m_obj.dspark_hidden_rows([], [], [])
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_logits requires"):
        m_obj.dspark_logits(None)
    m_obj._native_m41_loaded = lambda: SimpleNamespace(project_lm_head=lambda _x: None)
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_logits cannot"):
        m_obj.dspark_logits(None)
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_markov"):
        m_obj.dspark_markov(None)
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_confidence"):
        m_obj.dspark_confidence(None, None)
    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED.*dspark_confidence_split"):
        m_obj.dspark_confidence_split(None)

    # Exercise False branches of every mtp.py `if not getattr(self, "mtp", None)` guard
    class _StopMtpError(RuntimeError):
        pass

    def _stop_mtp(*_a: object, **_kw: object) -> object:
        raise _StopMtpError("passed_mtp_guard")

    m_obj.mtp = [
        SimpleNamespace(
            main_norm=lambda x: x,
            main_proj=_stop_mtp,
            norm=lambda x: x,
            markov_head=lambda _t, return_bf16=False: ("mk", return_bf16),
            confidence_head=None,
        )
    ]
    m_obj._native_m41_loaded = lambda: None
    with pytest.raises(_StopMtpError):
        m_obj.dspark_append_context(None, [])
    with monkeypatch.context() as mp:
        mp.setattr(mtp_mod.mx, "concatenate", _stop_mtp, raising=False)
        with pytest.raises(_StopMtpError):
            m_obj.dspark_hidden_rows([SimpleNamespace(shape=(1, 1))], [], [])
    m_obj._native_m41_loaded = lambda: SimpleNamespace(project_lm_head=lambda x: ("nat_l", x))
    assert m_obj.dspark_logits("hid") == ("nat_l", "hid")
    m_obj._native_m41_loaded = lambda: None
    m_obj.head = SimpleNamespace(weight=None)
    with monkeypatch.context() as mp:
        mp.setattr(dspark_mod, "fast_dspark_enabled", lambda: False, raising=False)
        mp.setattr(mtp_mod, "project_logits", lambda _x, _w: "cpu_l")
        assert m_obj.dspark_logits("hid") == "cpu_l"
    assert m_obj.dspark_markov("tok", return_bf16=True) == ("mk", True)
    assert m_obj.dspark_confidence(None, None) is None
    assert m_obj.dspark_confidence_split(None) is None

    # 4. omlx/patches/deepseek_v41/loading.py native_metal41_only skip-MLX-MTP & fail-closed
    closed_calls: list[int] = []
    native_mtp_flag = {"ok": False}

    class _FakeEngine:
        def __init__(self, engram_posture: str = "disk_stream") -> None:
            self.engram_posture = engram_posture

        def configure_lossless_ced(self, **_kw: object) -> None:
            pass

        def load_checkpoint_option_a(self, *_a: object, **_kw: object) -> dict[str, object]:
            return {
                "layers_loaded": 2,
                "c4_layers": 2,
                "b2_layers": 0,
                "mtp_tensors_skipped": 0,
                "arena_active_sets": 1,
                "total_resident_bytes": 1 << 20,
                "elapsed_ms": 1.0,
            }

        def dspark_has_native_mtp(self) -> bool:
            return native_mtp_flag["ok"]

        def attach_to_model(self, _m: object) -> None:
            pass

        def get_native_drafter(self) -> str:
            return "native_drafter"

        def close(self) -> None:
            closed_calls.append(1)

    class _FakeLM:
        def __init__(self) -> None:
            self.mtp: object = "should_be_cleared"
            self.layers: list[object] = []
            self.norm: object = None
            self.head: object = None
            self._configured: tuple[bool, int] | None = None
            self._native_dspark_drafter: object = None

        def configure_mtp(self, en: bool, depth: int) -> None:
            self._configured = (en, depth)

    class _FakeModel:
        def __init__(self, cfg: Any) -> None:
            assert cfg.preserve_mtp is False
            self.config = cfg
            self.language_model = _FakeLM()

        def eval(self) -> None:
            pass

    class _FakeCfg:
        def __init__(self) -> None:
            self.preserve_mtp = True
            self.vision_enabled = False
            self.vision_n_layers = 0
            self.n_layers = 2
            self.n_mtp_layers = 3
            self.engram_layer_ids: list[int] = []
            self.lossless_ced_prefill = False
            self.dim = 5120
            self.n_heads = 64
            self.head_dim = 512
            self.ced_prefill = False
            self.a8_prefill = False

        @classmethod
        def from_dict(cls, _raw: dict[str, object]) -> _FakeCfg:
            return cls()

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "omlx_deepseek_v41": {"version": 2}}),
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    load_stubs = dict(base_stubs)
    load_stubs.update(
        {
            "mlx_lm": _make_stub_module("mlx_lm"),
            "mlx_lm.generate": _make_stub_module("mlx_lm.generate", wired_limit=lambda *_a, **_kw: None),
            "transformers": _make_stub_module(
                "transformers",
                PreTrainedTokenizerFast=SimpleNamespace(from_pretrained=lambda _p: SimpleNamespace()),
            ),
            "omlx.custom_kernels": _make_stub_module("omlx.custom_kernels"),
            "omlx.custom_kernels.quant_matmul": _make_stub_module("omlx.custom_kernels.quant_matmul", fast=SimpleNamespace()),
            "omlx.oqh": _make_stub_module("omlx.oqh", format=SimpleNamespace()),
            "omlx.oqh.modules": _make_stub_module("omlx.oqh.modules", from_tensors=None),
            "omlx.patches.mlx_lm_mtp": _make_stub_module(
                "omlx.patches.mlx_lm_mtp", get_mtp_depth=lambda: 3, is_mtp_active=lambda: True
            ),
            f"{pkg}.a8": _make_stub_module(f"{pkg}.a8", MIN_TOKENS_FLOOR=1, tag_dense_a8=None),
            f"{pkg}.config": _make_stub_module(f"{pkg}.config", ModelConfig=_FakeCfg),
            f"{pkg}.convert": _make_stub_module(
                f"{pkg}.convert", iter_source_weights=None, mxfp8_2d_scale_shape=None, source_engram_tables=None
            ),
            f"{pkg}.dspark": _make_stub_module(f"{pkg}.dspark", make_stages=None),
            f"{pkg}.engram": _make_stub_module(f"{pkg}.engram", engram_ram_promote_enabled=lambda: False),
            f"{pkg}.model": _make_stub_module(f"{pkg}.model", Model=_FakeModel),
            f"{pkg}.processing": _make_stub_module(
                f"{pkg}.processing", Processor=lambda tok, cfg: SimpleNamespace(tok=tok, cfg=cfg)
            ),
            f"{pkg}.storage": _make_stub_module(
                f"{pkg}.storage",
                DiskEngramEmbedding=object,
                EngramPrefetch=object,
                TensorFile=object,
                decode_array=None,
                load_safetensors_nocache=None,
            ),
            f"{pkg}.tool_parser": _make_stub_module(
                f"{pkg}.tool_parser",
                parse_tool_call=None,
                tool_call_end="",
                tool_call_start="",
            ),
            f"{pkg}.metal41_engine": _make_stub_module(
                f"{pkg}.metal41_engine",
                DeepSeekV41Metal41Engine=_FakeEngine,
                find_extension_binary=lambda: "/fake/_v41_metal41_ext.so",
            ),
        }
    )
    loading_mod = _load_isolated_module(monkeypatch, "omlx/patches/deepseek_v41/loading.py", pkg, load_stubs)

    with pytest.raises(RuntimeError, match="NP-11 FAIL-CLOSED"):
        loading_mod.load(ckpt_dir, native_metal41_only=True, preserve_mtp=True, engram_ssd_offload=True)
    assert closed_calls == [1]

    native_mtp_flag["ok"] = True
    mdl, _proc = loading_mod.load(
        ckpt_dir, native_metal41_only=True, preserve_mtp=True, engram_ssd_offload=True
    )
    assert mdl.language_model.mtp is None
    assert mdl.language_model._native_dspark_drafter == "native_drafter"
    assert mdl.language_model._configured == (True, 3)
    assert mdl._metal41_load_result["mtp_mlx_skipped_native_only"] is True


def test_np11_process_memory_enforcer_sysctlbyname_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise _sysctlbyname_int and get_iogpu_wired_limit_bytes without subprocess forks."""
    mlx_mod = _make_stub_module("mlx", core=_make_stub_module("mlx.core"))
    pme_stubs = {
        "mlx": mlx_mod,
        "mlx.core": mlx_mod.core,
        "omlx.settings": _make_stub_module("omlx.settings"),
        "omlx.engine": _make_stub_module("omlx.engine"),
        "omlx.engine.base": _make_stub_module("omlx.engine.base", BaseNonStreamingEngine=object),
        "omlx.utils": _make_stub_module("omlx.utils"),
        "omlx.utils.psutil_compat": _make_stub_module("omlx.utils.psutil_compat"),
        "omlx.utils.image": _make_stub_module("omlx.utils.image", clear_image_decode_cache=None),
        "omlx.utils.metal_sync": _make_stub_module("omlx.utils.metal_sync", unreleased_graphics_bytes=lambda: 0),
        "omlx.utils.proc_memory": _make_stub_module(
            "omlx.utils.proc_memory",
            get_graphics_footprint=lambda: 0,
            get_graphics_footprint_compressed=lambda: 0,
            get_phys_footprint=lambda: 0,
            release_free_malloc_memory=lambda: None,
        ),
    }
    pme_mod = _load_isolated_module(monkeypatch, "omlx/process_memory_enforcer.py", "omlx", pme_stubs)

    # Non-darwin returns None -> 0
    monkeypatch.setattr(pme_mod.sys, "platform", "linux")
    assert pme_mod._sysctlbyname_int("iogpu.wired_limit_mb") is None
    assert pme_mod.get_iogpu_wired_limit_bytes() == 0

    # Mock darwin libc.sysctlbyname across 8-byte, 4-byte, bad-size, nonzero-rc, and OSError
    monkeypatch.setattr(pme_mod.sys, "platform", "darwin")
    behavior: dict[str, Any] = {"rc": 0, "payload": struct.pack("<q", 4096)}

    class _FakeSysctlFn:
        argtypes: object = None
        restype: object = None

        def __call__(self, _name: Any, buf: Any, sz_ptr: Any, _newp: Any, _newlen: Any) -> int:
            if behavior.get("raise"):
                raise OSError("boom")
            payload: bytes = behavior["payload"]
            ctypes.memmove(buf, payload, len(payload))
            sz_ptr._obj.value = len(payload)
            return int(behavior["rc"])

    fake_libc = SimpleNamespace(sysctlbyname=_FakeSysctlFn())
    monkeypatch.setattr(pme_mod.ctypes, "CDLL", lambda _p: fake_libc)

    assert pme_mod.get_iogpu_wired_limit_bytes() == 4096 * 1024**2
    behavior["payload"] = struct.pack("<i", 2048)
    assert pme_mod.get_iogpu_wired_limit_bytes() == 2048 * 1024**2
    behavior["payload"] = struct.pack("<q", 0)
    assert pme_mod.get_iogpu_wired_limit_bytes() == 0
    behavior["payload"] = struct.pack("<q", -1)
    assert pme_mod.get_iogpu_wired_limit_bytes() == 0
    behavior["payload"] = b"\x01\x02"
    assert pme_mod._sysctlbyname_int("iogpu.wired_limit_mb") is None
    behavior["payload"] = struct.pack("<q", 4096)
    behavior["rc"] = -1
    assert pme_mod._sysctlbyname_int("iogpu.wired_limit_mb") is None
    behavior["rc"] = 0
    behavior["raise"] = True
    assert pme_mod._sysctlbyname_int("iogpu.wired_limit_mb") is None


def _build_safetensors_bytes(
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_str, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        chunks.append(payload)
        offset += len(payload)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


class _FakeTensor:
    def __init__(self, raw: bytes, dtype: str, shape: list[int] | None = None) -> None:
        self.raw = bytes(raw)
        self.dtype = dtype
        self.shape = shape if shape is not None else [len(self.raw)]

    def view(self, target_dtype: str) -> _FakeTensor:
        return _FakeTensor(self.raw, target_dtype, list(self.shape))

    def reshape(self, shape: list[int]) -> _FakeTensor:
        return _FakeTensor(self.raw, self.dtype, list(shape))


def test_np11_paged_ssd_boundary_and_vision_nocache_gate_stdlib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pure-stdlib Gate 1b coverage for NP-11 safetensors F_NOCACHE gate across all 3 cache modules."""
    item_sizes = {
        "float16": 2,
        "float32": 4,
        "uint16": 2,
        "uint8": 1,
        "int8": 1,
        "int16": 2,
        "int32": 4,
        "int64": 8,
        "uint32": 4,
        "uint64": 8,
        "bool_": 1,
    }
    np_stub = _make_stub_module(
        "numpy",
        float16="float16",
        float32="float32",
        uint16="uint16",
        uint8="uint8",
        int8="int8",
        int16="int16",
        int32="int32",
        int64="int64",
        uint32="uint32",
        uint64="uint64",
        bool_="bool_",
        dtype=lambda dt: SimpleNamespace(itemsize=item_sizes[dt]),
        frombuffer=lambda raw, dtype: _FakeTensor(bytes(raw), dtype),
    )

    eval_calls: list[int] = []
    mx_load_calls: list[tuple[str, bool]] = []

    def _fake_mx_load(p: str, return_metadata: bool = False) -> object:
        mx_load_calls.append((p, return_metadata))
        if return_metadata:
            return {"fallback": "ok"}, {"k": "v"}
        return {"fallback": "ok"}

    class _MxArray:
        def __new__(cls, obj: Any) -> Any:
            return obj

    mx_core = _make_stub_module(
        "mlx.core",
        float16="float16",
        float32="float32",
        bfloat16="bfloat16",
        int8="int8",
        int16="int16",
        int32="int32",
        int64="int64",
        uint8="uint8",
        uint16="uint16",
        uint32="uint32",
        uint64="uint64",
        bool_="bool_",
        array=_MxArray,
        eval=lambda *vals: eval_calls.append(len(vals)),
        load=_fake_mx_load,
    )
    mlx_mod = _make_stub_module("mlx", core=mx_core)
    mlx_utils = _make_stub_module("mlx.utils", tree_flatten=lambda x: x, tree_unflatten=lambda x: x)

    cache_stubs = {
        "numpy": np_stub,
        "mlx": mlx_mod,
        "mlx.core": mx_core,
        "mlx.utils": mlx_utils,
        "omlx": _make_stub_module("omlx"),
        "omlx.utils": _make_stub_module("omlx.utils"),
        "omlx.utils.formatting": _make_stub_module("omlx.utils.formatting", format_bytes=str),
        "omlx.utils.fatal": _make_stub_module("omlx.utils.fatal", fatal_exit=lambda msg: (_ for _ in ()).throw(SystemExit(msg))),
        "omlx.cache": _make_stub_module("omlx.cache"),
        "omlx.cache.interface": _make_stub_module("omlx.cache.interface", CacheManager=object),
        "omlx.cache.pooling_delta": _make_stub_module(
            "omlx.cache.pooling_delta",
            POOLING_CACHE_DELTA_CLASS="pooling_delta",
            POOLING_CACHE_DELTA_FORMAT_VERSION="1",
            compact_pooling_cache_snapshot=lambda x: x,
        ),
        "omlx.cache.stats": _make_stub_module("omlx.cache.stats", PagedSSDCacheStats=object),
        "omlx.cache.deepseek_v41_delta": _make_stub_module(
            "omlx.cache.deepseek_v41_delta", compact_snapshot=lambda x: x
        ),
    }

    psc = _load_isolated_module(monkeypatch, "omlx/cache/paged_ssd_cache.py", "omlx.cache", cache_stubs)
    assert psc.CACHE_NOCACHE_MIN_BYTES == 2 * 1024 * 1024
    assert psc._should_use_nocache_for_file(psc.CACHE_NOCACHE_MIN_BYTES - 1) is False
    assert psc._should_use_nocache_for_file(psc.CACHE_NOCACHE_MIN_BYTES) is True
    assert psc._should_use_nocache_for_file(psc.CACHE_NOCACHE_MIN_BYTES + 1) is True

    # Header-only reader & validation edge cases
    sf_small = tmp_path / "small.safetensors"
    bf16_raw = b"\x00\x3f\x80\xbf"
    fp8_raw = b"\x11\x22\x33\x44"
    e8m0_raw = b"\x7f\x80"
    f32_raw = struct.pack("<2f", 1.5, -2.5)
    sf_small.write_bytes(
        _build_safetensors_bytes(
            {
                "bf16": ("BF16", [2], bf16_raw),
                "fp8": ("F8_E4M3", [4], fp8_raw),
                "scale": ("F8_E8M0", [2], e8m0_raw),
                "f32": ("F32", [2], f32_raw),
            },
            metadata={"image_hash": "abc", "model_name": "m1", "num_tensors": "1", "grid_thw": "[1,2,3]"},
        )
    )
    hdr = psc._read_safetensors_header_only(sf_small)
    assert set(hdr.keys()) == {"__metadata__", "bf16", "fp8", "scale", "f32"}
    assert psc._read_safetensors_metadata_only(sf_small)["image_hash"] == "abc"

    sf_nometa = tmp_path / "nometa.safetensors"
    sf_nometa.write_bytes(_build_safetensors_bytes({"x": ("U8", [2], b"\x01\x02")}))
    assert psc._read_safetensors_metadata_only(sf_nometa) == {}

    sf_trunc = tmp_path / "trunc.safetensors"
    sf_trunc.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated safetensors header length"):
        psc._read_safetensors_header_only(sf_trunc)
    sf_badlen = tmp_path / "badlen.safetensors"
    sf_badlen.write_bytes(struct.pack("<Q", 0) + b"{}")
    with pytest.raises(ValueError, match="Invalid safetensors header length"):
        psc._read_safetensors_header_only(sf_badlen)
    sf_nonobj = tmp_path / "nonobj.safetensors"
    sf_nonobj.write_bytes(struct.pack("<Q", 2) + b"[]")
    with pytest.raises(ValueError, match="not a JSON object"):
        psc._read_safetensors_header_only(sf_nonobj)

    # Test _load_safetensors_with_nocache_gate on < 2 MiB (zero F_NOCACHE calls)
    fcntl_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(psc.fcntl, "F_NOCACHE", 48, raising=False)
    monkeypatch.setattr(psc.fcntl, "F_RDAHEAD", 45, raising=False)
    monkeypatch.setattr(psc.fcntl, "fcntl", lambda _fd, cmd, arg=0: fcntl_calls.append((cmd, arg)))
    arrs_s, meta_s = psc._load_safetensors_with_nocache_gate(sf_small, return_metadata=True)
    assert fcntl_calls == []
    assert arrs_s["bf16"].dtype == "bfloat16" and arrs_s["bf16"].raw == bf16_raw
    assert arrs_s["fp8"].dtype == "uint8" and arrs_s["fp8"].raw == fp8_raw
    assert arrs_s["scale"].dtype == "uint8" and arrs_s["scale"].raw == e8m0_raw
    assert arrs_s["f32"].raw == f32_raw
    assert meta_s["model_name"] == "m1"

    # Test >= nocache_min_bytes aligned bulk + partial tail via fake libc.pread (handles EINTR)
    sf_bulk = tmp_path / "bulk.safetensors"
    bulk_payload = bytes(range(256)) * 160  # 40960 bytes (bulk_end=32768, tail=8192)
    sf_bulk.write_bytes(_build_safetensors_bytes({"t": ("U8", [len(bulk_payload)], bulk_payload)}))
    real_pread = os.pread
    pread_mode = {"mode": "normal", "eintr_once": True}

    class _FakePreadFn:
        argtypes: object = None
        restype: object = None

        def __call__(self, fd: int, buf_ptr: Any, count: int, offset: int) -> int:
            mode = pread_mode["mode"]
            if mode == "eintr_once" and pread_mode["eintr_once"]:
                pread_mode["eintr_once"] = False
                ctypes.set_errno(errno.EINTR)
                return -1
            if mode == "eio":
                ctypes.set_errno(errno.EIO)
                return -1
            if mode == "eof":
                return 0
            if mode == "unaligned_bulk" and offset == 0:
                chunk = real_pread(fd, min(count, 1000), offset)
                ctypes.memmove(buf_ptr, chunk, len(chunk))
                return len(chunk)
            if mode == "eof_tail" and offset >= 32768:
                return 0
            if mode == "eintr_tail" and offset >= 32768 and pread_mode["eintr_once"]:
                pread_mode["eintr_once"] = False
                ctypes.set_errno(errno.EINTR)
                return -1
            if mode == "eio_tail" and offset >= 32768:
                ctypes.set_errno(errno.EIO)
                return -1
            chunk = real_pread(fd, count, offset)
            ctypes.memmove(buf_ptr, chunk, len(chunk))
            return len(chunk)

    monkeypatch.setattr(psc.ctypes, "CDLL", lambda *_a, **_kw: SimpleNamespace(pread=_FakePreadFn()))
    eval_calls.clear()
    fcntl_calls.clear()
    pread_mode["mode"] = "eintr_once"
    arrs_b = psc._load_safetensors_with_nocache_gate(sf_bulk, return_metadata=False, nocache_min_bytes=128)
    assert fcntl_calls == [(48, 1), (45, 0)]
    assert arrs_b["t"].raw == bulk_payload
    assert eval_calls == [1]

    # Linux path: F_NOCACHE & F_RDAHEAD absent
    monkeypatch.setattr(psc.fcntl, "F_NOCACHE", None, raising=False)
    monkeypatch.setattr(psc.fcntl, "F_RDAHEAD", None, raising=False)
    fcntl_calls.clear()
    pread_mode["mode"] = "normal"
    arrs_lin = psc._load_safetensors_with_nocache_gate(sf_bulk, return_metadata=False, nocache_min_bytes=128)
    assert fcntl_calls == []
    assert arrs_lin["t"].raw == bulk_payload

    # _pread_into_aligned_mmap error branches
    for bad_mode, exc_cls in (
        ("unaligned_bulk", OSError),
        ("eof", ValueError),
        ("eio", OSError),
        ("eof_tail", ValueError),
        ("eio_tail", OSError),
    ):
        pread_mode["mode"] = bad_mode
        with pytest.raises(exc_cls):
            psc._load_safetensors_with_nocache_gate(sf_bulk, nocache_min_bytes=128)
    pread_mode["mode"] = "eintr_tail"
    pread_mode["eintr_once"] = True
    assert psc._load_safetensors_with_nocache_gate(sf_bulk, nocache_min_bytes=128)["t"].raw == bulk_payload

    # Validation error branches + exotic dtype fallback to mx.load
    with pytest.raises(ValueError, match="Truncated safetensors file"):
        psc._load_safetensors_with_nocache_gate(sf_trunc)
    with pytest.raises(ValueError, match="Invalid safetensors header length"):
        psc._load_safetensors_with_nocache_gate(sf_badlen)
    with pytest.raises(ValueError, match="not a JSON object"):
        psc._load_safetensors_with_nocache_gate(sf_nonobj)

    bad_cases = [
        ({"a": "not-a-dict"}, b"", "Malformed tensor entry"),
        ({"a": {"dtype": 1, "shape": [1], "data_offsets": [0, 1]}}, b"\x00", "Malformed dtype"),
        ({"a": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 1]}}, b"\x00", "Malformed shape"),
        ({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0]}}, b"\x00", "Malformed data_offsets"),
        ({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 5]}}, b"\x00", "Out-of-bounds data_offsets"),
        ({"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 1]}}, b"\x00", "Byte size mismatch"),
    ]
    for idx, (hdr_obj, pay, pat) in enumerate(bad_cases):
        p_bad = tmp_path / f"bad_{idx}.safetensors"
        hb = json.dumps(hdr_obj).encode("utf-8")
        p_bad.write_bytes(struct.pack("<Q", len(hb)) + hb + pay)
        with pytest.raises(ValueError, match=pat):
            psc._load_safetensors_with_nocache_gate(p_bad)

    sf_exotic = tmp_path / "exotic.safetensors"
    sf_exotic.write_bytes(_build_safetensors_bytes({"e": ("F64", [1], b"\x00" * 8)}))
    mx_load_calls.clear()
    res_ex, meta_ex = psc._load_safetensors_with_nocache_gate(sf_exotic, return_metadata=True)
    assert res_ex == {"fallback": "ok"} and meta_ex == {"k": "v"}
    assert mx_load_calls == [(str(sf_exotic), True)]

    # Wire real loaded paged_ssd_cache into boundary_snapshot_store & vision_feature_cache
    downstream_stubs = dict(cache_stubs)
    downstream_stubs["omlx.cache.paged_ssd_cache"] = psc
    bss = _load_isolated_module(monkeypatch, "omlx/cache/boundary_snapshot_store.py", "omlx.cache", downstream_stubs)
    snap_root = tmp_path / "snaps"
    snap_root.mkdir()
    store: Any = object.__new__(bss.BoundarySnapshotSSDStore)
    store._snapshot_root = snap_root
    store._pending_lock = threading.Lock()
    store._pending_writes = {}
    snap_file = snap_root / "req1_4.safetensors"
    snap_file.write_bytes(_build_safetensors_bytes({"s": ("U8", [2], b"\xaa\xbb")}, metadata={"m": "1"}))
    store._file_path = lambda _r, _t: snap_file
    store._is_safe_snapshot_path = lambda _p: True
    store._reconstruct_from_safetensors = lambda arrs, meta: [{"arrs": arrs, "meta": meta}]
    eval_calls.clear()
    loaded_load = store.load("req1", 4)
    assert loaded_load is not None and loaded_load[0]["arrs"]["s"].raw == b"\xaa\xbb"
    loaded_file = store.load_file(snap_file)
    assert loaded_file is not None and loaded_file[0]["meta"] == {"m": "1"}
    assert len(eval_calls) == 2

    # Vision feature SSD cache: _load_from_ssd (line 447) and _scan_existing_files (line 511)
    vfc = _load_isolated_module(monkeypatch, "omlx/cache/vision_feature_cache.py", "omlx.cache", downstream_stubs)
    vcache_dir = tmp_path / "vcache"
    sub0 = vcache_dir / "0"
    sub0.mkdir(parents=True)
    vf_path = sub0 / "item0.safetensors"
    vf_path.write_bytes(
        _build_safetensors_bytes(
            {"feature": ("U8", [4], b"\x01\x02\x03\x04")},
            metadata={"image_hash": "ih0", "model_name": "vm0", "num_tensors": "1", "grid_thw": "[1, 2, 3]"},
        )
    )
    vc: Any = object.__new__(vfc.VisionFeatureSSDCache)
    vc._cache_dir = vcache_dir
    vc._ssd_lock = threading.Lock()
    vc._ssd_index = OrderedDict()
    vc._ssd_total_size = 0
    vc._stats = {"errors": 0}
    vc._features_finite = lambda _f: True
    vc._scan_existing_files()
    assert len(vc._ssd_index) == 1
    key0 = next(iter(vc._ssd_index.keys()))
    loaded_feat = vc._load_from_ssd(key0)
    assert loaded_feat is not None and loaded_feat.raw == b"\x01\x02\x03\x04"


def test_np11_cluster_inference_worker_native_m41_mtp_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-stdlib Gate 1b coverage for _host_has_native_m41_mtp & rank-0 _arm_cluster_mtp."""
    stubs = {
        "omlx": _make_stub_module("omlx"),
        "omlx.cache": _make_stub_module("omlx.cache"),
        "omlx.cache.paged_ssd_cache": _make_stub_module(
            "omlx.cache.paged_ssd_cache", numerics_revision_for_model=lambda *_a, **_kw: "rev0"
        ),
        "omlx.cluster": _make_stub_module("omlx.cluster"),
        "omlx.cluster.control_plane": _make_stub_module("omlx.cluster.control_plane", RankControlPlane=object),
        "omlx.cluster.deployment": _make_stub_module(
            "omlx.cluster.deployment",
            decode_worker_contract=None,
            decode_worker_path_map=None,
        ),
        "omlx.cluster.jaccl_lease": _make_stub_module(
            "omlx.cluster.jaccl_lease", acquire_jaccl_communicator_lease=None
        ),
        "omlx.cluster.liveness": _make_stub_module("omlx.cluster.liveness", PeerWatchdog=object),
        "omlx.cluster.memory_guard": _make_stub_module(
            "omlx.cluster.memory_guard",
            admission_budget=None,
            assignment_memory_safety=None,
            check_rank_fits=None,
            guard_rank_load=None,
            watch_rank_load=None,
        ),
        "omlx.cluster.mtp_sync": _make_stub_module(
            "omlx.cluster.mtp_sync", ClusterMtpSync=lambda rank: SimpleNamespace(rank=rank)
        ),
        "omlx.cluster.performance": _make_stub_module("omlx.cluster.performance", ExecutionSettings=object),
        "omlx.cluster.pipeline_compat": _make_stub_module(
            "omlx.cluster.pipeline_compat",
            install_pipeline_compatibility=None,
            pipeline_assignment_is_honored=None,
        ),
        "omlx.cluster.planner": _make_stub_module(
            "omlx.cluster.planner", PipelineAssignment=object, tensor_split_to_dict=None
        ),
        "omlx.cluster.prefill_guard": _make_stub_module("omlx.cluster.prefill_guard", build_guard=None),
        "omlx.cluster.progressive_loading": _make_stub_module(
            "omlx.cluster.progressive_loading", install_progressive_loader=None
        ),
        "omlx.cluster.runtime_optimizations": _make_stub_module(
            "omlx.cluster.runtime_optimizations",
            install_runtime_optimizations=None,
            wait_for_pipeline_peers_on_host=None,
        ),
        "omlx.cluster.telemetry": _make_stub_module("omlx.cluster.telemetry", install_server_telemetry=None),
    }
    iw = _load_isolated_module(monkeypatch, "omlx/cluster/inference_worker.py", "omlx.cluster", stubs)

    assert iw._host_has_native_m41_mtp(SimpleNamespace()) is False
    assert (
        iw._host_has_native_m41_mtp(
            SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True))
        )
        is True
    )
    assert (
        iw._host_has_native_m41_mtp(
            SimpleNamespace(_native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: False))
        )
        is False
    )
    assert iw._host_has_native_m41_mtp(SimpleNamespace(_native_m41_loaded=lambda: None)) is False
    assert (
        iw._host_has_native_m41_mtp(
            SimpleNamespace(
                _native_metal41_engine=SimpleNamespace(
                    has_loaded_weights=True, dspark_has_native_mtp=lambda: True
                )
            )
        )
        is True
    )
    assert (
        iw._host_has_native_m41_mtp(
            SimpleNamespace(
                _native_metal41_engine=SimpleNamespace(
                    has_loaded_weights=False, dspark_has_native_mtp=lambda: True
                )
            )
        )
        is False
    )
    assert (
        iw._host_has_native_m41_mtp(
            SimpleNamespace(
                _native_metal41_engine=SimpleNamespace(
                    has_loaded_weights=True, dspark_has_native_mtp=lambda: False
                )
            )
        )
        is False
    )

    # Verify rank-0 _arm_cluster_mtp arms MTP when host.mtp is None but native M41 MTP is present
    fake_mx = SimpleNamespace(
        cpu="cpu",
        array=lambda v: SimpleNamespace(item=lambda: v),
        distributed=SimpleNamespace(all_sum=lambda arr, group=None, stream=None: arr),
    )
    host = SimpleNamespace(
        _omlx_mtp_decode_enabled=True,
        mtp=None,
        _native_m41_loaded=lambda: SimpleNamespace(dspark_has_native_mtp=lambda: True),
    )
    model = SimpleNamespace(language_model=host)
    sync = iw._arm_cluster_mtp(model, SimpleNamespace(size=lambda: 1), 0, fake_mx)
    assert sync is not None and sync.rank == 0

    # Negative rank-0 case: host.mtp is None and no native M41 MTP -> must NOT arm cluster MTP
    host_no_mtp = SimpleNamespace(_omlx_mtp_decode_enabled=True, mtp=None)
    assert (
        iw._arm_cluster_mtp(
            SimpleNamespace(language_model=host_no_mtp),
            SimpleNamespace(size=lambda: 1),
            0,
            fake_mx,
        )
        is None
    )
