# SPDX-License-Identifier: MIT
"""NP-11 (RT1-D1-25): Gated Optional M5PACKV3 Atomic 7-Step Versioned Manifest & Validator.

Fail-closed guarantees:
  1. Disk-free gate strictly requires `statvfs(dst_dir).f_bavail * f_frsize >= pack + 64 GiB`
     (68,719,476,736 bytes), AND rejects co-resident internal-volume writes by default unless
     targeting an external SSD volume (or explicit opt-in with >= 64 GiB free headroom).
  2. Exact 7-step crash-safe atomic write order ending with atomic `COMMITTED.tmp -> COMMITTED`.
  3. Supports streaming section payloads (file `Path`, binary file-like object, or `Iterable[bytes]`)
     so multi-GB checkpoint packs never require buffering whole sections in RAM.
  4. Fail-closed reader enforces strict `int` types (no `bool`/`float`/`NaN`/strings), required
     `source_index_sha256` & `source_config_sha256`, basename-only non-duplicate shard paths
     confined to `expected_source_dir`, non-duplicate/non-overlapping 16 KiB-aligned sections,
     `COMMITTED` marker, and optional CRC32C + SHA-256 verification.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

M5PACK_MAGIC = "M5PACKV3"
M5PACK_FORMAT_VERSION = 3
M5PACK_ABI_VERSION = "v41_metal41_abi_v3"
M5PACK_PAGE_ALIGN_BYTES = 16384
M5PACK_MIN_HEADROOM_BYTES = 64 * (1 << 30)  # 68,719,476,736 B (64 GiB)
M5PACK_COMMIT_MARKER_NAME = "COMMITTED"
M5PACK_COMMIT_MARKER_STATE = "COMMITTED"
M5PACK_MANIFEST_NAME = "manifest.json"
M5PACK_DATA_NAME = "data.m5pack"
_STREAM_CHUNK_BYTES = 1 << 20  # 1 MiB streaming I/O buffer

# Exact measured 4-codec `.m5pack` sizes on DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp
# (RT1-D1-25 / rt2_w05_m5pack_schema_audit.json: 36B1+4B2(120) + MTP C4 + Vision + SZ12 + pad).
M5PACK_EXACT_CODEC_SIZES_BYTES: dict[str, int] = {
    "tANS12_2s": 457_013_088_191,
    "tANS12_4s_ILP": 459_222_228_242,
    "ECF4_meta3_4s_trimmed": 462_510_755_852,
    "ECF4_prealloc92_live": 464_074_194_814,
}

_CRC32C_POLY = 0x82F63B78


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ (_CRC32C_POLY if (crc & 1) else 0)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


if TYPE_CHECKING:
    class _StatVfsResult(Protocol):
        @property
        def f_frsize(self) -> int: ...
        @property
        def f_bsize(self) -> int: ...
        @property
        def f_bavail(self) -> int: ...


class DiskGateInfo(TypedDict):
    ok: bool
    reason: str
    dst_dir: str
    probe_dir: str
    is_external_ssd: bool
    avail_bytes: int
    expected_pack_bytes: int
    min_headroom_bytes: int
    required_bytes: int
    deficit_bytes: int


class ManifestSectionEntry(TypedDict):
    section_id: str
    file_offset: int
    byte_length: int
    padded_length: int
    residency_set_hint: int
    crc32c: str
    sha256: str


class M5PackManifest(TypedDict):
    magic: str
    format_version: int
    abi_version: str
    page_align_bytes: int
    created_utc: str
    commit_marker: dict[str, str]
    disk_free_gate: dict[str, int | bool]
    source_checkpoint: dict[str, object]
    codecs: dict[str, object]
    sections: list[ManifestSectionEntry]


_NATIVE_CRC32C_LOOKUP_DONE = False
_NATIVE_CRC32C_FN: Callable[[bytes, int], int] | None = None


def _wrap_native_crc32c(fn: object) -> Callable[[bytes, int], int] | None:
    if not callable(fn):
        return None

    def _call(data: bytes, init: int) -> int:
        return int(fn(data, init)) & 0xFFFFFFFF

    return _call


def _get_native_crc32c_fn() -> Callable[[bytes, int], int] | None:
    """Resolve native ARM64 HW `np11_crc32c_arm64` from `_v41_metal41_ext` when built."""
    global _NATIVE_CRC32C_LOOKUP_DONE, _NATIVE_CRC32C_FN
    if _NATIVE_CRC32C_LOOKUP_DONE:
        return _NATIVE_CRC32C_FN
    _NATIVE_CRC32C_LOOKUP_DONE = True
    for cand_name in (
        "_v41_metal41_ext",
        "omlx.native.deepseek_v41_metal41.runtime._v41_metal41_ext",
    ):
        existing = sys.modules.get(cand_name)
        wrapped = _wrap_native_crc32c(getattr(existing, "np11_crc32c_arm64", None))
        if wrapped is not None:
            _NATIVE_CRC32C_FN = wrapped
            return wrapped
    from .metal41_engine import find_extension_binary, load_v41_metal41_extension

    if find_extension_binary() is not None:
        ext = load_v41_metal41_extension()
        _NATIVE_CRC32C_FN = _wrap_native_crc32c(getattr(ext, "np11_crc32c_arm64", None))
    return _NATIVE_CRC32C_FN


def crc32c_bytes(data: bytes | bytearray | memoryview, init_crc: int = 0) -> int:
    """Compute Castagnoli CRC32C (0x82F63B78), delegating to ARM64 HW `__crc32cd` when available."""
    init = int(init_crc) & 0xFFFFFFFF
    native_fn = _get_native_crc32c_fn()
    if native_fn is not None:
        raw = data if isinstance(data, bytes) else bytes(data)
        return int(native_fn(raw, init)) & 0xFFFFFFFF
    crc = (~init) & 0xFFFFFFFF
    table = _CRC32C_TABLE
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    for b in mv:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def _is_strict_int(val: object) -> bool:
    return type(val) is int


def _is_nonempty_str(val: object) -> bool:
    return isinstance(val, str) and len(val.strip()) > 0


def _is_safe_basename(name: object) -> bool:
    if not isinstance(name, str) or not _is_nonempty_str(name):
        return False
    return (
        "/" not in name
        and "\\" not in name
        and "\x00" not in name
        and name not in (".", "..")
        and Path(name).name == name
    )


def _align_up(value: int, align: int = M5PACK_PAGE_ALIGN_BYTES) -> int:
    if not _is_strict_int(value) or value < 0:
        raise ValueError(f"value must be a non-negative int (got {value!r})")
    return int(((value + align - 1) // align) * align)


def _fsync_dir(dir_path: Path) -> None:
    """Fsync a directory entry fail-closed so durability errors never disappear silently."""
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def is_external_ssd_path(path: Path) -> bool:
    """Return True iff `path` resides on a mounted external volume (e.g., /Volumes/<ext>)."""
    resolved = path.resolve()
    parts = resolved.parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        try:
            root_dev = os.stat("/").st_dev
            probe = resolved
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            return os.stat(probe).st_dev != root_dev
        except OSError:
            return False
    return False


def check_m5pack_disk_gate(
    dst_dir: Path,
    expected_pack_bytes: int,
    *,
    allow_co_resident_internal: bool = False,
    statvfs_fn: Callable[[str | os.PathLike[str]], _StatVfsResult] = os.statvfs,
    is_external_fn: Callable[[Path], bool] = is_external_ssd_path,
) -> tuple[bool, DiskGateInfo]:
    """Enforce the NP-11 M5PACKV3 disk-free and external-SSD gate.

    Requires BOTH:
      - `statvfs(probe).f_bavail * f_frsize >= expected_pack_bytes + 64 GiB`
      - destination is on an external SSD volume OR `allow_co_resident_internal=True`
        (and still strictly >= expected_pack_bytes + 64 GiB!).
    """
    dst_path = Path(dst_dir)
    probe = dst_path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent

    if not _is_strict_int(expected_pack_bytes) or expected_pack_bytes < 0:
        return False, {
            "ok": False,
            "reason": f"invalid negative expected_pack_bytes={expected_pack_bytes!r}",
            "dst_dir": str(dst_path),
            "probe_dir": str(probe),
            "is_external_ssd": False,
            "avail_bytes": 0,
            "expected_pack_bytes": 0,
            "min_headroom_bytes": M5PACK_MIN_HEADROOM_BYTES,
            "required_bytes": M5PACK_MIN_HEADROOM_BYTES,
            "deficit_bytes": 0,
        }

    external = bool(is_external_fn(dst_path))
    vfs = statvfs_fn(probe)
    unit = int(getattr(vfs, "f_frsize", 0) or getattr(vfs, "f_bsize", 0) or 4096)
    avail_bytes = int(vfs.f_bavail) * unit
    required_bytes = expected_pack_bytes + M5PACK_MIN_HEADROOM_BYTES
    deficit_bytes = max(0, required_bytes - avail_bytes)

    info: DiskGateInfo = {
        "ok": False,
        "reason": "",
        "dst_dir": str(dst_path),
        "probe_dir": str(probe),
        "is_external_ssd": external,
        "avail_bytes": avail_bytes,
        "expected_pack_bytes": expected_pack_bytes,
        "min_headroom_bytes": M5PACK_MIN_HEADROOM_BYTES,
        "required_bytes": required_bytes,
        "deficit_bytes": deficit_bytes,
    }

    if avail_bytes < required_bytes:
        info["ok"] = False
        info["reason"] = (
            f"insufficient free space: avail={avail_bytes} B < required={required_bytes} B "
            f"(pack={expected_pack_bytes} B + 64 GiB headroom; short {deficit_bytes} B)"
        )
        return False, info

    if not external and not allow_co_resident_internal:
        info["ok"] = False
        info["reason"] = (
            "co-resident internal-volume M5PACKV3 write disabled by default; "
            "place pack on external SSD or pass allow_co_resident_internal=True with >=64 GiB headroom"
        )
        return False, info

    info["ok"] = True
    info["reason"] = "ok"
    return True, info


def compute_file_sha256(path: Path, max_bytes: int | None = None) -> str:
    """Compute hex SHA-256 of a file (or its first `max_bytes` bytes)."""
    h = hashlib.sha256()
    remaining = max_bytes
    with open(path, "rb") as f:
        while True:
            chunk_sz = _STREAM_CHUNK_BYTES if remaining is None else min(_STREAM_CHUNK_BYTES, remaining)
            if chunk_sz <= 0:
                break
            chunk = f.read(chunk_sz)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def compute_shard_fingerprint(shard_path: Path, head_bytes: int = 1 << 20) -> dict[str, object]:
    """Compute canonical M5PACKV3 shard fingerprint (`filename`, `st_size`, `mtime_ns`, `head_sha256_1m`)."""
    st = shard_path.stat()
    return {
        "filename": shard_path.name,
        "st_size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "head_sha256_1m": compute_file_sha256(shard_path, max_bytes=head_bytes),
    }


def _estimate_section_length(sec: Mapping[str, object]) -> int:
    if "byte_length" in sec:
        blen = sec["byte_length"]
        if not isinstance(blen, int) or isinstance(blen, bool) or blen < 0:
            raise ValueError(f"section {sec.get('section_id')!r} has invalid byte_length={blen!r}")
        return int(blen)
    payload = sec["payload"]
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, Path):
        return int(payload.stat().st_size)
    tell_fn = getattr(payload, "tell", None)
    seek_fn = getattr(payload, "seek", None)
    if callable(tell_fn) and callable(seek_fn):
        cur = int(tell_fn())
        seek_fn(0, os.SEEK_END)
        end = int(tell_fn())
        seek_fn(cur, os.SEEK_SET)
        return max(0, end - cur)
    raise ValueError(
        f"streaming section {sec.get('section_id')!r} must supply explicit integer byte_length"
    )


def _iter_payload_chunks(payload: object) -> Iterable[bytes | bytearray | memoryview]:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        mv = memoryview(payload)
        for off in range(0, len(mv), _STREAM_CHUNK_BYTES):
            yield mv[off : off + _STREAM_CHUNK_BYTES]
        return
    if isinstance(payload, Path):
        with open(payload, "rb") as sf:
            while True:
                chunk = sf.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        return
    read_fn = getattr(payload, "read", None)
    if callable(read_fn):
        while True:
            chunk = read_fn(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError(f"payload.read() must return bytes-like, got {type(chunk).__name__}")
            yield chunk
        return
    if isinstance(payload, Iterable):
        for chunk in payload:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError(f"payload chunk must be bytes-like, got {type(chunk).__name__}")
            yield chunk
        return
    raise TypeError(f"unsupported payload type: {type(payload).__name__}")


def write_m5pack_v3_atomic(
    final_dir: Path,
    sections: Sequence[Mapping[str, object]],
    source_checkpoint: Mapping[str, object],
    codecs: Mapping[str, object],
    *,
    allow_co_resident_internal: bool = False,
    statvfs_fn: Callable[[str | os.PathLike[str]], _StatVfsResult] = os.statvfs,
    is_external_fn: Callable[[Path], bool] = is_external_ssd_path,
) -> M5PackManifest:
    """Write a canonical M5PACKV3 directory using the exact 7-step atomic write protocol.

    Each entry in `sections` must supply:
      - `section_id`: unique non-empty str
      - `payload`: bytes | bytearray | memoryview | Path | BinaryIO | Iterable[bytes]
      - `byte_length`: optional strict non-negative int (required for `Iterable[bytes]`)
      - `residency_set_hint`: strict int (0..31)
    """
    final_path = Path(final_dir)
    if final_path.exists() or final_path.is_symlink():
        raise FileExistsError(f"M5PACKV3 target already exists: {final_path}")
    if not sections:
        raise ValueError("M5PACKV3 requires at least one section")

    seen_sec_ids: set[str] = set()
    est_lengths: list[int] = []
    for sec in sections:
        sec_id = sec.get("section_id")
        if not isinstance(sec_id, str) or not sec_id.strip():
            raise ValueError(f"section_id must be a non-empty str (got {sec_id!r})")
        if sec_id in seen_sec_ids:
            raise ValueError(f"duplicate section_id: {sec_id!r}")
        seen_sec_ids.add(sec_id)
        set_hint = sec.get("residency_set_hint", 0)
        if not isinstance(set_hint, int) or isinstance(set_hint, bool) or not (0 <= set_hint <= 31):
            raise ValueError(f"residency_set_hint out of range 0..31: {set_hint!r}")
        est_lengths.append(_estimate_section_length(sec))

    parent_dir = final_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    # Estimate total aligned bytes for Step 1 disk-free gate before creating staging files
    expected_pack_bytes = sum(
        _align_up(blen, M5PACK_PAGE_ALIGN_BYTES) for blen in est_lengths
    ) + M5PACK_PAGE_ALIGN_BYTES

    # Step 1: Strictly enforce statvfs.f_bavail >= expected_pack_bytes + 64 GiB
    gate_ok, gate_info = check_m5pack_disk_gate(
        parent_dir,
        expected_pack_bytes,
        allow_co_resident_internal=allow_co_resident_internal,
        statvfs_fn=statvfs_fn,
        is_external_fn=is_external_fn,
    )
    if not gate_ok:
        raise OSError(f"M5PACKV3 disk gate rejected write: {gate_info['reason']}")

    # Step 2: Create temporary staging directory `<parent>/.m5pack.tmp.<pid>.<uuid>`
    tmp_dir = parent_dir / f".m5pack.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        data_path = tmp_dir / M5PACK_DATA_NAME
        section_entries: list[ManifestSectionEntry] = []
        file_offset = 0
        # Steps 2-4: Stream 16 KiB-aligned sections, computing CRC32C + SHA-256, then fsync
        with open(data_path, "wb") as df:
            for sec, est_len in zip(sections, est_lengths):
                sec_id = str(sec["section_id"])
                raw_hint = sec.get("residency_set_hint", 0)
                set_hint = raw_hint if type(raw_hint) is int else 0
                if (file_offset % M5PACK_PAGE_ALIGN_BYTES) != 0:
                    raise RuntimeError("internal alignment error in M5PACKV3 writer")
                sec_crc = 0
                sha = hashlib.sha256()
                byte_len = 0
                for chunk in _iter_payload_chunks(sec["payload"]):
                    if not chunk:
                        continue
                    sec_crc = crc32c_bytes(chunk, sec_crc)
                    sha.update(chunk)
                    df.write(chunk)
                    byte_len += len(chunk)
                if byte_len != est_len:
                    raise ValueError(
                        f"section {sec_id!r} streamed {byte_len} B, expected byte_length={est_len} B"
                    )
                padded_len = _align_up(byte_len, M5PACK_PAGE_ALIGN_BYTES)
                if padded_len > byte_len:
                    df.write(b"\x00" * (padded_len - byte_len))
                section_entries.append(
                    {
                        "section_id": sec_id,
                        "file_offset": file_offset,
                        "byte_length": byte_len,
                        "padded_length": padded_len,
                        "residency_set_hint": set_hint,
                        "crc32c": f"{sec_crc:08x}",
                        "sha256": sha.hexdigest(),
                    }
                )
                file_offset += padded_len
            df.flush()
            os.fsync(df.fileno())

        # Step 5: Write manifest.json.tmp, fsync, replace -> manifest.json
        manifest: M5PackManifest = {
            "magic": M5PACK_MAGIC,
            "format_version": M5PACK_FORMAT_VERSION,
            "abi_version": M5PACK_ABI_VERSION,
            "page_align_bytes": M5PACK_PAGE_ALIGN_BYTES,
            "created_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit_marker": {"state": M5PACK_COMMIT_MARKER_STATE},
            "disk_free_gate": {
                "min_headroom_bytes": M5PACK_MIN_HEADROOM_BYTES,
                "co_resident_default_allowed": False,
                "avail_bytes_at_write": gate_info["avail_bytes"],
                "is_external_ssd": gate_info["is_external_ssd"],
            },
            "source_checkpoint": dict(source_checkpoint),
            "codecs": dict(codecs),
            "sections": section_entries,
        }
        manifest_tmp = tmp_dir / f"{M5PACK_MANIFEST_NAME}.tmp"
        manifest_final = tmp_dir / M5PACK_MANIFEST_NAME
        with open(manifest_tmp, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, sort_keys=False)
            mf.write("\n")
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(manifest_tmp, manifest_final)
        _fsync_dir(tmp_dir)

        # Step 6: Atomic rename(tmp_dir -> final_dir) + fsync(parent_dir)
        os.rename(tmp_dir, final_path)
        _fsync_dir(parent_dir)

        # Step 7: Atomic COMMITTED.tmp -> fsync -> os.replace(..., COMMITTED) -> fsync(final_dir)
        commit_tmp = final_path / f"{M5PACK_COMMIT_MARKER_NAME}.tmp"
        commit_path = final_path / M5PACK_COMMIT_MARKER_NAME
        with open(commit_tmp, "w", encoding="utf-8") as cf:
            cf.write(f"{M5PACK_COMMIT_MARKER_STATE}\n")
            cf.flush()
            os.fsync(cf.fileno())
        os.replace(commit_tmp, commit_path)
        _fsync_dir(final_path)
        return manifest
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def validate_m5pack_v3(
    pack_dir: Path,
    *,
    expected_source_dir: Path | None = None,
    expected_codecs: Mapping[str, object] | None = None,
    verify_sections: bool = False,
) -> tuple[bool, str, dict[str, object] | None]:
    """Fail-closed M5PACKV3 validator. Returns `(ok, reason, manifest_or_none)`."""
    pdir = Path(pack_dir)
    if not pdir.is_dir():
        return False, f"pack directory missing: {pdir}", None

    commit_path = pdir / M5PACK_COMMIT_MARKER_NAME
    if not commit_path.is_file():
        return False, "missing COMMITTED marker (incomplete or torn write)", None
    try:
        commit_text = commit_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return False, f"failed reading COMMITTED marker: {exc}", None
    if commit_text != M5PACK_COMMIT_MARKER_STATE:
        return False, f"invalid COMMITTED marker content: {commit_text!r}", None

    manifest_path = pdir / M5PACK_MANIFEST_NAME
    data_path = pdir / M5PACK_DATA_NAME
    if not manifest_path.is_file() or not data_path.is_file():
        return False, "missing manifest.json or data.m5pack", None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"corrupt manifest.json: {exc}", None
    if not isinstance(manifest, dict):
        return False, "manifest root must be JSON object", None

    if manifest.get("magic") != M5PACK_MAGIC:
        return False, f"magic mismatch: {manifest.get('magic')!r}", None
    if not _is_strict_int(manifest.get("format_version")) or manifest.get("format_version") != M5PACK_FORMAT_VERSION:
        return False, f"format_version mismatch: {manifest.get('format_version')!r}", None
    if manifest.get("abi_version") != M5PACK_ABI_VERSION:
        return False, f"abi_version mismatch: {manifest.get('abi_version')!r}", None
    if not _is_strict_int(manifest.get("page_align_bytes")) or manifest.get("page_align_bytes") != M5PACK_PAGE_ALIGN_BYTES:
        return False, f"page_align_bytes mismatch: {manifest.get('page_align_bytes')!r}", None

    if expected_codecs is not None:
        m_codecs = manifest.get("codecs")
        if not isinstance(m_codecs, dict):
            return False, "manifest missing codecs object", None
        for k, expected_v in expected_codecs.items():
            actual_v = m_codecs.get(k)
            if type(actual_v) is not type(expected_v) or actual_v != expected_v:
                return False, f"codec mismatch on {k}: got {actual_v!r}, expected {expected_v!r}", None

    if expected_source_dir is not None:
        src_dir = Path(expected_source_dir)
        src_dir_resolved = src_dir.resolve()
        src_meta = manifest.get("source_checkpoint")
        if not isinstance(src_meta, dict):
            return False, "manifest missing source_checkpoint metadata", None

        idx_sha = src_meta.get("source_index_sha256")
        if not _is_nonempty_str(idx_sha):
            return False, "manifest missing required source_index_sha256", None
        idx_file = src_dir / "model.safetensors.index.json"
        if not idx_file.is_file():
            return False, "source model.safetensors.index.json missing", None
        if compute_file_sha256(idx_file) != idx_sha:
            return False, "source_index_sha256 mismatch", None

        cfg_sha = src_meta.get("source_config_sha256")
        if not _is_nonempty_str(cfg_sha):
            return False, "manifest missing required source_config_sha256", None
        cfg_file = src_dir / "config.json"
        if not cfg_file.is_file():
            return False, "source config.json missing", None
        if compute_file_sha256(cfg_file) != cfg_sha:
            return False, "source_config_sha256 mismatch", None

        shards = src_meta.get("shards")
        if not isinstance(shards, list) or len(shards) == 0:
            return False, "manifest source_checkpoint.shards must be a non-empty list", None
        shard_count = src_meta.get("shard_count")
        if not _is_strict_int(shard_count) or shard_count != len(shards):
            return False, f"shard_count mismatch: got {shard_count!r}, len(shards)={len(shards)}", None

        seen_shards: set[str] = set()
        for sh in shards:
            if not isinstance(sh, dict):
                return False, "malformed shard entry in manifest", None
            fname = sh.get("filename")
            if not isinstance(fname, str) or not _is_safe_basename(fname):
                return False, f"unsafe shard filename in manifest: {fname!r}", None
            if fname in seen_shards:
                return False, f"duplicate shard filename in manifest: {fname!r}", None
            seen_shards.add(fname)
            sp = src_dir / fname
            sp_resolved = sp.resolve()
            if not sp_resolved.is_relative_to(src_dir_resolved):
                return False, f"shard path escapes expected_source_dir: {fname!r}", None
            if not sp.is_file():
                return False, f"source shard missing: {fname}", None
            st_size = sh.get("st_size")
            mtime_ns = sh.get("mtime_ns")
            head_sha = sh.get("head_sha256_1m")
            if type(st_size) is not int or st_size < 0:
                return False, f"invalid st_size for shard {fname}: {st_size!r}", None
            if type(mtime_ns) is not int or mtime_ns < 0:
                return False, f"invalid mtime_ns for shard {fname}: {mtime_ns!r}", None
            if not _is_nonempty_str(head_sha):
                return False, f"invalid head_sha256_1m for shard {fname}", None
            st = sp.stat()
            if int(st.st_size) != st_size:
                return False, f"shard st_size mismatch on {fname}", None
            if int(st.st_mtime_ns) != mtime_ns:
                return False, f"shard mtime_ns mismatch on {fname}", None
            if compute_file_sha256(sp, max_bytes=1 << 20) != head_sha:
                return False, f"shard head_sha256_1m mismatch on {fname}", None

    sections = manifest.get("sections")
    if not isinstance(sections, list) or not sections:
        return False, "manifest sections must be a non-empty list", None
    data_size = data_path.stat().st_size

    seen_ids: set[str] = set()
    ranges: list[tuple[int, int, str]] = []
    for sec in sections:
        if not isinstance(sec, dict):
            return False, "malformed section entry", None
        sec_id = sec.get("section_id")
        if not isinstance(sec_id, str) or not sec_id.strip():
            return False, f"invalid section_id: {sec_id!r}", None
        if sec_id in seen_ids:
            return False, f"duplicate section_id: {sec_id!r}", None
        seen_ids.add(sec_id)

        off = sec.get("file_offset")
        blen = sec.get("byte_length")
        plen = sec.get("padded_length")
        if not (type(off) is int and type(blen) is int and type(plen) is int):
            return False, f"section {sec_id} offset/length fields must be strict ints", None
        set_hint = sec.get("residency_set_hint", 0)
        if type(set_hint) is not int or not (0 <= set_hint <= 31):
            return False, f"section {sec_id} residency_set_hint out of range 0..31: {set_hint!r}", None
        if off < 0 or (off % M5PACK_PAGE_ALIGN_BYTES) != 0:
            return False, f"section {sec_id} file_offset not 16 KiB aligned: {off}", None
        if blen < 0 or plen < blen or (plen % M5PACK_PAGE_ALIGN_BYTES) != 0:
            return False, f"section {sec_id} invalid byte_length/padded_length", None
        if off + plen > data_size:
            return False, f"section {sec_id} exceeds data.m5pack size", None
        ranges.append((off, off + plen, sec_id))

    ranges.sort()
    for (_a0, a1, aid), (b0, _b1, bid) in zip(ranges, ranges[1:]):
        if b0 < a1:
            return False, f"overlapping sections {aid!r} and {bid!r}", None

    if verify_sections:
        with open(data_path, "rb") as df:
            for sec in sections:
                sec_id = str(sec["section_id"])
                df.seek(int(sec["file_offset"]))
                remaining = int(sec["byte_length"])
                sec_crc = 0
                sha = hashlib.sha256()
                while remaining > 0:
                    chunk = df.read(min(_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        return False, f"short read on section {sec_id}", None
                    sec_crc = crc32c_bytes(chunk, sec_crc)
                    sha.update(chunk)
                    remaining -= len(chunk)
                if f"{sec_crc:08x}" != sec.get("crc32c"):
                    return False, f"crc32c mismatch on section {sec_id}", None
                if sha.hexdigest() != sec.get("sha256"):
                    return False, f"sha256 mismatch on section {sec_id}", None

    return True, "ok", manifest
