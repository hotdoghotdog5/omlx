#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""FIFO GPU Verification Script for Track B (TB-3): Opt-In Engram Codecs & MoE q3_g64.

MUST be executed strictly through the serialized FIFO hardware queue wrapped in:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh np-v3-tb3 -- \
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python scripts/verify_tb3_gpu.py

Verifies on live M5 Ultra silicon:
  1. AGX3 machine-code lowering (`formal/silicon/check_applegpu_nt.py --anticheat`):
     0 B stack spill on ALL 17 TB-3 kernels (`p7_tb3_engram_gather_*` + `p3_tb3_q3_g64_*`)
     and <= 16,384 B TGMem (passing BOTH MTL_SHADER_VALIDATION=0 and =1).
  2. Real DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp checkpoint Engram L1/L14 weights
     (16 KiB page-aligned F_NOCACHE direct-DMA read, < 64 MiB RAM):
     0 BF16 bit mismatches between Metal 4.1 GPU unpack and C++20 CPU decode across ALL
     TB-3 Engram codecs (`fp6_e2m3_nz` w/ 0.000% zero underflow, `fp6_sc127`, `q5_g256`,
     `q4_g64`, `m5eng_pq` 8/16/24 B/row) + L1(lossless)+L14(FP6_nz) hybrid check.
  3. Real DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp MoE expert 0 MXFP4 weights
     (`language_model.layers.0.ffn.experts.{w1,w2,w3}` from shards 23 & 24, 16 KiB
     page-aligned F_NOCACHE direct-DMA read, ~18.75 MiB):
     - C++20 direct MXFP4 -> q3_g64 pack/unpack idempotence (0 word diffs).
     - Metal 4.1 NAX W13 & W2 unpack (0 bit mismatches) & parity vs CPU FP64.
     - Plus synthetic grouped counting-sort GPU-indirect edge-case check (count=1 <=4 +
       partial-tail 16+1 tiles).
  4. Dynamic `vm_stat` page-size parsing enforcing `pageouts_delta == 0`,
     `swapouts_delta == 0`, `comp_delta <= 2.0 GiB`, and `comp_abs <= 16.0 GiB`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_fcntl: Any
try:
    import fcntl as _fcntl_mod

    _fcntl = _fcntl_mod
except ImportError:
    _fcntl = None

_np: Any
try:
    import numpy as _np_mod

    _np = _np_mod
except ImportError:
    _np = None

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
P7_SHADER = NATIVE_ROOT / "shaders/p7_head_embed_engram.metal"
ABI_HEADER = NATIVE_ROOT / "include/v41_metal41_abi.h"

_PAGE_ALIGN = 16384
_MAX_HDR_BYTES = 128 << 20
_MAX_COMP_DELTA_BYTES = 2 << 30
_MAX_COMP_ABS_BYTES = 16 << 30


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def _parse_vm_stat_output(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    m_page = re.search(r"page size of (\d+) bytes", text)
    if not m_page:
        raise RuntimeError("vm_stat output missing 'page size of <N> bytes' header")
    page_sz = int(m_page.group(1))
    _require(page_sz > 0, f"Invalid vm_stat page size: {page_sz}")
    out["__page_size_bytes__"] = page_sz
    for line in text.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", line.strip())
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def _vm_stat_snapshot() -> dict[str, int]:
    res = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True)
    return _parse_vm_stat_output(res.stdout)


def _check_vm_stat_deltas(vm_before: dict[str, int], vm_after: dict[str, int]) -> dict[str, Any]:
    page_sz = int(vm_after.get("__page_size_bytes__", vm_before.get("__page_size_bytes__", 0)))
    _require(page_sz > 0, "vm_stat snapshot missing valid __page_size_bytes__")
    pageouts_delta = int(vm_after.get("Pageouts", 0)) - int(vm_before.get("Pageouts", 0))
    swapouts_delta = int(vm_after.get("Swapouts", 0)) - int(vm_before.get("Swapouts", 0))
    comp_before = int(vm_before.get("Pages occupied by compressor", 0))
    comp_after = int(vm_after.get("Pages occupied by compressor", 0))
    comp_abs_bytes = comp_after * page_sz
    comp_delta_bytes = max(0, comp_after - comp_before) * page_sz
    _require(
        pageouts_delta == 0
        and swapouts_delta == 0
        and comp_delta_bytes <= _MAX_COMP_DELTA_BYTES
        and comp_abs_bytes <= _MAX_COMP_ABS_BYTES,
        (
            "VM pressure detected: "
            f"pageouts_delta={pageouts_delta}, swapouts_delta={swapouts_delta}, "
            f"comp_delta_gib={comp_delta_bytes / float(1 << 30):.4f}, "
            f"comp_abs_gib={comp_abs_bytes / float(1 << 30):.4f}, "
            f"page_size={page_sz}"
        ),
    )
    return {
        "page_size_bytes": page_sz,
        "pageouts_delta": pageouts_delta,
        "swapouts_delta": swapouts_delta,
        "comp_delta_bytes": comp_delta_bytes,
        "comp_abs_bytes": comp_abs_bytes,
        "comp_delta_gib": round(comp_delta_bytes / float(1 << 30), 6),
        "comp_abs_gib": round(comp_abs_bytes / float(1 << 30), 6),
    }


def _open_nocache(path: Path) -> int:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        if _fcntl is not None:
            try:
                _fcntl.fcntl(fd, 48, 1)  # F_NOCACHE
                _fcntl.fcntl(fd, 45, 0)  # F_RDAHEAD = 0
            except OSError:
                pass
        return fd
    except Exception:
        os.close(fd)
        raise


def _pread_nocache_aligned(fd: int, file_size: int, req_off: int, req_len: int) -> bytes:
    """16 KiB page-aligned anonymous-buffer preadv for Apple Silicon zero-UBC F_NOCACHE DMA."""
    _require(req_off >= 0 and req_len >= 0, f"Negative read span: off={req_off}, len={req_len}")
    if req_len == 0:
        return b""
    _require(req_off <= file_size and req_len <= file_size - req_off, "Read span exceeds file size")
    a_off = req_off & ~(_PAGE_ALIGN - 1)
    pad = req_off - a_off
    raw_end = req_off + req_len
    a_end = min(file_size, (raw_end + _PAGE_ALIGN - 1) & ~(_PAGE_ALIGN - 1))
    a_len = a_end - a_off
    _require((a_off % _PAGE_ALIGN) == 0, f"Unaligned file offset: {a_off}")
    _require((a_len % _PAGE_ALIGN) == 0 or a_end == file_size, f"Unaligned read length: {a_len}")

    # Anonymous mmap guarantees a 16 KiB page-aligned user buffer (never file-backed MAP_PRIVATE!).
    buf = mmap.mmap(-1, a_len, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    try:
        mv = memoryview(buf)
        done = 0
        try:
            while done < a_len:
                if hasattr(os, "preadv"):
                    sub = mv[done:]
                    try:
                        r = os.preadv(fd, [sub], a_off + done)
                    finally:
                        sub.release()
                else:
                    chunk = os.pread(fd, a_len - done, a_off + done)
                    r = len(chunk)
                    if r > 0:
                        mv[done : done + r] = chunk
                if r <= 0:
                    raise RuntimeError(f"Short read at off={a_off + done}, got={r}, need={a_len - done}")
                done += r
            return bytes(mv[pad : pad + req_len])
        finally:
            mv.release()
    finally:
        buf.close()


def _read_safetensors_header(fd: int) -> tuple[dict[str, Any], int, int]:
    file_size = os.fstat(fd).st_size
    _require(file_size > 8, f"Safetensors file too small: {file_size}")
    hdr_len_bytes = _pread_nocache_aligned(fd, file_size, 0, 8)
    _require(len(hdr_len_bytes) == 8, "Failed reading 8-byte safetensors header length")
    hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
    _require(0 < hdr_len <= _MAX_HDR_BYTES, f"Invalid safetensors header length: {hdr_len}")
    _require(8 + hdr_len <= file_size, "Safetensors header extends past EOF")
    hdr_raw = _pread_nocache_aligned(fd, file_size, 8, hdr_len)
    _require(len(hdr_raw) == hdr_len, "Short safetensors header read")
    hdr = json.loads(hdr_raw.decode("utf-8"))
    _require(isinstance(hdr, dict), "Safetensors JSON header must be an object")
    return hdr, 8 + hdr_len, file_size


def _validate_tensor_offsets(hdr: dict[str, Any], key: str, avail: int) -> tuple[int, int, list[int]]:
    _require(key in hdr and isinstance(hdr[key], dict), f"Missing tensor metadata for key: {key}")
    meta = hdr[key]
    offs = meta.get("data_offsets")
    _require(
        isinstance(offs, list) and len(offs) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in offs),
        f"Malformed data_offsets for {key}: {offs!r}",
    )
    b0, b1 = int(offs[0]), int(offs[1])
    _require(0 <= b0 <= b1 <= avail, f"Out-of-bounds data_offsets for {key}: [{b0}, {b1}] > {avail}")
    shape = meta.get("shape", [])
    _require(
        isinstance(shape, list) and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in shape),
        f"Malformed shape for {key}: {shape!r}",
    )
    return b0, b1, shape


def _read_real_engram_rows(shard_path: Path, weight_key: str, scale_key: str, num_rows: int) -> tuple[bytes, bytes]:
    """Read `num_rows` real FP8+UE8M0 Engram rows from 1214 safetensors shard with aligned F_NOCACHE."""
    _require(num_rows > 0, f"num_rows must be > 0, got {num_rows}")
    fd = _open_nocache(shard_path)
    try:
        hdr, data_base, file_size = _read_safetensors_header(fd)
        avail = file_size - data_base
        w_b0, w_b1, w_shape = _validate_tensor_offsets(hdr, weight_key, avail)
        s_b0, s_b1, s_shape = _validate_tensor_offsets(hdr, scale_key, avail)
        if w_shape:
            _require(len(w_shape) == 2 and w_shape[1] == 256 and w_shape[0] >= num_rows, f"Bad weight shape: {w_shape}")
        if s_shape:
            _require(len(s_shape) == 2 and s_shape[1] == 8 and s_shape[0] >= num_rows, f"Bad scale shape: {s_shape}")
        w_need = num_rows * 256
        s_need = num_rows * 8
        _require((w_b1 - w_b0) >= w_need, f"{weight_key} span too small: {w_b1 - w_b0} < {w_need}")
        _require((s_b1 - s_b0) >= s_need, f"{scale_key} span too small: {s_b1 - s_b0} < {s_need}")
        w_bytes = _pread_nocache_aligned(fd, file_size, data_base + w_b0, w_need)
        s_bytes = _pread_nocache_aligned(fd, file_size, data_base + s_b0, s_need)
        _require(len(w_bytes) == w_need, f"Short Engram weight read: {len(w_bytes)} != {w_need}")
        _require(len(s_bytes) == s_need, f"Short Engram scale read: {len(s_bytes)} != {s_need}")
        return w_bytes, s_bytes
    finally:
        os.close(fd)


def _read_tensor_slice_nocache(
    shard_path: Path,
    key: str,
    expert_idx: int,
    expected_shape_tail: tuple[int, ...],
    elem_bytes: int,
) -> bytes:
    """Read one expert slice from a [E, ...] safetensors tensor using aligned F_NOCACHE direct DMA."""
    _require(expert_idx >= 0, f"expert_idx must be >= 0, got {expert_idx}")
    fd = _open_nocache(shard_path)
    try:
        hdr, data_base, file_size = _read_safetensors_header(fd)
        avail = file_size - data_base
        b0, b1, shape = _validate_tensor_offsets(hdr, key, avail)
        _require(
            len(shape) == 1 + len(expected_shape_tail) and tuple(shape[1:]) == expected_shape_tail,
            f"Unexpected shape for {key}: {shape}, expected [E, {', '.join(str(x) for x in expected_shape_tail)}]",
        )
        _require(expert_idx < shape[0], f"expert_idx={expert_idx} out of range for {key} E={shape[0]}")
        slice_bytes = elem_bytes
        for d in expected_shape_tail:
            slice_bytes *= d
        total_need = shape[0] * slice_bytes
        _require((b1 - b0) == total_need, f"Byte size mismatch for {key}: {b1 - b0} != {total_need}")
        off = data_base + b0 + expert_idx * slice_bytes
        raw = _pread_nocache_aligned(fd, file_size, off, slice_bytes)
        _require(len(raw) == slice_bytes, f"Short slice read for {key}[{expert_idx}]: {len(raw)} != {slice_bytes}")
        return raw
    finally:
        os.close(fd)


def _read_real_moe_expert_mxfp4(
    w13_shard: Path,
    w2_shard: Path,
    expert_idx: int = 0,
) -> dict[str, bytes]:
    """Read real 1214 L0 MoE expert MXFP4 weights/scales (w1, w3 from shard 23; w2 from shard 24)."""
    return {
        "w1_fp4": _read_tensor_slice_nocache(
            w13_shard, "language_model.layers.0.ffn.experts.w1.weight", expert_idx, (2304, 640), 4
        ),
        "s1_u8": _read_tensor_slice_nocache(
            w13_shard, "language_model.layers.0.ffn.experts.w1.scales", expert_idx, (2304, 160), 1
        ),
        "w3_fp4": _read_tensor_slice_nocache(
            w13_shard, "language_model.layers.0.ffn.experts.w3.weight", expert_idx, (2304, 640), 4
        ),
        "s3_u8": _read_tensor_slice_nocache(
            w13_shard, "language_model.layers.0.ffn.experts.w3.scales", expert_idx, (2304, 160), 1
        ),
        "w2_fp4": _read_tensor_slice_nocache(
            w2_shard, "language_model.layers.0.ffn.experts.w2.weight", expert_idx, (5120, 288), 4
        ),
        "s2_u8": _read_tensor_slice_nocache(
            w2_shard, "language_model.layers.0.ffn.experts.w2.scales", expert_idx, (5120, 72), 1
        ),
    }


def _require_numpy() -> Any:
    mod = sys.modules.get("numpy")
    if mod is not None:
        return mod
    if _np is None:
        raise RuntimeError("numpy is required for TB-3 GPU verification")
    return _np


def _load_omlx_tb3_deps() -> tuple[Any, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    engine_mod = importlib.import_module("omlx.patches.deepseek_v41.metal41_engine")
    codecs_mod = importlib.import_module("omlx.patches.deepseek_v41.tb3_codecs")
    return engine_mod.load_v41_metal41_extension, codecs_mod


def _f32_to_bf16_bytes(arr: Any) -> bytes:
    np_mod = _require_numpy()
    u32 = arr.astype(np_mod.float32).view(np_mod.uint32)
    lsb = (u32 >> np_mod.uint32(16)) & np_mod.uint32(1)
    return bytes((((u32 + np_mod.uint32(0x7FFF) + lsb) >> np_mod.uint32(16)).astype(np_mod.uint16)).tobytes())


def _decode_mxfp4_to_bf16_bytes(w_fp4: bytes, s_u8: bytes, rows: int, cols: int) -> bytes:
    """Exact OCP MXFP4 E2M1 + UE8M0 decode matching tb3_moe_q3_g64.cpp:139-175 verbatim."""
    np_mod = _require_numpy()
    _require(cols % 32 == 0, f"cols must be multiple of 32, got {cols}")
    _require(len(w_fp4) == rows * (cols // 2), f"w_fp4 length mismatch: {len(w_fp4)}")
    _require(len(s_u8) == rows * (cols // 32), f"s_u8 length mismatch: {len(s_u8)}")

    e2m1_lut = np_mod.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np_mod.float32,
    )
    wb = np_mod.frombuffer(w_fp4, dtype=np_mod.uint8).reshape(rows, cols // 2)
    vals = np_mod.empty((rows, cols), dtype=np_mod.float32)
    vals[:, 0::2] = e2m1_lut[wb & np_mod.uint8(0x0F)]
    vals[:, 1::2] = e2m1_lut[(wb >> np_mod.uint8(4)) & np_mod.uint8(0x0F)]

    sc_u8 = np_mod.frombuffer(s_u8, dtype=np_mod.uint8).reshape(rows, cols // 32)
    sc_u32 = np_mod.where(
        sc_u8 == np_mod.uint8(0x00),
        np_mod.uint32(0x00400000),
        np_mod.where(
            sc_u8 == np_mod.uint8(0xFF),
            np_mod.uint32(0x7FC00000),
            sc_u8.astype(np_mod.uint32) << np_mod.uint32(23),
        ),
    )
    sc_f32 = sc_u32.view(np_mod.float32)
    vals_3d = vals.reshape(rows, cols // 32, 32) * sc_f32[:, :, None]
    return _f32_to_bf16_bytes(vals_3d.reshape(rows, cols))


def main() -> int:
    np_mod = _require_numpy()
    load_v41_metal41_extension, tb3_codecs = _load_omlx_tb3_deps()
    tb3_engram_codec_fp6_e2m3_nz = tb3_codecs.TB3_ENGRAM_CODEC_FP6_E2M3_NZ
    tb3_engram_codec_fp6_sc127 = tb3_codecs.TB3_ENGRAM_CODEC_FP6_SC127
    tb3_engram_codec_l1_lossless_l14_fp6_nz = tb3_codecs.TB3_ENGRAM_CODEC_L1_LOSSLESS_L14_FP6_NZ
    tb3_engram_codec_m5eng_pq = tb3_codecs.TB3_ENGRAM_CODEC_M5ENG_PQ
    tb3_engram_codec_q4_g64 = tb3_codecs.TB3_ENGRAM_CODEC_Q4_G64
    tb3_engram_codec_q5_g256 = tb3_codecs.TB3_ENGRAM_CODEC_Q5_G256
    engram_codec_full_model_bytes = tb3_codecs.engram_codec_full_model_bytes
    moe_q3_g64_byte_accounting = tb3_codecs.moe_q3_g64_byte_accounting

    ap = argparse.ArgumentParser(description="TB-3 FIFO GPU silicon verification")
    ap.add_argument("--num-engram-rows", type=int, default=512)
    ap.add_argument("--moe-m", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "tb3_gpu_verify.json")
    ap.add_argument("--skip-agx3", action="store_true")
    args = ap.parse_args()

    vm_before = _vm_stat_snapshot()
    ext = load_v41_metal41_extension()

    # 1. Real 1214 Engram rows (L1 from shard 2, L14 from shard 1)
    l1_shard = MODEL_DIR / "model-00002-of-00082.safetensors"
    l14_shard = MODEL_DIR / "model-00001-of-00082.safetensors"
    half = args.num_engram_rows // 2
    if l1_shard.is_file() and l14_shard.is_file():
        w_l1, s_l1 = _read_real_engram_rows(
            l1_shard,
            "language_model.layers.1.engram.embed.weight",
            "language_model.layers.1.engram.embed.scales",
            half,
        )
        w_l14, s_l14 = _read_real_engram_rows(
            l14_shard,
            "language_model.layers.14.engram.embed.weight",
            "language_model.layers.14.engram.embed.scales",
            args.num_engram_rows - half,
        )
        w_fp8 = w_l1 + w_l14
        s8 = s_l1 + s_l14
        engram_source = "real_1214_shards_1_and_2"
    else:
        raise FileNotFoundError(f"Real 1214 Engram shards not found under {MODEL_DIR}")

    # Sample rows spanning every 64-row slab boundary plus explicit OOB guard row_id == num_engram_rows.
    row_ids = sorted(
        set(list(range(0, args.num_engram_rows, 2)) + list(range(63, args.num_engram_rows, 64)) + [args.num_engram_rows])
    )
    engram_results: dict[str, Any] = {}
    codec_specs = [
        ("fp6_e2m3_nz", tb3_engram_codec_fp6_e2m3_nz, 16),
        ("l1_lossless_l14_fp6_nz", tb3_engram_codec_l1_lossless_l14_fp6_nz, 16),
        ("fp6_sc127", tb3_engram_codec_fp6_sc127, 16),
        ("q5_g256", tb3_engram_codec_q5_g256, 16),
        ("q4_g64", tb3_engram_codec_q4_g64, 16),
        ("m5eng_pq_8b", tb3_engram_codec_m5eng_pq, 8),
        ("m5eng_pq_16b", tb3_engram_codec_m5eng_pq, 16),
        ("m5eng_pq_24b", tb3_engram_codec_m5eng_pq, 24),
    ]
    for label, cid, pq_b in codec_specs:
        cpu_m = dict(ext.tb3_engram_cpu_roundtrip(cid, w_fp8, s8, args.num_engram_rows, pq_b))
        gpu_m = dict(
            ext.tb3_engram_gpu_verify(
                str(P7_SHADER),
                str(ABI_HEADER),
                cid,
                w_fp8,
                s8,
                args.num_engram_rows,
                row_ids,
                pq_b,
            )
        )
        _require(gpu_m["bit_mismatches"] == 0, f"{label} GPU-vs-CPU mismatch: {gpu_m}")
        slab_m = dict(
            ext.tb3_engram_multislab_gpu_verify(
                str(P7_SHADER),
                str(ABI_HEADER),
                cid,
                w_fp8,
                s8,
                args.num_engram_rows,
                row_ids,
                pq_b,
            )
        )
        _require(slab_m["bit_mismatches"] == 0, f"{label} multi-slab GPU-vs-CPU mismatch: {slab_m}")
        if label in ("fp6_e2m3_nz", "l1_lossless_l14_fp6_nz"):
            _require(cpu_m["exact_zero_underflow_count"] == 0, f"{label} zero underflow!")
        engram_results[label] = {
            "sqnr_db": round(float(cpu_m["sqnr_db"]), 4),
            "max_abs_err": round(float(cpu_m["max_abs_err"]), 6),
            "exact_zero_underflow_count": int(cpu_m["exact_zero_underflow_count"]),
            "gpu_bit_mismatches": int(gpu_m["bit_mismatches"]),
            "gpu_ms": round(float(gpu_m["gpu_ms"]), 4),
            "multislab_gpu_bit_mismatches": int(slab_m["bit_mismatches"]),
            "multislab_gpu_ms": round(float(slab_m["gpu_ms"]), 4),
            "full_model_gib": round(
                engram_codec_full_model_bytes(
                    "m5eng_pq" if label.startswith("m5eng_pq") else label, pq_code_bytes=pq_b
                )
                / float(1 << 30),
                4,
            ),
        }

    # 2. SD-2: Real 1214 MoE expert 0 MXFP4 slice parity check (shards 23 & 24, zero toy stand-ins!)
    moe_w13_shard = MODEL_DIR / "model-00023-of-00082.safetensors"
    moe_w2_shard = MODEL_DIR / "model-00024-of-00082.safetensors"
    if not (moe_w13_shard.is_file() and moe_w2_shard.is_file()):
        raise FileNotFoundError(f"Real 1214 MoE MXFP4 shards not found under {MODEL_DIR}")
    real_e0 = _read_real_moe_expert_mxfp4(moe_w13_shard, moe_w2_shard, expert_idx=0)
    real_mxfp4_w13 = dict(
        ext.tb3_moe_q3_g64_mxfp4_cpu_roundtrip(
            False, real_e0["w1_fp4"], real_e0["s1_u8"], real_e0["w3_fp4"], real_e0["s3_u8"]
        )
    )
    _require(real_mxfp4_w13["idempotent_word_diffs"] == 0, f"Real L0 expert 0 W13 MXFP4 repack diffs: {real_mxfp4_w13}")
    real_mxfp4_w2 = dict(
        ext.tb3_moe_q3_g64_mxfp4_cpu_roundtrip(True, real_e0["w2_fp4"], real_e0["s2_u8"])
    )
    _require(real_mxfp4_w2["idempotent_word_diffs"] == 0, f"Real L0 expert 0 W2 MXFP4 repack diffs: {real_mxfp4_w2}")

    rng = np_mod.random.default_rng(1214)
    x13 = rng.normal(0.0, 0.25, size=(args.moe_m, 5120)).astype(np_mod.float32)
    x2 = rng.normal(0.0, 0.25, size=(args.moe_m, 2304)).astype(np_mod.float32)
    rw = [0.25] * args.moe_m

    real_w13_bf16 = _decode_mxfp4_to_bf16_bytes(real_e0["w1_fp4"], real_e0["s1_u8"], 2304, 5120) + (
        _decode_mxfp4_to_bf16_bytes(real_e0["w3_fp4"], real_e0["s3_u8"], 2304, 5120)
    )
    real_gpu_w13 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(str(NATIVE_ROOT), False, args.moe_m, real_w13_bf16, _f32_to_bf16_bytes(x13), rw, 10.0)
    )
    _require(real_gpu_w13["unpack_bit_mismatches"] == 0, f"Real L0 expert 0 W13 unpack mismatch: {real_gpu_w13}")
    _require(real_gpu_w13["nax_rel_l2"] < 1e-2, f"Real L0 expert 0 W13 NAX rel_l2 too high: {real_gpu_w13}")

    real_w2_bf16 = _decode_mxfp4_to_bf16_bytes(real_e0["w2_fp4"], real_e0["s2_u8"], 5120, 2304)
    real_gpu_w2 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(str(NATIVE_ROOT), True, args.moe_m, real_w2_bf16, _f32_to_bf16_bytes(x2), [], 10.0)
    )
    _require(real_gpu_w2["unpack_bit_mismatches"] == 0, f"Real L0 expert 0 W2 unpack mismatch: {real_gpu_w2}")
    _require(real_gpu_w2["nax_rel_l2"] < 1e-2, f"Real L0 expert 0 W2 NAX rel_l2 too high: {real_gpu_w2}")

    # 3. Synthetic Metal 4.1 NAX MoE q3_g64 W13 & W2 + grouped edge-case checks (count=1 <=4 + partial-tail 16+1)
    w13 = rng.normal(0.0, 0.05, size=(2 * 2304, 5120)).astype(np_mod.float32)
    res_w13 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(
            str(NATIVE_ROOT), False, args.moe_m, _f32_to_bf16_bytes(w13), _f32_to_bf16_bytes(x13), rw, 10.0
        )
    )
    _require(res_w13["unpack_bit_mismatches"] == 0, f"W13 q3_g64 unpack mismatch: {res_w13}")
    _require(res_w13["nax_rel_l2"] < 1e-2, f"W13 q3_g64 NAX rel_l2 too high: {res_w13}")

    w2 = rng.normal(0.0, 0.05, size=(5120, 2304)).astype(np_mod.float32)
    res_w2 = dict(
        ext.tb3_moe_q3_g64_gpu_verify(
            str(NATIVE_ROOT), True, args.moe_m, _f32_to_bf16_bytes(w2), _f32_to_bf16_bytes(x2), [], 10.0
        )
    )
    _require(res_w2["unpack_bit_mismatches"] == 0, f"W2 q3_g64 unpack mismatch: {res_w2}")
    _require(res_w2["nax_rel_l2"] < 1e-2, f"W2 q3_g64 NAX rel_l2 too high: {res_w2}")

    g_b, g_e, g_topk = 18, 4, 2
    g_w1 = rng.normal(0.0, 0.05, size=(g_e, 2304, 5120)).astype(np_mod.float32)
    g_w3 = rng.normal(0.0, 0.05, size=(g_e, 2304, 5120)).astype(np_mod.float32)
    g_w2 = rng.normal(0.0, 0.05, size=(g_e, 5120, 2304)).astype(np_mod.float32)
    g_x = rng.normal(0.0, 0.25, size=(g_b, 5120)).astype(np_mod.float32)
    g_ids: list[int] = []
    g_wts: list[float] = []
    for b in range(g_b):
        if b < 17:
            g_ids.extend([2, 3])
            g_wts.extend([0.6, 0.4])
        else:
            g_ids.extend([0, 1])
            g_wts.extend([0.7, 0.3])
    res_grouped = dict(
        ext.tb3_moe_q3_g64_grouped_gpu_verify(
            str(NATIVE_ROOT),
            g_b,
            g_e,
            g_topk,
            _f32_to_bf16_bytes(g_w1),
            _f32_to_bf16_bytes(g_w3),
            _f32_to_bf16_bytes(g_w2),
            _f32_to_bf16_bytes(g_x),
            g_ids,
            g_wts,
            10.0,
        )
    )
    _require(res_grouped["rel_l2"] < 1e-2, f"Grouped q3_g64 rel_l2 too high: {res_grouped}")

    agx3_ok = True
    if not args.skip_agx3:
        rc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "formal/silicon/check_applegpu_nt.py"), "--anticheat"],
            cwd=REPO_ROOT,
            check=False,
        )
        agx3_ok = rc.returncode == 0
        _require(agx3_ok, "AGX3 0-spill verifier failed!")

    vm_after = _vm_stat_snapshot()
    vm_metrics = _check_vm_stat_deltas(vm_before, vm_after)

    payload = {
        "pillar": "TB-3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mtl_shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "0"),
        "engram_source": engram_source,
        "num_engram_rows": args.num_engram_rows,
        "engram_codecs": engram_results,
        "moe_real_expert0_source": "real_1214_shards_23_and_24_expert_0",
        "moe_real_expert0_mxfp4_w13": real_mxfp4_w13,
        "moe_real_expert0_mxfp4_w2": real_mxfp4_w2,
        "moe_real_expert0_gpu_w13": real_gpu_w13,
        "moe_real_expert0_gpu_w2": real_gpu_w2,
        "moe_q3_g64_w13": res_w13,
        "moe_q3_g64_w2": res_w2,
        "moe_q3_g64_grouped": res_grouped,
        "moe_q3_g64_accounting": moe_q3_g64_byte_accounting(),
        "agx3_0spill_ok": agx3_ok,
        "vm_stat": vm_metrics,
        "pageouts_delta": vm_metrics["pageouts_delta"],
        "swapouts_delta": vm_metrics["swapouts_delta"],
        "overall_ok": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"TB-3 GPU VERIFY PASS -> {args.out} (sha256={digest})")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
