#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""NP-11 Phase B Live-Silicon GPU/IO Verification Script (run strictly via FIFO + run_exclusive.sh).

Verifies on live M5 Ultra Metal 4.1 silicon (PREFERENCES_LOCKED_v29 VM invariants):
  1. `alloc_anon_mmap_nocopy_buffer()` + `MTLResidencySet` (`addResidencySet -> requestResidency`)
     via `Metal41Runtime.load_safetensors_nocache(...)` + real GPU readback (`gpu_read_u32_from_handle`)
     + exact SHA-256 weight parity against raw file read.
  2. Real checkpoint shard EOF-safe 16 KiB direct DMA (`np11_pread_eof_safe_bytes`) over
     persistent 8T IO pool (== 8 spawns) with exact SHA-256 weight parity on a deterministic
     tensor (`tensor_len >= 16384`, `abs_beg % 4 == 0`).
  3. Live-proven `pack_chunk_ecf4_neon_u64` vs `pack_chunk_ecf4_scalar` bit-exactness (0 bit diffs,
     0 BF16 decode diffs, 0 MT table/stream diffs) on real `L14` Engram rows parsed dynamically
     from safetensors index + header, using lazy persistent 28-32T pack pool.
  4. `vm_stat` dynamic page size checks: `pageouts_delta == 0`, `swapouts_delta == 0`,
     `comp_delta_gib <= 2.0`, `comp_abs_gib <= 16.0`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


def _vm_stat_snapshot() -> tuple[int, dict[str, int]]:
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    snap: dict[str, int] = {}
    for ln in out.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", ln.strip())
        if m:
            snap[m.group(1).strip()] = int(m.group(2))
    return page_size, snap


def _load_ext():
    candidates = [
        *sorted((REPO_ROOT / "build").glob("_v41_metal41_ext*.so")),
        *sorted(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime").glob(
                "_v41_metal41_ext*.so"
            )
        ),
    ]
    if not candidates:
        raise FileNotFoundError("Missing built _v41_metal41_ext*.so; run build_ext.py first")
    spec = importlib.util.spec_from_file_location("_v41_metal41_ext", candidates[0])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v41_metal41_ext"] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_st_header(path: Path) -> tuple[int, dict[str, object]]:
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + int(hdr_len), hdr


def _pick_deterministic_dma_tensor(
    data_base: int, hdr: dict[str, object]
) -> tuple[str, int, int]:
    """Select the lexicographically first tensor with 16 KiB <= len <= 64 MiB and abs_beg % 4 == 0."""
    for key in sorted(hdr):
        if key == "__metadata__":
            continue
        entry = hdr[key]
        if not isinstance(entry, dict):
            continue
        offs = entry.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            continue
        abs_beg = data_base + int(offs[0])
        abs_end = data_base + int(offs[1])
        tlen = abs_end - abs_beg
        if 16384 <= tlen <= (64 * 1024 * 1024) and (abs_beg % 4) == 0:
            return key, abs_beg, abs_end
    raise AssertionError("No deterministic tensor with 16 KiB <= len <= 64 MiB and 4-byte aligned offset found")


def main() -> int:
    ap = argparse.ArgumentParser(description="NP-11 Phase B GPU/IO verification harness")
    ap.add_argument("--out-json", default="artifacts/np11_phase_b_verify.json")
    ap.add_argument("--engram-rows", type=int, default=65536)
    ap.add_argument("--engram-row-start", type=int, default=100_000_000)
    args = ap.parse_args()

    page_size, vm_before = _vm_stat_snapshot()
    ext = _load_ext()
    t0 = time.perf_counter()

    # 1. Real shard SHA-256 weight parity via EOF-safe mapped_len 16 KiB direct DMA
    # Use shard 05 (data_base=4512, 4-byte aligned; shard 03 has odd data_base=3943).
    dma_shard_name = "model-00005-of-00082.safetensors"
    dma_shard = CHECKPOINT_DIR / dma_shard_name
    fsize_dma = dma_shard.stat().st_size
    data_base_dma, hdr_dma = _parse_st_header(dma_shard)
    target_key, abs_beg, abs_end = _pick_deterministic_dma_tensor(data_base_dma, hdr_dma)
    tensor_len = abs_end - abs_beg
    with open(dma_shard, "rb") as f:
        f.seek(abs_beg)
        ref_bytes = f.read(tensor_len)
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()
    expected_u32 = struct.unpack("<I", ref_bytes[:4])[0]

    dma_res = ext.np11_pread_eof_safe_bytes(str(dma_shard), abs_beg, abs_end, fsize_dma)
    dma_sha = hashlib.sha256(dma_res["payload"]).hexdigest()
    assert dma_sha == ref_sha, f"SHA-256 mismatch: {dma_sha} != {ref_sha}"
    assert int(dma_res["tail_nonzero"]) == 0
    assert int(dma_res["io_pool_spawns"]) == 8

    # 2. Real L14 Engram rows NEON u64 vs scalar parity (parsed dynamically from index + header!)
    idx = json.loads((CHECKPOINT_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    w_key = "language_model.layers.14.engram.embed.weight"
    s_key = "language_model.layers.14.engram.embed.scales"
    w_shard_name = idx["weight_map"][w_key]
    s_shard_name = idx["weight_map"][s_key]
    assert w_shard_name == s_shard_name, f"Unexpected split Engram shards: {w_shard_name} vs {s_shard_name}"
    engram_shard = CHECKPOINT_DIR / w_shard_name
    engram_fsize = engram_shard.stat().st_size
    engram_base, engram_hdr = _parse_st_header(engram_shard)
    w_entry = engram_hdr[w_key]
    s_entry = engram_hdr[s_key]
    assert isinstance(w_entry, dict) and isinstance(s_entry, dict)
    total_engram_rows = int(w_entry["shape"][0])
    nrows = int(args.engram_rows)
    row_start = int(args.engram_row_start)
    assert row_start >= 0 and row_start + nrows <= total_engram_rows

    w_off = engram_base + int(w_entry["data_offsets"][0]) + row_start * 256
    s_off = engram_base + int(s_entry["data_offsets"][0]) + row_start * 8
    w_res = ext.np11_pread_eof_safe_bytes(str(engram_shard), w_off, w_off + nrows * 256, engram_fsize)
    s_res = ext.np11_pread_eof_safe_bytes(str(engram_shard), s_off, s_off + nrows * 8, engram_fsize)
    pack_res = ext.np11_verify_ecf4_neon_vs_scalar(
        w_res["payload"], s_res["payload"], nrows, 119, 120, 28
    )
    assert int(pack_res["bit_diffs"]) == 0
    assert int(pack_res["decode_diffs"]) == 0
    assert int(pack_res["mt_huff_diffs"]) == 0

    # 3. Live Metal 4.1 NoCopy + munmap deallocator + MTLResidencySet + GPU readback parity
    rt = ext.Metal41Runtime()
    try:
        assert rt.is_ready(), rt.init_error()
        load_h = rt.load_safetensors_nocache(str(dma_shard), [target_key], 64 * 1024 * 1024, -1, 0)
        try:
            assert load_h.is_resident
            assert load_h.tensor_count == 1
            tinfo = load_h.tensors[0]
            buf_idx = int(tinfo["buffer_index"])
            buf_off = int(tinfo["buffer_offset"])
            loaded_bytes = load_h.read_bytes(buf_idx, buf_off, tensor_len)
            loaded_sha = hashlib.sha256(loaded_bytes).hexdigest()
            assert loaded_sha == ref_sha, f"NoCopy buffer SHA-256 mismatch: {loaded_sha} != {ref_sha}"
            # Also verify raw handle SHA-256 from aligned byte 0 matches aligned_min..abs_end
            aligned_min = abs_beg & ~(16384 - 1)
            tail_span = abs_end - aligned_min
            with open(dma_shard, "rb") as f:
                f.seek(aligned_min)
                ref_tail_sha = hashlib.sha256(f.read(tail_span)).hexdigest()
            assert load_h.sha256_hex(buf_idx, tail_span) == ref_tail_sha
            # Real GPU compute readback from resident NoCopy buffer
            gpu_u32 = int(rt.gpu_read_u32_from_handle(load_h, buf_idx, buf_off))
            assert gpu_u32 == expected_u32, f"GPU readback mismatch: {gpu_u32:#x} != {expected_u32:#x}"
        finally:
            load_h.close()
    finally:
        rt.close()

    page_size_after, vm_after = _vm_stat_snapshot()
    assert page_size_after == page_size
    pageouts_delta = vm_after.get("Pageouts", 0) - vm_before.get("Pageouts", 0)
    swapouts_delta = vm_after.get("Swapouts", 0) - vm_before.get("Swapouts", 0)
    comp_before = vm_before.get("Pages occupied by compressor", 0)
    comp_after = vm_after.get("Pages occupied by compressor", 0)
    comp_delta_gib = ((comp_after - comp_before) * page_size) / float(1 << 30)
    comp_abs_gib = (comp_after * page_size) / float(1 << 30)
    assert pageouts_delta == 0, f"Non-zero pageouts delta: {pageouts_delta}"
    assert swapouts_delta == 0, f"Non-zero swapouts delta: {swapouts_delta}"
    assert comp_delta_gib <= 2.0, f"Compressor delta exceeded 2.0 GiB: {comp_delta_gib:.3f} GiB"
    assert comp_abs_gib <= 16.0, f"Compressor abs exceeded 16.0 GiB: {comp_abs_gib:.3f} GiB"

    report = {
        "pillar": "NP-11",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "vm_page_size": page_size,
        "dma_shard": dma_shard_name,
        "dma_tensor": target_key,
        "dma_tensor_bytes": tensor_len,
        "dma_sha256": dma_sha,
        "ref_sha256": ref_sha,
        "dma_sha256_match": dma_sha == ref_sha,
        "nocopy_buf_sha256_match": loaded_sha == ref_sha,
        "gpu_readback_u32_hex": f"{gpu_u32:#010x}",
        "gpu_readback_match": gpu_u32 == expected_u32,
        "io_pool_spawns": int(dma_res["io_pool_spawns"]),
        "engram_shard": w_shard_name,
        "engram_row_start": row_start,
        "engram_rows_verified": nrows,
        "neon_vs_scalar_bit_diffs": int(pack_res["bit_diffs"]),
        "neon_decode_diffs": int(pack_res["decode_diffs"]),
        "mt_huff_diffs": int(pack_res["mt_huff_diffs"]),
        "pack_pool_spawns": int(pack_res["pack_pool_spawns"]),
        "pageouts_delta": pageouts_delta,
        "swapouts_delta": swapouts_delta,
        "comp_delta_gib": round(comp_delta_gib, 4),
        "comp_abs_gib": round(comp_abs_gib, 4),
        "ok": True,
    }
    out_p = REPO_ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
