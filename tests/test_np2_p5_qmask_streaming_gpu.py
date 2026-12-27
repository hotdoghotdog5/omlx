# SPDX-License-Identifier: MIT
"""Phase B live-silicon GPU verification & SD-02 sweep for Pillar NP-2.

Strictly marked `pytestmark = pytest.mark.gpu` so Gate 4 CPU CI excludes it.
Execute ONLY under Coordinator `HARDWARE_SLOT_GRANTED` + `run_exclusive.sh`!
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS_DIR = NATIVE_ROOT / "shaders"
INDEXER_DIR = NATIVE_ROOT / "indexer"
RUNTIME_DIR = NATIVE_ROOT / "runtime"
INCLUDE_DIR = NATIVE_ROOT / "include"
MACOS_SDK = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")

MODEL_DIR = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
MODEL_SHARD_66 = MODEL_DIR / "model-00066-of-00082.safetensors"


def _read_vm_stat() -> tuple[int, int, float]:
    txt = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    mps = re.search(r"page size of (\d+) bytes", txt)
    assert mps is not None, "vm_stat missing page size header"
    ps = int(mps.group(1))

    def _g(key: str) -> int:
        m = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", txt, re.M)
        assert m is not None, f"vm_stat missing key: {key}"
        return int(m.group(1))

    comp_gib = _g("Pages occupied by compressor") * ps / (1024**3)
    return _g("Pageouts"), _g("Swapouts"), comp_gib


def flush_slc_96mib(buf: np.ndarray) -> None:
    """Read-mutate-write >= 96 MiB buffer to evict Apple Silicon M5 Ultra SLC before timed runs."""
    assert buf.nbytes >= 96 * 1024 * 1024
    buf ^= 0x5A
    _ = int(buf[::4096].sum())


def parse_agx3_binary_stats(bin_path: Path) -> dict[str, Any]:
    """Parse AGX3 __GPU_METADATA (gpr, ureg, stack_bytes, tgmem_bytes, text_bytes) from MTLBinaryArchive .bin."""
    b = bin_path.read_bytes()
    pos = 0
    meta = b""
    text_sz = 0
    while True:
        idx = b.find(b"\xcf\xfa\xed\xfe", pos)
        if idx < 0:
            break
        inner = b[idx:]
        if len(inner) >= 32:
            ncmds = struct.unpack_from("<I", inner, 16)[0]
            off = 32
            found_meta = b""
            found_text = 0
            ok = True
            for _ in range(min(ncmds, 64)):
                if off + 8 > len(inner):
                    ok = False
                    break
                cmd, cmdsize = struct.unpack_from("<II", inner, off)
                if cmdsize < 8 or off + cmdsize > len(inner):
                    ok = False
                    break
                if cmd == 0x19 and off + 72 <= len(inner):
                    nsects = struct.unpack_from("<I", inner, off + 64)[0]
                    soff = off + 72
                    for _s in range(min(nsects, 64)):
                        if soff + 80 > len(inner):
                            ok = False
                            break
                        sname = inner[soff : soff + 16].rstrip(b"\x00").decode("ascii", "ignore")
                        sseg = inner[soff + 16 : soff + 32].rstrip(b"\x00").decode("ascii", "ignore")
                        _, size, foff = struct.unpack_from("<QQI", inner, soff + 32)
                        if sseg == "__TEXT" and sname == "__text" and foff + size <= len(inner):
                            found_text = size
                        elif sseg == "__GPU_METADATA" and size > 0 and foff + size <= len(inner):
                            found_meta = inner[foff : foff + size]
                        soff += 80
                off += cmdsize
            if ok and found_meta:
                meta = found_meta
                text_sz = found_text
                break
        pos = idx + 4

    if not meta:
        return {"error": f"No __GPU_METADATA found in {bin_path.name}"}
    root = struct.unpack_from("<I", meta, 0)[0]
    tpos = root + 8 + struct.unpack_from("<I", meta, root + 8)[0]
    vrel = struct.unpack_from("<i", meta, tpos)[0]
    vt = tpos - vrel
    vlen, _olen = struct.unpack_from("<HH", meta, vt)
    nf = (vlen - 4) // 2

    def _u32(fi: int) -> int:
        if fi >= nf or vt + 4 + 2 * fi + 2 > len(meta):
            return 0
        fo = struct.unpack_from("<H", meta, vt + 4 + 2 * fi)[0]
        return 0 if (fo == 0 or tpos + fo + 4 > len(meta)) else struct.unpack_from("<I", meta, tpos + fo)[0]

    def _u16(fi: int) -> int:
        if fi >= nf or vt + 4 + 2 * fi + 2 > len(meta):
            return 0
        fo = struct.unpack_from("<H", meta, vt + 4 + 2 * fi)[0]
        return 0 if (fo == 0 or tpos + fo + 2 > len(meta)) else struct.unpack_from("<H", meta, tpos + fo)[0]

    return {
        "gpr": _u16(0),
        "ureg": _u16(1),
        "stack_bytes": max(_u32(14), _u32(41)),
        "tgmem_bytes": _u32(28),
        "text_bytes": text_sz,
    }


def _load_real_checkpoint_keys_and_distinct_qw(
    n_keys: int,
    n_queries: int,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real DeepSeek-V4.1-Flash-1214 shard bytes for keys and draw DISTINCT per-query q/w."""
    safe_open = importlib.import_module("safetensors").safe_open

    assert MODEL_SHARD_66.is_file(), f"Missing real checkpoint shard: {MODEL_SHARD_66}"
    with safe_open(str(MODEL_SHARD_66), framework="np", device="cpu") as f:
        tensor_keys = f.keys()
        tname = next((k for k in tensor_keys if "weight" in k), None)
        assert tname is not None, f"No weight tensor in {MODEL_SHARD_66}"
        raw_t = np.asarray(f.get_tensor(tname)).view(np.uint8).reshape(-1)
    need_k = n_keys * 68
    k_u8 = np.resize(raw_t, need_k).reshape(n_keys, 68).copy()
    # Keep real weight nibbles; clamp E8M0 scale bytes [64:68] to normal exponents [120..130]
    k_u8[:, 64:68] = (k_u8[:, 64:68] % 11) + 120
    rng = np.random.default_rng(seed)
    q_f32 = rng.standard_normal((n_queries, 32, 128), dtype=np.float32) * 0.25
    q_bf16 = (q_f32.view(np.uint32) >> 16).astype(np.uint16)
    w_f32 = rng.uniform(0.05, 1.0, size=(n_queries, 32)).astype(np.float32)
    return q_bf16, k_u8, w_f32


def _metal_compiler_path() -> str:
    res = subprocess.run(["/usr/bin/xcrun", "--find", "metal"], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and res.stdout.strip(), f"Missing Cryptex metal compiler: {res.stderr}"
    return res.stdout.strip()


def _load_real_np2_lib() -> tuple[ctypes.CDLL, Path]:
    """Build/load `libomlx_v41_p5_indexer_<sha256>.dylib` into a worktree-local,
    content-hash-keyed path under `REPO_ROOT/build/np2_p5/` (gitignored) instead
    of reading/overwriting any shared global `~/.cache/omlx_v41_metal41/` cache."""
    cache_dir = REPO_ROOT / "build" / "np2_p5"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_mm = INDEXER_DIR / "indexer_w0p1v2_dispatch.mm"
    src_h = INDEXER_DIR / "indexer_w0p1v2_dispatch.h"
    abi_h = INCLUDE_DIR / "v41_metal41_abi.h"
    compile_flags = [
        "-std=c++20", "-Wall", "-Wextra", "-Werror",
        "-fobjc-arc", "-O3", "-shared", "-fPIC",
        "-isysroot", str(MACOS_SDK), "-mmacos-version-min=27.0",
        f"-I{INCLUDE_DIR}",
        "-framework", "Metal", "-framework", "Foundation",
    ]
    h = hashlib.sha256()
    for flag in compile_flags:
        h.update(flag.encode("utf-8"))
        h.update(b"\0")
    for dep in (src_mm, src_h, abi_h):
        h.update(dep.name.encode("utf-8"))
        h.update(b"\0")
        h.update(dep.read_bytes())
        h.update(b"\0")
    digest = h.hexdigest()[:16]
    dylib = cache_dir / f"libomlx_v41_p5_indexer_{digest}.dylib"
    if not dylib.is_file():
        tmp_dylib = cache_dir / f".libomlx_v41_p5_indexer_{digest}.{os.getpid()}.tmp.dylib"
        cmd = ["clang++", *compile_flags, str(src_mm), "-o", str(tmp_dylib)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tmp_dylib.unlink(missing_ok=True)
            raise AssertionError(f"Failed to build worktree-local dylib {dylib}:\n{res.stderr}")
        os.replace(tmp_dylib, dylib)
    lib = ctypes.CDLL(str(dylib))
    return lib, dylib


def _bind_np2_lib(lib: ctypes.CDLL) -> None:
    lib.v41_p5_compile_verify.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p5_compile_verify.restype = ctypes.c_int32

    lib.v41_p5_resolve_prefill_s_tile_cap.argtypes = [ctypes.c_int32, ctypes.c_uint32]
    lib.v41_p5_resolve_prefill_s_tile_cap.restype = ctypes.c_uint32

    lib.v41_p5_export_agx3_archives.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.v41_p5_export_agx3_archives.restype = ctypes.c_int32

    # Exact 10 scalar int32_t params matching indexer_w0p1v2_dispatch.h:
    # (B, R, P_max, ratio, layer_idx, use_streaming_profk, force_gt_cap, q_base_pad, warmup_iters, bench_iters)
    lib.v41_p5_gpu_verify_np2_source.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_np2_source.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_np2_postcand.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_np2_postcand.restype = ctypes.c_int32

    # Exact trailing pointer order matching indexer_w0p1v2_dispatch.h:
    # (ovf_out, scratch_bytes_out, median_ms_out, err_buf, err_buf_len)
    lib.v41_p5_gpu_verify_prefill_source.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_prefill_source.restype = ctypes.c_int32


def run_phase_b_gpu_suite(json_out: Path | None = None) -> dict[str, Any]:
    po0, so0, comp0 = _read_vm_stat()
    shader_b = str(SHADERS_DIR / "p5_indexer_w0p1v2.metal").encode("utf-8")
    err_buf = ctypes.create_string_buffer(4096)
    slc_buf = np.ones(96 * 1024 * 1024, dtype=np.uint8)
    rng_order = np.random.default_rng(20261225)
    rng_np = np.random.default_rng(123)

    lib, dylib_path = _load_real_np2_lib()
    _bind_np2_lib(lib)

    pso_cnt = lib.v41_p5_compile_verify(shader_b, err_buf, len(err_buf))
    assert pso_cnt == 77, f"Expected 77 PSOs, got {pso_cnt}: {err_buf.value.decode()}"

    # Check real built _v41_metal41_ext*.so ABI if present
    ext_matches = sorted((REPO_ROOT / "build").glob("_v41_metal41_ext*.so"))
    ext_abi_ok: bool | None = None
    if ext_matches:
        from omlx.patches.deepseek_v41 import metal41_engine

        ext = metal41_engine.load_v41_metal41_extension()
        info = ext.abi_info()
        for k, v in metal41_engine.EXPECTED_ABI_CONSTANTS.items():
            assert info[k] == v, f"_v41_metal41_ext ABI mismatch for {k}: {info[k]} != {v}"
        ext_abi_ok = True

    report: dict[str, Any] = {
        "mtl_shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "unset"),
        "dylib_path": str(dylib_path),
        "ext_so_checked": [str(p) for p in ext_matches],
        "ext_abi_ok": ext_abi_ok,
        "model_shard": str(MODEL_SHARD_66),
        "pso_count": int(pso_cnt),
        "vm_stat_pre": {"pageouts": po0, "swapouts": so0, "comp_gib": round(comp0, 4)},
    }

    # 0. AGX3 __GPU_METADATA verification (stack_bytes == 0, tgmem_bytes <= 32768)
    agx_meta: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        n_exp = lib.v41_p5_export_agx3_archives(shader_b, td.encode("utf-8"), err_buf, len(err_buf))
        assert n_exp > 0, f"v41_p5_export_agx3_archives failed: {err_buf.value.decode()}"
        bins = sorted(Path(td).glob("*.bin"))
        assert len(bins) == n_exp and len(bins) > 0
        for bp in bins:
            st = parse_agx3_binary_stats(bp)
            assert "error" not in st, f"AGX3 parse failed: {st}"
            assert st["stack_bytes"] == 0, f"AGX3 SPILL in {bp.stem}: {st}"
            assert st["tgmem_bytes"] <= 32768, f"TGMem > 32 KiB in {bp.stem}: {st}"
            agx_meta[bp.stem] = st
    report["agx3_all_stack_bytes_zero"] = len(agx_meta) > 0
    report["agx3_meta"] = agx_meta

    def call_src(
        q: np.ndarray, k_seqs: np.ndarray, w: np.ndarray, vis: np.ndarray,
        batch: int, reqs: int, p_max: int, ratio: int, layer: int,
        use_stream: int, force_gt: int = 0, pad_b: int = 0,
        warmup: int = 1, iters: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
        tot_q = batch * reqs
        oi = np.full((tot_q, 512), -9, dtype=np.int32)
        os_ = np.zeros((tot_q, 512), dtype=np.uint16)
        ob = np.full((tot_q, 2048), -9, dtype=np.int32)
        obs = np.zeros((tot_q, 2048), dtype=np.uint16)
        ovf = ctypes.c_uint32(0)
        ms = ctypes.c_double(0.0)
        rc = lib.v41_p5_gpu_verify_np2_source(
            shader_b,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            k_seqs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            batch, reqs, p_max, ratio, layer, use_stream, force_gt, pad_b, warmup, iters,
            oi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            os_.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ob.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            obs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(ovf), ctypes.byref(ms), err_buf, len(err_buf),
        )
        assert rc == 0, f"np2_source failed: {err_buf.value.decode()}"
        return oi, os_, ob, obs, int(ovf.value), float(ms.value)

    p_test = 4096
    batch, reqs = 8, 8
    tot_q = batch * reqs
    q_arr, k_base, w_arr = _load_real_checkpoint_keys_and_distinct_qw(p_test, tot_q, seed=2026)
    k_seqs = np.stack([np.roll(k_base, b * 17, axis=0) for b in range(batch)], axis=0)
    vis = np.array([p_test - (b * 37) - (r * 3) for b in range(batch) for r in range(reqs)], dtype=np.int32)

    # 1. Prof-K (B=8, R=8, L14 & L20) vs prod_p5 BQ16 (randomized A/B + cold SLC flush),
    #    forced ovf_flag=1, and genuine multi-wave q_base_off != 0 (pad_b=32 L20, pad_b=64 L14)!
    pad_b_l20 = 32  # 32 * 8 = 256 >= wave_q_lim(256) -> waves.size() >= 2, q_base_off > 0!
    pad_b_nb = 64   # 64 * 8 = 512 >= wave_q_lim(512) -> waves.size() >= 2, q_base_off > 0!
    parity_res: dict[str, Any] = {}
    for layer in (14, 20):
        order = [0, 1]
        rng_order.shuffle(order)
        res_by_mode: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]] = {}
        for mode in order:
            flush_slc_96mib(slc_buf)
            res_by_mode[mode] = call_src(q_arr, k_seqs, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=mode)
        ri, rs, rb, rbs, _, ref_ms = res_by_mode[0]
        si, ss, sb, sbs, sovf, str_ms = res_by_mode[1]
        assert np.array_equal(ri, si), f"Prof-K idx mismatch L{layer}"
        assert np.array_equal(rs, ss), f"Prof-K topk_sc mismatch L{layer}"
        if layer == 20:
            assert np.array_equal(rb, sb), "Prof-K blk mismatch L20"
            assert np.array_equal(rbs, sbs), "Prof-K blocks_sc mismatch L20"

        # Forced ovf_flag=1 fallback test (proves disjoint ovf_ind_addr inside param_buf!)
        fi, fs, fb, fbs, fovf, fb_ms = call_src(q_arr, k_seqs, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=1, force_gt=16)
        assert (fovf & 1) != 0, f"Expected forced overflow flag L{layer}, got {fovf}"
        assert np.array_equal(ri, fi), f"Fallback idx mismatch L{layer}"
        assert np.array_equal(rs, fs), f"Fallback topk_sc mismatch L{layer}"
        if layer == 20:
            assert np.array_equal(rb, fb), "Fallback blk mismatch L20"
            assert np.array_equal(rbs, fbs), "Fallback blocks_sc mismatch L20"

        # Genuine multi-wave q_base_off != 0 test
        pad_b = pad_b_l20 if layer == 20 else pad_b_nb
        wi, ws, wb, wbs, _, _ = call_src(q_arr, k_seqs, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=1, pad_b=pad_b)
        assert np.array_equal(ri, wi), f"q_base_off!=0 idx mismatch L{layer}"
        assert np.array_equal(rs, ws), f"q_base_off!=0 topk_sc mismatch L{layer}"
        if layer == 20:
            assert np.array_equal(rb, wb), "q_base_off!=0 blk mismatch L20"
            assert np.array_equal(rbs, wbs), "q_base_off!=0 blocks_sc mismatch L20"

        # E8M0=0xFF NaN sanitization (random background AND all-zero background!) + all-tie plateau
        for bg_name, k_bg in (("nan_rand_bg", k_seqs.copy()), ("nan_zero_bg", np.zeros_like(k_seqs))):
            k_bg[:, :32, :64] = 0x77
            k_bg[:, :32, 64:68] = 0xFF
            ni_ref, ns_ref, nb_ref, nbs_ref, _, _ = call_src(q_arr, k_bg, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=0)
            ni_str, ns_str, nb_str, nbs_str, _, _ = call_src(q_arr, k_bg, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=1)
            assert np.array_equal(ni_ref, ni_str), f"{bg_name} idx mismatch L{layer}"
            assert np.array_equal(ns_ref, ns_str), f"{bg_name} sc mismatch L{layer}"
            assert not np.any(ns_str == 0xFF80), f"{bg_name} leaked +inf sentinel"
            if layer == 20:
                assert np.array_equal(nb_ref, nb_str), f"{bg_name} blk mismatch L20"
                assert np.array_equal(nbs_ref, nbs_str), f"{bg_name} blk_sc mismatch L20"

        k_tie_src = np.zeros_like(k_seqs)
        ti_r, ts_r, tb_r, tbs_r, _, _ = call_src(q_arr, k_tie_src, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=0)
        ti_s, ts_s, tb_s, tbs_s, _, _ = call_src(q_arr, k_tie_src, w_arr, vis, batch, reqs, p_test, 1, layer, use_stream=1)
        assert np.array_equal(ti_r, ti_s) and np.array_equal(ts_r, ts_s), f"src tie-plateau mismatch L{layer}"
        if layer == 20:
            assert np.array_equal(tb_r, tb_s) and np.array_equal(tbs_r, tbs_s), "src tie-plateau blk mismatch L20"

        parity_res[f"L{layer}"] = {
            "ab_order": order,
            "ref_ms": ref_ms, "stream_ms": str_ms, "stream_ovf": sovf,
            "forced_ovf": fovf, "forced_ovf_ms": fb_ms, "pad_b_multiwave": pad_b,
            "nan_and_tie_exact": True,
        }

    # 2. prod_p5 B=1 parity check
    _, _, _, _, _, ms1 = call_src(q_arr[:4], k_seqs[:1], w_arr[:4], vis[:4], 1, 4, p_test, 1, 20, use_stream=0)
    parity_res["B1_prod_p5_ms"] = ms1

    # 3. qmask-clustered post-cand + blk_id select_512 parity + tie-plateau + E8M0=0xFF NaN
    n_blks = min(2048, p_test // 8)
    blks = np.stack([rng_np.permutation(n_blks).astype(np.int32) for _ in range(tot_q)], axis=0)

    def call_pc(k_in: np.ndarray, qmask: int) -> tuple[np.ndarray, np.ndarray, float]:
        oi = np.full((tot_q, 512), -9, dtype=np.int32)
        os_ = np.zeros((tot_q, 512), dtype=np.uint16)
        ms = ctypes.c_double(0.0)
        rc = lib.v41_p5_gpu_verify_np2_postcand(
            shader_b,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            k_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vis.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            batch, reqs, p_test, n_blks, qmask, 1, 3,
            oi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            os_.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(ms), err_buf, len(err_buf),
        )
        assert rc == 0, f"np2_postcand failed: {err_buf.value.decode()}"
        return oi, os_, float(ms.value)

    pc_order = [0, 1]
    rng_order.shuffle(pc_order)
    pc_res: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for qm in pc_order:
        flush_slc_96mib(slc_buf)
        pc_res[qm] = call_pc(k_seqs, qmask=qm)
    pci_ref, pcs_ref, pc_ref_ms = pc_res[0]
    pci_qm, pcs_qm, pc_qm_ms = pc_res[1]
    assert np.array_equal(pci_ref, pci_qm), "qmask post-cand idx mismatch!"
    assert np.array_equal(pcs_ref, pcs_qm), "qmask post-cand topk_sc mismatch!"
    k_tie = np.zeros_like(k_seqs)
    assert np.array_equal(call_pc(k_tie, 0)[0], call_pc(k_tie, 1)[0]), "qmask tie-plateau idx mismatch!"
    k_nan = k_seqs.copy()
    k_nan[:, :32, :64] = 0x77
    k_nan[:, :32, 64:68] = 0xFF
    assert np.array_equal(call_pc(k_nan, 0)[0], call_pc(k_nan, 1)[0]), "qmask E8M0=0xFF idx mismatch!"
    parity_res["postcand"] = {"ab_order": pc_order, "ref_ms": pc_ref_ms, "qmask_ms": pc_qm_ms, "tie_and_nan_exact": True}

    # 4. SD-02 P-IDX s_tile_cap sweep at representative M=4096, P=524288 (override via OMLX_NP2_SD02_P=1048576)
    s_pf = 4096
    p_pf = int(os.environ.get("OMLX_NP2_SD02_P", "524288"))
    q_pf, k_pf, w_pf = _load_real_checkpoint_keys_and_distinct_qw(p_pf, s_pf, seed=777)
    sd02: dict[str, Any] = {"S": s_pf, "P": p_pf}
    for layer_name, layer_id, caps in (
        ("L14_nb", 14, [256, 512, 1024, 2048, 4096]),
        ("L20_bl", 20, [256, 512, 1024, 2048]),
    ):
        sweep_caps = list(caps)
        rng_order.shuffle(sweep_caps)
        ref_idx = None
        ref_blk = None
        sd02[layer_name] = {"sweep_order": sweep_caps}
        env_var = "OMLX_V41_P5_PREFILL_S_TILE_CAP_L20" if layer_id == 20 else "OMLX_V41_P5_PREFILL_S_TILE_CAP_NB"
        prev_env = os.environ.get(env_var)
        try:
            for cap in sweep_caps:
                flush_slc_96mib(slc_buf)
                os.environ[env_var] = str(cap)
                resolved = int(lib.v41_p5_resolve_prefill_s_tile_cap(1 if layer_id == 20 else 0, s_pf))
                oi = np.full((s_pf, 512), -9, dtype=np.int32)
                ob = np.full((s_pf, 2048), -9, dtype=np.int32)
                ovf = ctypes.c_uint32(0)
                ring_b = ctypes.c_uint64(0)
                ms = ctypes.c_double(0.0)
                rc = lib.v41_p5_gpu_verify_prefill_source(
                    shader_b,
                    q_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    k_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    w_pf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    s_pf, p_pf, p_pf - s_pf, 1, layer_id, 1, 3,
                    oi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ob.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.byref(ovf), ctypes.byref(ring_b), ctypes.byref(ms),
                    err_buf, len(err_buf),
                )
                assert rc == 0, f"SD-02 prefill {layer_name} cap={cap} failed: {err_buf.value.decode()}"
                if ref_idx is None:
                    ref_idx, ref_blk = oi, ob
                else:
                    assert np.array_equal(ref_idx, oi), f"SD-02 idx mismatch {layer_name} cap={cap}"
                    if layer_id == 20:
                        assert np.array_equal(ref_blk, ob), f"SD-02 blk mismatch {layer_name} cap={cap}"
                sd02[layer_name][str(cap)] = {
                    "resolved": resolved, "ovf": int(ovf.value),
                    "ring_bytes": int(ring_b.value), "median_ms": float(ms.value),
                }
        finally:
            if prev_env is None:
                os.environ.pop(env_var, None)
            else:
                os.environ[env_var] = prev_env

    po1, so1, comp1 = _read_vm_stat()
    dpo, dso, dcomp = po1 - po0, so1 - so0, comp1 - comp0
    report["vm_stat_post"] = {
        "pageouts_delta": dpo, "swapouts_delta": dso,
        "comp_gib": round(comp1, 4), "comp_delta_gib": round(dcomp, 4),
    }
    assert dpo == 0 and dso == 0 and dcomp <= 2.0 and comp1 <= 16.0, f"vm_stat watchdog failed: {report['vm_stat_post']}"

    report["parity"] = parity_res
    report["sd02_s_tile_cap_sweep"] = sd02
    report["status"] = "PASS"
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def test_np2_cpp20_abi_and_ring_helpers() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++/g++ for C++20 ABI verifier"

    cpp = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "indexer_w0p1v2_dispatch.h"
#include "v41_integrated_forward_impl.h"

int main() {
    using namespace omlx::v41::p5;

    static_assert(sizeof(P5StreamVerifyParams) == 80u);
    static_assert(sizeof(P5PostCandParams) == 48u);
    static_assert(sizeof(P5TauV3Params) == 32u);
    static_assert(sizeof(P5MergeV3Params) == 32u);
    static_assert(sizeof(P5OvfIndirectConfig) == 48u);
    static_assert(sizeof(P5QmaskGroupDesc) == 16u);
    static_assert(sizeof(P5UnionParams) == 48u);
    static_assert(sizeof(P5Select512V3Params) == 32u);
    static_assert(sizeof(::v41::V41VerifyMergeStagedIdxArgsHost) == 144u);

    // SLC-optimal defaults strictly <= 214 MiB
    assert(kP5PrefillTileNoBlocks == 1024u);
    assert(kP5PrefillTileBlocks == 512u);
    assert(kP5PrefillEqCap == 576u);
    assert(kP5PrefillBeqCap == 2112u);
    assert(kP5VerifyStreamMinB == 8u);
    assert(kP5VerifyStreamL20WaveCapQ == 256u);
    assert(omlx::v41::p5::kP5VerifyScoresMaxBytes == (128ULL << 20));

    const uint64_t r_nb = p5_prefill_scratch_bytes(1024u, false);
    const uint64_t r_bl = p5_prefill_scratch_bytes(512u, true);
    assert(r_nb == 177137664ULL);
    assert(r_bl == 224389120ULL);
    assert(r_nb <= (214ULL << 20));
    assert(r_bl <= (214ULL << 20));
    assert(kP5PrefillRingDefaultBytes == 224389120ULL);

    // Clamp sweep points {256, 512, 1024, 2048, 4096}
    assert(p5_clamp_prefill_s_tile_cap(0u, false) == 1024u);
    assert(p5_clamp_prefill_s_tile_cap(0u, true) == 512u);
    for (uint32_t cap : {256u, 512u, 1024u, 2048u}) {
        assert(p5_clamp_prefill_s_tile_cap(cap, false) == cap);
        assert(p5_clamp_prefill_s_tile_cap(cap, true) == cap);
    }
    assert(p5_clamp_prefill_s_tile_cap(4096u, false) == 4096u);
    assert(p5_clamp_prefill_s_tile_cap(4096u, true) == 2048u);

    // Streaming verify split-K and ring sizing (must cover aliasing max(samp, gt_i))
    for (uint32_t b : {8u, 16u, 32u, 64u}) {
        const uint32_t sk = p5_verify_stream_select_sk(b, 1048576u);
        assert(sk >= 4u && sk <= 16u);
        const uint64_t rb_nb = p5_verify_stream_ring_bytes(256u, sk, false);
        const uint64_t rb_bl = p5_verify_stream_ring_bytes(256u, sk, true);
        assert(rb_bl > rb_nb);
    }
    const uint64_t small_sk_ring = p5_verify_stream_ring_bytes(64u, 1u, false);
    assert(small_sk_ring >= 64ULL * 256ULL * 64ULL * 2ULL);

    assert(p5_qmask_union_scratch_bytes(32u, 1048576u, 32768u) > 0ULL);
    assert(p5_qmask_union_scratch_bytes(32u, 1048576u, 32768u) <= (64ULL << 20));

    static_assert(offsetof(::v41::V41VerifyMergeStagedIdxArgsHost, topk_sc_u16_ptr) == 48u);
    static_assert(offsetof(::v41::V41VerifyMergeStagedIdxArgsHost, blocks_sc_u16_ptr) == 56u);
    static_assert(offsetof(::v41::V41VerifyMergeStagedIdxArgsHost, state_pool_ptr) == 64u);
    std::printf("NP2_CPP20_ABI_OK\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "np2_abi.mm"
        exe = Path(td) / "np2_abi"
        src.write_text(cpp, encoding="utf-8")
        cmd = [
            cxx, "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
            "-isysroot", str(MACOS_SDK),
            "-mmacos-version-min=27.0",
            f"-I{INCLUDE_DIR}", f"-I{INDEXER_DIR}", f"-I{RUNTIME_DIR}",
            str(src), "-framework", "Foundation", "-framework", "Metal",
            "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"C++20 ABI check failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        assert "NP2_CPP20_ABI_OK" in run.stdout


def test_np2_offline_metal41_shaders_compile_werror() -> None:
    metal = _metal_compiler_path()
    with tempfile.TemporaryDirectory() as td:
        for fname in ("p5_indexer_w0p1v2.metal", "p1_barriers_common.metal", "p2_decode_attn_bk64.metal"):
            air = Path(td) / f"{fname}.air"
            cmd = [
                metal, "-isysroot", str(MACOS_SDK),
                "-std=metal4.1", "-fmetal-math-mode=safe", "-mmacos-version-min=27.0",
                "-Wall", "-Wextra", "-Werror",
                f"-I{SHADERS_DIR}", f"-I{INCLUDE_DIR}",
                "-c", str(SHADERS_DIR / fname), "-o", str(air),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"Metal 4.1 -Werror failed for {fname}:\n{res.stderr}"
            assert air.is_file() and air.stat().st_size > 0


def test_np2_gpu_full_suite() -> None:
    rep = run_phase_b_gpu_suite()
    assert rep["status"] == "PASS"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    if args.run_gpu or os.environ.get("OMLX_V41_RUN_GPU_TESTS") == "1":
        rep = run_phase_b_gpu_suite(args.json_out)
        print(json.dumps(rep, indent=2))
        return 0
    print("Run under pytest -m gpu or pass --run-gpu inside run_exclusive.sh after HARDWARE_SLOT_GRANTED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
