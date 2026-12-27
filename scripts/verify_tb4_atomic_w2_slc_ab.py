#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""FIFO Live M5 Ultra GPU + Dual-ANE Verification & SLC-Eviction A/B Probe for Track B TB-4.

MUST be executed strictly through the serialized FIFO hardware queue wrapped in:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh

Verifies:
  1. AGX3 `check_applegpu_nt` lowering on `p3_moe_c4_b2_nax.metal`: 0 B register spill
     across ALL P3 kernels (including all 15 new `*_atomic` W2 kernels +
     `p3_moe_atomic_zero_band` + `p3_moe_atomic_cast_band`), without mutating tracked reports.
  2. Real DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp layer 0 MXFP4 MoE weights (B2 sparse dir)
     AND layer 39 (C4/B2):
     - Default OFF (`opt_in_nondet_moe_combine=0`): 100% bit-exact deterministic Track A
       (`det_repeat_bit_diffs == 0`).
     - `M = 16` (`direct_m16` MR4 atomic path, `B_n=1`).
     - `M = 192` (`B=32 R=6`, `B_n=1`, `3.75 MiB <= 64 MiB` SLC): numeric parity
       `rmse <= 1e-3`, `rel_l2 <= 5e-3`, cold-SLC-flushed randomized interleaved A/B timing.
     - `M = 4096` (prefill, `B_n=2`, `cols=2560`, `40.00 MiB <= 64 MiB` SLC vs `B_n=1` `80 MiB`):
       numeric parity `rmse <= 1e-3`, `rel_l2 <= 5e-3`, live SLC-eviction A/B timing
       (non-zero `96 MiB` cold-SLC flush between every randomized trial!).
  3. Real Dual-ANE T4 late-dense hardware check (`tb4_ane_late_dense.mm`):
     compiles & evaluates real layer 20 `shared_experts.w1` MXFP8 weight across physical
     ANE dies 1 & 2 using `B_scaled_fp16_tok_ch` at `M = 4096` (2x2048 chunk loop!) AND
     exercises `run_swiglu_pair_bf16` on real layer 20 `w1` + `w3` (`non_finite_count == 0`,
     `rel_l2_vs_f32 <= 5e-3`, truthful `dies_used` & `eval_overlap_ms` telemetry).
  4. Separate `MTL_SHADER_VALIDATION=0` and `MTL_SHADER_VALIDATION=1` verification
     plus `vm_stat` pageouts/swapouts == 0 and compressor delta <= 2.0 GiB / abs <= 16.0 GiB audit.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
MOE_DIR = METAL41_ROOT / "moe"
RUNTIME_DIR = METAL41_ROOT / "runtime"
DEFAULT_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


class V41P3Tb4SlcAbResultC(ctypes.Structure):
    _fields_ = [
        ("det_median_ms", ctypes.c_double),
        ("det_min_ms", ctypes.c_double),
        ("atomic_b1_median_ms", ctypes.c_double),
        ("atomic_b1_min_ms", ctypes.c_double),
        ("atomic_b2_median_ms", ctypes.c_double),
        ("atomic_b2_min_ms", ctypes.c_double),
        ("b1_rmse", ctypes.c_double),
        ("b1_max_abs", ctypes.c_double),
        ("b1_rel_l2", ctypes.c_double),
        ("b2_rmse", ctypes.c_double),
        ("b2_max_abs", ctypes.c_double),
        ("b2_rel_l2", ctypes.c_double),
        ("det_repeat_bit_diffs", ctypes.c_uint64),
        ("auto_bands", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class V41Tb4AneBenchResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("seq_bucket", ctypes.c_uint32),
        ("non_finite_count", ctypes.c_uint32),
        ("dies_used", ctypes.c_uint32),
        ("compile_ms", ctypes.c_double),
        ("eval_median_ms", ctypes.c_double),
        ("eval_min_ms", ctypes.c_double),
        ("ane0_eval_ms", ctypes.c_double),
        ("ane1_eval_ms", ctypes.c_double),
        ("eval_overlap_ms", ctypes.c_double),
        ("rmse_vs_f32", ctypes.c_double),
        ("max_abs_vs_f32", ctypes.c_double),
        ("rel_l2_vs_f32", ctypes.c_double),
    ]


INVALID_EXP_BASE = (1 << 64) - 1


def _clangxx_bin() -> str:
    return shutil.which("clang++") or "/usr/bin/clang++"


def _read_vm_stat() -> dict[str, int]:
    vm_stat_bin = shutil.which("vm_stat") or "/usr/bin/vm_stat"
    out = subprocess.check_output([vm_stat_bin], text=True)
    res: dict[str, int] = {}
    for key, label in (
        ("pageouts", "Pageouts"),
        ("swapouts", "Swapouts"),
        ("pages_wired", "Pages wired down"),
        ("pages_compressed", "Pages occupied by compressor"),
    ):
        m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", out, re.M)
        if m:
            res[key] = int(m.group(1))
    m_ps = re.search(r"page size of (\d+) bytes", out)
    res["page_size"] = int(m_ps.group(1)) if m_ps else 16384
    return res


def _check_agx3_p3_zero_spill() -> tuple[bool, int, int, list[str]]:
    """Run AGX3 BinaryArchive lowering strictly on p3_moe_c4_b2_nax.metal without mutating tracked files."""
    agx_path = REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"
    spec = importlib.util.spec_from_file_location("check_applegpu_nt", str(agx_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {agx_path}")
    agx = importlib.util.module_from_spec(spec)
    sys.modules["check_applegpu_nt"] = agx
    spec.loader.exec_module(agx)

    tc_bin = agx.find_metal_toolchain_bin()
    p3_path = METAL41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal"
    with tempfile.TemporaryDirectory(prefix="tb4_agx3_p3_") as td:
        tmp_dir = Path(td)
        ba_helper = agx.build_ba_helper(tmp_dir)
        stats = agx.compile_and_analyze_shader(tc_bin, ba_helper, p3_path, tmp_dir)
    spilling = [f"{k.name}:{k.stack_bytes}B" for k in stats if k.stack_bytes > 0]
    errs = [f"{k.name}:{k.note}" for k in stats if k.gpr < 0]
    tg_oob = [f"{k.name}:{k.tgmem_bytes}B" for k in stats if k.tgmem_bytes > agx.MAX_SHADER_VAL_TGMEM_BYTES]
    ok = bool(len(stats) > 0 and not spilling and not errs and not tg_oob)
    return ok, len(stats), len(spilling), (spilling + errs + tg_oob)


def _build_p3_dylib(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    dylib = build_dir / "libomlx_v41_p3_moe_tb4.dylib"
    cmd = [
        _clangxx_bin(),
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-shared",
        "-fPIC",
        "-isysroot",
        "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk",
        f"-I{METAL41_ROOT / 'include'}",
        f"-I{MOE_DIR}",
        str(MOE_DIR / "moe_c4_b2_pack.cpp"),
        str(MOE_DIR / "moe_tb2_pack.cpp"),
        str(MOE_DIR / "moe_dispatch.mm"),
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(dylib),
    ]
    subprocess.run(cmd, check=True)
    return dylib


def _build_ane_dylib(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    dylib = build_dir / "libomlx_v41_tb4_ane.dylib"
    cmd = [
        _clangxx_bin(),
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-fobjc-arc-exceptions",
        "-shared",
        "-fPIC",
        "-isysroot",
        "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk",
        f"-I{METAL41_ROOT / 'include'}",
        f"-I{RUNTIME_DIR}",
        str(RUNTIME_DIR / "tb4_ane_late_dense.mm"),
        "-framework",
        "Foundation",
        "-framework",
        "CoreFoundation",
        "-framework",
        "IOSurface",
        "-framework",
        "Metal",
        "-o",
        str(dylib),
    ]
    subprocess.run(cmd, check=True)
    return dylib


def _bind_p3_lib(dylib: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib))
    lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p3_create.restype = ctypes.c_void_p
    lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p3_destroy.restype = None
    lib.v41_p3_pso_count.argtypes = [ctypes.c_void_p]
    lib.v41_p3_pso_count.restype = ctypes.c_uint32
    lib.v41_p3_free_buf.argtypes = [ctypes.c_void_p]
    lib.v41_p3_free_buf.restype = None

    lib.v41_p3_pack_w13_c4.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w13_c4.restype = ctypes.c_uint64

    lib.v41_p3_pack_w2_c4.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w2_c4.restype = ctypes.c_uint64

    lib.v41_p3_pack_w13_b2_sparse_dir.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.v41_p3_pack_w13_b2_sparse_dir.restype = ctypes.c_uint64

    lib.v41_p3_pack_w2_b2_sparse_dir.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.v41_p3_pack_w2_b2_sparse_dir.restype = ctypes.c_uint64

    lib.v41_p3_bench_atomic_w2_slc_ab.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(V41P3Tb4SlcAbResultC),
    ]
    lib.v41_p3_bench_atomic_w2_slc_ab.restype = ctypes.c_int
    return lib


def _bind_ane_lib(dylib: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib))
    lib.v41_tb4_ane_available.argtypes = []
    lib.v41_tb4_ane_available.restype = ctypes.c_int
    lib.v41_tb4_ane_t4_bench_linear.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(V41Tb4AneBenchResultC),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_tb4_ane_t4_bench_linear.restype = ctypes.c_int
    lib.v41_tb4_ane_t4_bench_swiglu_pair.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.POINTER(V41Tb4AneBenchResultC),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_tb4_ane_t4_bench_swiglu_pair.restype = ctypes.c_int
    return lib


def _load_real_layer_moe_tensors(
    checkpoint_dir: Path, layer_idx: int, num_experts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read real DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp MXFP4 MoE layer weights via safetensors."""
    from safetensors import safe_open

    index_path = checkpoint_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    prefix = f"language_model.layers.{layer_idx}.mlp.experts"
    keys = {
        "w1": f"{prefix}.w1.weight",
        "s1": f"{prefix}.w1.scales",
        "w3": f"{prefix}.w3.weight",
        "s3": f"{prefix}.w3.scales",
        "w2": f"{prefix}.w2.weight",
        "s2": f"{prefix}.w2.scales",
    }
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for short, full in keys.items():
        shard = weight_map[full]
        by_shard.setdefault(shard, []).append((short, full))
    loaded: dict[str, np.ndarray] = {}
    for shard, items in by_shard.items():
        with safe_open(str(checkpoint_dir / shard), framework="numpy") as f:
            for short, full in items:
                arr = np.ascontiguousarray(f.get_tensor(full)[:num_experts])
                loaded[short] = arr.view(np.uint8)
    return (
        loaded["w1"],
        loaded["s1"],
        loaded["w3"],
        loaded["s3"],
        loaded["w2"],
        loaded["s2"],
    )


def _load_real_layer_mxfp8_2d(
    checkpoint_dir: Path, layer_idx: int, op_suffix: str
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load real MXFP8 dense weight [N, K] (uint8 e4m3fn) + 2D scale [ceil(N/32), K/32]."""
    from safetensors import safe_open

    index_path = checkpoint_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    wk = f"language_model.layers.{layer_idx}.{op_suffix}.weight"
    sk = f"language_model.layers.{layer_idx}.{op_suffix}.scales"
    if sk not in weight_map:
        sk = f"language_model.layers.{layer_idx}.{op_suffix}.scale"
    with safe_open(str(checkpoint_dir / weight_map[wk]), framework="numpy") as f:
        w = np.ascontiguousarray(f.get_tensor(wk)).view(np.uint8)
    with safe_open(str(checkpoint_dir / weight_map[sk]), framework="numpy") as f:
        s = np.ascontiguousarray(f.get_tensor(sk)).view(np.uint8)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D MXFP8 weight for {wk}, got shape {w.shape}")
    if s.ndim != 2:
        raise ValueError(f"Expected 2D scale tensor for {sk}, got shape {s.shape}")
    n_dim, k_dim = int(w.shape[0]), int(w.shape[1])
    if n_dim < 2 or (k_dim % 32) != 0:
        raise ValueError(f"Invalid MXFP8 shape ({n_dim}, {k_dim}) for {wk}")
    k32 = k_dim // 32
    n32 = (n_dim + 31) // 32
    if s.shape[0] == n_dim:
        if s.shape != (n_dim, k32):
            raise ValueError(f"Expected 1D scale shape ({n_dim}, {k32}) for {sk}, got {s.shape}")
        for r0 in range(0, n_dim, 32):
            r1 = min(r0 + 32, n_dim)
            blk = s[r0:r1, :k32]
            if not np.array_equal(blk, np.broadcast_to(blk[:1, :], blk.shape)):
                raise ValueError(
                    f"Scale rows [{r0}:{r1}] in {sk} are not constant per 32-row block; cannot fold to 2D"
                )
        s2d = np.ascontiguousarray(s[::32][:n32, :k32])
    else:
        if s.shape != (n32, k32):
            raise ValueError(f"Expected 2D scale shape ({n32}, {k32}) for {sk}, got {s.shape}")
        s2d = np.ascontiguousarray(s)
    return w, s2d, n_dim, k_dim


def _gen_zipf_routing(num_tokens: int, num_experts: int, topk: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    probs = ranks ** (-1.08)
    probs /= probs.sum()
    ids = np.empty((num_tokens, topk), dtype=np.uint32)
    wts = np.empty((num_tokens, topk), dtype=np.float32)
    for t in range(num_tokens):
        chosen = rng.choice(num_experts, size=topk, replace=False, p=probs)
        ids[t] = chosen.astype(np.uint32)
        raw_w = rng.uniform(0.1, 1.0, size=topk)
        wts[t] = (raw_w / raw_w.sum()).astype(np.float32)
    return ids, wts


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser(description="TB-4 FIFO Live GPU + Dual-ANE Atomic W2 & SLC-Eviction Verification")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--layers", type=str, default="0,39", help="Comma-separated MoE layers to verify (default: 0,39)")
    ap.add_argument("--ane-layer", type=int, default=20)
    ap.add_argument("--ane-m", type=int, default=4096, help="Token count for Dual-ANE linear probe (4096 exercises 2x2048 chunk loop)")
    ap.add_argument("--num-experts", type=int, default=384)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=9)
    ap.add_argument("--validation-only", action="store_true", help="Run fast parity check for MTL_SHADER_VALIDATION=1")
    ap.add_argument("--skip-ane", action="store_true", help="Skip live Dual-ANE T4 check")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    if not layers:
        raise ValueError("--layers must contain at least one layer index")

    vm_before = _read_vm_stat()
    t0 = time.perf_counter()

    # 1. Verify AGX3 0 B stack spill on p3_moe_c4_b2_nax.metal
    agx_ok, agx_kernel_count, agx_spill_count, agx_issues = _check_agx3_p3_zero_spill()

    layer_reports: dict[str, Any] = {}
    ane_report: dict[str, Any] = {"skipped": True}
    ane_swiglu_report: dict[str, Any] = {"skipped": True}
    num_exp = 64 if args.validation_only else int(args.num_experts)
    pso_cnt = 0
    with tempfile.TemporaryDirectory(prefix="tb4_gpu_verify_") as td:
        td_path = Path(td)
        dylib = _build_p3_dylib(td_path)
        lib = _bind_p3_lib(dylib)
        err_buf = ctypes.create_string_buffer(8192)
        ctx = lib.v41_p3_create(str(METAL41_ROOT).encode("utf-8"), err_buf, len(err_buf))
        if not ctx:
            raise RuntimeError(f"v41_p3_create failed: {err_buf.value.decode('utf-8', 'replace')}")

        try:
            pso_cnt = int(lib.v41_p3_pso_count(ctx))
            for layer_idx in layers:
                w1, s1, w3, s3, w2, s2 = _load_real_layer_moe_tensors(args.checkpoint, layer_idx, num_exp)
                s13_min = int(min(np.min(s1), np.min(s3)))
                s13_max = int(max(np.max(s1), np.max(s3)))
                s2_min = int(np.min(s2))
                s2_max = int(np.max(s2))
                use_c4 = (s13_max - s13_min <= 15) and (s2_max - s2_min <= 15)
                scale_mode = 0 if use_c4 else 1
                c4_base_w13 = s13_min if use_c4 else 113
                c4_base_w2 = s2_min if use_c4 else 113

                tile_u32 = 2112 if use_c4 else 2080
                w13_tiles = np.empty(num_exp * 72 * 20 * tile_u32, dtype=np.uint32)
                w2_tiles = np.empty(num_exp * 80 * 9 * tile_u32, dtype=np.uint32)
                c13_ptr = ctypes.c_void_p()
                c13_len = ctypes.c_size_t()
                c2_ptr = ctypes.c_void_p()
                c2_len = ctypes.c_size_t()

                if use_c4:
                    esc13 = int(
                        lib.v41_p3_pack_w13_c4(
                            num_exp,
                            w1.ctypes.data,
                            s1.ctypes.data,
                            w3.ctypes.data,
                            s3.ctypes.data,
                            w13_tiles.ctypes.data,
                            c4_base_w13,
                        )
                    )
                    esc2 = int(
                        lib.v41_p3_pack_w2_c4(
                            num_exp,
                            w2.ctypes.data,
                            s2.ctypes.data,
                            w2_tiles.ctypes.data,
                            c4_base_w2,
                        )
                    )
                    if esc13 == INVALID_EXP_BASE or esc2 == INVALID_EXP_BASE:
                        raise RuntimeError(
                            f"Layer {layer_idx} C4 pack failed: esc13={esc13:#x} esc2={esc2:#x}"
                        )
                else:
                    esc13 = int(
                        lib.v41_p3_pack_w13_b2_sparse_dir(
                            num_exp,
                            w1.ctypes.data,
                            s1.ctypes.data,
                            w3.ctypes.data,
                            s3.ctypes.data,
                            w13_tiles.ctypes.data,
                            ctypes.byref(c13_ptr),
                            ctypes.byref(c13_len),
                        )
                    )
                    esc2 = int(
                        lib.v41_p3_pack_w2_b2_sparse_dir(
                            num_exp,
                            w2.ctypes.data,
                            s2.ctypes.data,
                            w2_tiles.ctypes.data,
                            ctypes.byref(c2_ptr),
                            ctypes.byref(c2_len),
                        )
                    )
                    if (
                        esc13 == INVALID_EXP_BASE
                        or esc2 == INVALID_EXP_BASE
                        or not c13_ptr.value
                        or not c2_ptr.value
                        or c13_len.value == 0
                        or c2_len.value == 0
                    ):
                        if c13_ptr.value:
                            lib.v41_p3_free_buf(c13_ptr)
                        if c2_ptr.value:
                            lib.v41_p3_free_buf(c2_ptr)
                        raise RuntimeError(
                            f"Layer {layer_idx} B2 sparse-dir pack failed: "
                            f"esc13={esc13:#x} esc2={esc2:#x} c13_ptr={c13_ptr.value} c2_ptr={c2_ptr.value}"
                        )

                layer_regimes: dict[str, Any] = {}
                try:
                    shapes = [16, 192] if args.validation_only else [16, 192, 4096]
                    for b_val in shapes:
                        rng = np.random.default_rng(20261225 + layer_idx * 10000 + b_val)
                        x_bf16 = _f32_to_bf16_u16(rng.standard_normal((b_val, 5120)).astype(np.float32) * 0.5)
                        sh_bf16 = _f32_to_bf16_u16(rng.standard_normal((b_val, 5120)).astype(np.float32) * 0.25)
                        ids, wts = _gen_zipf_routing(b_val, num_exp, 6, seed=1000 + layer_idx * 10000 + b_val)

                        res_c = V41P3Tb4SlcAbResultC()
                        rc = int(
                            lib.v41_p3_bench_atomic_w2_slc_ab(
                                ctx,
                                num_exp,
                                b_val,
                                6,
                                scale_mode,
                                c4_base_w13,
                                c4_base_w2,
                                10.0,
                                1 if args.validation_only else int(args.warmup),
                                3 if args.validation_only else int(args.iters),
                                20261225 + layer_idx * 10000 + b_val,
                                x_bf16.ctypes.data,
                                ids.ctypes.data,
                                wts.ctypes.data,
                                w13_tiles.ctypes.data,
                                w13_tiles.nbytes,
                                c13_ptr.value if c13_ptr.value else None,
                                c13_len.value,
                                w2_tiles.ctypes.data,
                                w2_tiles.nbytes,
                                c2_ptr.value if c2_ptr.value else None,
                                c2_len.value,
                                sh_bf16.ctypes.data,
                                ctypes.byref(res_c),
                            )
                        )
                        if rc != 0 or res_c.status != 0:
                            raise RuntimeError(
                                f"v41_p3_bench_atomic_w2_slc_ab(L={layer_idx}, B={b_val}) "
                                f"failed rc={rc} status={res_c.status}"
                            )

                        auto_ms = res_c.atomic_b1_median_ms if res_c.auto_bands == 1 else res_c.atomic_b2_median_ms
                        layer_regimes[f"M{b_val}"] = {
                            "B": b_val,
                            "auto_bands": int(res_c.auto_bands),
                            "det_repeat_bit_diffs": int(res_c.det_repeat_bit_diffs),
                            "det_median_ms": float(res_c.det_median_ms),
                            "det_min_ms": float(res_c.det_min_ms),
                            "atomic_b1_median_ms": float(res_c.atomic_b1_median_ms),
                            "atomic_b1_min_ms": float(res_c.atomic_b1_min_ms),
                            "atomic_b2_median_ms": float(res_c.atomic_b2_median_ms),
                            "atomic_b2_min_ms": float(res_c.atomic_b2_min_ms),
                            "b1_rmse": float(res_c.b1_rmse),
                            "b1_max_abs": float(res_c.b1_max_abs),
                            "b1_rel_l2": float(res_c.b1_rel_l2),
                            "b2_rmse": float(res_c.b2_rmse),
                            "b2_max_abs": float(res_c.b2_max_abs),
                            "b2_rel_l2": float(res_c.b2_rel_l2),
                            "delta_auto_vs_det_1l_ms": float(res_c.det_median_ms - auto_ms),
                            "delta_b2_vs_b1_1l_ms": float(res_c.atomic_b1_median_ms - res_c.atomic_b2_median_ms),
                            "parity_ok": bool(
                                res_c.det_repeat_bit_diffs == 0
                                and res_c.b1_rmse <= 1e-3
                                and res_c.b2_rmse <= 1e-3
                                and res_c.b1_rel_l2 <= 5e-3
                                and res_c.b2_rel_l2 <= 5e-3
                            ),
                        }
                finally:
                    if c13_ptr.value:
                        lib.v41_p3_free_buf(c13_ptr)
                    if c2_ptr.value:
                        lib.v41_p3_free_buf(c2_ptr)

                layer_reports[f"L{layer_idx}"] = {
                    "layer": int(layer_idx),
                    "scale_mode": "C4" if use_c4 else "B2",
                    "c4_exp_base_w13": int(c4_base_w13),
                    "c4_exp_base_w2": int(c4_base_w2),
                    "pack_stat_w13": esc13,
                    "pack_stat_w2": esc2,
                    "regimes": layer_regimes,
                }
        finally:
            lib.v41_p3_destroy(ctx)

        # 3. Live Dual-ANE T4 hardware verification on real layer 20 shared_experts.w1 (M=4096 2x2048 loop)
        #    AND shared_experts.{w1,w3} run_swiglu_pair_bf16.
        if not args.skip_ane and not args.validation_only:
            ane_dylib = _build_ane_dylib(td_path)
            ane_lib = _bind_ane_lib(ane_dylib)
            if int(ane_lib.v41_tb4_ane_available()) != 1:
                ane_report = {"skipped": False, "available": False, "ok": False}
                ane_swiglu_report = {"skipped": False, "available": False, "ok": False}
            else:
                w1_mxfp8, s1_2d, n_dim, k_dim = _load_real_layer_mxfp8_2d(
                    args.checkpoint, args.ane_layer, "mlp.shared_experts.w1"
                )
                w3_mxfp8, s3_2d, n3_dim, k3_dim = _load_real_layer_mxfp8_2d(
                    args.checkpoint, args.ane_layer, "mlp.shared_experts.w3"
                )
                if (n3_dim, k3_dim) != (n_dim, k_dim):
                    raise ValueError(
                        f"shared_experts w1/w3 shape mismatch: {(n_dim, k_dim)} vs {(n3_dim, k3_dim)}"
                    )
                rng = np.random.default_rng(20261225 + args.ane_layer)
                m_ane = int(args.ane_m)
                x_ane = _f32_to_bf16_u16(rng.standard_normal((m_ane, k_dim)).astype(np.float32) * 0.25)
                ane_res = V41Tb4AneBenchResultC()
                ane_err = ctypes.create_string_buffer(4096)
                rc_ane = int(
                    ane_lib.v41_tb4_ane_t4_bench_linear(
                        x_ane.ctypes.data,
                        w1_mxfp8.ctypes.data,
                        s1_2d.ctypes.data,
                        m_ane,
                        n_dim,
                        k_dim,
                        2,
                        5,
                        ctypes.byref(ane_res),
                        ane_err,
                        len(ane_err),
                    )
                )
                ane_ok = bool(
                    rc_ane == 0
                    and ane_res.status == 0
                    and ane_res.non_finite_count == 0
                    and ane_res.rel_l2_vs_f32 <= 5e-3
                )
                ane_report = {
                    "skipped": False,
                    "available": True,
                    "layer": int(args.ane_layer),
                    "op": "mlp.shared_experts.w1",
                    "M": m_ane,
                    "N": n_dim,
                    "K": k_dim,
                    "rc": rc_ane,
                    "status": int(ane_res.status),
                    "error": ane_err.value.decode("utf-8", "replace"),
                    "seq_bucket": int(ane_res.seq_bucket),
                    "chunks_per_eval": int((m_ane + ane_res.seq_bucket - 1) // max(int(ane_res.seq_bucket), 1)),
                    "dies_used": int(ane_res.dies_used),
                    "non_finite_count": int(ane_res.non_finite_count),
                    "compile_ms": float(ane_res.compile_ms),
                    "eval_median_ms": float(ane_res.eval_median_ms),
                    "eval_min_ms": float(ane_res.eval_min_ms),
                    "ane0_eval_ms": float(ane_res.ane0_eval_ms),
                    "ane1_eval_ms": float(ane_res.ane1_eval_ms),
                    "eval_overlap_ms": float(ane_res.eval_overlap_ms),
                    "rmse_vs_f32": float(ane_res.rmse_vs_f32),
                    "max_abs_vs_f32": float(ane_res.max_abs_vs_f32),
                    "rel_l2_vs_f32": float(ane_res.rel_l2_vs_f32),
                    "ok": ane_ok,
                }

                # SwiGLU pair check (exercises run_swiglu_pair_bf16 + swiglu_limit + act_quant)
                m_sw = 128
                x_sw = _f32_to_bf16_u16(rng.standard_normal((m_sw, k_dim)).astype(np.float32) * 0.25)
                sw_res = V41Tb4AneBenchResultC()
                sw_err = ctypes.create_string_buffer(4096)
                rc_sw = int(
                    ane_lib.v41_tb4_ane_t4_bench_swiglu_pair(
                        x_sw.ctypes.data,
                        w1_mxfp8.ctypes.data,
                        s1_2d.ctypes.data,
                        w3_mxfp8.ctypes.data,
                        s3_2d.ctypes.data,
                        m_sw,
                        n_dim,
                        k_dim,
                        10.0,
                        ctypes.byref(sw_res),
                        sw_err,
                        len(sw_err),
                    )
                )
                sw_ok = bool(
                    rc_sw == 0
                    and sw_res.status == 0
                    and sw_res.non_finite_count == 0
                    and sw_res.rel_l2_vs_f32 <= 5e-3
                )
                ane_swiglu_report = {
                    "skipped": False,
                    "available": True,
                    "layer": int(args.ane_layer),
                    "op": "mlp.shared_experts.{w1,w3}_swiglu",
                    "M": m_sw,
                    "N": n_dim,
                    "K": k_dim,
                    "swiglu_limit": 10.0,
                    "rc": rc_sw,
                    "status": int(sw_res.status),
                    "error": sw_err.value.decode("utf-8", "replace"),
                    "seq_bucket": int(sw_res.seq_bucket),
                    "non_finite_count": int(sw_res.non_finite_count),
                    "compile_ms": float(sw_res.compile_ms),
                    "eval_median_ms": float(sw_res.eval_median_ms),
                    "rmse_vs_f32": float(sw_res.rmse_vs_f32),
                    "max_abs_vs_f32": float(sw_res.max_abs_vs_f32),
                    "rel_l2_vs_f32": float(sw_res.rel_l2_vs_f32),
                    "ok": sw_ok,
                }

    vm_after = _read_vm_stat()
    pageouts_delta = vm_after.get("pageouts", 0) - vm_before.get("pageouts", 0)
    swapouts_delta = vm_after.get("swapouts", 0) - vm_before.get("swapouts", 0)
    ps_after = vm_after.get("page_size", 16384)
    ps_before = vm_before.get("page_size", 16384)
    wired_gib = (vm_after.get("pages_wired", 0) * ps_after) / float(1 << 30)
    comp_before_gib = (vm_before.get("pages_compressed", 0) * ps_before) / float(1 << 30)
    comp_abs_gib = (vm_after.get("pages_compressed", 0) * ps_after) / float(1 << 30)
    comp_delta_gib = comp_abs_gib - comp_before_gib

    all_parity_ok = bool(layer_reports) and all(
        r["parity_ok"] for lr in layer_reports.values() for r in lr["regimes"].values()
    )
    ane_gate_ok = bool(ane_report.get("skipped", False) or ane_report.get("ok", False))
    ane_sw_gate_ok = bool(ane_swiglu_report.get("skipped", False) or ane_swiglu_report.get("ok", False))
    vm_ok = bool(
        pageouts_delta == 0
        and swapouts_delta == 0
        and comp_delta_gib <= 2.0
        and comp_abs_gib <= 16.0
    )
    overall_ok = bool(agx_ok and all_parity_ok and ane_gate_ok and ane_sw_gate_ok and vm_ok)

    payload = {
        "pillar": "TB-4",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mtl_shader_validation": os.environ.get("MTL_SHADER_VALIDATION", "0"),
        "checkpoint": str(args.checkpoint),
        "layers": layers,
        "num_experts": num_exp,
        "core_pso_count": pso_cnt,
        "agx3_zero_spill_ok": agx_ok,
        "agx3_p3_kernel_count": agx_kernel_count,
        "agx3_p3_spill_count": agx_spill_count,
        "agx3_p3_issues": agx_issues,
        "vm_pageouts_delta": int(pageouts_delta),
        "vm_swapouts_delta": int(swapouts_delta),
        "vm_comp_before_gib": round(comp_before_gib, 3),
        "vm_comp_delta_gib": round(comp_delta_gib, 3),
        "vm_comp_abs_gib": round(comp_abs_gib, 3),
        "vm_ok": vm_ok,
        "wired_gib_after": round(wired_gib, 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "layer_reports": layer_reports,
        "dual_ane_t4": ane_report,
        "dual_ane_t4_swiglu_pair": ane_swiglu_report,
        "overall_ok": overall_ok,
    }
    text = json.dumps(payload, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        print(f"WROTE {args.out_json} (sha256={sha})")
    print(text)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
