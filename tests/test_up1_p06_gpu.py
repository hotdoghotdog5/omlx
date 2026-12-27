# SPDX-License-Identifier: MIT
"""GPU A/B verification for Campaign UP-1 Pillar 6 (UP1-P06).

Runs ONLY via FIFO hardware mutex queue (.fifo_queue/pending/).
Never execute directly when .fifo_queue/running/ is non-empty or lock.d exists.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
V41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

_P4_SUBPROC_SCRIPT = r"""
import ctypes
import sys
from pathlib import Path

dylib_path = Path(sys.argv[1])
native_dir = Path(sys.argv[2])
abi_h = str(native_dir / "include" / "v41_metal41_abi.h").encode("utf-8")
disp_h = str(native_dir / "dense" / "dense_mxfp8_dispatch.h").encode("utf-8")
shader_m = str(native_dir / "shaders" / "p4_dense_mxfp8_nax.metal").encode("utf-8")


class DecodeAuditResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("finite_pairs_tested", ctypes.c_uint32),
        ("mismatches_all_0_254", ctypes.c_uint32),
        ("mismatches_tgbf16_10_246", ctypes.c_uint32),
        ("sign_wrap_errors_ge248", ctypes.c_uint32),
        ("zero_inf_nan_errors_ge247", ctypes.c_uint32),
        ("ftz_errors_sc0", ctypes.c_uint32),
        ("subnormal_ref_count_0_9", ctypes.c_uint32),
        ("subnormal_mismatch_count_0_9", ctypes.c_uint32),
    ]


class CorrectnessReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("oob_canary_violations", ctypes.c_uint32),
        ("fp32_accum_rel_l2", ctypes.c_double),
        ("max_rel_l2_generic", ctypes.c_double),
        ("max_rel_l2_wqa_wkv", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l0_10k", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l2_40k", ctypes.c_double),
        ("max_rel_l2_wqb_multiseq", ctypes.c_double),
        ("max_rel_l2_woa_aq", ctypes.c_double),
        ("max_rel_l2_shared_swiglu", ctypes.c_double),
        ("max_rel_l2_b1_gemv", ctypes.c_double),
        ("max_rel_l2_b2_b3_gemv", ctypes.c_double),
        ("max_bf16_ulp_all_ops", ctypes.c_uint32),
        ("woa_m1_oob", ctypes.c_uint32),
        ("woa_m37_oob", ctypes.c_uint32),
        ("woa_m255_oob", ctypes.c_uint32),
        ("woa_m2048_oob", ctypes.c_uint32),
        ("all_ops_gm_matrix_cases_tested", ctypes.c_uint32),
        ("all_ops_gm_matrix_oob", ctypes.c_uint32),
        ("max_rel_l2_gm_overrides", ctypes.c_double),
        ("max_bf16_ulp_gm_overrides", ctypes.c_uint32),
        ("gemv_unaligned_n_cases_tested", ctypes.c_uint32),
        ("gemv_unaligned_n_oob", ctypes.c_uint32),
        ("max_rel_l2_gemv_unaligned_n", ctypes.c_double),
    ]


lib = ctypes.CDLL(str(dylib_path))
lib.v41_p4_compile_and_verify_metal41.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
]
lib.v41_p4_compile_and_verify_metal41.restype = ctypes.c_int
err_buf = ctypes.create_string_buffer(8192)
rc = lib.v41_p4_compile_and_verify_metal41(abi_h, disp_h, shader_m, err_buf, len(err_buf))
assert rc == 0, f"v41_p4_compile_and_verify_metal41 failed rc={rc}: {err_buf.value.decode()}"

lib.v41_p4_run_decode_audit.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(DecodeAuditResult)
]
lib.v41_p4_run_decode_audit.restype = ctypes.c_int
audit = DecodeAuditResult()
rc = lib.v41_p4_run_decode_audit(abi_h, disp_h, shader_m, ctypes.byref(audit))
assert rc == 0 and audit.status == 0, f"decode audit failed rc={rc} status={audit.status}"
assert audit.mismatches_all_0_254 == 0, f"mismatches_all_0_254={audit.mismatches_all_0_254}"
assert audit.sign_wrap_errors_ge248 == 0
assert audit.zero_inf_nan_errors_ge247 == 0
assert audit.ftz_errors_sc0 == 0

lib.v41_p4_run_correctness_and_canary_suite.argtypes = [
    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(CorrectnessReport)
]
lib.v41_p4_run_correctness_and_canary_suite.restype = ctypes.c_int
report = CorrectnessReport()
rc = lib.v41_p4_run_correctness_and_canary_suite(abi_h, disp_h, shader_m, ctypes.byref(report))
assert rc == 0 and report.status == 0, f"correctness suite failed rc={rc} status={report.status}"
assert report.oob_canary_violations == 0
assert report.all_ops_gm_matrix_oob == 0
assert report.gemv_unaligned_n_oob == 0
"""

_P3_SUBPROC_SCRIPT = r"""
import ctypes
import sys
from pathlib import Path

import numpy as np

dylib_path = Path(sys.argv[1])
native_dir = Path(sys.argv[2])

lib = ctypes.CDLL(str(dylib_path))
lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
lib.v41_p3_create.restype = ctypes.c_void_p
lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
lib.v41_p3_pso_count.argtypes = [ctypes.c_void_p]
lib.v41_p3_pso_count.restype = ctypes.c_uint32
lib.v41_p3_pack_w13_c4.argtypes = [
    ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_uint8,
]
lib.v41_p3_pack_w13_c4.restype = ctypes.c_uint64
lib.v41_p3_pack_w2_c4.argtypes = [
    ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
]
lib.v41_p3_pack_w2_c4.restype = ctypes.c_uint64
lib.v41_p3_run_single_layer_ext.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
    ctypes.c_float,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
]
lib.v41_p3_run_single_layer_ext.restype = ctypes.c_int

err_buf = ctypes.create_string_buffer(8192)
ctx = lib.v41_p3_create(str(native_dir).encode("utf-8"), err_buf, len(err_buf))
assert ctx, f"v41_p3_create failed: {err_buf.value.decode()}"
try:
    pso_cnt = lib.v41_p3_pso_count(ctx)
    assert pso_cnt == 31, f"Expected 31 core P3 PSOs, got {pso_cnt}"

    num_experts = 6
    k_dim = 5120
    k_inter = 2304
    c4_base = 113
    rng = np.random.default_rng(20261225)
    w1_fp4 = rng.integers(0, 256, size=(num_experts, k_inter, k_dim // 2), dtype=np.uint8)
    w3_fp4 = rng.integers(0, 256, size=(num_experts, k_inter, k_dim // 2), dtype=np.uint8)
    s1_u8 = rng.integers(c4_base, c4_base + 16, size=(num_experts, k_inter, k_dim // 32), dtype=np.uint8)
    s3_u8 = rng.integers(c4_base, c4_base + 16, size=(num_experts, k_inter, k_dim // 32), dtype=np.uint8)
    w2_fp4 = rng.integers(0, 256, size=(num_experts, k_dim, k_inter // 2), dtype=np.uint8)
    s2_u8 = rng.integers(c4_base, c4_base + 16, size=(num_experts, k_dim, k_inter // 32), dtype=np.uint8)

    w13_tiles = np.zeros((num_experts * 72 * 40 * 4224) // 4, dtype=np.uint32)
    w2_tiles = np.zeros((num_experts * 80 * 18 * 4224) // 4, dtype=np.uint32)
    lib.v41_p3_pack_w13_c4(
        num_experts, w1_fp4.ctypes.data, s1_u8.ctypes.data,
        w3_fp4.ctypes.data, s3_u8.ctypes.data, w13_tiles.ctypes.data, c4_base,
    )
    lib.v41_p3_pack_w2_c4(
        num_experts, w2_fp4.ctypes.data, s2_u8.ctypes.data, w2_tiles.ctypes.data, c4_base,
    )

    # Exercises dynamic req_tpg=0 fallback (topk=3), specialized req_tpg (topk=6),
    # direct-M16 indirect MR4 (B=4), and BM<=32 direct-X (B=20, allow_direct_m16=0).
    cases = (
        (1, 3, 1, 0),
        (1, 3, 1, 1),
        (1, 6, 1, 0),
        (1, 6, 1, 1),
        (4, 6, 1, 0),
        (20, 6, 0, 0),
    )
    for b_sz, topk, allow_m16, use_160 in cases:
        x_f32 = rng.uniform(-0.25, 0.25, size=(b_sz, k_dim)).astype(np.float32)
        x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16)
        topk_ids = np.tile(np.arange(topk, dtype=np.uint32), (b_sz, 1))
        topk_w = np.full((b_sz, topk), 1.0 / float(topk), dtype=np.float32)
        out_bf16 = np.zeros((b_sz, k_dim), dtype=np.uint16)
        gpu_ms = ctypes.c_double(0.0)
        rc = lib.v41_p3_run_single_layer_ext(
            ctx, num_experts, b_sz, topk, 0, c4_base, c4_base, allow_m16, use_160, 10.0,
            x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
            w13_tiles.ctypes.data, w13_tiles.nbytes, None, 0,
            w2_tiles.ctypes.data, w2_tiles.nbytes, None, 0,
            None, out_bf16.ctypes.data, ctypes.byref(gpu_ms),
        )
        assert rc == 0, f"P3 dispatch failed for B={b_sz} topk={topk} m16={allow_m16} w160={use_160}: rc={rc}"
        out_f32 = (out_bf16.astype(np.uint32) << 16).view(np.float32)
        assert np.all(np.isfinite(out_f32)), f"Non-finite output for B={b_sz} topk={topk}"
finally:
    lib.v41_p3_destroy(ctx)
"""


def _build_p4_dylib(out_dir: pathlib.Path) -> pathlib.Path:
    dylib_path = out_dir / "libv41_p4_dense.dylib"
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        f"-I{V41_ROOT / 'include'}",
        f"-I{V41_ROOT / 'dense'}",
        str(V41_ROOT / "dense" / "dense_mxfp8_dispatch.mm"),
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(dylib_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"P4 compile failed:\n{res.stderr}\n{res.stdout}"
    return dylib_path


def _build_p3_dylib(out_dir: pathlib.Path) -> pathlib.Path:
    pack_o = out_dir / "moe_c4_b2_pack.o"
    tb2_o = out_dir / "moe_tb2_pack.o"
    disp_o = out_dir / "moe_dispatch.o"
    dylib_path = out_dir / "libomlx_v41_p3_moe.dylib"
    cpp_flags = ["clang++", "-std=c++20", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror", "-c"]
    for cmd in (
        [*cpp_flags, str(V41_ROOT / "moe" / "moe_c4_b2_pack.cpp"), "-o", str(pack_o)],
        [*cpp_flags, str(V41_ROOT / "moe" / "moe_tb2_pack.cpp"), "-o", str(tb2_o)],
        [*cpp_flags, "-fobjc-arc", str(V41_ROOT / "moe" / "moe_dispatch.mm"), "-o", str(disp_o)],
        [
            "clang++", "-shared", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
            str(pack_o), str(tb2_o), str(disp_o), "-o", str(dylib_path),
        ],
    ):
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"P3 build failed:\n{res.stderr}\n{res.stdout}"
    return dylib_path


def test_up1_p06_metal41_shaders_compile_werror(tmp_path: pathlib.Path) -> None:
    """Verify all UP1-P06 touched Metal 4.1 shaders compile cleanly with -Werror."""
    xcrun = shutil.which("xcrun")
    assert xcrun is not None, "xcrun executable not found on PATH"
    sdk_proc = subprocess.run(
        [xcrun, "--show-sdk-path"], check=True, capture_output=True, text=True
    )
    assert sdk_proc.stdout.strip()
    for rel in (
        "shaders/p3_moe_c4_b2_nax.metal",
        "shaders/p4_dense_mxfp8_nax.metal",
        "shaders/p7_head_embed_engram.metal",
    ):
        shader = V41_ROOT / rel
        air_out = tmp_path / (shader.stem + ".air")
        res = subprocess.run(
            [
                xcrun,
                "--sdk",
                "macosx",
                "metal",
                "-std=metal4.1",
                "-fmetal-math-mode=safe",
                "-mmacosx-version-min=27.0",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(V41_ROOT / "include"),
                "-c",
                str(shader),
                "-o",
                str(air_out),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{rel} failed:\n{res.stdout}\n{res.stderr}"
        assert air_out.exists() and air_out.stat().st_size > 0


def test_up1_p06_p4_gpu_pso_decode_and_correctness_under_env_flags(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise real P4 Metal 4.1 PSO creation, SWAR decode audit, and dispatch parity."""
    dylib_path = _build_p4_dylib(tmp_path)
    for extra_env in (
        {},
        {
            "OMLX_V41_CONTENTION_RELIEF_NONE": "1",
            "OMLX_V41_P4_8K_VARIANT": "1",
            "OMLX_V41_P4_BURST_GEMV": "1",
        },
    ):
        env = os.environ.copy()
        for key in (
            "OMLX_V41_CONTENTION_RELIEF_NONE",
            "OMLX_V41_P4_8K_VARIANT",
            "OMLX_V41_P4_BURST_GEMV",
        ):
            env.pop(key, None)
        env.update(extra_env)
        res = subprocess.run(
            [sys.executable, "-c", _P4_SUBPROC_SCRIPT, str(dylib_path), str(V41_ROOT)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, (
            f"P4 GPU subprocess failed (env={extra_env}):\n{res.stdout}\n{res.stderr}"
        )


def test_up1_p06_p3_gpu_pso_and_topk_dispatch_under_env_flags(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise real P3 Metal 4.1 PSO creation and topk=3/6 + direct-X dispatches."""
    dylib_path = _build_p3_dylib(tmp_path)
    env = os.environ.copy()
    env["OMLX_V41_CONTENTION_RELIEF_NONE"] = "1"
    env["OMLX_V41_P3_DIRECT_X"] = "1"
    res = subprocess.run(
        [sys.executable, "-c", _P3_SUBPROC_SCRIPT, str(dylib_path), str(V41_ROOT)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, (
        f"P3 GPU subprocess failed:\n{res.stdout}\n{res.stderr}"
    )
