# SPDX-License-Identifier: MIT
"""GPU A/B & Silicon Parity Verification Suite for Campaign UP-1 Pillar UP1-P09.

Covers:
  1. Cryptex Metal 4.1 (-std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror) compile
     + live MTL4Compiler PSO compilation across all kMhcRmDec/RM_GATE/NAX/Ozaki-3/SWA PSOs.
  2. mHC decode kMhcRmDec in {1, 2, 4, 8, 16} (M=1,2,4,6,8,12,16) + b16xf32 NAX prefill.
  3. Gate decode RM_GATE in {4, 8, 16} (M=2..32) + b16xf32 NAX Stage A (M=33..192).
  4. W0-2 head-to-head race: b16xf32 NAX (+0 MiB) vs 3-slice Ozaki b16xb16 NAX (+225 MiB).
  5. Parallel 1-SG/head SWA-128 Wheel A (0/512 vs live ref) & Wheel B (0/512 self-consistency).
"""

import ctypes
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
DISPATCH_MM = NATIVE_DIR / "mhc" / "mhc_gate_multiseq_dispatch.mm"
SHADER_METAL = NATIVE_DIR / "shaders" / "p8_mhc_gate_w0p3v2.metal"
BUILD_DYLIB = REPO_ROOT / "build" / "up1_p09" / "libomlx_v41_p8_up1_p09.dylib"


def _metal_compiler_cmd() -> list[str]:
    xcodebuild_bin = "/usr/bin/xcodebuild"
    xcrun_bin = "/usr/bin/xcrun"
    if not Path(xcodebuild_bin).is_file():
        return [xcrun_bin, "metal"]
    try:
        rc = subprocess.run(
            [xcodebuild_bin, "-showComponent", "MetalToolchain"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        rc = None
    if rc is not None and rc.returncode == 0:
        for line in rc.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                cand = (
                    Path(line.split("Toolchain Search Path:", 1)[1].strip())
                    / "Metal.xctoolchain"
                    / "usr"
                    / "bin"
                    / "metal"
                )
                if cand.is_file():
                    return [str(cand)]
    return [xcrun_bin, "metal"]


@pytest.fixture(scope="module")
def p8_lib():
    BUILD_DYLIB.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/usr/bin/clang++",
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-mmacosx-version-min=27.0",
        "-shared",
        "-fPIC",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        str(DISPATCH_MM),
        "-o",
        str(BUILD_DYLIB),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ObjC++20 compile failed:\n{res.stderr}"
    assert res.stderr.strip() == "", f"Unexpected compiler warnings:\n{res.stderr}"
    return ctypes.CDLL(str(BUILD_DYLIB))


def test_up1_p09_metal41_compile(p8_lib):
    xcrun_res = subprocess.run(
        [
            *_metal_compiler_cmd(),
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            "-mmacosx-version-min=27.0",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_DIR / 'include'}",
            "-fsyntax-only",
            str(SHADER_METAL),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert xcrun_res.returncode == 0, f"Metal 4.1 compile failed:\n{xcrun_res.stderr}"
    assert xcrun_res.stderr.strip() == "", f"Unexpected Metal 4.1 warnings:\n{xcrun_res.stderr}"

    pso_cnt = ctypes.c_uint32(0)
    err_buf = ctypes.create_string_buffer(4096)
    rc = p8_lib.v41_p8_compile_verify_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(pso_cnt),
        err_buf,
        len(err_buf),
    )
    assert rc == 0, f"Live MTL4Compiler compile failed: {err_buf.value.decode()}"
    assert pso_cnt.value >= 60, f"Expected >=60 specialized PSOs for UP1-P09, got {pso_cnt.value}"


def test_up1_p09_mhc_rmdec_and_nax_b16f32(p8_lib):
    p8_lib.v41_p8_run_mhc_live.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    p8_lib.v41_p8_run_mhc_live.restype = ctypes.c_int

    for m in (1, 2, 4, 6, 8, 12, 16, 24, 48, 64, 96, 256):
        neg0, hexact = ctypes.c_uint32(0), ctypes.c_uint32(0)
        pre_e, post_e, comb_e, xq_pct, ms80 = (ctypes.c_double(0.0) for _ in range(5))
        rc = p8_lib.v41_p8_run_mhc_live(
            str(SHADER_METAL).encode(),
            ctypes.c_uint32(m),
            ctypes.byref(neg0),
            ctypes.byref(hexact),
            ctypes.byref(pre_e),
            ctypes.byref(post_e),
            ctypes.byref(comb_e),
            ctypes.byref(xq_pct),
            ctypes.byref(ms80),
        )
        assert rc == 0
        assert neg0.value == 1 and hexact.value == 1
        assert pre_e.value <= 1e-5 and post_e.value <= 1e-5 and comb_e.value <= 1e-5
        assert xq_pct.value == 100.0


def test_up1_p09_gate_rm_tiled_and_nax_b16f32(p8_lib):
    p8_lib.v41_p8_run_gate_csort_live.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    p8_lib.v41_p8_run_gate_csort_live.restype = ctypes.c_int

    for m in (1, 2, 4, 6, 8, 12, 16, 32, 33, 48, 64, 65, 70, 96, 100, 192):
        top6_mm, csort_mm = ctypes.c_uint32(0), ctypes.c_uint32(0)
        w_err, cs_us, g_ms = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0)
        rc = p8_lib.v41_p8_run_gate_csort_live(
            str(SHADER_METAL).encode(),
            ctypes.c_uint32(m),
            ctypes.byref(top6_mm),
            ctypes.byref(w_err),
            ctypes.byref(csort_mm),
            ctypes.byref(cs_us),
            ctypes.byref(g_ms),
        )
        assert rc == 0
        assert top6_mm.value == 0, f"Gate M={m} top-6 mismatch: {top6_mm.value}"
        assert w_err.value <= 1e-5, f"Gate M={m} weight max err: {w_err.value}"
        assert csort_mm.value == 0, f"Gate M={m} counting sort mismatch: {csort_mm.value}"


def test_up1_p09_w02_race_b16f32_vs_ozaki3(p8_lib):
    p8_lib.v41_p8_race_nax_vs_ozaki3_live.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    p8_lib.v41_p8_race_nax_vs_ozaki3_live.restype = ctypes.c_int

    for m in (1, 2, 4, 6, 16, 48, 65, 70, 100, 128, 256):
        mhc_f32, mhc_oz3, mhc_err = (ctypes.c_double(0.0) for _ in range(3))
        gate_f32, gate_oz3, gate_err = (ctypes.c_double(0.0) for _ in range(3))
        mm_f32, mm_oz3 = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = p8_lib.v41_p8_race_nax_vs_ozaki3_live(
            str(SHADER_METAL).encode(),
            ctypes.c_uint32(m),
            ctypes.byref(mhc_f32),
            ctypes.byref(mhc_oz3),
            ctypes.byref(mhc_err),
            ctypes.byref(gate_f32),
            ctypes.byref(gate_oz3),
            ctypes.byref(gate_err),
            ctypes.byref(mm_f32),
            ctypes.byref(mm_oz3),
        )
        assert rc == 0
        print(
            f" [W0-2 race M={m}: mHC b16xf32={mhc_f32.value:.3f}ms oz3={mhc_oz3.value:.3f}ms err={mhc_err.value:.2e} | "
            f"Gate b16xf32={gate_f32.value:.3f}ms oz3={gate_oz3.value:.3f}ms err={gate_err.value:.2e} "
            f"mm={mm_f32.value}/{mm_oz3.value}]"
        )
        assert mhc_err.value <= 1e-5, f"mHC ozaki3 M={m} max abs err: {mhc_err.value}"
        assert gate_err.value <= 1e-4, f"Gate ozaki3 M={m} max abs err: {gate_err.value}"
        assert mm_f32.value == 0, f"Gate b16xf32 M={m} top-6 mismatch: {mm_f32.value}"
        assert mm_oz3.value == 0, f"Gate ozaki3 M={m} top-6 mismatch: {mm_oz3.value}"


def test_up1_p09_swa128_wheels_exact_uint16_parity(p8_lib):
    p8_lib.v41_p8_verify_swa128_wheels_live.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]
    p8_lib.v41_p8_verify_swa128_wheels_live.restype = ctypes.c_int

    wa_mm, wb_self_mm, wb_chunk_mm = (ctypes.c_uint64(999) for _ in range(3))
    wb_err = ctypes.c_double(999.0)
    rc = p8_lib.v41_p8_verify_swa128_wheels_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(wa_mm),
        ctypes.byref(wb_self_mm),
        ctypes.byref(wb_chunk_mm),
        ctypes.byref(wb_err),
    )
    assert rc == 0
    print(f" [SWA-128 Wheel B max_abs_err={wb_err.value:.2e}]")
    assert wa_mm.value == 0, f"Wheel A uint16_t diffs vs live ref: {wa_mm.value}"
    assert wb_self_mm.value == 0, f"Wheel B self-consistency uint16_t diffs: {wb_self_mm.value}"
    assert wb_chunk_mm.value == 0, f"Wheel B chunked uint16_t diffs: {wb_chunk_mm.value}"
    assert wb_err.value <= 1e-2, f"Wheel B max_abs_err too large: {wb_err.value}"

    # Also verify existing chunked FP8/BF16 win_ring suite stays 0 uint16_t diffs
    bf16_mm, fp8_mm, fp8_byte_mm, sng_mm = (ctypes.c_uint64(999) for _ in range(4))
    gt0_ok = ctypes.c_uint32(0)
    rc2 = p8_lib.v41_p8_run_multiseq_chunked_winring_live(
        str(SHADER_METAL).encode(),
        ctypes.byref(bf16_mm),
        ctypes.byref(fp8_mm),
        ctypes.byref(fp8_byte_mm),
        ctypes.byref(sng_mm),
        ctypes.byref(gt0_ok),
    )
    assert rc2 == 0
    assert bf16_mm.value == 0 and fp8_mm.value == 0 and fp8_byte_mm.value == 0
    assert sng_mm.value == 0 and gt0_ok.value == 1
