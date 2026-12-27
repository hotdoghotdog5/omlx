# SPDX-License-Identifier: MIT
"""Regression tests for UP1-P02 exact-32-SG-tree 256T bfloat4 p7_engram_gate_add contract.

Enforces two invariants simultaneously:
1. `encode_p7_engram_gate_add_mtl4` MUST dispatch the UP1-P02 256-thread `bfloat4 xr[5]`
   `p7_engram_gate_add_256t_vec4` kernel on `dim == kDim` (`M > 8`, non-`text_idx`) — zero
   silent disable!
2. `p7_engram_gate_add_256t_vec4` MUST reproduce the exact canonical 1024-thread (32-SG)
   FP32 reduction tree bit-for-bit (0-ULP drift):
   - 4 independent FP32 lane accumulators (`float4 s_xx, s_kk, s_dot`) in exact `i=0..4` FMA order,
   - `p7_reduce_canon_sg32_from_f4`: `(v.x + v.y) + (v.z + v.w)` + `simd_shuffle_xor(1, 2, 4)`
     across each 8-thread group -> exact 32 canonical SG partial sums in `tg_*[32]`,
   - final `sg == 0u` `simd_sum(tg_*[lane])` across all 32 canonical SG partials.
"""
from __future__ import annotations

import ctypes
import re
from pathlib import Path

import numpy as np

_LIBM = ctypes.CDLL(None)
_LIBM_FMAF = _LIBM.fmaf
_LIBM_FMAF.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
_LIBM_FMAF.restype = ctypes.c_float


def _fmaf(a: float, b: float, c: float) -> np.float32:
    return np.float32(_LIBM_FMAF(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c)))

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
HEAD_DISPATCH_MM = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm"
P7_SHADER = NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal"


def _extract_func(src: str, name: str) -> str:
    idx = src.find(name)
    assert idx >= 0, f"Function {name} not found"
    brace = src.find("{", idx)
    assert brace >= 0
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unbalanced braces in {name}")


def _bottom_up_32_tree_fp32(vals: np.ndarray) -> np.float32:
    """Exact Apple Silicon AGX3 32-lane simd_sum bottom-up butterfly tree (xor 1,2,4,8,16)."""
    assert vals.shape == (32,) and vals.dtype == np.float32
    a = vals.copy()
    for stride in (1, 2, 4, 8, 16):
        b = np.empty_like(a)
        for i in range(32):
            b[i] = np.float32(a[i] + a[i ^ stride])
        a = b
    return np.float32(a[0])


def test_engram_gate_add_m_gt_8_dispatches_exact_32sg_256t_vec4() -> None:
    """UP1-P02: M > 8 dim == kDim non-text_idx branch must dispatch p.engram_gate_add_vec4."""
    src = HEAD_DISPATCH_MM.read_text(encoding="utf-8")
    body = _extract_func(src, "void encode_p7_engram_gate_add_mtl4(")
    assert "else if (dim == kDim && p.engram_gate_add_vec4 != nil)" in body, (
        "UP1-P02 deviation: encode_p7_engram_gate_add_mtl4 must NOT silently disable "
        "p.engram_gate_add_vec4 on M > 8 dim == kDim"
    )
    vec4_branch = body.split("else if (dim == kDim && p.engram_gate_add_vec4 != nil)", 1)[1].split("} else {", 1)[0]
    assert "[arg_table setAddress:h_io_gpu_addr atIndex:7];" in vec4_branch
    assert "[enc4 setArgumentTable:arg_table];" in vec4_branch
    assert "[enc4 setComputePipelineState:p.engram_gate_add_vec4];" in vec4_branch
    assert "threadsPerThreadgroup:MTLSizeMake(256, 1, 1)" in vec4_branch
    # Canonical 1024T kernel remains wired for text_idx and non-kDim fallback
    assert "[enc4 setComputePipelineState:p.engram_gate_add];" in body
    assert "threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)" in body


def test_engram_gate_add_256t_vec4_implements_exact_32sg_canonical_tree() -> None:
    """Verify UP1-P02 256T bfloat4 xr[5] kernel implements exact 32-SG canonical FP32 tree."""
    shader = P7_SHADER.read_text(encoding="utf-8")
    helper = _extract_func(shader, "static inline float p7_reduce_canon_sg32_from_f4(")
    assert "(v.x + v.y) + (v.z + v.w)" in helper
    for xor_off in ("1u", "2u", "4u"):
        assert f"simd_shuffle_xor(s, {xor_off})" in helper

    body = _extract_func(shader, "kernel void p7_engram_gate_add_256t_vec4(")
    assert "vec<bfloat, 4> xr[5];" in body
    assert "float4 s_xx" in body and "float4 s_kk" in body and "float4 s_dot" in body
    assert "p7_reduce_canon_sg32_from_f4(s_xx)" in body
    assert "p7_reduce_canon_sg32_from_f4(s_kk)" in body
    assert "p7_reduce_canon_sg32_from_f4(s_dot)" in body
    assert "threadgroup float tg_xx[32], tg_kk[32], tg_dot[32], tg_gate[1];" in body
    assert "if ((lane & 7u) == 0u)" in body
    assert "const uint canon_sg = sg * 4u + (lane >> 3u);" in body
    assert "simd_sum(tg_xx[lane])" in body
    assert "simd_sum(tg_kk[lane])" in body
    assert "simd_sum(tg_dot[lane])" in body
    # Guard against regression back to approximate 8-SG tree
    assert "tg_xx[8]" not in body
    assert "(lane < 8u)" not in body


def test_engram_gate_add_variants_remain_compiled_for_kernel_union() -> None:
    """All p7_engram_gate_add Metal kernels remain compiled & bound (0 dropped kernels)."""
    shader = P7_SHADER.read_text(encoding="utf-8")
    dispatch = HEAD_DISPATCH_MM.read_text(encoding="utf-8")
    for kname in (
        "p7_engram_gate_add",
        "p7_engram_gate_add_256t_vec4",
        "p7_engram_gate_add_256t_vec4_splitd",
    ):
        assert re.search(rf"\bkernel\s+void\s+{kname}\s*\(", shader), f"Missing kernel {kname}"
        assert f'"{kname}"' in dispatch, f"Missing pipeline bind for {kname}"


def test_exact_32sg_256t_vec4_matches_canonical_1024t_bit_for_bit_on_5120_vec() -> None:
    """Prove exact-32-SG-tree 256T vec4 produces 0-ULP bit-exact sums vs 1024T 32-SG at D=5120."""
    rng = np.random.default_rng(1214)
    D = 5120

    def _to_bf16_f32(arr: np.ndarray) -> np.ndarray:
        return (arr.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)

    for _ in range(4):
        x = _to_bf16_f32(rng.normal(0.0, 1.5, size=D))
        k = _to_bf16_f32(rng.normal(0.0, 1.5, size=D))
        qw = _to_bf16_f32(rng.normal(0.0, 1.0, size=D))
        kw = _to_bf16_f32(rng.normal(0.0, 1.0, size=D))
        w = (qw * kw).astype(np.float32)

        # 1) Canonical 1024-thread (32-SG) p7_engram_gate_add
        c_xx = np.zeros(1024, dtype=np.float32)
        c_kk = np.zeros(1024, dtype=np.float32)
        c_dd = np.zeros(1024, dtype=np.float32)
        for i in range(5):
            sl = slice(i * 1024, (i + 1) * 1024)
            for t in range(1024):
                xv = float(x[sl][t])
                kv = float(k[sl][t])
                xw = float(np.float32(x[sl][t] * w[sl][t]))
                c_xx[t] = _fmaf(xv, xv, float(c_xx[t]))
                c_kk[t] = _fmaf(kv, kv, float(c_kk[t]))
                c_dd[t] = _fmaf(xw, kv, float(c_dd[t]))
        c_tg_xx = np.array([_bottom_up_32_tree_fp32(c_xx[s * 32 : (s + 1) * 32]) for s in range(32)], dtype=np.float32)
        c_tg_kk = np.array([_bottom_up_32_tree_fp32(c_kk[s * 32 : (s + 1) * 32]) for s in range(32)], dtype=np.float32)
        c_tg_dd = np.array([_bottom_up_32_tree_fp32(c_dd[s * 32 : (s + 1) * 32]) for s in range(32)], dtype=np.float32)
        canon_xx = _bottom_up_32_tree_fp32(c_tg_xx)
        canon_kk = _bottom_up_32_tree_fp32(c_tg_kk)
        canon_dd = _bottom_up_32_tree_fp32(c_tg_dd)

        # 2) New exact-32-SG-tree 256-thread bfloat4 p7_engram_gate_add_256t_vec4
        v_xx = np.zeros((256, 4), dtype=np.float32)
        v_kk = np.zeros((256, 4), dtype=np.float32)
        v_dd = np.zeros((256, 4), dtype=np.float32)
        x4 = x.reshape(1280, 4)
        k4 = k.reshape(1280, 4)
        w4 = w.reshape(1280, 4)
        for i in range(5):
            sl = slice(i * 256, (i + 1) * 256)
            for t in range(256):
                for c in range(4):
                    xv = float(x4[sl][t, c])
                    kv = float(k4[sl][t, c])
                    xw = float(np.float32(x4[sl][t, c] * w4[sl][t, c]))
                    v_xx[t, c] = _fmaf(xv, xv, float(v_xx[t, c]))
                    v_kk[t, c] = _fmaf(kv, kv, float(v_kk[t, c]))
                    v_dd[t, c] = _fmaf(xw, kv, float(v_dd[t, c]))

        def _reduce_8x4_to_32sg(arr256x4: np.ndarray) -> np.ndarray:
            q = np.float32(
                np.float32(arr256x4[:, 0] + arr256x4[:, 1])
                + np.float32(arr256x4[:, 2] + arr256x4[:, 3])
            )
            tg = np.zeros(32, dtype=np.float32)
            for sg in range(8):
                sg_q = q[sg * 32 : (sg + 1) * 32].copy()
                for stride in (1, 2, 4):
                    nxt = np.empty_like(sg_q)
                    for lane in range(32):
                        nxt[lane] = np.float32(sg_q[lane] + sg_q[lane ^ stride])
                    sg_q = nxt
                for sub in range(4):
                    tg[sg * 4 + sub] = sg_q[sub * 8]
            return tg

        vec4_xx = _bottom_up_32_tree_fp32(_reduce_8x4_to_32sg(v_xx))
        vec4_kk = _bottom_up_32_tree_fp32(_reduce_8x4_to_32sg(v_kk))
        vec4_dd = _bottom_up_32_tree_fp32(_reduce_8x4_to_32sg(v_dd))

        assert canon_xx.view(np.uint32) == vec4_xx.view(np.uint32)
        assert canon_kk.view(np.uint32) == vec4_kk.view(np.uint32)
        assert canon_dd.view(np.uint32) == vec4_dd.view(np.uint32)


def test_p3_b1_w13_uses_single_tgmem_struct_for_sv1_safety() -> None:
    """Guard against Metal 4.1 SV=1 dual threadgroup-pointer OOB false-positive in exec_b1_w13.

    Passing two separate `threadgroup float (*rg)[32], threadgroup float (*ru)[32]` pointers
    caused MTL_SHADER_VALIDATION=1 to intermittently flag `rg[sg_id][lane] = ga` (offset >= 1024)
    as invalid threadgroup store and drop writes, corrupting B=1 logits under SV=1.
    """
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "struct P3B1W13Tg" in p3
    assert "threadgroup float (*rg)[32]" not in p3
    assert "threadgroup float (*ru)[32]" not in p3
    assert "threadgroup P3B1W13Tg& tg" in p3
    assert p3.count("threadgroup P3B1W13Tg tg;") == 10


def test_zero_threadgroup_array_pointer_params_across_all_metal_shaders() -> None:
    """Permanent repo-wide Metal 4.1 SV=1 bug-class regression guard.

    Metal 4.1 MTL_SHADER_VALIDATION=1 mis-bound-checks `threadgroup T (*ptr)[...]` helper
    array-pointer parameters and intermittently drops in-bounds threadgroup stores.
    All threadgroup arrays passed to helper functions MUST be wrapped in a `struct` and
    passed by reference (`threadgroup StructName& tg`) instead.
    """
    shaders_dir = NATIVE_ROOT / "shaders"
    metal_files = sorted(shaders_dir.glob("*.metal"))
    assert metal_files, f"No .metal files found under {shaders_dir}"

    pat = re.compile(r"threadgroup[^\n;]*\(\*")
    offenders: list[str] = []
    for path in metal_files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.split("//", 1)[0]
            if pat.search(stripped):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, (
        "Found forbidden Metal 4.1 SV=1-unsafe `threadgroup T (*ptr)[...]` parameter(s):\n"
        + "\n".join(offenders)
    )

    p3 = (shaders_dir / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    for struct_name in (
        "P3B1W13Tg",
        "P3B1W2_12sgTg",
        "P3B1W2Slot6Tg",
        "P3W13Mr4Tg",
        "P3W2Mr4DualHalfTg",
        "P3W2Mr1DualHalfTg",
        "P3W2Mr4Tb2Tg",
        "P3B1W2SplitgTg",
        "P3W13Mr2Tg",
        "P3W2Mr2DualHalfTg",
        "P3W2PersistTg",
    ):
        assert f"struct {struct_name}" in p3, f"Expected struct {struct_name} in p3_moe_c4_b2_nax.metal"
