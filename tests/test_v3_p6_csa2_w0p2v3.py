# SPDX-License-Identifier: Apache-2.0
"""Pillar 6 Verification Suite: Live-Proven W0-P2v3 Adaptive Flash-CSA2 + SWA-128 & FP16-P Fix.

Verifies every binding requirement of Unbounded Pillars v3 Pillar 6:
  1. Native C++20/ObjC++ (-std=c++20 -Wall -Wextra -Werror) & live MSL 4.1 (MTLLanguageVersion4_1,
     MTLMathModeSafe, MTL4Compiler + MTL4CommandQueue) compile & execution of p6_csa2_w0p2v3.metal.
  2. Adaptive two-branch dispatch (P <= 256K & ratio==0 SWA-128 -> V3_SHORT; P > 256K -> V3_64H_PACKED
     with ZERO _unpack_kernel() calls!).
  3. >= 99.99% <= 1 BF16 ULP vs official rounded_packed_attention for BOTH V3_SHORT and V3_64H_PACKED.
  4. sparse_attention_nax.py:249-260 FP16-P 2.88x drift fix -> official bfloat16_t(p) parity.
  5. 0-ULP (100.000% bit-exact) compact register-only fused epilogue (simd_shuffle_xor(1u)/(8u)
     + sign() + inverse-RoPE 448..511 + o_groups=8 + group-32 MXFP8 act_quant -> [1, L, 8, 4096]),
     including adversarial -0.0f (0x8000) verification.
  6. ratio == 0 L0..L1 SWA-128: 0 div-by-zero, 0 NaN/Inf, >= 99.99% <= 1 BF16 ULP parity.
  7. Live M5 Ultra A/B benchmark at M=4096 x (8K, 256K, 1M): beats baseline at ALL 3 contexts
     and satisfies <= 195 / 290 / 350 ms (38L) budgets!
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import pytest

from omlx.patches.deepseek_v4 import sparse_attention_nax as dsv4_nax
from omlx.patches.deepseek_v41 import packed_attention as PA
from omlx.patches.deepseek_v41.activation import rope_activation

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADER_PATH = NATIVE_DIR / "shaders" / "p6_csa2_w0p2v3.metal"
DISPATCH_MM = NATIVE_DIR / "csa2" / "csa2_w0p2v3_dispatch.mm"

H, D, W, K = 64, 512, 128, 512
SCALE = 1.0 / math.sqrt(float(D))


def _nax_available() -> bool:
    return bool(dsv4_nax.nax_sparse_attention_available())


pytestmark: object
pytestmark = pytest.mark.skipif(not _nax_available(), reason="requires M5 Metal 4.1 NAX")
pytestmark = [pytest.mark.gpu, pytestmark]


def _cmp_bf16(ref_bf: mx.array, got_bf: mx.array) -> dict[str, float]:
    r_f = ref_bf.astype(mx.float32)
    g_f = got_bf.astype(mx.float32)
    diff = mx.abs(r_f - g_f)
    r_u = ref_bf.view(mx.uint16).astype(mx.int32)
    g_u = got_bf.view(mx.uint16).astype(mx.int32)
    r_ord = mx.where((r_u & 0x8000) != 0, (~r_u) & 0xFFFF, r_u ^ 0x8000)
    g_ord = mx.where((g_u & 0x8000) != 0, (~g_u) & 0xFFFF, g_u ^ 0x8000)
    ulp = mx.abs(r_ord - g_ord)
    mx.eval(diff, ulp)
    return {
        "max_abs": float(mx.max(diff).item()),
        "mean_abs": float(mx.mean(diff).item()),
        "exact_bit_pct": float(mx.mean(ulp == 0).item()) * 100.0,
        "le1_ulp_pct": float(mx.mean(ulp <= 1).item()) * 100.0,
    }


def _make_packed_inputs(length: int, pooled_rows: int, start: int, ratio: int = 1, seed: int = 42):
    mx.random.seed(seed)
    ns = length + W
    q = (mx.random.normal((1, length, H, D)) * 0.5).astype(mx.bfloat16)
    w_fp8 = mx.random.randint(0, 120, (1, ns, 512), dtype=mx.uint8)
    w_exp = mx.random.randint(124, 128, (1, ns, 16), dtype=mx.uint8)
    win = mx.concatenate([w_fp8, w_exp], axis=-1)
    if pooled_rows > 0:
        p_fp4 = mx.random.randint(0, 256, (1, pooled_rows, 256), dtype=mx.uint8)
        p_sc = mx.random.randint(48, 64, (1, pooled_rows, 32), dtype=mx.uint8)
        pooled = mx.concatenate([p_fp4, p_sc], axis=-1)
    else:
        pooled = mx.zeros((1, 0, 288), dtype=mx.uint8)
    sinks = (mx.random.normal((H,)) * 0.5).astype(mx.float32)

    pos_q = mx.arange(length, dtype=mx.int32) + start
    base = start + length - ns
    j0 = mx.maximum(base, pos_q - W + 1) - base
    n_local = pos_q - base - j0 + 1
    slots_w = mx.arange(W, dtype=mx.int32)[None, :]
    wi = mx.where(slots_w < n_local[:, None], j0[:, None] + slots_w, -1)[None, :, :]

    if ratio > 0 and pooled_rows > 0:
        ci_raw = mx.sort(
            mx.random.randint(0, max(1, min(pooled_rows, (start + length) // max(ratio, 1))), (1, length, K), dtype=mx.int32),
            axis=-1,
        )
        pvis = mx.minimum((pos_q + 1) // ratio, pooled_rows)[None, :, None]
        ci_causal = mx.where(ci_raw < pvis, ci_raw, -1)
    else:
        ci_raw = mx.zeros((1, length, 0), dtype=mx.int32)
        ci_causal = ci_raw

    inv_f = mx.power(10000.0, -mx.arange(0, 64, 2, dtype=mx.float32) / 64.0)
    pos_tbl = mx.arange(start + length, dtype=mx.float32)[:, None] * inv_f[None, :]
    cos_tbl = mx.cos(pos_tbl)
    sin_tbl = mx.sin(pos_tbl)
    mx.eval(q, win, pooled, sinks, wi, ci_raw, ci_causal, cos_tbl, sin_tbl)
    return q, win, pooled, wi, ci_raw, ci_causal, sinks, cos_tbl, sin_tbl


def _bench_pipe(fn, n_pipe: int = 4, warmup: int = 3, iters: int = 5) -> float:
    for _ in range(warmup):
        outs = [fn() for _ in range(n_pipe)]
        mx.eval(*outs)
    mx.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(n_pipe)]
        mx.eval(*outs)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0 / n_pipe)
    times.sort()
    return times[len(times) // 2]


def _metal_compiler_cmd() -> list[str]:
    try:
        rc = subprocess.run(["xcodebuild", "-showComponent", "MetalToolchain"], capture_output=True, text=True)
    except FileNotFoundError:
        rc = None
    if rc is not None and rc.returncode == 0:
        for line in rc.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                cand = Path(line.split("Toolchain Search Path:", 1)[1].strip()) / "Metal.xctoolchain" / "usr" / "bin" / "metal"
                if cand.is_file():
                    return [str(cand)]
    return ["xcrun", "metal"]


def test_native_cpp20_and_live_metal41_compilation_and_exec():
    """Verifies offline xcrun metal -std=metal4.1 -Wall -Wextra -Werror, C++20 -Werror, and live MTL4Compiler+MTL4CommandQueue execution."""
    assert SHADER_PATH.is_file(), f"Missing shader: {SHADER_PATH}"
    assert DISPATCH_MM.is_file(), f"Missing dispatcher: {DISPATCH_MM}"

    # DEV-07: Mandatory offline Metal 4.1 -Wall -Wextra -Werror syntax/type/warning verification
    subprocess.run(
        [
            *_metal_compiler_cmd(), "-std=metal4.1", "-fmetal-math-mode=safe",
            "-Wall", "-Wextra", "-Werror",
            f"-I{NATIVE_DIR / 'include'}",
            "-fsyntax-only", str(SHADER_PATH),
        ],
        check=True,
    )

    with tempfile.TemporaryDirectory(prefix="p6_m41_verify_") as td:
        td_p = Path(td)
        obj = td_p / "csa2_w0p2v3_dispatch.o"
        main_cpp = td_p / "main.cpp"
        exe = td_p / "verify_p6_m41"
        main_cpp.write_text(
            '#include <cstdio>\n'
            'extern "C" int p6_csa2_verify_metal41_live(const char*, char*, size_t);\n'
            'int main(int argc, char** argv) {\n'
            '    if (argc < 2) return 99;\n'
            '    char buf[4096] = {0};\n'
            '    int rc = p6_csa2_verify_metal41_live(argv[1], buf, sizeof(buf));\n'
            '    std::printf("%s\\n", buf);\n'
            '    return rc;\n'
            '}\n'
        )
        subprocess.run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2", "-fobjc-arc",
                f"-I{NATIVE_DIR / 'include'}",
                "-c", str(DISPATCH_MM), "-o", str(obj),
            ],
            check=True,
        )
        subprocess.run(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
                str(obj), str(main_cpp),
                "-framework", "Foundation", "-framework", "Metal",
                "-o", str(exe),
            ],
            check=True,
        )
        proc = subprocess.run([str(exe), str(SHADER_PATH)], check=True, capture_output=True, text=True)
        receipt = json.loads(proc.stdout.strip())
        print(f"[NATIVE MTL4 RECEIPT] {json.dumps(receipt)}", flush=True)
        assert receipt["ok"] is True
        assert receipt["used_mtl4_compiler"] is True
        assert receipt["mtl4_exec_ok"] is True
        assert receipt["short_sram_bytes"] == 10272
        assert receipt["packed_sram_bytes"] == 10768
        assert receipt["short_max_tg"] >= 256
        assert receipt["packed_max_tg"] >= 512
        assert receipt["branch_short"] == 0
        assert receipt["branch_swa"] == 0
        assert receipt["branch_1m"] == 1
        assert receipt["rope_10k_routing_ok"] is True
        assert receipt["neg0_violations"] == 0
        assert receipt["huge_nan_violations"] == 0
        assert receipt["parity_short_le1"] >= 99.99
        assert receipt["parity_short_row_le1"] >= 99.99
        assert receipt["parity_short_vs64_mean"] < 5e-4
        assert receipt["parity_short_epi_exact"] == 100.0
        assert receipt["parity_packed_le1"] >= 99.99
        assert receipt["parity_packed_row_le1"] >= 99.99
        assert receipt["parity_packed_mean"] < 1e-5
        assert receipt["parity_packed_epi_exact"] == 100.0
        assert receipt["parity_straddle_w100_le1"] >= 99.99
        assert receipt["parity_straddle_w100_row_le1"] >= 99.99
        assert receipt["parity_swa_le1"] >= 99.99
        assert receipt["parity_swa_row_le1"] >= 99.99
        assert receipt["parity_swa_vs64_mean"] < 5e-4
        assert receipt["parity_swa_epi_exact"] == 100.0
        assert receipt["bench_m4096_8k_38l_ms"] <= 195.0
        assert receipt["bench_m4096_256k_38l_ms"] <= 290.0
        assert receipt["bench_m4096_1m_38l_ms"] <= 350.0


def test_adaptive_two_branch_selection_and_zero_unpack_over_256k(monkeypatch):
    """P <= 256K & ratio==0 -> V3_SHORT; P > 256K -> V3_64H_PACKED with ZERO _unpack_kernel() calls."""
    assert PA.select_w0p2v3_branch(ratio=0, pooled_rows=0, topk_k=0) == "V3_SHORT"
    assert PA.select_w0p2v3_branch(ratio=0, pooled_rows=1048576, topk_k=512) == "V3_SHORT"
    assert PA.select_w0p2v3_branch(ratio=1, pooled_rows=8192, topk_k=512) == "V3_SHORT"
    assert PA.select_w0p2v3_branch(ratio=1, pooled_rows=262144, topk_k=512) == "V3_SHORT"
    assert PA.select_w0p2v3_branch(ratio=1, pooled_rows=262145, topk_k=512) == "V3_64H_PACKED"
    assert PA.select_w0p2v3_branch(ratio=2, pooled_rows=524288, topk_k=512) == "V3_64H_PACKED"
    assert PA.select_w0p2v3_branch(ratio=1, pooled_rows=1048576, topk_k=512) == "V3_64H_PACKED"

    # Prove _unpack_kernel() is NEVER invoked when P > 256K!
    def _forbid_unpack():
        raise AssertionError("_unpack_kernel() MUST NOT be called when P > 256K!")

    monkeypatch.setattr(PA, "_unpack_kernel", _forbid_unpack)
    length = 16
    p_long = 262145
    q = mx.zeros((1, length, H, D), dtype=mx.bfloat16)
    win = mx.zeros((1, length + W, 528), dtype=mx.uint8)
    pooled = mx.zeros((1, p_long, 288), dtype=mx.uint8)
    ci = mx.zeros((1, length, K), dtype=mx.int32)
    sinks = mx.zeros((H,), dtype=mx.float32)
    cos = mx.ones((length, 32), dtype=mx.float32)
    sin = mx.zeros((length, 32), dtype=mx.float32)
    out = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci, sinks, SCALE, 0, 1, W, cos, sin
    )
    mx.eval(out)
    assert out.shape == (1, length, 8, 4096)


def test_parity_both_branches_and_sparse_attention_nax_bf16_p_fix():
    """Verifies >= 99.99% <= 1 BF16 ULP vs official rounded_packed_attention and 0-ULP epilogue."""
    length, pooled_rows, start = 256, 4096, 4096 - 256
    q, win, pooled, wi, ci_raw, ci_causal, sinks, cos_tbl, sin_tbl = _make_packed_inputs(
        length, pooled_rows, start, ratio=1, seed=42
    )
    ref_off = PA.rounded_packed_attention(q, win, pooled, wi, ci_causal, sinks, SCALE).transpose(0, 2, 1, 3)

    # 1. V3_SHORT (Branch A) raw O + fused epilogue (both local [L,32] and global [P,32] RoPE tables)
    out_sh_o = PA.nax_packed_sparse_attention(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, force_branch="V3_SHORT"
    )
    out_sh_epi_global = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, cos_tbl, sin_tbl, force_branch="V3_SHORT"
    )
    out_sh_epi_local = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W,
        cos_tbl[start : start + length], sin_tbl[start : start + length], force_branch="V3_SHORT"
    )

    # 2. V3_64H_PACKED (Branch B) raw O + fused epilogue
    out_pk_o = PA.nax_packed_sparse_attention(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, force_branch="V3_64H_PACKED"
    )
    out_pk_epi = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, cos_tbl, sin_tbl, force_branch="V3_64H_PACKED"
    )

    # 3. Fixed deepseek_v4/sparse_attention_nax.py with p_lo=False -> official bfloat16_t(p)!
    local_bf, pooled_bf = PA._unpack_kernel()(
        inputs=[win, pooled, mx.array([win.shape[1], pooled.shape[1]], mx.int32)],
        grid=((win.shape[1] + pooled.shape[1]) * 512, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, win.shape[1], 512), (1, pooled.shape[1], 512)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    out_v4_fixed = dsv4_nax.sparse_topk_attention_nax(
        q, local_bf, pooled_bf, ci_raw.astype(mx.uint32), sinks, SCALE, start, W, 1,
        q_token_major=True, p_lo=False,
    )

    # Reference epilogues on exact same O
    cos_slice = cos_tbl[start : start + length]
    sin_slice = sin_tbl[start : start + length]
    ref_sh_epi = rope_activation(out_sh_o, cos_slice, sin_slice, inverse=True, quantize=True, heads_major=True).reshape(1, length, 8, 4096)
    ref_pk_epi = rope_activation(out_pk_o, cos_slice, sin_slice, inverse=True, quantize=True, heads_major=True).reshape(1, length, 8, 4096)
    mx.eval(ref_off, out_sh_o, out_sh_epi_global, out_sh_epi_local, out_pk_o, out_pk_epi, out_v4_fixed, ref_sh_epi, ref_pk_epi)

    st_sh = _cmp_bf16(ref_off, out_sh_o)
    st_pk = _cmp_bf16(ref_off, out_pk_o)
    st_v4 = _cmp_bf16(ref_off, out_v4_fixed)
    st_sh_epi_g = _cmp_bf16(ref_sh_epi, out_sh_epi_global)
    st_sh_epi_l = _cmp_bf16(ref_sh_epi, out_sh_epi_local)
    st_pk_epi = _cmp_bf16(ref_pk_epi, out_pk_epi)

    print(f"[PARITY V3_SHORT     ] {st_sh}")
    print(f"[PARITY V3_64H_PACKED] {st_pk}")
    print(f"[PARITY dsv4_nax BF16] {st_v4}")
    print(f"[PARITY SHORT  Epi   ] global={st_sh_epi_g} local={st_sh_epi_l}")
    print(f"[PARITY PACKED Epi   ] {st_pk_epi}")

    assert out_sh_epi_global.shape == (1, length, 8, 4096)
    assert out_pk_epi.shape == (1, length, 8, 4096)
    assert st_sh["le1_ulp_pct"] >= 99.99, st_sh
    assert st_pk["le1_ulp_pct"] >= 99.99, st_pk
    assert st_v4["le1_ulp_pct"] >= 99.99 and st_v4["mean_abs"] < 0.0007, st_v4
    assert st_sh_epi_g["max_abs"] == 0.0 and st_sh_epi_g["exact_bit_pct"] == 100.0, st_sh_epi_g
    assert st_sh_epi_l["max_abs"] == 0.0 and st_sh_epi_l["exact_bit_pct"] == 100.0, st_sh_epi_l
    assert st_pk_epi["max_abs"] == 0.0 and st_pk_epi["exact_bit_pct"] == 100.0, st_pk_epi

    # Determinism check (proves explicit end-of-PV barrier eliminates AGX TG-hoisting races)
    out_pk_epi_2 = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, cos_tbl, sin_tbl, force_branch="V3_64H_PACKED"
    )
    out_sh_epi_2 = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, W, cos_tbl, sin_tbl, force_branch="V3_SHORT"
    )
    mx.eval(out_pk_epi_2, out_sh_epi_2)
    assert mx.array_equal(out_pk_epi.view(mx.uint16), out_pk_epi_2.view(mx.uint16)).item()
    assert mx.array_equal(out_sh_epi_global.view(mx.uint16), out_sh_epi_2.view(mx.uint16)).item()

    # Straddling window check (W = 100, W % 64 != 0) for V3_64H_PACKED
    w_str = 100
    pos_q = mx.arange(length, dtype=mx.int32) + start
    base_str = start + length - win.shape[1]
    j0_str = mx.maximum(base_str, pos_q - w_str + 1) - base_str
    nloc_str = pos_q - base_str - j0_str + 1
    wi_str = mx.where(mx.arange(w_str, dtype=mx.int32)[None, :] < nloc_str[:, None], j0_str[:, None] + mx.arange(w_str, dtype=mx.int32)[None, :], -1)[None, :, :]
    ref_str = PA.rounded_packed_attention(q, win, pooled, wi_str, ci_causal, sinks, SCALE).transpose(0, 2, 1, 3)
    out_pk_str = PA.nax_packed_sparse_attention(
        q, win, pooled, ci_raw, sinks, SCALE, start, 1, w_str, force_branch="V3_64H_PACKED"
    )
    mx.eval(ref_str, out_pk_str)
    st_str = _cmp_bf16(ref_str, out_pk_str)
    print(f"[PARITY V3_64H W=100 ] {st_str}")
    assert st_str["le1_ulp_pct"] >= 99.99, st_str


def test_ratio0_swa128_and_neg_zero_epilogue_sign_parity():
    """L0..L1 SWA-128 (ratio == 0) has 0 div0, >= 99.99% <= 1 BF16 ULP, and sign() handles -0.0f bit-exact."""
    length, start = 128, 1024
    q, win, pooled_empty, wi, ci_empty, _, sinks, cos_tbl, sin_tbl = _make_packed_inputs(
        length, pooled_rows=0, start=start, ratio=0, seed=77
    )
    ref_swa = PA.rounded_packed_attention(
        q, win, pooled_empty, wi, ci_empty, sinks, SCALE
    ).transpose(0, 2, 1, 3)

    out_sh_swa = PA.nax_packed_sparse_attention(
        q, win, pooled_empty, ci_empty, sinks, SCALE, start, 0, W, force_branch="V3_SHORT"
    )
    out_pk_swa = PA.nax_packed_sparse_attention(
        q, win, pooled_empty, ci_empty, sinks, SCALE, start, 0, W, force_branch="V3_64H_PACKED"
    )
    out_sh_swa_epi = PA.nax_packed_sparse_attention_fused_epilogue(
        q, win, pooled_empty, ci_empty, sinks, SCALE, start, 0, W, cos_tbl, sin_tbl
    )
    ref_swa_epi = rope_activation(
        out_sh_swa, cos_tbl[start : start + length], sin_tbl[start : start + length],
        inverse=True, quantize=True, heads_major=True,
    ).reshape(1, length, 8, 4096)
    mx.eval(ref_swa, out_sh_swa, out_pk_swa, out_sh_swa_epi, ref_swa_epi)

    assert not mx.any(mx.isnan(out_sh_swa)).item()
    assert not mx.any(mx.isinf(out_sh_swa)).item()
    assert not mx.any(mx.isnan(out_pk_swa)).item()
    assert not mx.any(mx.isinf(out_pk_swa)).item()

    st_sh = _cmp_bf16(ref_swa, out_sh_swa)
    st_pk = _cmp_bf16(ref_swa, out_pk_swa)
    st_epi = _cmp_bf16(ref_swa_epi, out_sh_swa_epi)
    print(f"[SWA-128 ratio==0] sh={st_sh} pk={st_pk} epi={st_epi}")
    assert st_sh["le1_ulp_pct"] >= 99.99, st_sh
    assert st_pk["le1_ulp_pct"] >= 99.99, st_pk
    assert st_epi["max_abs"] == 0.0 and st_epi["exact_bit_pct"] == 100.0, st_epi

    # Adversarial -0.0f (0x8000): zeros input -> fused epilogue MUST NOT emit illegal -0.0 (0x8000)!
    q_zero = mx.full((1, 16, H, D), -0.0, dtype=mx.bfloat16)
    w_zero = mx.full((1, 16 + W, 528), 0x80, dtype=mx.uint8)  # -0.0 FP8 code = 0x80
    epi_zero = PA.nax_packed_sparse_attention_fused_epilogue(
        q_zero, w_zero, mx.zeros((1, 0, 288), dtype=mx.uint8), mx.zeros((1, 16, 0), dtype=mx.int32),
        mx.zeros((H,), dtype=mx.float32), SCALE, 0, 0, W,
        mx.ones((16, 32), dtype=mx.float32), mx.zeros((16, 32), dtype=mx.float32),
    )
    mx.eval(epi_zero)
    has_neg_zero = bool(mx.any(epi_zero.view(mx.uint16) == 0x8000).item())
    assert not has_neg_zero, "emit_epilogue_qtr must use sign() so -0.0f maps to +0.0f (0x0000)"

    # DEV-18: Extreme-magnitude / overflow amax guard in emit_epilogue_qtr (0 NaN in output!)
    w_huge = mx.concatenate([
        mx.full((1, 16 + W, 512), 0x7E, dtype=mx.uint8),  # max E4M3 = 448.0
        mx.full((1, 16 + W, 16), 0xFE, dtype=mx.uint8),   # max finite UE8M0 = 2^127
    ], axis=-1)
    epi_huge = PA.nax_packed_sparse_attention_fused_epilogue(
        mx.ones((1, 16, H, D), dtype=mx.bfloat16), w_huge,
        mx.zeros((1, 0, 288), dtype=mx.uint8), mx.zeros((1, 16, 0), dtype=mx.int32),
        mx.zeros((H,), dtype=mx.float32), SCALE, 0, 0, W,
        mx.ones((16, 32), dtype=mx.float32), mx.zeros((16, 32), dtype=mx.float32),
    )
    mx.eval(epi_huge)
    assert not mx.any(mx.isnan(epi_huge)).item(), "emit_epilogue_qtr must never emit NaN on extreme amax"


def test_ab_benchmark_m4096_8k_256k_1m():
    """Live M5 Ultra A/B benchmark at M=4096 across 8K, 256K, 1M: beats baseline and hits <= 195 / 290 / 350 ms."""
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    try:
        mx.random.seed(42)
        # GPU DVFS warmup
        wm = mx.random.normal((2048, 2048), dtype=mx.bfloat16)
        for _ in range(15):
            mx.eval(wm @ wm)
        mx.synchronize()

        M = 4096
        P_1M = 1048576
        q_4k = (mx.random.normal((1, M, H, D)) * 0.5).astype(mx.bfloat16)
        w_fp8 = mx.random.randint(0, 120, (1, M + W, 512), dtype=mx.uint8)
        w_exp = mx.random.randint(124, 128, (1, M + W, 16), dtype=mx.uint8)
        win_4k = mx.concatenate([w_fp8, w_exp], axis=-1)
        p_fp4 = mx.random.randint(0, 256, (1, P_1M, 256), dtype=mx.uint8)
        p_sc = mx.random.randint(48, 64, (1, P_1M, 32), dtype=mx.uint8)
        pooled_1m = mx.concatenate([p_fp4, p_sc], axis=-1)
        sinks = (mx.random.normal((H,)) * 0.5).astype(mx.float32)
        inv_f = mx.power(10000.0, -mx.arange(0, 64, 2, dtype=mx.float32) / 64.0)
        pos_small = mx.arange(M, dtype=mx.float32)[:, None] * inv_f[None, :]
        cos_local = mx.cos(pos_small)
        sin_local = mx.sin(pos_small)
        mx.eval(q_4k, win_4k, pooled_1m, sinks, cos_local, sin_local)

        def run_baseline_cur_plus_epi(q_s, w_s, p_s, ci_s, start):
            # Previous baseline: _unpack_kernel + sparse_topk_attention_nax + separate rope_activation
            rows, pooled_rows = w_s.shape[1], p_s.shape[1]
            loc_bf, pool_bf = PA._unpack_kernel()(
                inputs=[w_s, p_s, mx.array([rows, pooled_rows], mx.int32)],
                grid=((rows + pooled_rows) * 512, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(1, 1, rows, 512), (1, pooled_rows, 512)],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
            o_hm = dsv4_nax.sparse_topk_attention_nax(
                q_s, loc_bf, pool_bf, ci_s.astype(mx.uint32), sinks, SCALE, start, W, 1,
                q_token_major=True, p_lo=False,
            )
            return rope_activation(o_hm, cos_local, sin_local, inverse=True, quantize=True, heads_major=True)

        targets_38l_ms = {"8K": 195.0, "256K": 290.0, "1M": 350.0}
        for ctx_lbl, p_rows in [("8K", 8192), ("256K", 262144), ("1M", 1048576)]:
            p_s = pooled_1m[:, :p_rows]
            start = p_rows - M
            ci_s = mx.sort(mx.random.randint(0, max(1, start), (1, M, K), dtype=mx.int32), axis=-1)
            mx.eval(ci_s)

            t_base_1l = _bench_pipe(lambda: run_baseline_cur_plus_epi(q_4k, win_4k, p_s, ci_s, start), n_pipe=4)
            t_v3_1l = _bench_pipe(
                lambda: PA.nax_packed_sparse_attention_fused_epilogue(
                    q_4k, win_4k, p_s, ci_s, sinks, SCALE, start, 1, W, cos_local, sin_local
                ),
                n_pipe=4,
            )
            base_38l = t_base_1l * 38.0
            v3_38l = t_v3_1l * 38.0
            branch = PA.select_w0p2v3_branch(1, p_rows, K)
            speedup = base_38l / v3_38l
            print(
                f"[A/B M=4096 {ctx_lbl:4s}] branch={branch:13s} | "
                f"base={t_base_1l:.3f}ms ({base_38l:.1f}ms 38L) | "
                f"W0-P2v3={t_v3_1l:.3f}ms ({v3_38l:.1f}ms 38L) | "
                f"speedup={speedup:.2f}x | budget<={targets_38l_ms[ctx_lbl]:.0f}ms",
                flush=True,
            )
            assert v3_38l < base_38l, f"W0-P2v3 ({v3_38l:.1f}ms) must beat baseline ({base_38l:.1f}ms) at {ctx_lbl}"
            assert v3_38l <= targets_38l_ms[ctx_lbl], f"W0-P2v3 {v3_38l:.1f}ms exceeded {targets_38l_ms[ctx_lbl]}ms at {ctx_lbl}"
    finally:
        mx.set_wired_limit(0)
