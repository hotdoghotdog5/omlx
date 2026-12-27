# SPDX-License-Identifier: MIT
"""GPU W0-8 parity test suite for UP1-P10 (SoA MXFP8 + D4-3 W13 Epilogue + p3_w2 Opt C).

Run serialized on M5 Ultra silicon ONLY via .fifo_queue/pending/ or:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh up1-p10-w08 -- \
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/pytest -v -s tests/test_up1_p10_soa_mxfp8_w13_gpu.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu


def _tool(name: str) -> str:
    path = shutil.which(name)
    assert path is not None, f"required tool not found on PATH: {name}"
    return path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
P1_METAL = NATIVE_DIR / "shaders" / "p1_barriers_common.metal"
P3_METAL = NATIVE_DIR / "shaders" / "p3_moe_c4_b2_nax.metal"
P4_METAL = NATIVE_DIR / "shaders" / "p4_dense_mxfp8_nax.metal"


def _compile_metal41(shader: Path, tmp_path: Path) -> Path:
    out_air = tmp_path / f"{shader.stem}.air"
    cmd = [
        _tool("xcrun"),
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
        str(NATIVE_DIR / "include"),
        "-I",
        str(NATIVE_DIR / "moe"),
        "-I",
        str(NATIVE_DIR / "dense"),
        "-c",
        str(shader),
        "-o",
        str(out_air),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"metal4.1 compile failed for {shader}:\n{res.stderr}"
    return out_air


def _build_metallib(shader: Path, tmp_path: Path) -> Path:
    air = _compile_metal41(shader, tmp_path)
    out_lib = tmp_path / f"{shader.stem}.metallib"
    res = subprocess.run(
        [_tool("xcrun"), "--sdk", "macosx", "metallib", str(air), "-o", str(out_lib)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"metallib link failed for {shader}:\n{res.stderr}"
    return out_lib


def test_w08_metal41_shaders_compile_werror(tmp_path: Path) -> None:
    for shader in (P1_METAL, P3_METAL, P4_METAL):
        air = _compile_metal41(shader, tmp_path)
        assert air.exists() and air.stat().st_size > 0


def test_w08_d43_lane_map_and_exhaustive_mxfp8_ftz_gpu(tmp_path: Path) -> None:
    import mlx.core as mx

    assert mx.metal.is_available()

    p3_lib = _build_metallib(P3_METAL, tmp_path)

    # Compile and execute standalone Metal 4.1 W0-8 probe verifying:
    #   1. All finite normal MXFP8 roundtrip pairs + sc=0/255 + qNaN + -0.0 + +-Inf
    #   2. ALL 568 IEEE-754 FP32 subnormal pairs at sc<=9 constructed via pure integer bits
    #   3. v41_f32_to_fp8_e4m3fn & v41_fp8_e4m3fn_to_bf16_scaled across full sc in [0..255]
    #   4. Real p3_d43_verify_lane_map kernel loaded from p3_moe_c4_b2_nax.metallib (0/512 mismatches!)
    probe_src = f"""
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static const char* kKernelSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
#include "{NATIVE_DIR / 'include' / 'v41_ocp_mx_common.h'}"

static inline ushort ref_e4m3_sc_to_bf16_u16(uint8_t code, uint8_t sc_u8) {{
    if (sc_u8 == 255u || (code & 0x7Fu) == 0x7Fu) return 0x7FC0u;
    const ushort sign16 = (code & 0x80u) ? 0x8000u : 0x0000u;
    const uint mag = code & 0x7Fu;
    if (mag == 0u) return sign16;
    const uint e4 = (mag >> 3) & 0xFu;
    const uint m3 = mag & 0x7u;
    // Exact value = sig4 * 2^exp2 where sig4 in [1..15], exp2 = (e4==0 ? -9 : e4-10) + (sc_u8 - 127)
    const uint sig4 = (e4 == 0u) ? m3 : (8u | m3);
    const int msb = 31 - int(metal::clz(sig4)); // 0..3
    const int exp2 = ((e4 == 0u) ? -9 : (int(e4) - 10)) + (int(sc_u8) - 127);
    const int unbiased = exp2 + msb;
    const uint sig_norm = sig4 << uint(7 - msb); // 8-bit normalized significand [128..255]
    if (unbiased > 127) return ushort(sign16 | 0x7F80u); // +Inf / -Inf
    if (unbiased >= -126) {{
        return ushort(sign16 | (uint(unbiased + 127) << 7) | (sig_norm & 0x7Fu));
    }}
    const int shift = -126 - unbiased;
    if (shift >= 9) return sign16;
    const uint q = sig_norm >> uint(shift);
    const uint rem = sig_norm & ((1u << uint(shift)) - 1u);
    const uint half_b = 1u << uint(shift - 1);
    const uint inc = (rem > half_b || (rem == half_b && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(sign16 | (q + inc));
}}

kernel void w08_mxfp8_ftz_audit(device uint* out_stats [[buffer(0)]], uint gid [[thread_position_in_grid]]) {{
    if (gid != 0u) return;
    uint errs = 0u;
    uint sub_count = 0u;
    uint f32_enc_errs = 0u;
    uint bf16_dec_errs = 0u;

    for (uint sc = 0u; sc <= 254u; ++sc) {{
        const int sc_e = int(sc) - 127;
        for (uint c = 0u; c <= 254u; ++c) {{
            if ((c & 0x7Fu) == 0x7Fu) continue;
            const float q = v41_e4m3fn_to_f32(uint8_t(c));
            if (q == 0.0f) continue;
            const uint qb = as_type<uint>(q);
            const uint q_exp = (qb >> 23) & 0xFFu;
            const uint sum_exp = q_exp + sc;

            if (sum_exp < 128u) {{
                // Construct exact IEEE-754 FP32 subnormal bit pattern via integer math (immune to AGX3 FTZ!)
                const uint shift = 128u - sum_exp;
                const uint sub_man = (0x800000u | (qb & 0x7FFFFFu)) >> shift;
                const uint sub_bits = (qb & 0x80000000u) | sub_man;
                const float sub_val = as_type<float>(sub_bits);
                if (v41_f32_to_fp8_e4m3fn_canon_zero(sub_val, uint8_t(sc)) != uint8_t(c)) errs++;
                if (v41_f32_to_fp8_e4m3fn_u8(sub_val, uint8_t(sc), false) != uint8_t(c)) errs++;
                sub_count++;
            }} else if (sum_exp <= 381u) {{
                const uint norm_bits = (qb & 0x807FFFFFu) | ((sum_exp - 127u) << 23);
                const float val = as_type<float>(norm_bits);
                if (v41_f32_to_fp8_e4m3fn_canon_zero(val, uint8_t(sc)) != uint8_t(c)) errs++;
                if (v41_f32_to_fp8_e4m3fn(val, sc_e) != uint8_t(c)) f32_enc_errs++;
            }}
            const ushort got_bf = as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(uint8_t(c), uint8_t(sc)));
            const ushort exp_bf = ref_e4m3_sc_to_bf16_u16(uint8_t(c), uint8_t(sc));
            if (got_bf != exp_bf) bf16_dec_errs++;
        }}
    }}
    if (sub_count != 568u) errs++;

    // Special values: canon_zero encoder
    if (v41_f32_to_fp8_e4m3fn_canon_zero(NAN, 127u) != 0x7Fu) errs++;
    if (v41_f32_to_fp8_e4m3fn_canon_zero(-NAN, 127u) != 0x7Fu) errs++;
    if (v41_f32_to_fp8_e4m3fn_canon_zero(1.0f, 255u) != 0x7Fu) errs++;
    if (v41_f32_to_fp8_e4m3fn_canon_zero(-0.0f, 127u) != 0x00u) errs++;
    if (v41_f32_to_fp8_e4m3fn_u8(-0.0f, 127u, false) != 0x80u) errs++;
    if (v41_f32_to_fp8_e4m3fn_canon_zero(INFINITY, 127u) != 0x7Eu) errs++;
    if (v41_f32_to_fp8_e4m3fn_canon_zero(-INFINITY, 127u) != 0xFEu) errs++;

    // Special values: v41_f32_to_fp8_e4m3fn (sign-preserving packed encoder)
    if (v41_f32_to_fp8_e4m3fn(-0.0f, 0) != 0x80u) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(+0.0f, 0) != 0x00u) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(NAN, 0) != 0x7Fu) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(-NAN, 0) != 0x7Fu) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(1.0f, 128) != 0x7Fu) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(INFINITY, 0) != 0x7Eu) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(-INFINITY, 0) != 0xFEu) f32_enc_errs++;
    if (v41_f32_to_fp8_e4m3fn(as_type<float>(0x7F000000u), 127) != 0x38u) f32_enc_errs++;

    // Special values: v41_fp8_e4m3fn_to_bf16_scaled
    if (as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(0x00u, 255u)) != 0x7FC0u) bf16_dec_errs++;
    if (as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(0x7Fu, 127u)) != 0x7FC0u) bf16_dec_errs++;
    if (as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(0xFFu, 127u)) != 0x7FC0u) bf16_dec_errs++;
    if (as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(0x80u, 127u)) != 0x8000u) bf16_dec_errs++;
    if (as_type<ushort>(v41_fp8_e4m3fn_to_bf16_scaled(0x00u, 127u)) != 0x0000u) bf16_dec_errs++;

    // Verify 2-normal-factor inverse scaling at sc_e == -127 and +127 and >127
    if (!metal::isfinite(v41_scale_by_ue8m0_inv(1.0f, -127))) errs++;
    if (v41_scale_by_ue8m0_inv(as_type<float>(0x7F000000u), 127) != 1.0f) errs++;
    if (!metal::isnan(v41_scale_by_ue8m0_inv(1.0f, 128))) errs++;

    out_stats[0] = errs;
    out_stats[1] = sub_count;
    out_stats[2] = f32_enc_errs;
    out_stats[3] = bf16_dec_errs;
}}
)MSL";

int main() {{
    @autoreleasepool {{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> audit_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kKernelSrc]
                                                     options:opts error:&err];
        if (!audit_lib) {{ std::fprintf(stderr, "audit lib: %s\\n", err.localizedDescription.UTF8String); return 3; }}
        NSURL* p3_url = [NSURL fileURLWithPath:@"{p3_lib}"];
        id<MTLLibrary> p3_lib = [dev newLibraryWithURL:p3_url error:&err];
        if (!p3_lib) {{ std::fprintf(stderr, "p3 lib: %s\\n", err.localizedDescription.UTF8String); return 4; }}

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto run_buf = [&](id<MTLLibrary> lib, const char* name, uint32_t tg, uint32_t* out4) -> bool {{
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {{ std::fprintf(stderr, "missing fn %s\\n", name); return false; }}
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {{ std::fprintf(stderr, "PSO %s: %s\\n", name, pe.localizedDescription.UTF8String); return false; }}
            id<MTLBuffer> buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            std::memset(buf.contents, 0xFF, 16);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(tg,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::memcpy(out4, buf.contents, 16);
            return true;
        }};

        uint32_t stats[4] = {{99, 0, 99, 99}};
        uint32_t lane_bad[4] = {{99, 0, 0, 0}};
        if (!run_buf(audit_lib, "w08_mxfp8_ftz_audit", 1, stats)) return 5;
        if (!run_buf(p3_lib, "p3_d43_verify_lane_map", 32, lane_bad)) return 6;
        std::printf("ftz_errs=%u sub_count=%u f32_enc_errs=%u bf16_dec_errs=%u lane_map_bad=%u\\n",
                    stats[0], stats[1], stats[2], stats[3], lane_bad[0]);
        return (stats[0] == 0u && stats[1] == 568u && stats[2] == 0u &&
                stats[3] == 0u && lane_bad[0] == 0u) ? 0 : 1;
    }}
}}
"""
    probe_mm = tmp_path / "w08_probe.mm"
    probe_bin = tmp_path / "w08_probe"
    probe_mm.write_text(probe_src)
    c = subprocess.run(
        [
            _tool("clang++"),
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            str(probe_mm),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(probe_bin),
        ],
        capture_output=True,
        text=True,
    )
    assert c.returncode == 0, c.stderr
    r = subprocess.run([str(probe_bin)], capture_output=True, text=True)
    assert r.returncode == 0, f"W0-8 GPU probe failed:\n{r.stdout}\n{r.stderr}"


def test_w08_p4_woa_soa_parity_gpu(tmp_path: Path) -> None:
    import mlx.core as mx

    assert mx.metal.is_available()

    p4_lib = _build_metallib(P4_METAL, tmp_path)

    # Exercises k_p4_soa_quant_woa_x + k_p4_woa_bm64_sk1_gm_soa against live k_p4_woa_bm64_sk1_gm
    # at M=129 (non-multiple of 64 -> GUARD_M tail!) across all 8 o_groups x 1024 = 8192 outputs.
    probe_src = f"""
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "{NATIVE_DIR / 'include' / 'v41_metal41_abi.h'}"
#include "{NATIVE_DIR / 'dense' / 'dense_mxfp8_dispatch.h'}"

static const char* kDequantSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
#include "{NATIVE_DIR / 'include' / 'v41_ocp_mx_common.h'}"

kernel void dequant_soa_to_bf16(
    device const uchar* fp8_in [[buffer(0)]],
    device const uchar* sc_in  [[buffer(1)]],
    device bfloat* bf_out      [[buffer(2)]],
    constant uint& n_elems     [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{{
    if (gid >= n_elems) return;
    bf_out[gid] = v41_fp8_e4m3fn_to_bf16_scaled(fp8_in[gid], sc_in[gid >> 5]);
}}
)MSL";

static inline uint16_t f32_to_bf16_rne(float x) {{
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((u + r) >> 16);
}}

static inline float bf16_to_f32(uint16_t h) {{
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}}

static inline uint32_t xorshift32(uint32_t& s) {{
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}}

int main() {{
    @autoreleasepool {{
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        NSError* err = nil;
        NSURL* p4_url = [NSURL fileURLWithPath:@"{p4_lib}"];
        id<MTLLibrary> p4_lib = [dev newLibraryWithURL:p4_url error:&err];
        if (!p4_lib) {{ std::fprintf(stderr, "p4 lib: %s\\n", err.localizedDescription.UTF8String); return 3; }}
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> dq_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kDequantSrc]
                                                  options:opts error:&err];
        if (!dq_lib) {{ std::fprintf(stderr, "dq lib: %s\\n", err.localizedDescription.UTF8String); return 4; }}

        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        bool check_nan = false;
        [fcv setConstantValue:&check_nan type:MTLDataTypeBool atIndex:0];

        auto mk_pso = [&](id<MTLLibrary> lib, const char* name, MTLFunctionConstantValues* fc) -> id<MTLComputePipelineState> {{
            NSError* pe = nil;
            id<MTLFunction> fn = fc
                ? [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:fc error:&pe]
                : [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {{ std::fprintf(stderr, "fn %s: %s\\n", name, pe ? pe.localizedDescription.UTF8String : "missing"); return nil; }}
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!pso) {{ std::fprintf(stderr, "pso %s: %s\\n", name, pe ? pe.localizedDescription.UTF8String : "err"); return nil; }}
            return pso;
        }};

        id<MTLComputePipelineState> p_quant = mk_pso(p4_lib, "k_p4_soa_quant_woa_x", nil);
        id<MTLComputePipelineState> p_soa   = mk_pso(p4_lib, "k_p4_woa_bm64_sk1_gm_soa", fcv);
        id<MTLComputePipelineState> p_ref   = mk_pso(p4_lib, "k_p4_woa_bm64_sk1_gm", fcv);
        id<MTLComputePipelineState> p_dq    = mk_pso(dq_lib, "dequant_soa_to_bf16", nil);
        if (!p_quant || !p_soa || !p_ref || !p_dq) return 5;

        constexpr uint32_t M = 129u; // exercises full tiles (0..63, 64..127) + GUARD_M tail (128)!
        constexpr uint32_t N = 8192u;
        constexpr uint32_t K = 4096u;
        constexpr uint32_t K_TOT = 32768u;
        constexpr uint32_t N_ELEMS = M * K_TOT;
        constexpr uint32_t N_GROUPS = N_ELEMS / 32u;

        id<MTLBuffer> b_x_bf    = [dev newBufferWithLength:size_t(N_ELEMS) * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x_dq    = [dev newBufferWithLength:size_t(N_ELEMS) * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x_fp8   = [dev newBufferWithLength:size_t(N_ELEMS) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x_sc    = [dev newBufferWithLength:size_t(N_GROUPS) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_w       = [dev newBufferWithLength:size_t(N) * size_t(K) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_s2d     = [dev newBufferWithLength:size_t(N / 32u) * size_t(K / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_soa = [dev newBufferWithLength:size_t(M) * size_t(N) * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_ref = [dev newBufferWithLength:size_t(M) * size_t(N) * 2u options:MTLResourceStorageModeShared];

        uint32_t rng = 0x5EED1234u;
        uint16_t* xp = static_cast<uint16_t*>(b_x_bf.contents);
        for (size_t i = 0; i < N_ELEMS; ++i) {{
            if (i < 32u) {{
                xp[i] = (i == 0u) ? 0x8000u : ((i == 1u) ? 0x0000u : f32_to_bf16_rne(float(int(i) - 16) * 0.25f));
            }} else {{
                float v = (float(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 4.0f;
                xp[i] = f32_to_bf16_rne(v);
            }}
        }}
        uint8_t* wp = static_cast<uint8_t*>(b_w.contents);
        for (size_t i = 0; i < size_t(N) * size_t(K); ++i) {{
            uint8_t code = uint8_t(xorshift32(rng) & 0x7Fu);
            if (code == 0x7Fu) code = 0x7Eu;
            uint8_t sgn = uint8_t((xorshift32(rng) & 1u) << 7);
            wp[i] = sgn | code;
        }}
        uint8_t* sp = static_cast<uint8_t*>(b_s2d.contents);
        for (size_t i = 0; i < size_t(N / 32u) * size_t(K / 32u); ++i) {{
            sp[i] = uint8_t(120u + (xorshift32(rng) % 7u));
        }}
        std::memset(b_out_soa.contents, 0, size_t(M) * size_t(N) * 2u);
        std::memset(b_out_ref.contents, 0, size_t(M) * size_t(N) * 2u);

        P4DenseGemmArgs qargs{{}};
        qargs.a_ptr = b_x_bf.gpuAddress;
        qargs.c_ptr = b_x_fp8.gpuAddress;
        qargs.M = M;
        qargs.K = K_TOT;
        p4_set_a_sc_ptr(qargs, b_x_sc.gpuAddress);
        qargs.a_flags = kP4FlagSoaMxfp8Act;

        P4DenseGemmArgs sargs{{}};
        sargs.a_ptr = b_x_fp8.gpuAddress;
        sargs.b_ptr = b_w.gpuAddress;
        sargs.bs2d_ptr = b_s2d.gpuAddress;
        sargs.c_ptr = b_out_soa.gpuAddress;
        sargs.M = M; sargs.N = N; sargs.N1 = N; sargs.K = K;
        sargs.SK = 1u; sargs.K_chunk = K; sargs.swizzle_g = 8u;
        p4_set_a_sc_ptr(sargs, b_x_sc.gpuAddress);
        sargs.a_flags = kP4FlagSoaMxfp8Act;

        P4DenseGemmArgs rargs{{}};
        rargs.a_ptr = b_x_dq.gpuAddress;
        rargs.b_ptr = b_w.gpuAddress;
        rargs.bs2d_ptr = b_s2d.gpuAddress;
        rargs.c_ptr = b_out_ref.gpuAddress;
        rargs.M = M; rargs.N = N; rargs.N1 = N; rargs.K = K;
        rargs.SK = 1u; rargs.K_chunk = K; rargs.swizzle_g = 8u;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_quant];
        [enc setBytes:&qargs length:sizeof(qargs) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(((K_TOT >> 5) + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t ne = N_ELEMS;
        [enc setComputePipelineState:p_dq];
        [enc setBuffer:b_x_fp8 offset:0 atIndex:0];
        [enc setBuffer:b_x_sc  offset:0 atIndex:1];
        [enc setBuffer:b_x_dq  offset:0 atIndex:2];
        [enc setBytes:&ne length:sizeof(ne) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N_ELEMS + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const uint32_t gx = (N + 63u) / 64u;
        const uint32_t gy = (M + 63u) / 64u;
        [enc setComputePipelineState:p_soa];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_ref];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {{
            std::fprintf(stderr, "cmd buf error: %s\\n", cb.error.localizedDescription.UTF8String);
            return 6;
        }}

        const uint16_t* o_soa = static_cast<const uint16_t*>(b_out_soa.contents);
        const uint16_t* o_ref = static_cast<const uint16_t*>(b_out_ref.contents);
        size_t non_exact = 0, bad_nan = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (size_t i = 0; i < size_t(M) * size_t(N); ++i) {{
            if (o_soa[i] != o_ref[i]) non_exact++;
            float a = bf16_to_f32(o_soa[i]);
            float b = bf16_to_f32(o_ref[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) {{ bad_nan++; continue; }}
            double d = std::fabs(double(a) - double(b));
            if (d > max_abs) max_abs = d;
            double denom = std::max(std::fabs(double(b)), 1e-6);
            if (d / denom > max_rel) max_rel = d / denom;
        }}
        std::printf("woa_soa_parity M=%u N=%u non_exact=%zu bad_nan=%zu max_abs=%.6g max_rel=%.6g\\n",
                    M, N, non_exact, bad_nan, max_abs, max_rel);
        return (bad_nan == 0 && non_exact == 0) ? 0 : (bad_nan == 0 && max_rel <= 1e-2 ? 0 : 1);
    }}
}}
"""
    probe_mm = tmp_path / "w08_woa_soa_probe.mm"
    probe_bin = tmp_path / "w08_woa_soa_probe"
    probe_mm.write_text(probe_src)
    c = subprocess.run(
        [
            _tool("clang++"),
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-I",
            str(NATIVE_DIR / "include"),
            "-I",
            str(NATIVE_DIR / "dense"),
            str(probe_mm),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(probe_bin),
        ],
        capture_output=True,
        text=True,
    )
    assert c.returncode == 0, c.stderr
    r = subprocess.run([str(probe_bin)], capture_output=True, text=True)
    assert r.returncode == 0, f"W0-8 wo_a SoA GPU probe failed:\n{r.stdout}\n{r.stderr}"
