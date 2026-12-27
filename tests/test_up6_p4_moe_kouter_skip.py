# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe verification of UP6-P4:
Zero-Bloat K-Outer BK=1 Dynamic Activation-Gated MoE.

Strictly pure-CPU (ZERO Metal GPU / ANE / MLX / macOS-only .so imports):
  1. ABI contracts (B2KOuterDirHeader=64 B "14K2", MoeSparsePtrs=128 B with NO
     w3_row_norms_fp8, LayerWeightPtrs=512 B, P3MoeDispatchArgs=192 B,
     P3B1DispatchArgs=192 B, W1 BK=512 = 8,320 B = 65 exact 128 B CLs).
  2. Real C++20 packer/unpacker round-trip of pack_w2_kouter_b2_14k2 &
     unpack_w2_kouter_b2_14k2 with >3,576 escapes in a SINGLE (e, kg) bucket
     (0 cnt_10b overflow via sentinel kg_off[]!), mixed base_nt_1b in {0,1}
     ({119,120}), and extreme scales {0,116,118,119,120,121,122,123,126,254}.
  3. PO-D2-4 exact soundness verification (1.0672f normal + 2^-9 * sc_aq slack,
     0 violations across normal, boundary 1/64, and subnormal/FTZ activations).
  4. M_cap(beta) routing: m_e >= 3 ALWAYS routes directly to dense NAX.
  5. Layer policy: L0..L2 & L38..L39 stay N-outer B2 (tau_l == 0.0); L3..L37 allow K-outer.
  6. Strict Track-A / Track-B isolation: --opt-in-moe-w32-skip OFF by default,
     opt_in_moe_w32_skip_enabled() defaults False, shader & dispatcher hygiene checks.
"""

from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41 import metal41_engine

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _e4m3fn_to_f64(code: int) -> float:
    mag = code & 0x7F
    if mag == 0x7F:
        return math.nan
    sign = -1.0 if (code & 0x80) else 1.0
    exp_bits = (mag >> 3) & 0x0F
    mant = mag & 0x07
    if exp_bits == 0:
        return sign * math.ldexp(float(mant), -9)
    return sign * math.ldexp(1.0 + float(mant) / 8.0, exp_bits - 7)


def _ceil_e4m3fn(x: float) -> int:
    if not (x > 0.0):
        return 0
    if x >= 448.0:
        return 0x7E
    for c in range(1, 0x7F):
        if _e4m3fn_to_f64(c) >= x:
            return c
    return 0x7E


def _round_e4m3_act_quant(a: float, sc_f: float) -> float:
    if math.isnan(a):
        return math.nan
    bits = struct.unpack("<I", struct.pack("<f", sc_f))[0]
    sc_e = max(-126, min(127, ((bits >> 23) & 0xFF) - 127))
    inv_sc = math.ldexp(1.0, -sc_e)
    sc_v = max(-448.0, min(448.0, a * inv_sc))
    b = min(abs(sc_v), 448.0)
    bb = struct.unpack("<I", struct.pack("<f", b))[0]
    e = max(((bb >> 23) & 0xFF) - 127 - 3, -9)
    step = math.ldexp(1.0, e)
    inv_step = math.ldexp(1.0, -e)
    q = min(round(b * inv_step) * step, 448.0)
    if sc_v > 0.0:
        return q * sc_f
    if sc_v < 0.0:
        return -q * sc_f
    return 0.0


def test_up6_p4_cpp20_14k2_sentinel_roundtrip_and_abi() -> None:
    """Compile & run real moe_c4_b2_pack.cpp verifying 14K2 sentinel kg_off[] (>3,576 esc/kg),
    base_nt_1b {119,120}, PO-D2-4 norms, W1 BK=512, W3 split, and M_cap(beta) routing."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required on PATH"

    cpp_src = r"""
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"

static_assert(sizeof(B2KOuterDirHeader) == 64u && alignof(B2KOuterDirHeader) == 64u, "14K2 hdr 64B");
static_assert(sizeof(MoeSparsePtrs) == 128u && alignof(MoeSparsePtrs) == 64u, "MoeSparsePtrs 128B");
static_assert(sizeof(LayerWeightPtrs) == 512u, "LayerWeightPtrs 512B preserved");
static_assert(sizeof(P3MoeDispatchArgs) == 192u, "P3MoeDispatchArgs 192B preserved");
static_assert(sizeof(P3B1DispatchArgs) == 192u, "P3B1DispatchArgs 192B preserved");
static_assert(kP3B2KOuterDirMagic == 0x324B3431u, "14K2 magic");
static_assert(kP4W1SplitSuperTileBytes == 8320u && (kP4W1SplitSuperTileBytes % 128u) == 0u, "W1 BK=512 65 CLs");
static_assert(kP4W3SplitScaleRowBytes == 40u, "W3 40B scales");
static_assert(kP4MCapHardMax == 2u, "M_cap hard max 2");

int main() {
    using namespace omlx::v41::moe;

    // 1. Layer policy: L0..L2 & L38..L39 MUST stay N-outer B2; L3..L37 allow K-outer (35/40).
    uint32_t allowed = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool ok = v41_p4_layer_allows_kouter(l);
        if (l <= 2u || l >= 38u) assert(!ok);
        else { assert(ok); allowed++; }
    }
    assert(allowed == 35u);

    // 2. M_cap(beta) routing: m_e >= 3 ALWAYS returns false (dense NAX on K-outer W2)!
    assert(v41_p4_m_cap_from_beta(0.85f, 0.30f) == 1u);
    assert(v41_p4_m_cap_from_beta(0.95f, 0.30f) == 2u);
    assert(v41_p4_m_cap_from_beta(0.90f, 0.50f) == 2u);
    for (uint32_t cap = 0u; cap <= 10u; ++cap) {
        assert(!v41_p4_route_m_cap_sparse(0u, cap));
        for (uint32_t m = 3u; m <= 64u; ++m) {
            assert(!v41_p4_route_m_cap_sparse(m, cap));
        }
    }
    assert(!v41_p4_route_m_cap_sparse(1u, 0u));
    assert(v41_p4_route_m_cap_sparse(1u, 1u));
    assert(!v41_p4_route_m_cap_sparse(2u, 1u));
    assert(v41_p4_route_m_cap_sparse(1u, 2u));
    assert(v41_p4_route_m_cap_sparse(2u, 2u));
    assert(v41_p4_route_m_cap_sparse(2u, 99u)); // clamped <= 2!

    // 3. Synthetic E=2 W2 stress test:
    //    - (e=0, kg=0): >3,800 escapes (FAR over cnt_10b=1,023 limit!) -> tests sentinel kg_off[]!
    //    - (e=0, kg=1): mostly {120..123} -> forces base_nt_1b == 1 (120u)!
    //    - (e=1, kg=71): extreme scales {0, 116, 118, 126, 254} on final kg slot!
    const uint32_t E = 2u;
    const size_t raw_w_bytes = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t raw_s_bytes = size_t(E) * kDim * kP4KOuterW2Kg;
    std::vector<uint8_t> w2(raw_w_bytes), s2(raw_s_bytes, 119u);

    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < raw_w_bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        w2[i] = uint8_t((rng >> 24u) & 0xFFu);
    }
    // (e=0, kg=0): 4,000 escapes (overflows cnt_10b almost 4x!)
    const uint8_t ext_sc[10] = {0u, 116u, 118u, 119u, 120u, 121u, 122u, 123u, 126u, 254u};
    for (uint32_t n = 0u; n < 4000u; ++n) {
        s2[(0u * kDim + n) * kP4KOuterW2Kg + 0u] = ext_sc[(n % 2u == 0u) ? 0u : (n % 3u == 0u ? 1u : 9u)];
    }
    // (e=0, kg=1): force base_nt_1b == 1 (all 123 except 1 escape at 118)
    for (uint32_t n = 0u; n < kDim; ++n) {
        s2[(0u * kDim + n) * kP4KOuterW2Kg + 1u] = 123u;
    }
    s2[(0u * kDim + 5119u) * kP4KOuterW2Kg + 1u] = 118u;
    // (e=1, kg=71): final kg boundary + mixed extreme scales
    for (uint32_t n = 0u; n < 1500u; ++n) {
        s2[(1u * kDim + n) * kP4KOuterW2Kg + 71u] = ext_sc[n % 10u];
    }

    std::vector<uint8_t> k_tiles(w2_kouter_tiles_bytes(E));
    std::vector<uint8_t> k_scales(w2_kouter_scales_bytes(E));
    std::vector<uint8_t> col_norms(w2_col_norms_fp8_bytes(E));
    std::vector<uint8_t> dir_blob;
    std::vector<uint32_t> base_nt;

    assert(w2_base_nt_1b_bytes(E) == ((size_t(E) * kP4KOuterW2Kg + 31u) / 32u) * sizeof(uint32_t));
    const uint64_t n_esc = pack_w2_kouter_b2_14k2(
        E, w2.data(), s2.data(),
        k_tiles.data(), k_scales.data(), col_norms.data(),
        dir_blob, base_nt, 1u);
    assert(base_nt.size() * sizeof(uint32_t) == w2_base_nt_1b_bytes(E));
    assert(n_esc > 4000u);
    assert(dir_blob.size() >= sizeof(B2KOuterDirHeader));

    B2KOuterDirHeader hdr{};
    std::memcpy(&hdr, dir_blob.data(), sizeof(hdr));
    assert(hdr.magic == kP3B2KOuterDirMagic);
    assert(hdr.num_experts == E && hdr.num_kg == kP4KOuterW2Kg && hdr.num_rows == kDim);
    assert(hdr.num_escapes == n_esc);

    // Check sentinel kg_off[0..1] for (e=0, kg=0) has 4,000 entries (>1,023 cnt_10b!)
    const auto* kg_off = reinterpret_cast<const uint32_t*>(dir_blob.data() + hdr.kg_off_byte_off);
    assert((kg_off[1] - kg_off[0]) == 4000u);

    // Check base_nt_1b bit for (e=0, kg=1) == 1 (120u)
    assert(((base_nt[0] >> 1u) & 1u) == 1u);

    // Exact bit-for-bit unpack round-trip!
    std::vector<uint8_t> dec_w2(raw_w_bytes), dec_s2(raw_s_bytes);
    unpack_w2_kouter_b2_14k2(E, k_tiles.data(), k_scales.data(), dir_blob.data(), dec_w2.data(), dec_s2.data());
    assert(std::memcmp(w2.data(), dec_w2.data(), raw_w_bytes) == 0);
    assert(std::memcmp(s2.data(), dec_s2.data(), raw_s_bytes) == 0);

    // Negative test: corrupted magic must throw out_of_range!
    std::vector<uint8_t> bad_blob = dir_blob;
    bad_blob[0] ^= 0xFFu;
    bool threw = false;
    try {
        unpack_w2_kouter_b2_14k2(E, k_tiles.data(), k_scales.data(), bad_blob.data(), dec_w2.data(), dec_s2.data());
    } catch (const std::out_of_range&) {
        threw = true;
    }
    assert(threw);

    // 4. PO-D2-4 ceil_e4m3fn monotonicity & sound upper bound check
    for (double x : {0.0, 1e-6, 1.0/512.0, 1.0/64.0, 1.0, 1.0625, 1.125, 10.0, 447.9, 448.0}) {
        const uint8_t c = po_d2_4_ceil_e4m3fn(x);
        assert(po_d2_4_e4m3fn_to_f64(c) >= x);
    }
    // Note subnormal rounding: h_pre = (1/512) * 0.501 -> rounds UP to 1/512 (2x)
    const float sc_aq = 1.0f;
    const float h_sub = (1.0f / 512.0f) * 0.501f;
    const uint8_t nm = po_d2_4_ceil_e4m3fn(2.0);
    const float bnd = po_d2_4_sound_salience_bound(h_sub, sc_aq, nm);
    assert(bnd >= (1.0f / 512.0f) * 2.0f);

    // 5. Split W1 (BK=512, 8,320 B = 65 CLs) & Split W3 ([E,2304,2560 B] + [E,2304,40 B])
    const size_t w13_w_bytes = size_t(1u) * kMoeInter * (kDim / 2u);
    const size_t w13_s_bytes = size_t(1u) * kMoeInter * (kDim / 32u);
    std::vector<uint8_t> w1(w13_w_bytes, 0x35u), s1(w13_s_bytes, 119u);
    std::vector<uint8_t> w3(w13_w_bytes, 0x42u), s3(w13_s_bytes, 120u);
    s1[0] = 126u; s3[0] = 117u;
    std::vector<uint32_t> w1_out(w1_split_bk512_tiles_bytes(1u) / 4u);
    std::vector<uint8_t> w1_csr, w3_csr;
    std::vector<uint8_t> w3_out(w3_split_tiles_bytes(1u)), s3_out(w3_split_scales_bytes(1u));
    assert(pack_w1_split_bk512_b2(1u, w1.data(), s1.data(), w1_out.data(), w1_csr, 1u) == 1u);
    assert(pack_w3_split_b2(1u, w3.data(), s3.data(), w3_out.data(), s3_out.data(), w3_csr, 1u) == 1u);

    std::printf("PASS_UP6_P4_CPP20 n_esc=%llu dir_bytes=%zu allowed_layers=%u\n",
                (unsigned long long)n_esc, dir_blob.size(), allowed);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up6_p4_cpp_") as td:
        src = Path(td) / "verify_up6_p4.cpp"
        exe = Path(td) / "verify_up6_p4"
        src.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                f"-I{NATIVE_ROOT}",
                str(src),
                str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_UP6_P4_CPP20" in r.stdout
        assert "allowed_layers=35" in r.stdout


def test_po_d2_4_soundness_zero_violations() -> None:
    """Exhaustive check across normal, 1/64 boundary, and subnormal/FTZ E4M3FN values:
    fixed PO-D2-4 (1.0672f * |h_pre| + 2^-9 * sc_aq) * ceil_e4m3fn(norm) has 0 violations,
    while old 1.008f fails on real post-act_quant rounding."""
    norm_true = 1.0625 - 1e-4  # worst-case RNE/ceil test
    norm_ceil_code = _ceil_e4m3fn(norm_true)
    norm_ceil = _e4m3fn_to_f64(norm_ceil_code)
    assert norm_ceil >= norm_true

    sc_f = 1.0
    violations_fixed = 0
    violations_old = 0
    # Dense sweep across subnormals [0..2^-6] and normals [2^-6..448]
    test_vals = [i * math.ldexp(1.0, -12) for i in range(0, 128)]
    test_vals += [math.ldexp(1.0, e) * (1.0 + m / 16.0 - 1e-6) for e in range(-6, 9) for m in range(16)]
    test_vals += [1.0 / 512.0 * 0.501, 1.0 / 64.0 - 1.0 / 1024.0 + 1e-6, 447.999]

    for h_pre in test_vals:
        if h_pre > 448.0 * sc_f:
            continue
        # Simulate BF16 RNE rounding on h_pre
        bf_u32 = struct.unpack("<I", struct.pack("<f", h_pre))[0]
        bf_rne = (bf_u32 + 0x7FFF + ((bf_u32 >> 16) & 1)) & 0xFFFF0000
        h_bf = struct.unpack("<f", struct.pack("<I", bf_rne))[0]
        h_post = _round_e4m3_act_quant(h_bf, sc_f)
        lhs = abs(h_post) * norm_true
        rhs_fixed = (1.0672 * abs(h_bf) + (1.0 / 512.0) * sc_f) * norm_ceil
        rhs_old = (1.008 * abs(h_bf)) * norm_ceil
        if lhs > rhs_fixed * (1.0 + 1e-12):
            violations_fixed += 1
        if lhs > rhs_old * (1.0 + 1e-12):
            violations_old += 1

    assert violations_fixed == 0, f"PO-D2-4 violated {violations_fixed} times!"
    assert violations_old > 0, "Expected old 1.008f bound to fail post-act_quant"


def test_track_b_opt_in_off_by_default_and_no_banned_patterns() -> None:
    """Verify --opt-in-moe-w32-skip is strictly OFF by default and banned RT2-D2 traps are absent."""
    # 1. Python env flag helper defaults to False
    import os

    prev = os.environ.pop("OMLX_V41_OPT_IN_MOE_W32_SKIP", None)
    try:
        assert metal41_engine.opt_in_moe_w32_skip_enabled() is False
        os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = "0"
        assert metal41_engine.opt_in_moe_w32_skip_enabled() is False
        os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = "1"
        assert metal41_engine.opt_in_moe_w32_skip_enabled() is True
    finally:
        if prev is None:
            os.environ.pop("OMLX_V41_OPT_IN_MOE_W32_SKIP", None)
        else:
            os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = prev

    # 2. CLI flag exists and defaults False
    cli_py = (REPO_ROOT / "omlx" / "cli.py").read_text(encoding="utf-8")
    assert '"--opt-in-moe-w32-skip"' in cli_py
    assert 'os.environ["OMLX_V41_OPT_IN_MOE_W32_SKIP"] = "1"' in cli_py

    # 3. ABI struct has NO w3_row_norms_fp8 field
    abi_h = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    m = re.search(r"struct V41_ALIGNAS\(64\) MoeSparsePtrs \{.*?\};", abi_h, re.S)
    assert m is not None
    assert "w3_row_norms_fp8" not in m.group(0)

    # 4. Dispatcher defaults to Track-A (opt_in=false, tau=0.0f) and gates nonzero tau fail-closed
    disp_h = (NATIVE_ROOT / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    assert "bool     opt_in_moe_w32_skip = false;" in disp_h
    assert "float    tau_layer           = 0.0f;" in disp_h
    disp_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "void MoeDispatcher::encode_kouter_b1(" in disp_mm
    assert "void MoeDispatcher::encode_kouter_batched(" in disp_mm
    assert "allow_skip ? cfg.tau_layer : 0.0f" in disp_mm
    assert "std::min(cfg.m_cap_max, kP4MCapHardMax)" in disp_mm
    assert "if (has_shared_mode == 2u || has_shared_mode == 3u)" in disp_mm
    assert "p3_w2_kouter_active_k_po_d2_4" in disp_mm
    assert "pso_p4_active_k_" in disp_mm

    # 4b. Production runtime caller wiring (v41_integrated_model_exec.mm, forward.h, ext.mm)
    fwd_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    assert "bool     opt_in_moe_w32_skip = false;" in fwd_h
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "c.opt_in_moe_w32_skip = false;" in exec_mm
    assert "impl_->has_moe_sparse_ptrs[l]" in exec_mm
    assert "impl_->has_moe_sparse_ptrs[l] = sp_valid;" in exec_mm
    assert "impl_->has_moe_sparse_ptrs[l] = false;" not in exec_mm
    assert "lwp.moe_scale_mode != kMoeScaleB2KOuter14K2 && lwp.w2_moe_tiles != 0ULL" in exec_mm
    assert "if (lwp.moe_scale_mode == kMoeScaleB2KOuter14K2 || lwp.w2_moe_tiles == 0ULL)" in exec_mm
    assert "impl_->moe_sparse_ptrs[l]" in exec_mm
    assert "omlx::v41::moe::pack_w2_kouter_b2_14k2(" in exec_mm
    assert "push_moe_if_new(ob.w2_kouter_tiles);" in exec_mm
    assert "push_inc_moe_buf(ob.w2_kouter_tiles," in exec_mm
    assert "reinterpret_cast<const MoeSparsePtrs*>" not in exec_mm
    assert "impl_->p3_moe.encode_kouter_b1(" in exec_mm
    assert "impl_->p3_moe.encode_kouter_batched(" in exec_mm
    assert "layer.moe_scale_mode == kMoeScaleB2KOuter14K2" in disp_mm
    assert disp_mm.count("layer.moe_scale_mode == kMoeScaleB2KOuter14K2 || layer.w2_moe_tiles == 0ull") == 2
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    assert 'd["opt_in_moe_w32_skip"] = t.opt_in_moe_w32_skip;' in ext_mm
    assert 'cfg_dict.contains("opt_in_moe_w32_skip")' in ext_mm

    # 5. Metal 4.1 shader contains all required UP6-P4 kernels, <=32 KiB TGMem, NO (64,256,16), NO k_split=27
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    for sym in (
        "kernel void p3_b1_w2_kouter_160tg_6sg_fused",
        "kernel void p3_b1_w2_kouter_160tg_6sg_fused_optin",
        "kernel void p3_b1_w2_kouter_20_1cl_120tg",
        "kernel void p3_b1_w2_kouter_20_1cl_120tg_optin",
        "kernel void p3_b1_w2_kouter_reduce_bf16",
        "kernel void p3_moe_count_and_bucket_build_p4",
        "kernel void p3_w2_kouter_14k2_m2_b2",
        "kernel void p3_w2_kouter_14k2_m2_b2_optin",
        "p3_w2_kouter_nax_##BM",
        "p3_w13_split_nax_b2_##BM",
        "kernel void p3_w2_kouter_active_k_po_d2_4",
        "apply_b2_delta_base",
        "p4_resolve_base_nt_ptr",
        "(col_loc & (uint(NSG) - 1u)) != sg_id",
        "min(v41_unpack_moe_topk(A.c4_exp_base), 6u)",
    ):
        assert sym in p3, f"Missing UP6-P4 kernel/helper: {sym}"
    assert "matmul2d_descriptor(64, 256, 16" not in p3
    assert "k_split=27" not in p3
    assert "threadgroup float tg_pool[8192];" in p3


def test_python_cli_and_engine_opt_in_moe_w32_skip_coverage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Execute changed lines in omlx/cli.py and omlx/patches/deepseek_v41/metal41_engine.py (pure-CPU)."""
    import faulthandler
    import importlib.util
    import os
    import sys
    import types

    from omlx import cli

    # 1. Exercise REAL cli.main() parser registration for --opt-in-moe-w32-skip (default False & explicit True)
    parsed_args = []
    monkeypatch.setattr(cli, "serve_command", lambda a: parsed_args.append(a))
    monkeypatch.setattr(sys, "argv", ["omlx", "serve"])
    cli.main()
    monkeypatch.setattr(sys, "argv", ["omlx", "serve", "--opt-in-moe-w32-skip"])
    cli.main()
    assert len(parsed_args) == 2
    assert parsed_args[0].opt_in_moe_w32_skip is False
    assert parsed_args[1].opt_in_moe_w32_skip is True
    monkeypatch.undo()

    # 2. Exercise REAL cli.serve_command() env-export branch (stopping right after env export)
    class _StopAfterEnvError(RuntimeError):
        pass

    class _DummySock:
        def close(self) -> None:
            pass

    class _FakeCfg:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def bind_socket(self) -> _DummySock:
            return _DummySock()

    def _stop_init(*_a, **_kw):
        raise _StopAfterEnvError()

    def _stop_after_env():
        raise _StopAfterEnvError()

    fake_uvicorn = types.ModuleType("uvicorn")
    fake_uvicorn.__dict__["Config"] = _FakeCfg
    fake_server = types.ModuleType("omlx.server")
    fake_server.__dict__["init_server"] = _stop_init
    fake_cfg_mod = types.ModuleType("omlx.config")
    fake_cfg_mod.__dict__["parse_size"] = lambda x: x

    fake_settings_obj = types.SimpleNamespace(
        base_path=tmp_path,
        get_effective_model_dirs=_stop_after_env,
        ensure_directories=lambda: None,
        validate=lambda: [],
        save=lambda: None,
        save_cli_overrides=lambda _a: [],
        logging=types.SimpleNamespace(
            get_log_dir=lambda bp: bp,
            retention_days=1,
        ),
        server=types.SimpleNamespace(
            host="127.0.0.1", port=18080, api_key=None, log_level="info", burst_decode_mode="off"
        ),
        cache=types.SimpleNamespace(ane_compile_cache=False),
        huggingface=types.SimpleNamespace(endpoint=None, cache_enabled=True),
        modelscope=types.SimpleNamespace(endpoint=None),
        network=types.SimpleNamespace(http_proxy=None, https_proxy=None, no_proxy=None, ca_bundle=None),
        memory=types.SimpleNamespace(prefill_memory_guard=False, memory_guard_tier="off"),
    )
    fake_settings_mod = types.ModuleType("omlx.settings")
    fake_settings_mod.__dict__.update(
        {
            "GRACEFUL_SHUTDOWN_TIMEOUT_S": 1,
            "burst_decode_env": lambda _m: {},
            "init_settings": lambda **_kw: fake_settings_obj,
        }
    )
    fake_log_mod = types.ModuleType("omlx.logging_config")
    fake_log_mod.__dict__.update(
        {
            "AdminStatsAccessFilter": lambda: types.SimpleNamespace(filter=lambda _r: True),
            "configure_file_logging": lambda **_kw: tmp_path,
            "console_log_level": lambda lvl: lvl,
            "is_console_handler": lambda _h: False,
        }
    )

    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
    monkeypatch.setitem(sys.modules, "omlx.config", fake_cfg_mod)
    monkeypatch.setitem(sys.modules, "omlx.settings", fake_settings_mod)
    monkeypatch.setitem(sys.modules, "omlx.logging_config", fake_log_mod)
    monkeypatch.setattr(cli, "_activate_runtimes", lambda _s: None)
    monkeypatch.setattr(cli, "_migrate_saved_network_auth", lambda _s, _a: None)
    monkeypatch.setattr(cli, "_has_cli_overrides", lambda _a: False)
    monkeypatch.setattr(faulthandler, "enable", lambda **_kw: None)

    for flag, expected in ((False, None), (True, "1")):
        monkeypatch.delenv("OMLX_V41_OPT_IN_MOE_W32_SKIP", raising=False)
        args = parsed_args[1 if flag else 0]
        args.base_path = str(tmp_path)
        args.headless = False
        with pytest.raises(_StopAfterEnvError):
            cli.serve_command(args)
        assert os.environ.get("OMLX_V41_OPT_IN_MOE_W32_SKIP") == expected

    # 3. Exercise metal41_engine.py load_checkpoint_option_a opt_in_moe_w32_skip wiring (True/False/None)
    seen_env: list[str | None] = []

    class _FakeIntegrated:
        def is_ready(self) -> bool:
            return True

        def load_checkpoint_option_a(self, *_a):
            seen_env.append(os.environ.get("OMLX_V41_OPT_IN_MOE_W32_SKIP"))
            return {"ok": True}

    eng = metal41_engine.DeepSeekV41Metal41Engine.__new__(metal41_engine.DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated()
    eng._engram_posture = "unset"

    monkeypatch.delenv("OMLX_V41_OPT_IN_MOE_W32_SKIP", raising=False)
    r_def = eng.load_checkpoint_option_a(str(tmp_path), promote_engram_to_ram=False, load_dspark_mtp=False)
    assert r_def["opt_in_moe_w32_skip"] is False
    r_on = eng.load_checkpoint_option_a(
        str(tmp_path), promote_engram_to_ram=False, load_dspark_mtp=False, opt_in_moe_w32_skip=True
    )
    assert r_on["opt_in_moe_w32_skip"] is True
    assert "OMLX_V41_OPT_IN_MOE_W32_SKIP" not in os.environ  # restored cleanly!
    monkeypatch.setenv("OMLX_V41_OPT_IN_MOE_W32_SKIP", "1")
    r_off = eng.load_checkpoint_option_a(
        str(tmp_path), promote_engram_to_ram=False, load_dspark_mtp=False, opt_in_moe_w32_skip=False
    )
    assert r_off["opt_in_moe_w32_skip"] is False
    assert os.environ.get("OMLX_V41_OPT_IN_MOE_W32_SKIP") == "1"  # restored cleanly!
    assert seen_env == [None, "1", None]

    # 4. Verify formal/audit_real_code.py R22 passes cleanly on live repo AND catches every synthetic violation!
    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = audit
    spec.loader.exec_module(audit)
    assert audit.check_r22_up6_p4_kouter_skip_safety(REPO_ROOT) == []

    # Empty temp root returns no findings cleanly
    empty_root = tmp_path / "empty_r22"
    empty_root.mkdir()
    assert audit.check_r22_up6_p4_kouter_skip_safety(empty_root) == []

    # Synthetic broken tree triggers ALL R22 branches
    bad_root = tmp_path / "bad_r22"
    nat = bad_root / "omlx/native/deepseek_v41_metal41"
    (nat / "include").mkdir(parents=True)
    (nat / "moe").mkdir(parents=True)
    (nat / "runtime").mkdir(parents=True)
    (nat / "shaders").mkdir(parents=True)
    (nat / "include/v41_metal41_abi.h").write_text(
        "struct V41_ALIGNAS(64) MoeSparsePtrs { uint64_t w3_row_norms_fp8; };\n"
        "inline constexpr uint32_t kP4MCapHardMax = 4u;\n"
        "inline constexpr float kP4PoD24NormalFactor = 1.008f;\n"
        "inline bool v41_p4_layer_allows_kouter(uint32_t layer_idx) { return layer_idx < 40u; }\n",
        encoding="utf-8",
    )
    (nat / "moe/moe_dispatch.h").write_text(
        "struct MoeSparseConfig { bool opt_in_moe_w32_skip = true; };\n",
        encoding="utf-8",
    )
    (nat / "moe/moe_dispatch.mm").write_text(
        "void MoeDispatcher::encode_kouter_b1() { float t = cfg.tau_layer; }\n",
        encoding="utf-8",
    )
    (nat / "runtime/v41_integrated_model_exec.mm").write_text(
        "auto p = reinterpret_cast<const MoeSparsePtrs*>(lwp._reserved[0]);\n"
        "bool x = impl_->has_moe_sparse_ptrs[l];\n",
        encoding="utf-8",
    )
    (nat / "runtime/v41_integrated_forward.h").write_text(
        "struct ModelTopologyConfig { bool opt_in_moe_w32_skip = true; };\n",
        encoding="utf-8",
    )
    (nat / "shaders/p3_moe_c4_b2_nax.metal").write_text(
        "static inline void exec_w2_kouter_nax_64_128_32_8() { }\n"
        "kernel void p3_w2_kouter_active_k_po_d2_4() { threadgroup uint base_off; }\n",
        encoding="utf-8",
    )
    bad_findings = audit.check_r22_up6_p4_kouter_skip_safety(bad_root)
    assert len(bad_findings) == 15
    assert all(f.rule == "R22_UP6_P4_KOUTER_SKIP_SAFETY" for f in bad_findings)
