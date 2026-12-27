# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable contract & invariant tests for UP2-P4.

Covers:
  - Canonical 64.0000 MiB sc.p4_splitk map (0 overlap M in [1..8192], 6x256 KiB done_u32)
  - P4DenseGemmArgs (192 B, done_ptr @ byte offset 144 / _pad[1..2]),
    P4SuperOpAttnArgs (384 B), P4WoBHcPostArgs (128 B), P4MhcNormPreHsqArgs (64 B)
  - v41_ocp_mx_common.h ce==127 2-normal-factor scaling & isnan -> 0x7Fu
  - BW-1 XOR-swizzle tg_xf_u32[640] bijection & 0-bank-conflict math + entry-loaded local_sense
  - BW-3 partial_hsq[320] (CL 20..29, 0 float atomics) & H2->H1 sinkhorn hoist wiring
  - BW-5 dedicated M=4 kDecodeGemvB4 + coalesced M=2..3 c256_bn
  - WbTg16K exact 16,384 B union (BM=32/48/64/72/96/128), non-coherent cT.store,
    uniform post-exit mem_device | mem_threadgroup barrier, coherent peer_part,
    template <bool LOAD_FIRST> (both LF & RF present), sh_w2 SK=8 ban, P.swizzle_g fix,
    and live exec.mm ced_exact_invariance + abort_enc zeroing wiring.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
DISP_H = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h"
DISP_MM = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm"
OCP_H = NATIVE_ROOT / "include" / "v41_ocp_mx_common.h"
P4_METAL = NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal"
IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_u64_const(text: str, name: str) -> int:
    m = re.search(rf"V41_CONSTEXPR\s+uint(?:32|64)_t\s+{re.escape(name)}\s*=\s*([^;]+);", text)
    assert m is not None, f"Missing constant {name}"
    expr = m.group(1).strip()
    expr = re.sub(r"\b(\d+)(?:ULL|UL|u|U)\b", r"\1", expr)
    expr = expr.replace("kP4DoneBankOffset", str(48758784))
    expr = expr.replace("kP4DoneSlabBytes", str(262144))
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307


def test_canonical_64mib_p4_splitk_map_zero_overlap() -> None:
    hdr = _read(DISP_H)
    total = _extract_u64_const(hdr, "kP4SplitkTotalBytes")
    assert total == 64 * 1024 * 1024

    slices = [
        ("core", _extract_u64_const(hdr, "kP4SplitkCoreOffset"), _extract_u64_const(hdr, "kP4SplitkCoreBytes")),
        ("comp_wkv", _extract_u64_const(hdr, "kP4SplitkCompWkvOffset"), _extract_u64_const(hdr, "kP4SplitkCompWkvBytes")),
        ("comp_wgate", _extract_u64_const(hdr, "kP4SplitkCompWgateOffset"), _extract_u64_const(hdr, "kP4SplitkCompWgateBytes")),
        ("idx_wk", _extract_u64_const(hdr, "kP4SplitkIdxWkOffset"), _extract_u64_const(hdr, "kP4SplitkIdxWkBytes")),
        ("idx_wp", _extract_u64_const(hdr, "kP4SplitkIdxWpOffset"), _extract_u64_const(hdr, "kP4SplitkIdxWpBytes")),
        ("done_bank", _extract_u64_const(hdr, "kP4DoneBankOffset"), _extract_u64_const(hdr, "kP4DoneBankBytes")),
        ("idx_wqb", _extract_u64_const(hdr, "kP4SplitkIdxWqbOffset"), _extract_u64_const(hdr, "kP4SplitkIdxWqbBytes")),
    ]

    # Exact contiguous partition summing to 64.0000 MiB with NP-5 idx_wq_b anchored at 48 MiB
    cursor = 0
    for name, off, size in slices:
        assert off == cursor, f"{name}: expected offset {cursor}, got {off}"
        assert size > 0
        cursor += size
    assert cursor == total
    assert dict((n, o) for n, o, _ in slices)["idx_wqb"] == 48 * 1024 * 1024
    assert dict((n, s) for n, _, s in slices)["idx_wqb"] == 16 * 1024 * 1024

    # 6 disjoint 256 KiB done_u32 slabs, 128 B/tile, 2,048 max tiles
    slab = _extract_u64_const(hdr, "kP4DoneSlabBytes")
    stride_u32 = _extract_u64_const(hdr, "kP4DoneTileStrideU32")
    max_tiles = _extract_u64_const(hdr, "kP4DoneMaxTiles")
    assert slab == 256 * 1024
    assert stride_u32 == 32  # 128 B
    assert max_tiles == 2048
    assert max_tiles * stride_u32 * 4 == slab
    assert 6 * slab == dict((n, s) for n, _, s in slices)["done_bank"]

    # Worst-case byte bounds across M in [1..512]
    core_cap = 36 * 1024 * 1024
    assert 8 * 512 * 1792 * 4 <= core_cap       # wq_a+wkv SK=8 M<=512 = 28.00 MiB
    assert 4 * 288 * 8192 * 4 <= core_cap       # wo_a SK=4 M<=288 = 36.00 MiB
    assert 2 * 512 * 8192 * 4 <= core_cap       # wo_a SK=2 M<=512 = 32.00 MiB
    assert 4 * 460 * 5120 * 4 <= core_cap       # wo_b/sh_w2 SK=4 M<=460 = 35.94 MiB
    assert 4 * 512 * 4608 * 4 <= core_cap       # sh_w13 SK=4 M<=512 = 36.00 MiB
    assert 4 * 64 * 32768 * 4 <= core_cap       # wq_b SK=4 M<=64 = 32.00 MiB
    assert 2 * 144 * 32768 * 4 <= core_cap      # wq_b SK=2 M<=144 = 36.00 MiB
    assert 4 * 512 * 512 * 4 <= 4 * 1024 * 1024 # comp_wkv / comp_wgate SK=4 M<=512
    assert 4 * 512 * 128 * 4 <= 1 * 1024 * 1024 # idx_wk SK=4 M<=512
    assert 20 * 512 * 32 * 4 <= 1572864         # idx_wp SK=20 M<=512 = 1.25 MiB <= 1.50 MiB
    assert 2 * 511 * 4096 * 4 <= 16 * 1024 * 1024  # NP-5 idx_wq_b SK=2 M<=511

    # Worst-case tile counts <= 2,048 (fits 256 KiB slab @ 128 B/tile!)
    assert ((8192 + 63) // 64) * ((512 + 31) // 32) == 2048  # wo_a BM=32 M=512
    assert ((32768 + 63) // 64) * ((64 + 15) // 16) == 2048  # wq_b BM=16 M=64
    assert ((4096 + 63) // 64) * ((511 + 31) // 32) == 1024  # idx_wq_b BM=32 M=511


def test_p4_abi_structs_and_done_ptr_offset_144() -> None:
    hdr = _read(DISP_H)
    assert "V41_STATIC_ASSERT(sizeof(P4DenseGemmArgs) == 192" in hdr
    assert "V41_STATIC_ASSERT(V41_OFFSETOF(P4DenseGemmArgs, done_ptr) == 144" in hdr
    assert "V41_STATIC_ASSERT(sizeof(P4SuperOpAttnArgs) == 384" in hdr
    assert "V41_STATIC_ASSERT(sizeof(P4WoBHcPostArgs) == 128" in hdr
    assert "V41_STATIC_ASSERT(sizeof(P4MhcNormPreHsqArgs) == 64" in hdr
    assert "kDecodeGemvB4       = 3u" in hdr
    assert "bool        load_first;" in hdr
    assert "bool        use_wb_16k;" in hdr
    assert "uint64_t done_ptr;" in hdr


def test_ocp_mx_ce127_two_normal_factor_and_nan_guard() -> None:
    ocp = _read(OCP_H)
    assert "if (metal::isnan(a)) return uint8_t(0x7Fu);" in ocp
    assert ocp.count("(a * 0x1p-64f) * 0x1p-63f") >= 2

    # Numerical proof: 2-normal-factor avoids 2^(127-127) or subnormal 2^-127 FTZ collapse!
    def f32(x: float) -> float:
        return struct.unpack("<f", struct.pack("<f", x))[0]

    for a in (1e38, -1e38, 3.4e38, 2.0**127, 448.0 * (2.0**126)):
        got = f32(f32(a * math.ldexp(1.0, -64)) * math.ldexp(1.0, -63))
        ref = f32(a * math.ldexp(1.0, -127))
        assert got == ref
        assert math.isfinite(got) and (got == 0.0 or abs(got) >= math.ldexp(1.0, -126))


def test_bw1_xor_swizzle_bijection_and_zero_bank_conflicts() -> None:
    def swz(idx_u32: int) -> int:
        it = idx_u32 >> 7
        rem = idx_u32 & 127
        w_j = rem >> 5
        w_lane = rem & 31
        return (it << 7) | (w_j << 5) | (w_lane ^ (w_j << 2))

    # Full 640-element bijection (1,280 bf16 packed in bfloat2)
    mapped = [swz(i) for i in range(640)]
    assert len(set(mapped)) == 640
    assert min(mapped) == 0 and max(mapped) == 639

    # Zero bank conflicts across 32 lanes reading at the same kg, different group
    for it in range(5):
        banks = {(swz((it << 7) + lane)) & 31 for lane in range(32)}
        assert len(banks) == 32

    metal = _read(P4_METAL)
    assert "threadgroup uint  tg_xf_u32[640];" in metal
    assert "static_assert(sizeof(tg_xf_u32) + sizeof(tg_red) + sizeof(tg_sense) <= 4736u" in metal
    # Entry-loaded local_sense (acquire, mem_device) fixes stateless barrier bug!
    assert "tg_sense[0] = atomic_load_explicit(bar_sense, memory_order_acquire, mem_flags::mem_device);" in metal
    assert "v41_f32_to_fp8_e4m3fn" in metal
    assert "win_ring_ptr" in metal and "qr_aq_ptr" in metal
    assert "max(0, raw_p)" in metal
    assert "float(bfloat(v)) * P.idx_w_scale" in metal
    assert "static_assert(((kHeadDim - kRopeHeadDim) % 4u) == 0u" in metal


def test_bw3_deterministic_partial_hsq_and_h2_to_h1_hoist() -> None:
    hdr = _read(DISP_H)
    metal = _read(P4_METAL)
    exec_mm = _read(EXEC_MM)
    impl_h = _read(IMPL_H)

    assert _extract_u64_const(hdr, "kP4Bw3PartialHsqOffF32") == 640  # bytes [2560..3839], CL 20..29
    assert "k_p4_b1_wob_hcpost_hsq" in metal
    assert "k_p4_b1_mhc_norm_from_pre_hsq" in metal
    # No float atomics in BW-3!
    bw3_start = metal.index("kernel void k_p4_b1_wob_hcpost_hsq")
    bw3_src = metal[bw3_start:]
    assert "atomic_fetch_add_explicit(reinterpret_cast<device atomic_float" not in bw3_src
    assert "P.mhc_partial_ptr)[kP4Bw3PartialHsqOffF32 + tg_id * 2u + lane] = sum16;" in bw3_src
    assert "fma(post[s], sub_v, c_dot)" in bw3_src

    assert "id<MTLBuffer> b1_superop_scratch = nil;" in impl_h
    assert "ns.b1_superop_scratch = mk(kP4B1SuperOpScratchBytes);" in exec_mm
    assert "encode_mhc_b1_sinkhorn_only_mtl4" in exec_mm
    assert "encode_wob_hcpost_b1" in exec_mm
    assert "encode_mhc_b1_norm_from_pre_hsq" in exec_mm
    assert "std::swap(h_cur_base, h_nxt_base);" in exec_mm
    assert "h_cur_row_off = 0u;" in exec_mm


def test_wb16k_load_first_swizzle_and_dispatch_contracts() -> None:
    metal = _read(P4_METAL)
    disp_mm = _read(DISP_MM)
    exec_mm = _read(EXEC_MM)

    # Exact 16,384 B TGMem union
    assert "static_assert(sizeof(P4Tg16K) == 16384u" in metal
    # Non-coherent cT.store(my_part) + uniform post-exit mem_device|mem_threadgroup + coherent peer_part
    assert "tensor<device float, dextents<int, 2>, tensor_inline>(my_part," in metal
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in metal
    assert "const device coherent(device) float* peer_part =" in metal
    assert "atomic_store_explicit(done, 0u, memory_order_relaxed, mem_flags::mem_device);" in metal
    assert "kP4DoneTileStrideU32" in metal

    # Both LOAD_FIRST=true (_lf) and RUN_FIRST=false (_rf) compiled & selected per shape
    assert "template <int BM, bool SPLIT_K, bool GUARD_M, bool LOAD_FIRST = false>" in metal
    for name in (
        "k_p4_wb16k_dense_bm32_rf",
        "k_p4_wb16k_dense_bm32_lf",
        "k_p4_wb16k_dense_bm48_rf",
        "k_p4_wb16k_dense_bm64_rf",
        "k_p4_wb16k_dense_bm72_rf",
        "k_p4_wb16k_dense_bm96_rf",
        "k_p4_wb16k_dense_bm128_rf",
        "k_p4_wb16k_dense_bm128_lf",
        "k_p4_wb16k_swiglu_bm128_lf",
        "k_p4_wb16k_swiglu_bm96_rf",
        "k_p4_wb16k_woa_bm32_rf",
        "k_p4_wb16k_wqb_bm64_rf",
        "k_p4_splitk_reduce_bf16_8sg",
        "k_p4_splitk_reduce_wqb_rope_8sg",
        "k_p4_splitk_reduce_woa_aq_8sg",
        "k_p4_splitk_reduce_swiglu_aq_8sg",
        "k_p4_gemv_c256_bn",
        "k_p4_gemv_woa_aq_n32_8sg_b4",
        "k_p4_gemv_shared_w13_swiglu_aq_b4",
        "k_p4_gemv_wqb_rope_n32_8sg_b4",
    ):
        assert name in metal, f"Missing kernel {name}"
        assert name in disp_mm, f"Missing PSO load for {name}"

    # Hard ban on sh_w2 SK=8, hardcoded 8u removed in p4_run_woa_nax, ced_exact_invariance wired
    assert "if (op == DenseOpKind::kSharedW2 && sk >= 8u) return false;" in disp_mm
    assert "uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), P.swizzle_g)" in metal
    assert "select_dense_regime(op, m_run, N, K, ced_exact)" in exec_mm
    assert "select_shared_w2_concurrent_regime(" in exec_mm
    assert "ced_exact_shw2" in exec_mm
    assert "select_p4_part_offset(op)" in exec_mm
    assert "select_p4_done_offset(op)" in exec_mm
    assert "kP4DoneBankOffset" in exec_mm
    assert "kP4DoneBankBytes" in exec_mm
    assert "function_constant(1)" in metal
    assert "kP4FastSc10To246" in metal
    assert "newBufferWithLength:11 * sizeof(uint32_t)" in disp_mm


def test_audit_fixable_1_to_6_contracts() -> None:
    metal = _read(P4_METAL)
    disp_h = _read(DISP_H)
    disp_mm = _read(DISP_MM)
    impl_h = _read(IMPL_H)
    exec_mm = _read(EXEC_MM)
    step_mm = _read(NATIVE_ROOT / "runtime" / "step_dispatcher.mm")
    gpu_py = _read(REPO_ROOT / "tests" / "test_up2_p04_dense_wb16k_gpu.py")

    # FIXABLE-1: BW-1 ap2 288 B copy has device barrier + cooperative 128-thread copy
    assert "if (comp_emit && P.comp_packed_288_ptr != 0ull) {" in metal
    assert "threadgroup_barrier(mem_flags::mem_device);\n            if (P.state_pool_ptr != 0ull && P.active_slots_ptr != 0ull)" in metal
    assert "for (uint b = tid; b < kCompRowBytes; b += 128u) dst_pg[b] = out288[b];" in metal

    # FIXABLE-2: kSharedW13SwiGLU BM=24/48 Split-K PSOs + eff_bm grid_y + fail-closed nil check
    assert "P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm24_skn_gm, 24, true,  true)" in metal
    assert "P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm48_skn_gm, 48, true,  true)" in metal
    assert "k_p4_shared_w13_swiglu_bm24_skn_gm" in disp_mm
    assert "k_p4_shared_w13_swiglu_bm48_skn_gm" in disp_mm
    assert "if (pso == nil) return 0u;" in disp_mm
    assert "const uint32_t eff_tg_threads = (eff_bm >= 72u) ? 256u : 128u;" in disp_mm
    assert "const uint32_t grid_y = (M + eff_bm - 1u) / eff_bm;" in disp_mm
    assert "const bool gm32 = (M % 32u != 0u);" in disp_mm

    # FIXABLE-3: Explicit WbTg16K guards (no silent catch-all else)
    assert "} else if (op != DenseOpKind::kWqBRope && op != DenseOpKind::kWoAActQuant) {" in disp_mm
    assert "else if (bm == 32u) pso = impl_->p_wb16k_swiglu_bm32_rf;" in disp_mm
    assert "else if (bm == 32u) pso = lf ? impl_->p_wb16k_dense_bm32_lf : impl_->p_wb16k_dense_bm32_rf;" in disp_mm

    # FIXABLE-4: GPU timeout recovery via p4_scratch_dirty + step_dispatcher.mm liveness
    assert "bool          p4_scratch_dirty = false;" in impl_h
    assert "sc.p4_scratch_dirty = true;" in exec_mm
    assert "if (sc.p4_scratch_dirty) {" in exec_mm
    assert "wait_for_queue4_idle" in exec_mm
    assert 'add("b1_superop_scratch",  2048ULL,                                    all_phases, true);' in step_mm
    assert 'add("p4_splitk_pre_g",  64ULL << 20,                               phase_bit(4u) | phase_bit(8u) | phase_bit(10u) | phase_bit(16u), false);' in step_mm
    assert 'add("idx_k_packed_68",     M * kIdxRowBytes,                           phase_bit(8u) | phase_bit(15u), false);' in step_mm

    # FIXABLE-5: Comprehensive GPU verify C-ABI & ctypes tests wired with zero skips
    assert "struct V41P4Up2VerifyReport {" in disp_h
    assert "int v41_p4_run_up2_p04_verify(" in disp_h
    assert "test_p4_gpu_correctness_and_canary_suite" in gpu_py
    assert "test_p4_gpu_option3b_verify" in gpu_py
    assert "test_p4_gpu_up2_p04_verify" in gpu_py
    assert "pytest.mark.skip" not in gpu_py

    # FIXABLE-6: bypass_idx gates both idx_weights_proj and idx_wq_b
    assert "if (has_idx && !bypass_idx && P.idx_wp_w_ptr != 0ull && P.idx_w_f32_ptr != 0ull)" in metal
    assert "if (do_folded && has_idx && !bypass_idx && P.idx_wqb_w_ptr != 0ull && P.idx_q_ptr != 0ull)" in metal
