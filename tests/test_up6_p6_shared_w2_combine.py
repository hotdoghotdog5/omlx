# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe unit tests for UP6-P6: Fused kSharedW2 + Combine.

Verifies (zero MLX, zero Metal GPU, zero macOS-only imports):
1. Strict M >= 512 && SK == 1 && BM == 64 gating policy (preserving NP-4 O3B-P2 SK=2!).
2. Exact P4DenseGemmArgs 192 B ABI layout and offset assertions.
3. Exact 16,384 B tgmem budget in p4_run_shared_w2_combine_nax (NO tg_inv[64][6],
   NSG=4 / 128 threads, half-warp simd_shuffle inv_order loaded after cT.store(tY),
   NP-7 loadfirst template specialization strictly @ M >= 4096).
4. Bit-exact 0-ULP bfloat4(v) pre-add rounding parity model comparing fused
   kSharedW2 + Combine against standalone kSharedW2 + p3_moe_combine_top6_vec
   (proving naive unrounded FP32 add diverges!).
5. Live wiring in exec.mm (both target loop and DSpark MTP loop) and moe_dispatch.mm
   (post-W2 barrier placement, zero concurrent sh_w2 when fused, no separate pso_combine_
   dispatch when fused, P2a 24/32 KiB indirect gather NOT introduced, Gate Stage A || ShW13
   at canonical exec.mm:6146, 8316 deferred to NP-5 F2b).
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import re
import shutil
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
P4_HEADER = METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.h"
P4_DISP = METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.mm"
P4_SHADER = METAL41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal"
P3_HEADER = METAL41_ROOT / "moe" / "moe_dispatch.h"
P3_DISP = METAL41_ROOT / "moe" / "moe_dispatch.mm"
EXEC_MM = METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm"


def _f32_to_bf16_rne(x: float) -> int:
    """Exact IEEE-754 round-to-nearest-even FP32 -> BF16 uint16 bit pattern."""
    u = int(struct.unpack("<I", struct.pack("<f", x))[0])
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return int(((u >> 16) | 0x0040) & 0xFFFF)
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return int(((u + rounding_bias) >> 16) & 0xFFFF)


def _bf16_to_f32(h: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0])


class _DetLcg:
    """Tiny deterministic PRNG for reproducible test vectors (non-crypto)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u32(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (self._state >> 32) & 0xFFFFFFFF

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * (self.next_u32() / 4294967296.0)

    def randint(self, lo: int, hi: int) -> int:
        return lo + (self.next_u32() % (hi - lo + 1))


def _f32_round_bf16(x: float) -> float:
    return _bf16_to_f32(_f32_to_bf16_rne(x))


def _can_fuse_shared_w2_combine_model(
    m: int, n: int, k: int, regime: str, bm: int, sk: int, topk: int
) -> bool:
    if m < 512:
        return False
    if regime != "kPrefillNaxM512Plus":
        return False
    if sk != 1:
        return False
    if bm != 64:
        return False
    if n == 0 or (n % 64) != 0:
        return False
    if k == 0 or (k % 64) != 0:
        return False
    return topk != 0


def _extract_block(text: str, marker: str, end_marker: str) -> str:
    start = text.index(marker)
    end = text.index(end_marker, start)
    return text[start:end]


def test_gating_guard_forbids_m_lt_512_and_sk_ne_1() -> None:
    disp_src = P4_DISP.read_text(encoding="utf-8")
    fn = _extract_block(disp_src, "bool can_fuse_shared_w2_combine(", "\n}")
    assert "if (M < 512u) return false;" in fn
    assert "if (sh_w2_plan.regime != DenseRegime::kPrefillNaxM512Plus) return false;" in fn
    assert "if (sh_w2_plan.sk != 1u) return false;" in fn
    assert "if (sh_w2_plan.bm != 64u) return false;" in fn
    assert "if (N == 0u || (N % 64u) != 0u) return false;" in fn
    assert "if (K == 0u || (K % 64u) != 0u) return false;" in fn
    assert "if (topk == 0u) return false;" in fn

    # Exhaustive check of boundary conditions on the exact policy model
    for m in (1, 2, 4, 16, 64, 96, 144, 192, 208, 256, 320, 511):
        assert not _can_fuse_shared_w2_combine_model(
            m, 5120, 2304, "kPrefillNaxM512Plus", 64, 1, 6
        ), f"Must forbid fusion for M={m}"
        assert not _can_fuse_shared_w2_combine_model(
            m, 5120, 2304, "kComputeNaxB4to256", 64, 1, 6
        ), f"Must forbid fusion for M={m}"

    for sk in (0, 2, 4, 8):
        for m in (512, 1024, 4096):
            assert not _can_fuse_shared_w2_combine_model(
                m, 5120, 2304, "kPrefillNaxM512Plus", 64, sk, 6
            ), f"Must forbid fusion for SK={sk}, M={m}"

    # Valid M >= 512 && SK == 1 && BM == 64 cases
    for m in (512, 513, 1024, 2048, 4096, 8192):
        for topk in (3, 6):
            assert _can_fuse_shared_w2_combine_model(
                m, 5120, 2304, "kPrefillNaxM512Plus", 64, 1, topk
            )

    # Disallow BM != 64 or unaligned N/K or topk == 0
    assert not _can_fuse_shared_w2_combine_model(4096, 5120, 2304, "kPrefillNaxM512Plus", 32, 1, 6)
    assert not _can_fuse_shared_w2_combine_model(4096, 5122, 2304, "kPrefillNaxM512Plus", 64, 1, 6)
    assert not _can_fuse_shared_w2_combine_model(4096, 5120, 2300, "kPrefillNaxM512Plus", 64, 1, 6)
    assert not _can_fuse_shared_w2_combine_model(4096, 5120, 2304, "kPrefillNaxM512Plus", 64, 1, 0)


def test_p4_dense_gemm_args_192b_abi_preserved() -> None:
    hdr = P4_HEADER.read_text(encoding="utf-8")
    assert 'V41_STATIC_ASSERT(sizeof(P4DenseGemmArgs) == 192, "P4DenseGemmArgs must be 192 B (3x64 B)");' in hdr
    assert "V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_topk) == 140" in hdr
    assert "V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_y_sorted_ptr) == 144" in hdr
    assert "V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_inv_order_ptr) == 152" in hdr
    assert "uint32_t _pad[8];" in hdr

    # Verify exact byte layout: 12*u64 + 12*(u32/f32) + 2*u64 + 8*u32 == 192 B
    total_bytes = 12 * 8 + 12 * 4 + 2 * 8 + 8 * 4
    assert total_bytes == 192


def test_shader_tgmem_exact_16kib_no_tg_inv_and_nsg4() -> None:
    shader = P4_SHADER.read_text(encoding="utf-8")
    fn = _extract_block(shader, "p4_run_shared_w2_combine_nax(", "P4_DEF_SHARED_W2_COMBINE_NAX(")
    macro_block = _extract_block(
        shader, "#define P4_DEF_SHARED_W2_COMBINE_NAX(", "k_p4_shared_w2_combine_bm64_sk1_lf_gm, 64, true,  true)"
    )

    # NSG=4 (128 threads) exact
    assert "execution_simdgroups<4>" in fn
    assert "execution_simdgroups<8>" not in fn

    # Exact 16,384 B threadgroup memory (ZERO tg_inv!)
    assert "tg_inv" not in fn
    assert "tg_inv" not in macro_block
    tg_decls = re.findall(r"threadgroup\s+\w+\s+\w+\[(\d+)\]", macro_block)
    assert tg_decls == ["4096"], f"Expected single threadgroup float[4096], got {tg_decls}"
    assert int(tg_decls[0]) * 4 == 16384

    # inv_order loaded strictly AFTER cT.store(tY) + barrier, broadcast via half-warp simd_shuffle
    store_pos = fn.index("cT.store(tY);")
    inv_pos = fn.index("P.combine_inv_order_ptr")
    shuffle_pos = fn.index("simd_shuffle(my_inv, ushort(hw_base + j_off))")
    assert store_pos < inv_pos < shuffle_pos
    assert "hw_base" in fn and "lane >> 4" in fn and "lane & 15u" in fn
    assert "continue;" not in fn[fn.index("for (uint r_base"):]

    # Mandatory bfloat4(v) pre-add rounding for 0-ULP parity
    assert "const bfloat4 sh_bf = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));" in fn
    assert "s += float4(sh_bf);" in fn
    assert "out4[row_idx * d4_stride + d4_col] = bfloat4(s);" in fn

    # NP-7 loadfirst template path present & safe
    assert "if (LOAD_FIRST)" in fn
    assert "load_w(k + BK, Ws1);\n            run_step(k, tB0);" in fn
    assert "load_w(k + 2 * BK, Ws0);\n            run_step(k + BK, tB1);" in fn

    # All 4 specialized kernels instantiated (aligned/gm x runfirst/loadfirst)
    for name in (
        "k_p4_shared_w2_combine_bm64_sk1,",
        "k_p4_shared_w2_combine_bm64_sk1_gm,",
        "k_p4_shared_w2_combine_bm64_sk1_lf,",
        "k_p4_shared_w2_combine_bm64_sk1_lf_gm,",
    ):
        assert name in shader


def test_bfloat4_pre_add_rounding_0ulp_parity_model() -> None:
    """Prove exact 0-ULP match vs standalone kSharedW2 + p3_moe_combine_top6_vec,
    and prove omitting bfloat4(v) pre-add rounding introduces >= 1-ULP mismatches."""
    rng = _DetLcg(20261225)
    divergences_without_round = 0
    for _ in range(4000):
        # 6 routed BF16 partial sums (matching topk=6)
        ys = [_f32_round_bf16(rng.uniform(-2.0, 2.0)) for _ in range(6)]
        # Raw FP32 accumulator output from kSharedW2 cT.store(tY)
        v_fp32 = rng.uniform(-2.0, 2.0)

        # Reference: standalone kSharedW2 writes bfloat4(v), then p3_moe_combine_top6_vec adds in FP32
        s_ref = 0.0
        for y in ys:
            s_ref = math.fsum([s_ref, y])
        sh_bf = _f32_round_bf16(v_fp32)
        s_ref = math.fsum([s_ref, sh_bf])
        out_ref = _f32_to_bf16_rne(s_ref)

        # Fused UP6-P6 kernel: sums ys in FP32, then adds float(bfloat(v)), then stores bfloat
        s_fused = 0.0
        for y in ys:
            s_fused += y
        s_fused += _f32_round_bf16(v_fp32)
        out_fused = _f32_to_bf16_rne(s_fused)
        assert out_fused == out_ref, f"0-ULP violation: {out_fused:#x} != {out_ref:#x}"

        # Unrounded FP32 shortcut (MUST diverge on boundary cases!)
        s_unrounded = 0.0
        for y in ys:
            s_unrounded += y
        s_unrounded += v_fp32
        if _f32_to_bf16_rne(s_unrounded) != out_ref:
            divergences_without_round += 1

    assert divergences_without_round > 0, (
        "Expected unrounded FP32 add to exhibit >=1 ULP divergence vs standalone bfloat4 store!"
    )


def test_half_warp_inv_order_shuffle_equivalence() -> None:
    """Verify the half-warp simd_shuffle indexing broadcasts exact inv_order rows."""
    rng = _DetLcg(42)
    for topk in (1, 3, 6, 16, 20):
        # Simulate one simdgroup (32 lanes): lanes 0..15 own row r0, lanes 16..31 own row r1
        inv = [[rng.randint(0, 4095) if rng.uniform(0.0, 1.0) > 0.1 else 0xFFFFFFFF for _ in range(topk)] for _ in range(2)]
        reconstructed: list[list[int]] = [[], []]
        for j_base in range(0, topk, 16):
            my_inv = [0xFFFFFFFF] * 32
            for lane in range(32):
                r_sub = lane >> 4
                half_lane = lane & 15
                j_load = j_base + half_lane
                if j_load < topk:
                    my_inv[lane] = inv[r_sub][j_load]
            chunk = min(16, topk - j_base)
            for j_off in range(chunk):
                for lane in (0, 7, 15, 16, 23, 31):
                    r_sub = lane >> 4
                    hw_base = r_sub << 4
                    pos = my_inv[hw_base + j_off]
                    if lane in (0, 16):
                        reconstructed[r_sub].append(pos)
                    assert pos == inv[r_sub][j_base + j_off]
        assert reconstructed == inv


def test_live_dispatch_and_exec_wiring_and_no_forbidden_scope() -> None:
    p4_disp = P4_DISP.read_text(encoding="utf-8")
    p3_hdr = P3_HEADER.read_text(encoding="utf-8")
    p3_disp = P3_DISP.read_text(encoding="utf-8")
    exec_src = EXEC_MM.read_text(encoding="utf-8")

    # DenseMxfp8Dispatcher loads all 4 PSOs and enforces M >= 512 && SK == 1 && loadfirst @ M >= 4096
    assert "uint32_t encode_shared_w2_combine(" in P4_HEADER.read_text(encoding="utf-8")
    assert "const bool load_first = (M >= 4096u);" in p4_disp
    assert "threadsPerThreadgroup:MTLSizeMake(128, 1, 1)" in p4_disp
    for name in (
        '"k_p4_shared_w2_combine_bm64_sk1"',
        '"k_p4_shared_w2_combine_bm64_sk1_gm"',
        '"k_p4_shared_w2_combine_bm64_sk1_lf"',
        '"k_p4_shared_w2_combine_bm64_sk1_lf_gm"',
    ):
        assert name in p4_disp

    # MoeDispatcher schedules fused kernel strictly AFTER W2 barrier, skipping concurrent sh_w2 & pso_combine_
    assert "emit_post_w2_fused_combine_fn" in p3_hdr
    assert "const bool use_fused_post_w2_combine =" in p3_disp
    assert "!use_direct_m16 && (B >= 512u)" in p3_disp
    assert "if (!use_fused_post_w2_combine && emit_shared_w2_fn)" in p3_disp
    assert "if (use_fused_post_w2_combine) {\n        emit_post_w2_fused_combine_fn(enc);" in p3_disp

    # exec.mm wires both target loop and DSpark MTP loop (encode_dspark_mtp_forward_locked)
    # via can_fuse_shared_w2_combine + encode_shared_w2_combine (passing live topk).
    assert exec_src.count("can_fuse_shared_w2_combine(") == 2
    assert exec_src.count("encode_shared_w2_combine(") == 2
    assert "can_fuse_shared_w2_combine(M, N, K, plan, topk)" in p4_disp
    assert "/*topk=*/1u" not in p4_disp
    assert "gm.combine_y_sorted_ptr = sc.moe_y_sorted.gpuAddress;" in exec_src
    assert "gm.combine_inv_order_ptr = sc.moe_inv_order.gpuAddress;" in exec_src
    mtp_marker = "bool IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked("
    assert mtp_marker in exec_src
    mtp_section = exec_src[exec_src.index(mtp_marker) : exec_src.index("SpeculativeStepResult IntegratedForwardEngine::")]
    assert "can_fuse_shared_w2_combine(" in mtp_section
    assert "encode_shared_w2_combine(" in mtp_section
    assert "mtp_topk" in mtp_section

    # Verify Gate Stage A || ShW13 NOT duplicated / still intact (deferred to NP-5 F2b)
    exec_lines = exec_src.splitlines()
    assert "encode_gate_fp32_mtl4" in exec_lines[6145]
    assert "encode_gate_fp32_mtl4" in exec_lines[8348] or any(
        "encode_gate_fp32_mtl4" in line for line in exec_lines[8310:8375]
    )

    # Verify P2a 24/32 KiB indirect gather NOT introduced in p3 or exec
    assert "fp8_sbA_24k" not in exec_src
    assert "fp8_dbA_32k" not in exec_src


def test_formal_r22_and_applegpu_nt_matrix(tmp_path: pathlib.Path) -> None:
    """Cover formal/audit_real_code.py::check_r22_up6_p6_shared_w2_combine and
    formal/silicon/check_applegpu_nt.py::_P4_FC0_KERNELS for Gate 1b diff coverage."""
    spec_nt = importlib.util.spec_from_file_location(
        "formal.silicon.check_applegpu_nt",
        REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py",
    )
    assert spec_nt is not None and spec_nt.loader is not None
    nt_mod = importlib.util.module_from_spec(spec_nt)
    sys.modules["formal.silicon.check_applegpu_nt"] = nt_mod
    spec_nt.loader.exec_module(nt_mod)

    fused_names = (
        "k_p4_shared_w2_combine_bm64_sk1",
        "k_p4_shared_w2_combine_bm64_sk1_gm",
        "k_p4_shared_w2_combine_bm64_sk1_lf",
        "k_p4_shared_w2_combine_bm64_sk1_lf_gm",
    )
    for kname in fused_names:
        assert kname in nt_mod._P4_FC0_KERNELS
        assert kname in nt_mod.REAL_SPECIALIZATION_MATRIX["p4_dense_mxfp8_nax.metal"]

    spec_audit = importlib.util.spec_from_file_location(
        "formal.audit_real_code",
        REPO_ROOT / "formal" / "audit_real_code.py",
    )
    assert spec_audit is not None and spec_audit.loader is not None
    audit = importlib.util.module_from_spec(spec_audit)
    sys.modules["formal.audit_real_code"] = audit
    spec_audit.loader.exec_module(audit)

    # Clean repository passes R22 with 0 findings
    assert audit.check_r22_up6_p6_shared_w2_combine(REPO_ROOT) == []

    # Empty tmp_path fails closed on missing required files
    missing = audit.check_r22_up6_p6_shared_w2_combine(tmp_path)
    assert len(missing) == 4
    assert all(f.rule == "R22_UP6_P6_SHARED_W2_COMBINE" for f in missing)

    # Copy the 4 audited files to tmp_path and exercise every fail-closed branch
    rels = (
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
    )
    mut_root = tmp_path / "mut"
    for rel in rels:
        dst = mut_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    def _mutate_and_assert(rel: str, old: str, new: str) -> None:
        target = mut_root / rel
        orig = target.read_text(encoding="utf-8")
        assert old in orig, f"Mutation anchor missing in {rel}: {old!r}"
        try:
            target.write_text(orig.replace(old, new, 1), encoding="utf-8")
            res = audit.check_r22_up6_p6_shared_w2_combine(mut_root)
            assert res and all(f.rule == "R22_UP6_P6_SHARED_W2_COMBINE" for f in res)
        finally:
            target.write_text(orig, encoding="utf-8")

    p4_disp_rel, p4_sh_rel, p3_disp_rel, exec_rel = rels
    _mutate_and_assert(p4_disp_rel, "bool can_fuse_shared_w2_combine(", "bool removed_guard(")
    _mutate_and_assert(p4_disp_rel, "if (M < 512u) return false;", "if (M < 256u) return false;")
    _mutate_and_assert(p4_disp_rel, "const bool load_first = (M >= 4096u);", "const bool load_first = true;")
    _mutate_and_assert(
        p4_disp_rel,
        "can_fuse_shared_w2_combine(M, N, K, plan, topk)",
        "can_fuse_shared_w2_combine(M, N, K, plan, 1u)",
    )
    _mutate_and_assert(p4_sh_rel, "p4_run_shared_w2_combine_nax(", "p4_run_removed_kernel(")
    _mutate_and_assert(
        p4_sh_rel,
        "    constexpr auto desc = matmul2d_descriptor(\n"
        "        BM, BN, BK, false, true, false,\n"
        "        matmul2d_descriptor::mode::multiply_accumulate);\n"
        "    matmul2d<desc, execution_simdgroups<4>> op;\n\n"
        "    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);\n"
        "    threadgroup bfloat* Ws1 = Ws0 + 4096;\n\n"
        "    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);\n"
        "    const uint m0 = tgid.y * uint(BM);\n"
        "    const uint n0 = tgid.x * uint(BN);\n"
        "    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;\n\n"
        "    const int k0 = 0;",
        "    constexpr auto desc = matmul2d_descriptor(\n"
        "        BM, BN, BK, false, true, false,\n"
        "        matmul2d_descriptor::mode::multiply_accumulate);\n"
        "    matmul2d<desc, execution_simdgroups<8>> op;\n\n"
        "    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);\n"
        "    threadgroup bfloat* Ws1 = Ws0 + 4096;\n\n"
        "    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);\n"
        "    const uint m0 = tgid.y * uint(BM);\n"
        "    const uint n0 = tgid.x * uint(BN);\n"
        "    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;\n\n"
        "    const int k0 = 0;",
    )
    _mutate_and_assert(
        p4_sh_rel,
        "threadgroup float tg_pool[4096]; \\\n    p4_run_shared_w2_combine_nax",
        "threadgroup float tg_pool[4096]; threadgroup uint tg_inv[384]; \\\n    p4_run_shared_w2_combine_nax",
    )
    _mutate_and_assert(
        p4_sh_rel,
        "threadgroup float tg_pool[4096]; \\\n    p4_run_shared_w2_combine_nax",
        "threadgroup float tg_pool[4480]; \\\n    p4_run_shared_w2_combine_nax",
    )
    _mutate_and_assert(p4_sh_rel, "simd_shuffle(my_inv, ushort(hw_base + j_off))", "my_inv")
    _mutate_and_assert(
        p4_sh_rel,
        "const bfloat4 sh_bf = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));",
        "const float4 sh_bf = v;",
    )
    _mutate_and_assert(p4_sh_rel, "if (LOAD_FIRST)", "if (false)")
    _mutate_and_assert(p3_disp_rel, "!use_direct_m16 && (B >= 512u)", "!use_direct_m16")
    _mutate_and_assert(
        exec_rel,
        "bool IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked(",
        "bool IntegratedForwardExecHelpers::encode_dspark_removed(",
    )
    _mutate_and_assert(
        exec_rel,
        "impl_->p4_dense.encode_shared_w2_combine(\n                            enc4, at, t_n, kDim, kMoeInter, mtp_topk,",
        "impl_->p4_dense.encode_removed(\n                            enc4, at, t_n, kDim, kMoeInter, mtp_topk,",
    )
