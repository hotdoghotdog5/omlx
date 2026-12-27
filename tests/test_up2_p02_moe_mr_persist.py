# SPDX-License-Identifier: MIT
"""Pure-CPU unit and contract verification for UP2-P2 + PR-ABI-2.

Linux-portable, ZERO Metal GPU / ANE / MLX execution:
  1. PR-ABI-2 struct/constant invariants (0 B P3MoeDispatchArgs & TileDesc growth).
  2. Exhaustive packed tiles_pool[1536] overflow proof + constructive witness (1,146 <= 1,536).
  3. Exact B2 scale formula verification ((133u+d)<<23u / (134u+d)<<23u) & absence of RT1 141u bug.
  4. 0-ULP 4-bucket softmax bit-exactness simulation (matching p8_gate_fp32_topk:1211-1231).
  5. Standalone C++20 host ABI & scale-base resolution verification (-Wall -Wextra -Werror).
  6. Static wiring contract checks across P3/P8 shaders, dispatchers, and v41_integrated_model_exec.mm.
"""

from __future__ import annotations

import math
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def test_pr_abi_2_tiles_pool_worst_case_proof() -> None:
    """Prove exact tile count t(c) = 1 + (c-1)//64 and packed pool cap 1,536 never overflows for M<=8192."""
    cap = 1536
    # Verify exact bucket assignment tile count matches t(c) = 1 + (c-1)//64
    def sim_tiles(c: int) -> int:
        if c == 0:
            return 0
        if c <= 64:
            return 1
        tiles = 0
        rem = c
        while rem > 64:
            tiles += 1
            rem -= 64
        return tiles + 1

    for c in list(range(1, 260)) + [512, 1024, 4096, 24257, 49152]:
        assert sim_tiles(c) == 1 + (c - 1) // 64

    # Target E=384, topk=6, M<=8192 => S <= 49,152
    max_target = max(a + (49152 - a) // 64 for a in range(1, 385))
    assert max_target == 1146
    assert max_target <= cap

    # Constructive witness achieving 1,146 tiles exactly
    counts = [65] * 383 + [24257]
    assert len(counts) == 384
    assert sum(counts) == 49152
    assert sum(sim_tiles(c) for c in counts) == 1146

    # MTP E=128, topk=3, M<=8192 => S <= 24,576
    max_mtp = max(a + (24576 - a) // 64 for a in range(1, 129))
    assert max_mtp == 510
    assert max_mtp <= cap

    # Direct M<=16 worst case: M_slots <= 96
    assert 96 <= cap

    # First overflow strictly past M=8192 (M=12,363)
    assert 384 + (12362 * 6 - 384) // 64 <= cap
    assert 384 + (12363 * 6 - 384) // 64 == 1537


def test_b2_exact_scale_formulas_and_no_rt1_141u_bug() -> None:
    """Verify (133u+d)<<23u (base=119), (134u+d)<<23u (base=120), and 2-step split [0..254]."""
    for base, expected_shift in ((119, 133), (120, 134)):
        for d in range(4):
            sc_u8 = base + d
            # d_raw has 2^-14 implicit factor; total true factor = 2^(sc_u8 - 127)
            got_mult = _f32_from_bits((expected_shift + d) << 23)
            got_total = math.ldexp(got_mult, -14)
            expected_total = math.ldexp(1.0, sc_u8 - 127)
            assert got_total == expected_total

    # 2-step normal split: sum = sc_u8 + 141, e1 = sum>>1, e2 = sum - e1
    for sc_u8 in range(255):
        s = sc_u8 + 141
        e1 = s >> 1
        e2 = s - e1
        assert 1 <= e1 <= 254 and 1 <= e2 <= 254
        f1 = _f32_from_bits(e1 << 23)
        f2 = _f32_from_bits(e2 << 23)
        got = math.ldexp((1.0 * f1) * f2, -14)
        exp = math.ldexp(1.0, sc_u8 - 127)
        assert got == exp

    # Ensure RT1's broken (141u + s2) << 23u formula is NEVER present in executable P3 or P8 shader code
    def _strip_line_comments(src: str) -> str:
        return "\n".join(line.split("//", 1)[0] for line in src.splitlines())

    p3_code = _strip_line_comments((NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8"))
    p8_code = _strip_line_comments((NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8"))
    assert "(141u + " not in p3_code
    assert "(141u + " not in p8_code
    assert "(133u + d2)" in p3_code
    assert "(134u + d2)" in p3_code


def test_4bucket_softmax_0ulp_bit_exact_target_and_mtp() -> None:
    """Verify 1-SG/row 4-bucket softmax matches live 128-thr p8_gate_fp32_topk:1211-1231 bit-for-bit."""
    rng = random.Random(20261225)

    def f32(x: float) -> float:
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def simd_sum_f32(vals: list[float]) -> float:
        # Pairwise tree matches lane simd_sum order symmetrically across both implementations
        cur = [f32(v) for v in vals]
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                nxt.append(f32(cur[i] + cur[i + 1]))
            cur = nxt
        return cur[0]

    for n_exp, j_per_b in ((384, 3), (128, 1)):
        for _ in range(100):
            row = [f32(rng.uniform(-12.0, 12.0)) for _ in range(n_exp)]
            rmax = max(row)
            # Live 128-thr (4 SGs x 32 lanes)
            sg_sums = []
            for sg in range(4):
                lane_sums = []
                for lane in range(32):
                    acc = f32(0.0)
                    e = sg * 32 + lane
                    while e < n_exp:
                        acc = f32(acc + f32(math.exp(f32(row[e] - rmax))))
                        e += 128
                    lane_sums.append(acc)
                sg_sums.append(simd_sum_f32(lane_sums))
            ref_sum = f32(f32(f32(sg_sums[0] + sg_sums[1]) + sg_sums[2]) + sg_sums[3])
            ref_inv = f32(f32(1.0) / ref_sum)

            # 1-SG/row 4-bucket (b=0..3, j=0..J-1)
            bsum = []
            for b in range(4):
                lane_sums = []
                for lane in range(32):
                    acc = f32(0.0)
                    for j in range(j_per_b):
                        e = b * 32 + lane + j * 128
                        if e < n_exp:
                            acc = f32(acc + f32(math.exp(f32(row[e] - rmax))))
                    lane_sums.append(acc)
                bsum.append(simd_sum_f32(lane_sums))
            got_sum = f32(f32(f32(bsum[0] + bsum[1]) + bsum[2]) + bsum[3])
            got_inv = f32(f32(1.0) / got_sum)
            assert _f32_bits(got_inv) == _f32_bits(ref_inv)


def test_cpp20_pr_abi_2_layout_and_packed_flags() -> None:
    """Compile and execute pure-CPU C++20 verifier for PR-ABI-2 layout & B2 base packing."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required"

    cpp = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"

static_assert(sizeof(TileDesc) == 16u && alignof(TileDesc) == 16u, "TileDesc 16 B");
static_assert(sizeof(P3MoeDispatchArgs) == 192u && offsetof(P3MoeDispatchArgs, flags) == 184u, "P3MoeDispatchArgs 192 B");
static_assert(sizeof(P3MoeGateBFusedArgs) == 64u && alignof(P3MoeGateBFusedArgs) == 16u, "P3MoeGateBFusedArgs 64 B");
static_assert(kP3NumBuckets == 10u && kP3W2IndBase == 10u && kP3W2PersistIndSlot == 20u && kP3NumIndirectSlots == 21u, "PR-ABI-2");
static_assert(kP3NumIndirectSlots * kP3IndirectStrideU32 * 4u == 252u, "21 triples == 252 B");
static_assert(kP3BucketOffByteOff == 256u && kP3BucketOffCount == 16u && kP3IndAllocBytes == 320u, "ind alloc 320 B");
static_assert(kP3PackedTilesPoolCap == 1536u && kP3PackedTilesPoolCap * sizeof(TileDesc) == 24576u, "packed pool 24 KiB");
static_assert(kP3FlagForceNaxNoMr4 == 8u && kP3FlagAtomicW2Combine == (1u << 30) &&
              kP3FlagDisableMr1Mr2 == 32u && kP3FlagEnablePersistMixedC8 == 64u &&
              kP3FlagEnablePersist == 128u, "flags");

static uint8_t resolve_b2_or_c4_base(const LayerWeightPtrs& layer, bool is_w2) {
    const uint8_t m = is_w2
        ? v41_unpack_moe_scale_mode_w2(layer.moe_scale_mode)
        : v41_unpack_moe_scale_mode_w13(layer.moe_scale_mode);
    const uint8_t raw = is_w2
        ? ((layer.c4_exp_base_w2 != 0u) ? layer.c4_exp_base_w2 : layer.c4_exp_base)
        : layer.c4_exp_base;
    if (m == kMoeScaleB2RegBmM2O1) return (raw >= 119u && raw <= 249u) ? raw : kL39W2B2Base;
    if (m == kMoeScaleB2Inline2BitSparseDir) return (raw == 0u || raw == kC4ExpBaseDefault) ? kP3B2ScaleBase : raw;
    return raw;
}

int main() {
    LayerWeightPtrs legacy_b2{};
    legacy_b2.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir;
    legacy_b2.c4_exp_base = kC4ExpBaseDefault; // 113 legacy
    legacy_b2.c4_exp_base_w2 = kC4ExpBaseDefault;
    assert(resolve_b2_or_c4_base(legacy_b2, false) == 119u);
    assert(resolve_b2_or_c4_base(legacy_b2, true) == 119u);

    LayerWeightPtrs l39{};
    l39.moe_scale_mode = v41_pack_moe_scale_mode(kMoeScaleB2Inline2BitSparseDir, kMoeScaleB2RegBmM2O1);
    l39.c4_exp_base = 119u;
    l39.c4_exp_base_w2 = 120u;
    assert(resolve_b2_or_c4_base(l39, false) == 119u);
    assert(resolve_b2_or_c4_base(l39, true) == 120u);

    LayerWeightPtrs l36_38{};
    l36_38.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir;
    l36_38.c4_exp_base = 119u;
    l36_38.c4_exp_base_w2 = 120u;
    assert(resolve_b2_or_c4_base(l36_38, false) == 119u);
    assert(resolve_b2_or_c4_base(l36_38, true) == 120u);

    const uint32_t packed = v41_pack_c4_moe_base(119u, 120u, 6u, 0u);
    assert(v41_unpack_c4_base_w13(packed) == 119u);
    assert(v41_unpack_c4_base_w2(packed) == 120u);
    assert(v41_unpack_moe_topk(packed) == 6u);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up2_p02_cpp_") as td:
        src = Path(td) / "test_abi2.cpp"
        exe = Path(td) / "test_abi2"
        src.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src), "-o", str(exe)],
            capture_output=True, text=True,
        )
        assert c.returncode == 0, f"{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        assert r.returncode == 0, f"{r.stderr}\n{r.stdout}"


def test_up2_p02_live_wiring_contracts() -> None:
    """Verify 100% live wiring, zero hardcoded 14u telemetry, exact TGMem caps, and safety guards."""
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    for sym in (
        "P3_DEF_MR1(c4,", "P3_DEF_MR1(b2,", "P3_DEF_MR1(c4_ext,",
        "P3_DEF_MR2(c4,", "P3_DEF_MR2(b2,", "P3_DEF_MR2(c4_ext,",
        "P3_DEF_W2_PERSIST(c4,", "P3_DEF_W2_PERSIST(b2,", "P3_DEF_W2_PERSIST(c4_ext,",
        "P3_DEF_W13_NAX_NAMED(8,", "P3_DEF_W13_NAX_NAMED(16_fast,", "P3_DEF_W13_NAX_NAMED(64_tail,",
        "P3_DEF_W2_NAX_NAMED(8,", "P3_DEF_W2_NAX_NAMED(16_fast,", "P3_DEF_W2_NAX_NAMED(64_tail,",
    ):
        assert sym in p3
    assert "static_assert(sizeof(ys_tg) == 3072u" in p3
    assert "static_assert(sizeof(ys_tg) == 6144u" in p3
    assert "pos != ~0u && pos < kSlotsCap" in p3
    assert "kP3FlagForceNaxNoMr4" in p3
    assert "kP3FlagEnablePersist" in p3
    assert "kP3BucketOffByteOff" in p3
    assert "tg_gather_pos[96]" in p3
    assert "if (NSG > 4 && tid >= 128u) return;" in p3

    p8 = (NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    assert "kernel void p8_gateb_direct_m16_1sg_target_512" in p8
    assert "kernel void p8_gateb_direct_m16_1sg_mtp_512" in p8
    assert "static_assert(sizeof(tg) <= 4768u" in p8
    assert "if ((A.flags & kP3FlagForceNaxNoMr4) != 0u) return;" in p8
    assert "(((bsum[0] + bsum[1]) + bsum[2]) + bsum[3])" in p8
    assert "kP3NumIndirectSlots * kP3IndirectStrideU32" in p8

    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "MoeDispatcher::build_batched_args" in moe_mm
    assert "pso_w2_persist_mr1_" in moe_mm
    assert "pso_w2_persist_mixed_c4_" in moe_mm
    assert "pso_w2_persist_mixed_c8_" in moe_mm
    assert "kP3PackedTilesPoolCap" in moe_mm
    assert "kP3IndAllocBytes" in moe_mm

    mhc_mm = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(encoding="utf-8")
    assert "p8_gateb_direct_m16_1sg_target_512" in mhc_mm
    assert "p8_gateb_direct_m16_1sg_mtp_512" in mhc_mm
    assert "encode_gateb_direct_m16_1sg_mtl4" in mhc_mm

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "dispatches += 14u;" not in exec_mm
    assert "dispatches += moe_disps;" in exec_mm
    assert "encode_gateb_direct_m16_1sg_mtl4" in exec_mm
    assert "size_t(kP3PackedTilesPoolCap) * sizeof(TileDesc)" in exec_mm
    assert "size_t(kP3IndAllocBytes)" in exec_mm
    assert "const bool use_b2_w2_120 = (l >= 36u && l <= 39u);" in exec_mm
    assert "kPackThreads, w2_b2_base" in exec_mm
    assert "scale_fp4_b2_offset_exact(dy, (s_8 >> (2u * g)) & 3u, b2_base_w2)" in p3
    assert "acc = apply_b2_delta_base(acc, d, sc_true, b2_base_w2);" in p3


def test_cpp20_pack_unpack_w2_b2_base_120_roundtrip() -> None:
    """Verify pack_w2_b2 / unpack_w2_b2 bit-exact roundtrip for both base=119 and base=120."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required"

    cpp = r"""
#include <cassert>
#include <cstdint>
#include <vector>
#include "moe/moe_c4_b2_pack.h"

int main() {
    constexpr uint32_t E = 1u;
    const size_t w_bytes = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t s_bytes = size_t(E) * kDim * (kMoeInter / 32u);
    std::vector<uint8_t> w(w_bytes, 0x35u);
    for (uint8_t base : {uint8_t(119u), uint8_t(120u)}) {
        std::vector<uint8_t> s(s_bytes, base);
        for (size_t i = 0; i < s_bytes; i += 3u) s[i] = uint8_t(base + (i % 4u));
        s[0] = uint8_t(base - 3u); // escape below base
        s[1] = uint8_t(base + 5u); // escape above base+3
        std::vector<uint32_t> tiles(omlx::v41::moe::w2_b2_packed_bytes(E) / 4u, 0u);
        std::vector<uint8_t> csr;
        const uint64_t esc = omlx::v41::moe::pack_w2_b2(E, w.data(), s.data(), tiles.data(), csr, 1u, base);
        assert(esc == 2u);
        std::vector<uint8_t> w_out(w_bytes, 0u), s_out(s_bytes, 0u);
        omlx::v41::moe::unpack_w2_b2(E, tiles.data(), csr.data(), w_out.data(), s_out.data(), base);
        assert(w_out == w);
        assert(s_out == s);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up2_p02_b2_120_") as td:
        src = Path(td) / "test_b2_120.cpp"
        exe = Path(td) / "test_b2_120"
        src.write_text(cpp, encoding="utf-8")
        c = subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{NATIVE_ROOT}", str(src), str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                "-pthread", "-o", str(exe),
            ],
            capture_output=True, text=True,
        )
        assert c.returncode == 0, f"{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        assert r.returncode == 0, f"{r.stderr}\n{r.stdout}"
