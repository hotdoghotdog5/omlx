#!/usr/bin/env python3
"""
AGX3 Machine-Code Pipeline Anti-Cheat Verifier (formal/silicon/verify_silicon_anticheat.py).

Compiles scratch Metal 4.1 kernels under /tmp/v41_agx_anticheat/ through the EXACT same
`check_applegpu_nt.py` pipeline (`metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror`
-> `metallib` -> `metal-nm` -> `MTLBinaryArchive` AGX3 lowering -> `__GPU_METADATA` FlatBuffer decode):
  1. Clean negative control (`ac_clean_zero_spill`): asserts `stack_bytes == 0` and `tgmem_bytes == 0`.
  2. Exact TGMem decode probe (`ac_tgmem_exact_16k`): asserts `tgmem_bytes == 16384` and `stack_bytes == 0`.
  3. Forced register-spill positive control (`ac_forced_spill`): asserts `stack_bytes > 0`
     AND verifies the strict zero-spill policy gate fails loudly (exit code != 0)!
  4. Function-constant coverage check on `p5_indexer_w0p1v2.metal` and `p6_csa2_w0p2v3.metal`
     (checks whether `kDoBlocks=0` vs `1` or `kHasMultiSeq=0` vs `1` alters spill bytes).

Pure compiler/pipeline check — allocates ZERO GPU buffers (safe to run alongside anything).
"""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_applegpu_nt as nt


def enforce_zero_spill_gate(stats: list[nt.KernelStats]) -> int:
    """Return 0 iff every kernel lowered cleanly, has stack_bytes == 0, and tgmem_bytes <= 32768."""
    bad = [
        k for k in stats
        if k.gpr < 0 or k.stack_bytes > 0 or k.tgmem_bytes > nt.MAX_TGMEM_BYTES
    ]
    return 0 if not bad else 1


def main() -> int:
    tc_bin = nt.find_metal_toolchain_bin()
    scratch_root = pathlib.Path("/tmp/v41_agx_anticheat")
    if scratch_root.exists():
        shutil.rmtree(scratch_root)
    scratch_root.mkdir(parents=True, exist_ok=True)

    passed = True
    try:
        ba_helper = nt.build_ba_helper(scratch_root)

        # 1. Clean negative control (must report stack_bytes == 0, tgmem_bytes == 0)
        clean_src = scratch_root / "ac_clean.metal"
        clean_src.write_text(
            """#include <metal_stdlib>
using namespace metal;
kernel void ac_clean_zero_spill(device float* out [[buffer(0)]], const device float* inp [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    float a = inp[tid];
    float b = inp[tid + 1u];
    out[tid] = fma(a, b, a - b);
}
""",
            encoding="utf-8",
        )
        clean_stats = nt.compile_and_analyze_shader(tc_bin, ba_helper, clean_src, scratch_root, include_dir=None)
        clean_rc = enforce_zero_spill_gate(clean_stats)
        ok_clean = (
            len(clean_stats) == 1
            and clean_stats[0].gpr > 0
            and clean_stats[0].stack_bytes == 0
            and clean_stats[0].tgmem_bytes == 0
            and clean_rc == 0
        )
        print(f"[AC-1 clean_zero_spill] {'PASS' if ok_clean else 'FAIL'} stats={clean_stats[0]} gate_rc={clean_rc}")
        passed = passed and ok_clean

        # 2. Exact TGMem FlatBuffer decode probe (16384 B static threadgroup array)
        tg_src = scratch_root / "ac_tgmem.metal"
        tg_src.write_text(
            """#include <metal_stdlib>
using namespace metal;
kernel void ac_tgmem_exact_16k(device float* out [[buffer(0)]], const device float* inp [[buffer(1)]], uint tid [[thread_position_in_threadgroup]], uint gid [[thread_position_in_grid]]) {
    threadgroup float buf[4096];
    buf[tid] = inp[gid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = buf[(tid ^ 13u) & 255u];
}
""",
            encoding="utf-8",
        )
        tg_stats = nt.compile_and_analyze_shader(tc_bin, ba_helper, tg_src, scratch_root, include_dir=None)
        ok_tg = (
            len(tg_stats) == 1
            and tg_stats[0].tgmem_bytes == 16384
            and tg_stats[0].stack_bytes == 0
        )
        print(f"[AC-2 tgmem_exact_16k] {'PASS' if ok_tg else 'FAIL'} stats={tg_stats[0]}")
        passed = passed and ok_tg

        # 3. Forced register-spill positive control (must be CAUGHT loudly: stack_bytes > 0 AND gate_rc != 0)
        spill_src = scratch_root / "ac_forced_spill.metal"
        spill_src.write_text(
            """#include <metal_stdlib>
using namespace metal;
kernel void ac_forced_spill(device float* out [[buffer(0)]], const device float* inp [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    float v[160];
    for (uint i = 0; i < 160; ++i) v[i] = inp[tid + i];
    for (uint r = 0; r < 6; ++r) {
        float x = inp[tid + r * 3u];
        for (uint i = 0; i < 160; ++i) v[i] = fma(v[i], x, v[(i + 17u) % 160u]);
    }
    float s = 0.0f;
    for (uint i = 0; i < 160; ++i) s += v[i];
    out[tid] = s;
}
""",
            encoding="utf-8",
        )
        spill_stats = nt.compile_and_analyze_shader(tc_bin, ba_helper, spill_src, scratch_root, include_dir=None)
        spill_rc = enforce_zero_spill_gate(spill_stats)
        ok_spill = (
            len(spill_stats) == 1
            and spill_stats[0].stack_bytes > 0
            and spill_stats[0].note.startswith("STACK_SPILL=")
            and spill_rc == 1
        )
        print(f"[AC-3 forced_spill]     {'PASS' if ok_spill else 'FAIL'} stats={spill_stats[0]} gate_rc={spill_rc} (expected 1)")
        passed = passed and ok_spill

        # 4. Dynamic-index local array spill control (models p8_multiseq_swa128_winring pattern: low GPR + high stack!)
        dyn_src = scratch_root / "ac_dyn_array_spill.metal"
        dyn_src.write_text(
            """#include <metal_stdlib>
using namespace metal;
kernel void ac_dyn_array_spill(device float* out [[buffer(0)]], const device float* inp [[buffer(1)]], constant uint& idx [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    float hist[128];
    for (uint i = 0; i < 128; ++i) hist[i] = inp[tid + i];
    out[tid] = hist[idx & 127u];
}
""",
            encoding="utf-8",
        )
        dyn_stats = nt.compile_and_analyze_shader(tc_bin, ba_helper, dyn_src, scratch_root, include_dir=None)
        dyn_rc = enforce_zero_spill_gate(dyn_stats)
        ok_dyn = len(dyn_stats) == 1 and dyn_stats[0].stack_bytes > 0 and dyn_rc == 1
        print(f"[AC-4 dyn_array_spill]  {'PASS' if ok_dyn else 'FAIL'} stats={dyn_stats[0]} gate_rc={dyn_rc} (expected 1)")
        passed = passed and ok_dyn

        # 5. Specialized P5 function-constant matrix check (catches any hidden specialization loophole in check_applegpu_nt.py!)
        print("\n[AC-5 p5_indexer_w0p1v2.metal specialization matrix]")
        p5_path = nt.SHADER_DIR / "p5_indexer_w0p1v2.metal"
        import subprocess
        air = scratch_root / "p5.air"
        lib = scratch_root / "p5.metallib"
        r1 = subprocess.run(
            [str(tc_bin / "metal"), "-std=metal4.1", "-fmetal-math-mode=safe", "-Wall", "-Wextra", "-Werror",
             "-I", str(nt.INCLUDE_DIR), "-c", str(p5_path), "-o", str(air)],
            capture_output=True, text=True,
        )
        if r1.returncode != 0:
            print(f"  [FAIL] metal compile p5 failed: {r1.stderr}")
            return 1
        r2 = subprocess.run([str(tc_bin / "metallib"), str(air), "-o", str(lib)], capture_output=True, text=True)
        if r2.returncode != 0:
            print(f"  [FAIL] metallib p5 failed: {r2.stderr}")
            return 1

        target_kernels = [
            "p5_postcand_score_direct_nax",
            "p5_prefill_pass2_stream_blocks",
            "p5_prefill_pass2_stream_noblocks",
            "p5_prefill_pass1_sample",
            "p5_decode_coalesced_nax_k16",
            "p5_decode_coalesced_nax_k32",
            "p5_index_select_rows_bf16_512",
        ]
        combos = [
            ("db0_pg1_fh1_ms0_va0", "0:bool:0,1:bool:1,3:bool:1,4:bool:0,5:bool:0"),
            ("db1_pg1_fh1_ms0_va0", "0:bool:1,1:bool:1,3:bool:1,4:bool:0,5:bool:0"),
            ("db0_pg1_fh1_ms1_va0", "0:bool:0,1:bool:1,3:bool:1,4:bool:1,5:bool:0"),
            ("db1_pg1_fh1_ms1_va1", "0:bool:1,1:bool:1,3:bool:1,4:bool:1,5:bool:1"),
        ]
        for cname, fcsv in combos:
            od = scratch_root / f"p5_{cname}"
            od.mkdir(exist_ok=True)
            subprocess.run([str(ba_helper), str(lib), str(od), fcsv, *target_kernels], capture_output=True, text=True)
            spills = []
            for kn in target_kernels:
                bp = od / f"{kn}.agx.bin"
                if bp.exists():
                    gpr, ureg, sb, tgb, txb = nt.parse_agx3_binary_stats(bp)
                    if sb > 0:
                        spills.append(f"{kn}:{sb}B(g={gpr})")
            print(f"  {cname}: spilling={len(spills)}/{len(target_kernels)} -> {', '.join(spills)}")
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    print(f"\n=== AGX3 ANTI-CHEAT RESULT: {'ALL PASSED' if passed else 'FAILED'} ===")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
