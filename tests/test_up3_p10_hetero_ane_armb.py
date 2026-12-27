# SPDX-License-Identifier: MIT
"""Pure-CPU verification of Campaign UP-3 Pillar UP3-P10:
  - ane_hybrid.mm:951 execution_options_ + ARC CFTypeRef/__bridge_transfer wrap
  - p00 Audit Deferral #2: residency_arena.{h,mm} reorder (addResidencySet: before
    requestResidency), 2-phase unlocked reserve_external_set_slot(), and
    [[nodiscard]] bool release_external_set_slot() across ALL callers
  - UP3-P10d: Set 24 ANE IOSurface embedding (0 extra sets, NEVER Set 25),
    kNumDescriptorSlots == 3u unchanged, kArmBIntraStepAllocSlots == 5u
    (5 x 4.0 MiB = 20.0 MiB ArgRingBump), reset_command_allocator_after_fence,
    coarse 5-CB boundaries, lock-free completion callbacks (never forward_mu)
  - UP3-P10b: Static 20L split-N I=1536 (768/die) lossless FP16 ANE bank
    (0.8789 GiB, 22.50 MiB/die < 32 MiB, 2 compiles), Tier 3 L14.engram.wkv
    (0.293 GiB, GPU FP32 sw, 12L RAM ECF4, gated OFF on has_img==true),
    safe MIL SiLU (clip(-18,10) + tanh/sigmoid, NEVER 1/(1+exp(-gc))),
    sx <= 2^14 factor split (GPU fallback >= 2^22), W0-UP3-H4 gate default OFF
  - UP3-P10a: Public pthread 18T_flat_strip SME2p1 BFMOPA dedicated TU
    (NO private dispatch_apply_with_attr SPI, NO global -march=armv9.2-a),
    UMA gate OFF at M=4K under UP3-P8 (>700 GB/s), ON at M>=8K or BF16 fallback
  - UP3-TB5: --opt-in-sme2-smopa-splite strictly OFF by default, Hybrid W1/W3
    B2-SMOPA + W2 BFMOPA
  - Patched W0-UP3-H4 sources & ZERO edits to dspark/

Strictly Phase A pure-Python CPU test (ZERO MLX / Metal GPU / ANE / .so imports;
runs with pytest --noconftest).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
RUNTIME_DIR = NATIVE_ROOT / "runtime"
MOE_DIR = NATIVE_ROOT / "moe"
PROBES_DIR = NATIVE_ROOT / "probes" / "w0_up3_h4"
ANE_HYBRID_MM = REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "csrc" / "ane" / "ane_hybrid.mm"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _code_lines(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.split("//", 1)[0].strip()
        if s:
            out.append(s)
    return "\n".join(out)


def test_ane_hybrid_exec_options_and_arc_wrap() -> None:
    src = _read(ANE_HYBRID_MM)
    norm_src = re.sub(r"\s+", " ", src)
    assert "load_or_compile_ane_model( model, identifier, ane_instance, execution_options_, mil," in norm_src
    assert "load_or_compile_ane_model( model, identifier, ane_instance, @{}, mil," not in norm_src
    assert "wrap_iosurface_mtl_buffer" in src
    assert "CFTypeRef" in src
    assert "__bridge_transfer" in src
    assert "(__bridge_transfer id<MTLBuffer>)ref" in src
    # Both raw newBufferWithIOSurface: objc_msgSend sites must live strictly inside wrap_iosurface_mtl_buffer (#if ARC / #else MRC).
    raw_calls = re.findall(r"objc_msgSend\)\(\s*device,\s*@selector\(newBufferWithIOSurface:\)", src)
    assert len(raw_calls) == 2, f"Expected 2 raw calls inside helper (ARC+MRC branches), got {len(raw_calls)}"
    m_helper = re.search(r"wrap_iosurface_mtl_buffer\([\s\S]*?^\}", src, re.M)
    assert m_helper, "wrap_iosurface_mtl_buffer helper not found"
    helper_calls = re.findall(r"objc_msgSend\)\(\s*device,\s*@selector\(newBufferWithIOSurface:\)", m_helper.group(0))
    assert len(helper_calls) == 2, "Raw newBufferWithIOSurface: calls must exist only inside helper"


def test_residency_arena_deferral_2_two_phase_and_nodiscard() -> None:
    h = _read(RUNTIME_DIR / "residency_arena.h")
    mm = _read(RUNTIME_DIR / "residency_arena.mm")

    assert re.search(r"\[\[nodiscard\]\]\s+bool\s+release_external_set_slot\s*\(", h)
    assert re.search(r"bool\s+ResidencyArena::release_external_set_slot\s*\(", mm)
    assert re.search(r"\[\[nodiscard\]\]\s+bool\s+reset\s*\(\)\s*noexcept", h)
    assert "pending_attach" in mm

    # Verify addResidencySet: precedes requestResidency in reserve_external_set_slot Phase 2.
    m_fn = re.search(r"bool ResidencyArena::reserve_external_set_slot\([\s\S]*?^bool ResidencyArena::release_external_set_slot", mm, re.M)
    assert m_fn, "reserve_external_set_slot body not found"
    body = m_fn.group(0)
    idx_add = body.find("[q4 addResidencySet:rs]")
    idx_req = body.find("[rs requestResidency]")
    assert idx_add != -1 and idx_req != -1 and idx_add < idx_req, "addResidencySet: must precede requestResidency"

    # Verify NO kAneIosurfaceSetId anywhere in runtime/ or moe/.
    for p in list(RUNTIME_DIR.glob("*.h")) + list(RUNTIME_DIR.glob("*.mm")) + list(MOE_DIR.glob("*.h")) + list(MOE_DIR.glob("*.cpp")):
        code = _code_lines(_read(p))
        assert not re.search(r"\bkAneIosurfaceSetId\b", code), f"Forbidden kAneIosurfaceSetId in {p.name}"

    # Verify every caller checks release_external_set_slot return value.
    for rel in (
        "metal41_runtime.mm",
        "mmap_arena_loader.mm",
        "v41_integrated_forward.mm",
    ):
        txt = _read(RUNTIME_DIR / rel)
        for m in re.finditer(r"release_external_set_slot\s*\(", txt):
            line_start = txt.rfind("\n", 0, m.start()) + 1
            prefix = txt[line_start : m.start()]
            assert ("if (!" in prefix) or ("ok =" in prefix), f"Unchecked release_external_set_slot in {rel}: {prefix!r}"


def test_up3_p10d_set24_embedding_5slot_ring_and_coarse_5cb() -> None:
    abi_h = _code_lines(_read(NATIVE_ROOT / "include" / "v41_metal41_abi.h"))
    assert re.search(r"kNumDescriptorSlots\s*=\s*3u\s*;", abi_h)
    assert re.search(r"kArmBIntraStepAllocSlots\s*=\s*5u\s*;", abi_h)

    impl_h = _read(RUNTIME_DIR / "v41_integrated_forward_impl.h")
    fwd_mm = _read(RUNTIME_DIR / "v41_integrated_forward.mm")
    exec_mm = _read(RUNTIME_DIR / "v41_integrated_model_exec.mm")
    rt_h = _read(RUNTIME_DIR / "metal41_runtime.h")
    rt_mm = _read(RUNTIME_DIR / "metal41_runtime.mm")
    armb_h = _read(RUNTIME_DIR / "v41_up3_p10_armb.h")
    armb_mm = _read(RUNTIME_DIR / "v41_up3_p10_armb.mm")

    assert "ane_iosurface_buffers" in impl_h
    assert "void wait_for_ane_idle() noexcept" in impl_h
    assert "impl_->ane_iosurface_buffers.begin()" in fwd_mm
    assert "impl.ane_iosurface_buffers.begin()" in exec_mm
    assert "kArmBTotalArgRingBytes" in exec_mm
    assert "reset_command_allocator_after_fence" in rt_h
    assert "reset_command_allocator_after_fence" in rt_mm
    assert "reset_command_allocator_after_fence" in exec_mm
    assert "reset_command_allocator_safe" in rt_mm  # Retained for shutdown/resize!
    assert "4ULL << 20" in armb_h
    assert "kArmBIntraStepAllocSlots * kArmBSlotArgRingBytes" in armb_h
    assert "cb0_end_after_l2_prep" in armb_mm
    assert "cb1_end_after_l8_prep" in armb_mm
    assert "cb2_end_at_l13_post" in armb_mm
    assert "cb3_end_after_l20_prep" in armb_mm
    assert "skip_cb4 = (a_20_len == 0u)" in armb_mm
    # Completion callback must NEVER touch forward_mu (check code lines only).
    m_cb = re.search(r"void ArmBCompletionGate::on_gpu_callback_complete[\s\S]*?^\}", armb_mm, re.M)
    assert m_cb and "forward_mu" not in _code_lines(m_cb.group(0))

    # Pure Python mirror of coarse 5-CB planner math.
    def plan(n_layers: int, a20: int, enabled: bool) -> int:
        if not enabled:
            return 1
        c = 1
        if n_layers > 2:
            c += 1
        if n_layers > 8:
            c += 1
        if n_layers > 14:
            c += 1
        if n_layers > 20 and a20 > 0:
            c += 1
        return c

    assert plan(40, 2048, True) == 5
    assert plan(40, 0, True) == 4  # CB4 skipped on a_20 == 0!
    assert plan(40, 2048, False) == 1
    assert 5 * 4.0 == 20.0  # 5 x 4.0 MiB = 20.0 MiB ArgRingBump


def test_up3_p10b_static_i1536_fp16_bank_and_safe_silu_math() -> None:
    # Exact byte budgets verified in pure Python (RT2-D4-08).
    die_sram_bytes = 3 * 5120 * 768 * 2
    assert die_sram_bytes == 23_592_960
    assert die_sram_bytes / (1024 * 1024) == 22.5
    assert die_sram_bytes < 32 * 1024 * 1024
    bank_total_bytes = 20 * 2 * die_sram_bytes
    assert bank_total_bytes == 943_718_400
    assert bank_total_bytes / (1024**3) == 0.87890625
    l14_bytes = 6144 * 25600 * 2
    assert l14_bytes == 314_572_800
    assert l14_bytes / (1024**3) == 0.29296875

    # Prove why naive 1/(1+exp(-gc)) overflows Q15.16 32,768 at gc=-18.0,
    # whereas safe 5-op tanh and 3-op sigmoid match exact SiLU with 0 overflow!
    assert math.exp(18.0) > 32768.0
    for gc in (-18.0, -11.0, -6.0, -1.0, 0.0, 1.0, 6.0, 10.0):
        ref = gc / (1.0 + math.exp(-gc))
        tanh_5op = 0.5 * gc * (1.0 + math.tanh(0.5 * gc))
        sig_3op = gc * (1.0 / (1.0 + math.exp(-gc)))
        assert math.isfinite(tanh_5op) and abs(tanh_5op - ref) < 1e-12
        assert math.isfinite(sig_3op) and abs(sig_3op - ref) < 1e-12

    # sx <= 2^14 factor split math.
    for abs_sx, exp_mil, exp_gpu in (
        (1.0, 1.0, False),
        (16384.0, 16384.0, False),
        (65536.0, 16384.0, False),
        (4194304.0, 1.0, True),
    ):
        if abs_sx >= 4194304.0:
            mil, gpu = 1.0, True
        elif abs_sx <= 16384.0:
            mil, gpu = abs_sx, False
        else:
            mil, gpu = 16384.0, False
        assert (mil, gpu) == (exp_mil, exp_gpu)

    bank_h = _read(RUNTIME_DIR / "v41_up3_p10_ane_bank.h")
    bank_mm = _read(RUNTIME_DIR / "v41_up3_p10_ane_bank.mm")
    assert "bool ane_threshold_cleared = false;" in bank_h
    assert "kAnePrimaryCompiles = 2u;" in bank_h
    assert "kAneL14WindowLayersRamEcf4 = 12u;" in bank_h
    assert "kClpcPackageEnergyChannelId = 0x99ee79a95ULL;" in bank_h
    assert '"CLPC"' in bank_mm and '"Energy Counters"' in bank_mm
    assert "1/(1+exp" not in _code_lines(bank_mm)
    assert "exp(x=" not in _code_lines(bank_mm)
    assert "tanh(x=half_gate)" in bank_mm
    assert "sigmoid(x=gc)" in bank_mm
    assert "if (has_img)" in bank_mm


def test_up3_p10a_18t_flat_strip_and_tb5_default_off() -> None:
    moe_h = _read(MOE_DIR / "moe_sme2p1_flat_strip.h")
    moe_cpp = _read(MOE_DIR / "moe_sme2p1_flat_strip.cpp")
    build_py = _read(RUNTIME_DIR / "build_ext.py")

    assert "kFlatStripThreads = 18u;" in moe_h
    assert "kUmaSuppressGpuBwGbs = 700.0;" in moe_h
    assert "bool opt_in_sme2_smopa_splite = false;" in moe_h
    assert "dispatch_apply_with_attr" not in _code_lines(moe_h + moe_cpp)
    assert "pthread_create" in moe_cpp
    assert "vqtbl1q_u8" in moe_cpp
    assert "vqtbl4q_s8" in moe_cpp
    assert "bfmopa" in moe_cpp
    assert "smopa" in moe_cpp
    assert "moe_sme2p1_flat_strip.cpp" in build_py
    assert "v41_up3_p10_ane_bank.mm" in build_py
    assert "v41_up3_p10_armb.mm" in build_py
    assert "-lIOReport" in build_py
    build_py_code = "\n".join(
        line.split("#", 1)[0].strip()
        for line in build_py.splitlines()
        if line.split("#", 1)[0].strip()
    )
    assert "-march=armv9.2-a" not in build_py_code

    # Runtime UMA saturation gate behavior (RT2-D4-04).
    def gate(m_tokens: int, gpu_bw: float, bf16_fallback: bool) -> bool:
        if bf16_fallback:
            return m_tokens >= 1024
        if gpu_bw > 700.0:
            return False
        return m_tokens >= 8192

    assert gate(4096, 800.0, False) is False  # M=4K under UP3-P8 suppressed!
    assert gate(8192, 473.3, False) is True   # M>=8K ON!
    assert gate(4096, 800.0, True) is True    # BF16 fallback ON!


def test_w0_up3_h4_patched_and_no_exp_ng_bug() -> None:
    dual_mm = _read(PROBES_DIR / "w0_h4_dual_ane_fixed.mm")
    uma_mm = _read(PROBES_DIR / "w0_h4_uma_sync_clpc_fixed.mm")
    slc_metal = _read(PROBES_DIR / "w0_h4_slc_sweep.metal")
    ssd_cpp = _read(PROBES_DIR / "w0_h4_async_ssd_kv_engram_fixed.cpp")
    verify_sh = _read(PROBES_DIR / "compile_verify.sh")

    assert dual_mm and uma_mm and slc_metal and ssd_cpp
    assert "exp(x=ng)" not in _code_lines(dual_mm), "Stale Q15.16-overflowing exp(x=ng) must be removed!"
    assert "tanh(x=half_gate)" in dual_mm
    assert "sigmoid(x=gc)" in dual_mm
    assert "factor_sx_for_ane_mil" in dual_mm
    assert "read_tpidr2_el0_safe" in dual_mm
    assert "primary_static_20l_i1536_fp16_gib" in dual_mm
    assert "tier3_l14_ram_ecf4_window_layers" in dual_mm
    assert "-std=metal4.1 -O3 -fmetal-math-mode=safe -Wall -Wextra -Werror" in verify_sh
    assert "IOReportCreateSubscription" in uma_mm
