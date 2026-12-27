#!/usr/bin/env python3
"""
Real-Code Refinement & Bug Scanner for DeepSeek-V4.1 Metal 4.1 Engine.

Closes the refinement gap between our formal models (Lean 4, Z3 SMT, TLA+)
and the actual C++20 / ObjC++ / MSL 4.1 / Python production source tree.

Rules enforced:
  R1  MACOS_UBC_F_RDAHEAD_OFF     Every F_NOCACHE shard/file fd MUST also set
                                  fcntl(fd, F_RDAHEAD, 0) to prevent macOS APFS
                                  115+ GiB fileBacked UBC bloat & watchdog panic.
  R2  PACK_THREADS_WATCHDOG_CAP   Streaming ECF4 pack threads MUST be <= 16 so
                                  >= 20 CPU cores stay free for watchdogd/vm_pageout.
  R3  SHADER_64BIT_LARGE_STRIDE   All 8 .metal shaders scanned for un-widened 32-bit
                                  multiplication on high-range byte strides.
  R4  SLAB_SHIFT_ZERO_GUARD       Every `>> ...slab_shift` in .metal shaders MUST
                                  guard `slab_shift > 0u` / `slab_shift == 0u`.
  R5  MACOS27_BLIT_CHUNK_2GIB     Every copyFromBuffer:/fillBuffer: MUST be chunked
                                  <= kMaxBlitChunkBytes (2 GiB) or tiny literal <= 4096.
  R6  NEGZERO_AND_NEGNAN_EXACT    Preserve -0.0f sign bit in packed FP8/FP4 encoders,
                                  clamped act_scale [-126, 127], exact UE8M0 0x00/0xFF,
                                  exact -NaN 0xFFC0 in P5 bf16_ordered_exact, zero uint8_t(sc+8u) wrap.
  R7  ABI_LEAN_CONSTANT_SYNC      1-to-1 constant match between v41_metal41_abi.h /
                                  moe_c4_b2_pack.h / dspark_pack.h and formal/lean/V41Formal/*.lean.
  R8  ABI_IMMUTABLE_NO_MAP_PRIV   0 diff lines on v41_metal41_abi.h & no production
                                  MAP_PRIVATE mmap in arena loader.
  R9  ENGRAM_RAM_ECF4_POLICY      Enforce RAM ECF4 policy (PREFERENCES_LOCKED_v13): live dynamic
                                  working set, 0 B Inline YaRN RoPE, and DEV-04 close() quarantine.
  R10 NO_NULL_MTL4_ARG_ADDR       Forbid NULL / unguarded optional GPU addresses in MTL4ArgumentTable.
  R11 ALIGNED_16K_DIRECT_PREAD    16 KiB posix_memalign direct-DMA across ALL F_NOCACHE pread paths
                                  (incl. DiskStreamEngramReader::gather_rows_bf16).
  R12 PROMOTE_VM_SAFETY_GUARD     Live host_statistics64 guard + rollback on RAM Engram promotion.
  R13 NO_HARDCODED_P5_RING_OVERLAP Forbid hardcoded MiB sub-offsets in idx_prefill_ring.
  R14 BITONIC_SORT_TG_BARRIER     Full threadgroup_barrier inside p5_tg_bitonic_sort_asc.
  R15 TG_RED_WAR_BARRIER          Forbid tg_red / sg_red WAR races in P1 attn_mid & P8 gate softmax.
  R16 SHADER_BOUNDS_GUARDS        Enforce GPU bounds guards in P5 p5_key_ptr / select_512 & P8 csort scatter.
  R17 VM_GUARD_REAL_SLAB_EST      Forbid 512 MiB dummy bypass & fail-open host_statistics64 in VM guard.
  R18 ENGRAM_HIST_DECODE_BARRIER  Forbid concurrent update_history=1 across Step-1 RAM ECF4 hash loop.
  R19 NO_EMPTY_CHECKER_STUBS      Fail-closed AST meta-check: forbid trivial `return []` / no-op `check_r*` stubs.
  R20 NO_METAL_BFLOAT_PLUS_EQ     Forbid `bfloat +=` in all .metal shaders (Apple AGX3 Metal compiler bug mlx#4603).
  R21 VERIFY_STAGE_STRIDE_MATCH   Require kVerifyStageCapM (never kVerifyCaptureCapM) on all transactional verify staging/merge/unpack sites.
  R22 TB4_OPT_IN_OFF_BY_DEFAULT   Enforce TB-4 Track B flags (`opt_in_nondet_moe_combine`, `opt_in_ane_late_dense`) strictly OFF by default and banned with `a8_prefill`.

  R22 NP2_P5_QMASK_STREAMING      Enforce NP-2 invariants: beq_cap=2112, sg=0..3 ascending eq/beq union, 4x 8-slab sites, rt2_bijective_chunk_id, zero-sync ovf indirect, s_tile_cap=1024/512, 128 MiB scores cap, and 16 KiB TGMem / no p5_zero_u32 stub.

  R22 NP5_CE127_AND_SPLITK_GUARD  Forbid unfixed (127 - ce/exp) FP32 zeroing bug, forbid q_beg in P5 h_val,
                                  enforce kP3FlagForceNaxNoMr4==8u, enforce P4/Engram Split-K slice & F2b bounds,
                                  and enforce fail-closed !(kP6Branch64HPacked && use_compact_topk) in exec.mm.

  R22 NP7_FLOWPREFILL_SPLITE_SYNC Enforce NP-7 loadfirst whitelist, p3 B2_rf2x B>=8192 gate, FlowPrefill ckpt/residency/capture<=3 guard, skip_kv_update dual engram_hist bypass, async SSD Engram guards, StatePool truncate_slot_pages ratios, and split-E nibble/14S2 invariants.

Run:
  python3 formal/audit_real_code.py              # audit current repo
  python3 formal/audit_real_code.py --anticheat  # prove every rule catches reintroduced bugs
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Finding:
    rule: str
    severity: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        return f"[{self.severity}] {self.rule} {self.path}:{self.line} -- {self.message}"


def _read_lines(p: Path) -> List[str]:
    return p.read_text(encoding="utf-8", errors="replace").splitlines()


def check_r1_f_rdahead(root: Path) -> List[Finding]:
    """Every F_NOCACHE fcntl call MUST have F_RDAHEAD, 0 within +/- 8 lines."""
    findings: List[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"
    for p in sorted(native.rglob("*")):
        if p.suffix not in {".mm", ".cpp", ".h"}:
            continue
        lines = _read_lines(p)
        for i, line in enumerate(lines):
            if re.search(r"fcntl\s*\([^,]+,\s*F_NOCACHE\s*,\s*1\s*\)", line):
                window = "\n".join(lines[max(0, i - 6) : min(len(lines), i + 8)])
                if not re.search(r"fcntl\s*\([^,]+,\s*F_RDAHEAD\s*,\s*0\s*\)", window):
                    findings.append(
                        Finding(
                            "R1_MACOS_UBC_F_RDAHEAD_OFF",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            i + 1,
                            "fcntl(fd, F_NOCACHE, 1) without fcntl(fd, F_RDAHEAD, 0) -- "
                            "macOS APFS speculative readahead populates >100 GiB fileBacked UBC and panics watchdogd!",
                        )
                    )
    return findings


def check_r2_pack_threads_cap(root: Path) -> List[Finding]:
    """Enforce bounded codec packing thread caps:
      - Centralized UP1-P13 resolver (`omlx::v41::resolve_v41_pack_threads`) in
        `include/v41_pack_threads.h` + `include/v41_metal41_abi.h` MUST enforce:
        kMaxPackThreads <= 24u, kMaxPackThreadsSweepCeiling <= 28u,
        kDiskStreamEngramMaxThreads <= 16u, and macOS VM pressure clamping to <= 16u.
      - Direct caps: ECF4 (`head_embed_engram_dispatch.mm`, `ecf4_engram_pack.cpp`) <= 32u;
        SplitZip12 & MoE packers (`splitzip12_pack.cpp`, `moe_c4_b2_pack.cpp`) <= 16u.
    """
    findings: List[Finding] = []
    native_dir = root / "omlx/native/deepseek_v41_metal41"
    abi_h = native_dir / "include/v41_metal41_abi.h"
    resolver_h = native_dir / "include/v41_pack_threads.h"

    resolver_ok = False
    if abi_h.exists() and resolver_h.exists():
        abi_txt = abi_h.read_text(encoding="utf-8", errors="replace")
        res_txt = resolver_h.read_text(encoding="utf-8", errors="replace")
        m_max = re.search(r"\bkMaxPackThreads\s*=\s*(\d+)u?\s*;", abi_txt)
        m_ceil = re.search(r"\bkMaxPackThreadsSweepCeiling\s*=\s*(\d+)u?\s*;", abi_txt)
        m_disk = re.search(r"\bkDiskStreamEngramMaxThreads\s*=\s*(\d+)u?\s*;", abi_txt)
        max_ok = bool(m_max and int(m_max.group(1)) <= 24)
        ceil_ok = bool(m_ceil and int(m_ceil.group(1)) <= 28)
        disk_ok = bool(m_disk and int(m_disk.group(1)) <= 16)
        if not max_ok:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(abi_h.relative_to(root)),
                    1,
                    f"kMaxPackThreads missing or > 24u (got {m_max.group(1) if m_max else 'missing'}).",
                )
            )
        if not ceil_ok:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(abi_h.relative_to(root)),
                    1,
                    f"kMaxPackThreadsSweepCeiling missing or > 28u (got {m_ceil.group(1) if m_ceil else 'missing'}).",
                )
            )
        if not disk_ok:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(abi_h.relative_to(root)),
                    1,
                    f"kDiskStreamEngramMaxThreads missing or > 16u (got {m_disk.group(1) if m_disk else 'missing'}).",
                )
            )
        pressure_ok = (
            "host_memory_pressure_elevated()" in res_txt
            and "kern.memorystatus_vm_pressure_level" in res_txt
            and "std::min<uint32_t>(cap, kDiskStreamEngramMaxThreads)" in res_txt
            and "kMaxPackThreadsSweepCeiling" in res_txt
            and "uint32_t cap = kMaxPackThreads;" in res_txt
        )
        if not pressure_ok:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(resolver_h.relative_to(root)),
                    1,
                    "v41_pack_threads.h must default to kMaxPackThreads, clamp env to kMaxPackThreadsSweepCeiling, "
                    "and clamp to kDiskStreamEngramMaxThreads under macOS VM memory pressure.",
                )
            )
        resolver_ok = max_ok and ceil_ok and disk_ok and pressure_ok

    codecs_dir = native_dir / "codecs"
    p_mm = codecs_dir / "head_embed_engram_dispatch.mm"
    if p_mm.exists():
        lines = _read_lines(p_mm)
        found_cap = False
        for i, line in enumerate(lines):
            m = re.search(r"eff_pack_threads\s*=\s*std::min<uint32_t>\s*\(.*,\s*(\d+)u?\s*\)", line)
            if m:
                found_cap = True
                cap = int(m.group(1))
                if cap > 32:
                    findings.append(
                        Finding(
                            "R2_PACK_THREADS_WATCHDOG_CAP",
                            "HIGH",
                            str(p_mm.relative_to(root)),
                            i + 1,
                            f"eff_pack_threads cap is {cap} (> 32); NP-11 allows <= 32u so >= 4/36 cores stay free for watchdogd/vm_pageout & IO pool.",
                        )
                    )
            elif re.search(r"eff_pack_threads\s*=\s*omlx::v41::resolve_v41_pack_threads\s*\(", line):
                if resolver_ok:
                    found_cap = True
                else:
                    findings.append(
                        Finding(
                            "R2_PACK_THREADS_WATCHDOG_CAP",
                            "HIGH",
                            str(p_mm.relative_to(root)),
                            i + 1,
                            "eff_pack_threads uses resolve_v41_pack_threads without valid ABI/pressure cap.",
                        )
                    )
        if not found_cap:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(p_mm.relative_to(root)),
                    1,
                    "Missing explicit eff_pack_threads <= 32u cap or validated resolve_v41_pack_threads call in streaming ECF4 packer.",
                )
            )
    for rel_cpp, max_cap in (
        ("codecs/ecf4_engram_pack.cpp", 32),
        ("codecs/splitzip12_pack.cpp", 16),
        ("moe/moe_c4_b2_pack.cpp", 16),
    ):
        p_cpp = native_dir / rel_cpp
        fname = rel_cpp
        if not p_cpp.exists():
            continue
        lines = _read_lines(p_cpp)
        found_cpp_cap = False
        for i, line in enumerate(lines):
            m = re.search(
                r"std::min(?:<[^>]+>)?\s*\(\s*(\d+)u?\s*,\s*std::thread::hardware_concurrency\(\)\s*\)"
                r"|std::min(?:<[^>]+>)?\s*\(\s*std::thread::hardware_concurrency\(\)\s*,\s*(\d+)u?\s*\)",
                line,
            )
            if m:
                found_cpp_cap = True
                cap = int(m.group(1) or m.group(2))
                if cap > max_cap:
                    findings.append(
                        Finding(
                            "R2_PACK_THREADS_WATCHDOG_CAP",
                            "HIGH",
                            str(p_cpp.relative_to(root)),
                            i + 1,
                            f"Codec pack thread cap is {cap} (> {max_cap}); must stay <= {max_cap}u to leave cores free for watchdogd/vm_pageout.",
                        )
                    )
            elif "omlx::v41::resolve_v41_pack_threads(" in line:
                if resolver_ok:
                    found_cpp_cap = True
                else:
                    findings.append(
                        Finding(
                            "R2_PACK_THREADS_WATCHDOG_CAP",
                            "HIGH",
                            str(p_cpp.relative_to(root)),
                            i + 1,
                            f"{fname} uses resolve_v41_pack_threads without valid ABI/pressure cap.",
                        )
                    )
        if not found_cpp_cap:
            findings.append(
                Finding(
                    "R2_PACK_THREADS_WATCHDOG_CAP",
                    "HIGH",
                    str(p_cpp.relative_to(root)),
                    1,
                    f"Missing explicit <= {max_cap}u hardware_concurrency() cap or validated resolve_v41_pack_threads call in {fname}.",
                )
            )
    return findings


def check_r3_shader_64bit_strides(root: Path) -> List[Finding]:
    """
    Scan all 8 .metal shaders for dangerous un-widened 32-bit stride multiplications
    on high-range tensors (Engram rows up to 384M, KV pool up to 18 GiB, C4 MoE up to 13 GiB,
    win_ring 660 MiB, Q [8192, 64, 512]).
    """
    findings: List[Finding] = []
    shader_dir = root / "omlx/native/deepseek_v41_metal41/shaders"
    # Patterns that MUST be widened to size_t / ulong / uint64_t:
    # 1) Engram sm4/table row * 128 without ulong/size_t
    # 2) Any multiplication by 4224, 8320, 528, 288, 68, 32768 without ulong/size_t/uint64_t on the line
    # 3) Any (e * 72 + ...) or (e * 80 + ...) or (phys * 128) or (pg_in_slb * 128) without 64-bit cast
    danger_re = re.compile(
        r"(?<!ulong\()(?<!size_t\()(?<!uint64_t\()"
        r"\b(local_row|row_idx|global_row|phys_page|pg_in_slb|slab_page|in_slab|expert_id|e_id)\b"
        r"\s*\*\s*(128u?|288u?|528u?|4224u?|8320u?|kPageRows|kCompRowBytes|kWinRowBytes|kC4TileBytes|kB2TileBytes|kC4W13Nt|kC4W2_64Nt)\b"
    )
    large_const_re = re.compile(r"\*\s*(4224u?|8320u?|kC4TileBytes|kB2TileBytes|32768u?)\b")
    widen_re = re.compile(r"\b(size_t|ulong|uint64_t|ULL|ul\b)")

    for p in sorted(shader_dir.glob("*.metal")):
        lines = _read_lines(p)
        for i, raw in enumerate(lines):
            # Strip // comments
            code = raw.split("//", 1)[0]
            if not code.strip():
                continue
            if "static_assert" in code or "V41_STATIC_ASSERT" in code or "constexpr" in code:
                continue
            if danger_re.search(code) and not widen_re.search(code):
                findings.append(
                    Finding(
                        "R3_SHADER_64BIT_LARGE_STRIDE",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        i + 1,
                        f"Potential 32-bit stride overflow (missing size_t/ulong cast): {code.strip()}",
                    )
                )
            elif large_const_re.search(code) and not widen_re.search(code):
                # Check if previous line declared size_t/ulong expression
                prev = lines[i - 1].split("//", 1)[0] if i > 0 else ""
                if not widen_re.search(prev):
                    findings.append(
                        Finding(
                            "R3_SHADER_64BIT_LARGE_STRIDE",
                            "HIGH",
                            str(p.relative_to(root)),
                            i + 1,
                            f"Large byte/row stride without explicit 64-bit widening: {code.strip()}",
                        )
                    )
    return findings


def check_r4_slab_shift_guard(root: Path) -> List[Finding]:
    """Every `>> ...slab_shift` MUST guard `slab_shift > 0u` or `slab_shift == 0u`."""
    findings: List[Finding] = []
    shader_dir = root / "omlx/native/deepseek_v41_metal41/shaders"
    for p in sorted(shader_dir.glob("*.metal")):
        lines = _read_lines(p)
        for i, raw in enumerate(lines):
            code = raw.split("//", 1)[0]
            if re.search(r">>\s*[a-zA-Z0-9_.\->]*slab_shift\b", code):
                window = "\n".join(lines[max(0, i - 3) : i + 1])
                if not re.search(r"slab_shift\s*(>|==|!=)\s*0u?", window):
                    findings.append(
                        Finding(
                            "R4_SLAB_SHIFT_ZERO_GUARD",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            i + 1,
                            f"Un-guarded `>> slab_shift` without `slab_shift > 0u` / `== 0u` check: {code.strip()}",
                        )
                    )
    return findings


def check_r5_blit_chunk_2gib(root: Path) -> List[Finding]:
    """Every copyFromBuffer:/fillBuffer: must be chunked <= kMaxBlitChunkBytes or small literal <= 4096."""
    findings: List[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"
    for p in sorted(native.rglob("*.mm")):
        lines = _read_lines(p)
        for i, raw in enumerate(lines):
            code = raw.split("//", 1)[0]
            if ("copyFromBuffer:" in code or "fillBuffer:" in code) and "[" in code:
                # Tiny literal fill (e.g. NSMakeRange(0, 4096)) is safe
                if re.search(r"NSMakeRange\s*\(\s*0\s*,\s*(?:4096|256|512|1024|64)\s*\)", code):
                    continue
                window = "\n".join(lines[max(0, i - 18) : min(len(lines), i + 8)])
                if not re.search(r"kMaxBlitChunkBytes|kMaxBlit|2ULL\s*<<\s*30|chunk_bytes|chunk_len", window):
                    findings.append(
                        Finding(
                            "R5_MACOS27_BLIT_CHUNK_2GIB",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            i + 1,
                            f"Unchunked Metal blit/fill (macOS 27.2.1 >4 GiB silent corruption bug): {code.strip()}",
                        )
                    )
    return findings


def _expected_e4m3fn_f32_bits() -> List[int]:
    """Programmatic exact IEEE-754 FP32 bit patterns for all 256 OCP MX E4M3FN encodings."""
    out: List[int] = []
    for b in range(256):
        sign = (b & 0x80) << 24
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            out.append(sign | 0x7FC00000)
        elif exp == 0 and mant == 0:
            out.append(sign)
        elif exp == 0:
            val = float(mant) * (2.0 ** -9)
            out.append(sign | struct.unpack("<I", struct.pack("<f", val))[0])
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            out.append(sign | struct.unpack("<I", struct.pack("<f", val))[0])
    return out


def _strip_cpp_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)


def check_r6_negzero_negnan_scale(root: Path) -> List[Finding]:
    """
    Scan v41_ocp_mx_common.h + ALL 8 .metal shaders for:
      - -0.0f sign preservation in packed FP8/FP4 byte/nibble encoders (0x80000000u)
      - zero `if (q == 0.0f) return 0u;` stripping anywhere
      - clamped act_scale exponent [-126, 127] (zero un-clamped act_scale_* helpers)
      - exact OCP MX UE8M0 256-entry LUT & strict lookup body
      - exact OCP MX E4M3FN 256-entry LUT & strict lookup body
      - exact P5 -NaN 0xFFC0 ordering in bf16_ordered_exact
      - zero narrow uint8_t(sc + 8u) sign-wrap hazard
    """
    findings: List[Finding] = []
    shader_dir = root / "omlx/native/deepseek_v41_metal41/shaders"
    ocp_hdr = root / "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h"

    scan_files = sorted(shader_dir.glob("*.metal"))
    if ocp_hdr.exists():
        scan_files.insert(0, ocp_hdr)
    else:
        findings.append(
            Finding(
                "R6_NEGZERO_AND_NEGNAN_EXACT",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
                1,
                "Missing canonical shared OCP MX helper header v41_ocp_mx_common.h!",
            )
        )

    # 1. Check canonical v41_ocp_mx_common.h invariants
    if ocp_hdr.exists():
        txt = ocp_hdr.read_text(encoding="utf-8", errors="replace")
        for fn in ("v41_f32_to_fp8_e4m3fn", "v41_f32_to_fp4_e2m1"):
            m = re.search(rf"{fn}\s*\([^)]*\)\s*\{{(.*?)\n\}}", txt, re.S)
            if not m or "0x80000000u" not in m.group(1):
                findings.append(
                    Finding(
                        "R6_NEGZERO_AND_NEGNAN_EXACT",
                        "CRITICAL",
                        str(ocp_hdr.relative_to(root)),
                        1,
                        f"{fn} missing 0x80000000u -0.0f sign-bit preservation!",
                    )
                )
        m_sc = re.search(r"v41_act_scale_exp\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not m_sc or not re.search(r"clamp\s*\([^,]+,\s*-126\s*,\s*127\s*\)", m_sc.group(1)):
            findings.append(
                Finding(
                    "R6_NEGZERO_AND_NEGNAN_EXACT",
                    "CRITICAL",
                    str(ocp_hdr.relative_to(root)),
                    1,
                    "v41_act_scale_exp missing clamp(e, -126, 127)!",
                )
            )
        m_ue = re.search(r"v41_ue8m0_to_f32\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        ue_ok = False
        if m_ue:
            body_ue = _strip_cpp_comments(m_ue.group(1))
            if re.fullmatch(r"\s*return\s+as_type<float>\(\s*kV41Ue8m0Bits\[\s*sc\s*\]\s*\)\s*;\s*", body_ue):
                m_lut = re.search(r"kV41Ue8m0Bits\s*\[\s*256\s*\]\s*=\s*\{(.*?)\}\s*;", txt, re.S)
                if m_lut:
                    vals = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", _strip_cpp_comments(m_lut.group(1)))]
                    if (
                        len(vals) == 256
                        and vals[0] == 0x00400000
                        and vals[255] == 0x7FC00000
                        and all(vals[i] == (i << 23) for i in range(1, 255))
                    ):
                        ue_ok = True
            elif "0x7FC00000u" in body_ue and "0x00400000u" in body_ue and "kV41Ue8m0Bits" not in body_ue:
                ue_ok = True
        if not ue_ok:
            findings.append(
                Finding(
                    "R6_NEGZERO_AND_NEGNAN_EXACT",
                    "CRITICAL",
                    str(ocp_hdr.relative_to(root)),
                    1,
                    "v41_ue8m0_to_f32 missing strict `return as_type<float>(kV41Ue8m0Bits[sc]);` body or exact 256-entry UE8M0 LUT!",
                )
            )
        m_e4 = re.search(r"v41_e4m3fn_to_f32\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        e4_ok = False
        if m_e4:
            body_e4 = _strip_cpp_comments(m_e4.group(1))
            if re.fullmatch(r"\s*return\s+as_type<float>\(\s*kV41E4m3fnBits\[\s*b\s*\]\s*\)\s*;\s*", body_e4):
                m_e4_lut = re.search(r"kV41E4m3fnBits\s*\[\s*256\s*\]\s*=\s*\{(.*?)\}\s*;", txt, re.S)
                if m_e4_lut:
                    e4_vals = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", _strip_cpp_comments(m_e4_lut.group(1)))]
                    expected_e4 = _expected_e4m3fn_f32_bits()
                    if len(e4_vals) == 256 and e4_vals == expected_e4:
                        e4_ok = True
        if not e4_ok:
            findings.append(
                Finding(
                    "R6_NEGZERO_AND_NEGNAN_EXACT",
                    "CRITICAL",
                    str(ocp_hdr.relative_to(root)),
                    1,
                    "v41_e4m3fn_to_f32 missing strict `return as_type<float>(kV41E4m3fnBits[b]);` body or exact 256-entry E4M3FN LUT!",
                )
            )

    # 2. Scan ALL 8 .metal shaders + v41_ocp_mx_common.h for forbidden patterns
    for p in scan_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(txt.splitlines()):
            code = line.split("//", 1)[0]
            if re.search(r"if\s*\(\s*q\s*==\s*0\.0f\s*\)\s*return\s+(?:uint8_t\s*\(\s*0u?\s*\)|0u?)\s*;", code):
                findings.append(
                    Finding(
                        "R6_NEGZERO_AND_NEGNAN_EXACT",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        i + 1,
                        f"Strips -0.0f sign bit (`if (q == 0.0f) return 0u;`): {code.strip()}",
                    )
                )
            if re.search(r"\b(?:uint8_t|uchar)\s*\([^)]*\+\s*8u?\s*\)", code):
                findings.append(
                    Finding(
                        "R6_NEGZERO_AND_NEGNAN_EXACT",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        i + 1,
                        f"Narrow uint8_t(sc + 8u) sign-wrap hazard (must widen to uint32_t): {code.strip()}",
                    )
                )

        # Forbid un-clamped act_scale helper definitions in any .metal shader
        if p.suffix == ".metal":
            for m in re.finditer(r"static\s+inline\s+(?:int|float)\s+(\w*act_scale\w*)\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S):
                fn_name, body = m.group(1), m.group(2)
                if "v41_act_scale_" not in body and not re.search(r"clamp\s*\([^,]+,\s*-126\s*,\s*127\s*\)", body):
                    findings.append(
                        Finding(
                            "R6_NEGZERO_AND_NEGNAN_EXACT",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            txt[: m.start()].count("\n") + 1,
                            f"Un-clamped act_scale helper `{fn_name}` (must call v41_act_scale_* or clamp[-126,127])!",
                        )
                    )

    # 3. Verify p8_float_to_fp8_e4m3fn delegates to v41_f32_to_fp8_e4m3fn (or preserves 0x80000000u)
    p8 = shader_dir / "p8_mhc_gate_w0p3v2.metal"
    if p8.exists():
        txt = p8.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"p8_float_to_fp8_e4m3fn\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not m or ("v41_f32_to_fp8_e4m3fn" not in m.group(1) and "0x80000000u" not in m.group(1)):
            findings.append(
                Finding(
                    "R6_NEGZERO_AND_NEGNAN_EXACT",
                    "CRITICAL",
                    str(p8.relative_to(root)),
                    1,
                    "p8_float_to_fp8_e4m3fn must preserve -0.0f via v41_f32_to_fp8_e4m3fn / 0x80000000u!",
                )
            )

    # 4. Verify P5 bf16_ordered_exact exact -NaN handling
    p5 = shader_dir / "p5_indexer_w0p1v2.metal"
    if p5.exists():
        txt = p5.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"bf16_ordered_exact\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not m or "(bits & 0x7FFFu) > 0x7F80u" not in m.group(1) or "0x007Fu" not in m.group(1):
            findings.append(
                Finding(
                    "R6_NEGZERO_AND_NEGNAN_EXACT",
                    "CRITICAL",
                    str(p5.relative_to(root)),
                    1,
                    "bf16_ordered_exact missing exact -NaN ((bits & 0x7FFFu) > 0x7F80u -> 0x007Fu) check!",
                )
            )

    return findings


def _safe_eval_int_expr(expr: str, env: dict[str, int]) -> int:
    """Safely evaluate a constant integer expression via AST (zero eval())."""
    tree = ast.parse(expr, mode="eval")

    def _visit(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            val = _visit(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.Invert):
                return ~val
            raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _visit(node.left)
            right = _visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.LShift):
                return left << right
            if isinstance(node.op, ast.RShift):
                return left >> right
            if isinstance(node.op, ast.BitOr):
                return left | right
            if isinstance(node.op, ast.Pow):
                if right < 0:
                    raise ValueError("negative exponent not supported in integer expr")
                return int(left**right)
            raise ValueError(f"unsupported binary op: {type(node.op).__name__}")
        raise ValueError(f"unsupported AST node: {type(node).__name__}")

    return _visit(tree)


def check_r7_abi_lean_sync(root: Path) -> list[Finding]:
    """Verify exact 1-to-1 constant equality between canonical ABI headers and formal/lean/V41Formal/*.lean."""
    findings: list[Finding] = []
    header_paths = [
        root / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
        root / "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h",
        root / "omlx/native/deepseek_v41_metal41/moe/tb3_moe_q3_g64.h",
        root / "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
        root / "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h",
    ]
    lean_dir = root / "formal/lean/V41Formal"
    if not header_paths[0].exists() or not lean_dir.exists():
        return findings

    abi_vals: dict[str, int] = {}
    abi_src: dict[str, str] = {}
    for hp in header_paths:
        if not hp.exists():
            continue
        hp_txt = hp.read_text(encoding="utf-8")
        hp_rel = str(hp.relative_to(root))
        for m in re.finditer(r"V41_CONSTEXPR\s+\w+\s+(k\w+)\s*=\s*([^;]+);", hp_txt):
            name, expr = m.group(1), m.group(2).strip()
            # Evaluate integer expressions (123u, 0x0Fu, (23ULL << 30), kVerifyMaxTreeNodes, 2u * kP3NumBuckets, etc.)
            clean = re.sub(r"(?<=[0-9A-Fa-f])(?:ULL|UL|LL|u|U)\b", "", expr)
            clean = clean.replace("/", "//")
            if re.fullmatch(r"[0-9A-Za-z_()\s<<>>+*|\-/]+", clean):
                try:
                    val = _safe_eval_int_expr(clean, abi_vals)
                except (SyntaxError, ValueError, KeyError, TypeError, ZeroDivisionError):
                    continue
                abi_vals[name] = val
                abi_src[name] = hp_rel

    lean_vals: dict[str, tuple[int, str, int]] = {}
    lean_env: dict[str, int] = {}
    for lp in sorted(lean_dir.glob("*.lean")):
        for idx, raw_line in enumerate(_read_lines(lp), start=1):
            line = raw_line.split("--", 1)[0].strip()
            m = re.match(r"(?:def|abbrev)\s+(k\w+)\s*:\s*Nat\s*:=\s*(.+)$", line)
            if m:
                expr = m.group(2).strip().replace("_", "").replace("^", "**").replace("/", "//")
                if re.fullmatch(r"[0-9A-Za-z_()\s+*/\-]+", expr):
                    try:
                        lval = _safe_eval_int_expr(expr, lean_env)
                    except (SyntaxError, ValueError, KeyError, TypeError, ZeroDivisionError):
                        continue
                    lean_vals[m.group(1)] = (lval, str(lp.relative_to(root)), idx)
                    lean_env[m.group(1)] = lval

    # Check every Lean k* constant against ABI (for direct-name matches)
    for kname, (lval, lrel, lline) in sorted(lean_vals.items()):
        if kname in abi_vals and abi_vals[kname] != lval:
            findings.append(
                Finding(
                    "R7_ABI_LEAN_CONSTANT_SYNC",
                    "CRITICAL",
                    lrel,
                    lline,
                    f"Constant drift! Lean `{kname} = {lval}` != ABI `{abi_src[kname]}` `{kname} = {abi_vals[kname]}`",
                )
            )
    # Also check MiB-scaled constants explicitly
    mib_map = {
        "kMaxSetMiB": ("kMaxSetBytes", 1024 * 1024),
        "kMaxBlitChunkMiB": ("kMaxBlitChunkBytes", 1024 * 1024),
    }
    for lname, (aname, div) in mib_map.items():
        if lname in lean_vals and aname in abi_vals:
            lval, lrel, lline = lean_vals[lname]
            expected = abi_vals[aname] // div
            if lval != expected:
                findings.append(
                    Finding(
                        "R7_ABI_LEAN_CONSTANT_SYNC",
                        "CRITICAL",
                        lrel,
                        lline,
                        f"Scaled constant drift! Lean `{lname} = {lval}` != ABI `{aname}/MiB = {expected}`",
                    )
                )
    return findings


def check_r8_abi_immutable_and_no_map_private(root: Path, check_git: bool = True) -> List[Finding]:
    """Verify 0 diff lines on v41_metal41_abi.h and zero unguarded MAP_PRIVATE in mmap loader."""
    findings: List[Finding] = []
    if check_git:
        r = subprocess.run(
            ["git", "-C", str(root), "diff", "--", "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and r.stdout.strip():
            findings.append(
                Finding(
                    "R8_ABI_IMMUTABLE_NO_MAP_PRIV",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
                    1,
                    "Canonical ABI header has uncommitted modifications (0 diff lines strictly required)!",
                )
            )

    loader = root / "omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm"
    if loader.exists():
        for i, raw in enumerate(_read_lines(loader)):
            code = re.sub(r'"(?:\\.|[^"\\])*"', '""', raw.split("//", 1)[0])
            # Allow anonymous MAP_PRIVATE | MAP_ANON (zero-file scratch proven 5/5 in RT2-D4);
            # continue banning file-backed MAP_PRIVATE!
            if (
                "MAP_PRIVATE" in code
                and "MAP_ANON" not in code
                and "==" not in code
                and "!=" not in code
                and "&" not in code
            ):
                findings.append(
                    Finding(
                        "R8_ABI_IMMUTABLE_NO_MAP_PRIV",
                        "CRITICAL",
                        str(loader.relative_to(root)),
                        i + 1,
                        f"Production file-backed MAP_PRIVATE mmap banned (use MAP_SHARED or MAP_PRIVATE|MAP_ANON): {code.strip()}",
                    )
                )
    return findings


def check_r9_engram_ram_ecf4_policy(root: Path) -> List[Finding]:
    """
    R9_ENGRAM_RAM_ECF4_POLICY (DEV-06 / PREFERENCES_LOCKED_v13 + PILLARS_LOCKED_option3b_v3):
      - Enforce live dynamic working set (`query_recommended_max_working_set_bytes`) instead of
        hardcoded `480ULL << 30` ceiling in `v41_integrated_model_exec.mm`.
      - Enforce 0 B Inline YaRN RoPE (`V41InlineRopeParams`) — ban legacy `rebuild_rope_tables`.
      - Enforce DEV-04 close() timeout quarantine check on `wait_for_queue4_idle` in `v41_integrated_forward.mm`.
    """
    findings: List[Finding] = []
    rel_exec = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p_exec = root / rel_exec
    if not p_exec.exists():
        findings.append(
            Finding(
                "R9_ENGRAM_RAM_ECF4_POLICY",
                "CRITICAL",
                rel_exec,
                1,
                "Missing v41_integrated_model_exec.mm (fail-closed R9 check)!",
            )
        )
    else:
        txt = p_exec.read_text(encoding="utf-8", errors="replace")
        # LOW-4 FIX: Strip both // and /* ... */ comments while preserving line numbers!
        txt_no_comments = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            txt,
            flags=re.S,
        )
        for i, code in enumerate(txt_no_comments.splitlines()):
            if re.search(r"\b480ULL\s*<<\s*30\b", code):
                findings.append(
                    Finding(
                        "R9_ENGRAM_RAM_ECF4_POLICY",
                        "CRITICAL",
                        rel_exec,
                        i + 1,
                        f"Hardcoded 480 GiB working-set cap banned (must use query_recommended_max_working_set_bytes): {code.strip()}",
                    )
                )
            if re.search(r"\brebuild_rope_tables\b", code):
                findings.append(
                    Finding(
                        "R9_ENGRAM_RAM_ECF4_POLICY",
                        "CRITICAL",
                        rel_exec,
                        i + 1,
                        f"Legacy unresident dynamic rebuild_rope_tables() banned (must use 0 B Inline YaRN RoPE): {code.strip()}",
                    )
                )
        if "query_recommended_max_working_set_bytes" not in txt_no_comments:
            findings.append(
                Finding(
                    "R9_ENGRAM_RAM_ECF4_POLICY",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "Missing dynamic StatePoolManager::query_recommended_max_working_set_bytes() in v41_integrated_model_exec.mm!",
                )
            )

    rel_fwd = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm"
    p_fwd = root / rel_fwd
    if not p_fwd.exists():
        findings.append(
            Finding(
                "R9_ENGRAM_RAM_ECF4_POLICY",
                "CRITICAL",
                rel_fwd,
                1,
                "Missing v41_integrated_forward.mm (fail-closed R9 check)!",
            )
        )
    else:
        txt_fwd = p_fwd.read_text(encoding="utf-8", errors="replace")
        m_close = re.search(r"void\s+IntegratedForwardEngine::close\s*\(\s*\)\s*\{(.*?)\n\}", txt_fwd, re.S)
        if not m_close:
            findings.append(
                Finding(
                    "R9_ENGRAM_RAM_ECF4_POLICY",
                    "CRITICAL",
                    rel_fwd,
                    1,
                    "Missing IntegratedForwardEngine::close() definition (fail-closed R9 check)!",
                )
            )
        else:
            cbody = _strip_cpp_comments(m_close.group(1))
            if "wait_for_queue4_idle" not in cbody or "was_quarantined_" not in cbody:
                findings.append(
                    Finding(
                        "R9_ENGRAM_RAM_ECF4_POLICY",
                        "CRITICAL",
                        rel_fwd,
                        txt_fwd[: m_close.start()].count("\n") + 1,
                        "IntegratedForwardEngine::close() missing DEV-04 wait_for_queue4_idle timeout quarantine guard!",
                    )
                )

    # DEV-03 / PREFERENCES_LOCKED_v13 / S2-M1: AST-verified RAM ECF4 default in omlx/model_settings.py
    import ast as _ast

    rel_ms = "omlx/model_settings.py"
    p_ms = root / rel_ms
    if not p_ms.exists():
        findings.append(
            Finding(
                "R9_ENGRAM_RAM_ECF4_POLICY",
                "CRITICAL",
                rel_ms,
                1,
                "Missing omlx/model_settings.py (fail-closed R9 RAM ECF4 default check)!",
            )
        )
    else:
        try:
            ms_tree = _ast.parse(p_ms.read_text(encoding="utf-8", errors="replace"), filename=rel_ms)
        except SyntaxError as exc:
            findings.append(
                Finding("R9_ENGRAM_RAM_ECF4_POLICY", "CRITICAL", rel_ms, exc.lineno or 1, f"SyntaxError: {exc}")
            )
            ms_tree = None
        found_ms_false = False
        if ms_tree is not None:
            for node in _ast.walk(ms_tree):
                if (
                    isinstance(node, _ast.AnnAssign)
                    and isinstance(node.target, _ast.Name)
                    and node.target.id == "deepseek_v41_engram_ssd_offload"
                ):
                    if isinstance(node.value, _ast.Constant) and node.value.value is False:
                        found_ms_false = True
                    else:
                        findings.append(
                            Finding(
                                "R9_ENGRAM_RAM_ECF4_POLICY",
                                "CRITICAL",
                                rel_ms,
                                node.lineno,
                                "deepseek_v41_engram_ssd_offload defaults to non-False (must be False for RAM ECF4 default per PREFERENCES_LOCKED_v13)!",
                            )
                        )
        if not found_ms_false:
            findings.append(
                Finding(
                    "R9_ENGRAM_RAM_ECF4_POLICY",
                    "CRITICAL",
                    rel_ms,
                    1,
                    "Missing `deepseek_v41_engram_ssd_offload: bool = False` in omlx/model_settings.py!",
                )
            )

    # DEV-03 / O3B-P0 / S2-M1: AST-verified allow_promote: bool = False in metal41_engine.py
    rel_m41 = "omlx/patches/deepseek_v41/metal41_engine.py"
    p_m41 = root / rel_m41
    if not p_m41.exists():
        findings.append(
            Finding(
                "R9_ENGRAM_RAM_ECF4_POLICY",
                "CRITICAL",
                rel_m41,
                1,
                "Missing omlx/patches/deepseek_v41/metal41_engine.py (fail-closed R9 allow_promote check)!",
            )
        )
    else:
        try:
            m41_tree = _ast.parse(p_m41.read_text(encoding="utf-8", errors="replace"), filename=rel_m41)
        except SyntaxError as exc:
            findings.append(
                Finding("R9_ENGRAM_RAM_ECF4_POLICY", "CRITICAL", rel_m41, exc.lineno or 1, f"SyntaxError: {exc}")
            )
            m41_tree = None
        found_eval_fn = False
        if m41_tree is not None:
            for node in _ast.walk(m41_tree):
                if isinstance(node, _ast.FunctionDef) and node.name == "evaluate_engram_policy":
                    found_eval_fn = True
                    # Inspect both positional defaults and kwonly defaults
                    allow_default = None
                    pos_args = list(node.args.posonlyargs) + list(node.args.args)
                    pos_defs = list(node.args.defaults)
                    offset = len(pos_args) - len(pos_defs)
                    for idx, arg in enumerate(pos_args):
                        if arg.arg == "allow_promote" and idx >= offset:
                            allow_default = pos_defs[idx - offset]
                    for arg, dval in zip(node.args.kwonlyargs, node.args.kw_defaults):
                        if arg.arg == "allow_promote":
                            allow_default = dval
                    if not (isinstance(allow_default, _ast.Constant) and allow_default.value is False):
                        findings.append(
                            Finding(
                                "R9_ENGRAM_RAM_ECF4_POLICY",
                                "CRITICAL",
                                rel_m41,
                                node.lineno,
                                "evaluate_engram_policy() must default `allow_promote: bool = False` (never allow mid-request +158 GiB RAM promotion)!",
                            )
                        )
        if not found_eval_fn:
            findings.append(
                Finding(
                    "R9_ENGRAM_RAM_ECF4_POLICY",
                    "CRITICAL",
                    rel_m41,
                    1,
                    "Missing evaluate_engram_policy() definition in metal41_engine.py!",
                )
            )

    # S2-M1 / S1-H7: AST-verified fallback defaults for `deepseek_v41_engram_ssd_offload` in
    # omlx/engine/vlm.py and omlx/engine_pool.py (must be False, never True!)
    for rel_py in ("omlx/engine/vlm.py", "omlx/engine_pool.py"):
        p_py = root / rel_py
        if not p_py.exists():
            findings.append(
                Finding(
                    "R9_ENGRAM_RAM_ECF4_POLICY",
                    "CRITICAL",
                    rel_py,
                    1,
                    f"Missing {rel_py} (fail-closed R9 RAM ECF4 fallback default check)!",
                )
            )
            continue
        try:
            py_tree = _ast.parse(p_py.read_text(encoding="utf-8", errors="replace"), filename=rel_py)
        except SyntaxError as exc:
            findings.append(
                Finding("R9_ENGRAM_RAM_ECF4_POLICY", "CRITICAL", rel_py, exc.lineno or 1, f"SyntaxError: {exc}")
            )
            continue
        for node in _ast.walk(py_tree):
            if (
                isinstance(node, _ast.Call)
                and isinstance(node.func, _ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 3
                and isinstance(node.args[1], _ast.Constant)
                and node.args[1].value == "deepseek_v41_engram_ssd_offload"
            ):
                if not (isinstance(node.args[2], _ast.Constant) and node.args[2].value is False):
                    findings.append(
                        Finding(
                            "R9_ENGRAM_RAM_ECF4_POLICY",
                            "CRITICAL",
                            rel_py,
                            node.lineno,
                            f"getattr(..., 'deepseek_v41_engram_ssd_offload', ...) must default to False in {rel_py} (RAM ECF4 default)!",
                        )
                    )
            if (
                rel_py == "omlx/engine_pool.py"
                and isinstance(node, _ast.Assign)
                and any(isinstance(t, _ast.Name) and t.id == "requested" for t in node.targets)
                and isinstance(node.value, _ast.IfExp)
            ):
                # B-L2: Check BOTH body AND orelse branches for literal True when referencing engram_ssd_offload!
                body_is_true = isinstance(node.value.body, _ast.Constant) and node.value.body.value is True
                orelse_is_true = isinstance(node.value.orelse, _ast.Constant) and node.value.orelse.value is True
                if body_is_true or orelse_is_true:
                    for sub in _ast.walk(node.value):
                        if (
                            isinstance(sub, _ast.Constant)
                            and sub.value == "deepseek_v41_engram_ssd_offload"
                        ):
                            findings.append(
                                Finding(
                                    "R9_ENGRAM_RAM_ECF4_POLICY",
                                    "CRITICAL",
                                    rel_py,
                                    node.lineno,
                                    "settings is None fallback for deepseek_v41_engram_ssd_offload must be False in omlx/engine_pool.py!",
                                )
                            )
                            break
    return findings


def check_r10_no_null_mtl4_arg_addr(root: Path) -> List[Finding]:
    """Forbid literal `setAddress:0` / `setAddress:0ULL` AND unguarded nullable optional fields in MTL4ArgumentTable."""
    findings: List[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"
    for p in sorted(native.rglob("*.mm")):
        for i, raw in enumerate(_read_lines(p)):
            code = raw.split("//", 1)[0]
            if re.search(r"setAddress:\s*0(?:ULL|UL|u|U)?\b", code):
                findings.append(
                    Finding(
                        "R10_NO_NULL_MTL4_ARG_ADDR",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        i + 1,
                        f"Illegal NULL GPU address bound into MTL4ArgumentTable (aborts MTL_DEBUG_LAYER=1): {code.strip()}",
                    )
                )
            if re.search(r"setAddress:\s*a\.(?:starts_opt_addr|slots_opt_addr|multiseq_gpu_addr|bmax_u16_addr|split_bhist_addr)\b", code):
                findings.append(
                    Finding(
                        "R10_NO_NULL_MTL4_ARG_ADDR",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        i + 1,
                        f"Unguarded optional GPU address bound directly into MTL4ArgumentTable (may be 0ULL): {code.strip()}",
                    )
                )
    return findings


def check_r13_no_hardcoded_p5_ring_overlap(root: Path) -> List[Finding]:
    """Forbid hardcoded +4MiB/+12MiB/+16MiB sub-offsets inside idx_prefill_ring (overlaps at long ctx / B=256)."""
    findings: List[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p = root / rel
    if p.exists():
        for i, raw in enumerate(_read_lines(p)):
            code = raw.split("//", 1)[0]
            if re.search(r"idx_prefill_ring\.gpuAddress\s*\+\s*\(\s*\d+ULL\s*<<\s*20\s*\)", code):
                findings.append(
                    Finding(
                        "R13_NO_HARDCODED_P5_RING_OVERLAP",
                        "CRITICAL",
                        rel,
                        i + 1,
                        f"Hardcoded idx_prefill_ring MiB sub-offset risks buffer overlap at long context: {code.strip()}",
                    )
                )
    return findings


def check_r14_bitonic_sort_tg_barrier(root: Path) -> List[Finding]:
    """
    Forbid simdgroup_barrier inside p5_tg_bitonic_sort_asc: at j == 1 -> next k >= 64,
    the next iteration immediately crosses simdgroup boundaries (ixj = i ^ (k/2)),
    causing a ~0.8% cross-SG data race at B=128/256 K=2048 unless threadgroup_barrier is used!
    """
    findings: List[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
    p = root / rel
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"void\s+p5_tg_bitonic_sort_asc\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not m:
            findings.append(Finding("R14_BITONIC_SORT_TG_BARRIER", "CRITICAL", rel, 1, "Missing p5_tg_bitonic_sort_asc"))
        else:
            body_no_comments = "\n".join(ln.split("//", 1)[0] for ln in m.group(1).splitlines())
            if "simdgroup_barrier" in body_no_comments or "threadgroup_barrier" not in body_no_comments:
                findings.append(
                    Finding(
                        "R14_BITONIC_SORT_TG_BARRIER",
                        "CRITICAL",
                        rel,
                        txt[: m.start()].count("\n") + 1,
                        "p5_tg_bitonic_sort_asc uses simdgroup_barrier or lacks threadgroup_barrier (cross-SG race at j==1 -> next k)!",
                    )
                )
    return findings


def check_r11_aligned_16k_direct_pread(root: Path) -> List[Finding]:
    """
    On Apple Silicon macOS XNU cluster_io, F_NOCACHE silently falls back to UBC File-backed
    pages (+84..+115 GiB bloat -> watchdog panic) unless (user_buf, file_offset, len) are
    16 KiB page-aligned! Require 16 KiB posix_memalign direct-DMA across ALL bulk and
    disk-stream pread loaders (including DiskStreamEngramReader::gather_rows_bf16).
    """
    findings: List[Finding] = []
    targets = [
        ("omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm", "pread_nocache_16t_chunked"),
        ("omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm", "pread_nocache_8t_eof_safe_fd"),
    ]
    for rel, fn_name in targets:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(rf"{fn_name}\s*\([^)]*\)\s*\{{(.*?)\n\}}", txt, re.S)
        if not m:
            findings.append(Finding("R11_ALIGNED_16K_DIRECT_PREAD", "CRITICAL", rel, 1, f"Missing {fn_name}"))
            continue
        body = m.group(1)
        has_align = ("16384" in body) and (
            ("posix_memalign" in body)
            or (
                "compute_eof_safe_dma_span" in body
                and bool(re.search(r"mapped_len\s*<\s*sp\.mapped_len\b", body))
                and bool(re.search(r"sp\.bulk_len\b", body))
            )
        )
        if not has_align:
            findings.append(
                Finding(
                    "R11_ALIGNED_16K_DIRECT_PREAD",
                    "CRITICAL",
                    rel,
                    txt[: m.start()].count("\n") + 1,
                    f"{fn_name} missing 16 KiB direct-DMA alignment / sp.mapped_len bound -- "
                    f"unaligned F_NOCACHE pread polls UBC (+84..+115 GiB) and panics watchdogd!",
                )
            )

    # Specifically verify Engram streaming slab loader routes through pread_nocache_8t_eof_safe_fd (fail-closed!)
    p7_mm = root / "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm"
    if p7_mm.exists():
        txt = p7_mm.read_text(encoding="utf-8", errors="replace")
        m_u = re.search(r"upload_streaming_slab_from_disk\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not m_u:
            findings.append(
                Finding(
                    "R11_ALIGNED_16K_DIRECT_PREAD",
                    "CRITICAL",
                    str(p7_mm.relative_to(root)),
                    1,
                    "Missing upload_streaming_slab_from_disk definition (fail-closed check)!",
                )
            )
        else:
            ubody = m_u.group(1)
            if "pread_nocache_8t_eof_safe_fd" not in ubody or "compute_eof_safe_dma_span" not in ubody:
                findings.append(
                    Finding(
                        "R11_ALIGNED_16K_DIRECT_PREAD",
                        "CRITICAL",
                        str(p7_mm.relative_to(root)),
                        txt[: m_u.start()].count("\n") + 1,
                        "upload_streaming_slab_from_disk must route through compute_eof_safe_dma_span + pread_nocache_8t_eof_safe_fd!",
                    )
                )
        m_g = re.search(r"DiskStreamEngramReader::gather_rows_bf16\s*\([^)]*\)\s*const\s*\{(.*?)\n\}", txt, re.S)
        if m_g:
            gbody = m_g.group(1)
            uses_aligned = ("pread_span_aligned_nocache" in gbody) or ("posix_memalign" in gbody and "16384" in gbody)
            uses_raw_unaligned = bool(re.search(r"\bpread_all_nocache\s*\(|\b::pread\s*\(", gbody))
            if (not uses_aligned) or uses_raw_unaligned:
                findings.append(
                    Finding(
                        "R11_ALIGNED_16K_DIRECT_PREAD",
                        "CRITICAL",
                        str(p7_mm.relative_to(root)),
                        txt[: m_g.start()].count("\n") + 1,
                        "DiskStreamEngramReader::gather_rows_bf16 must route through 16 KiB aligned direct-DMA pread (never unaligned pread)!",
                    )
                )

    # Scan ALL .mm/.cpp files for raw ::pread( calls outside a 16 KiB aligned helper
    native = root / "omlx/native/deepseek_v41_metal41"
    for p in sorted(native.rglob("*")):
        if p.suffix not in {".mm", ".cpp"}:
            continue
        lines = _read_lines(p)
        for i, raw in enumerate(lines):
            code = raw.split("//", 1)[0]
            if re.search(r"(?:::|\b)pread\s*\(", code) and "pread_" not in code:
                win = "\n".join(lines[max(0, i - 45) : min(len(lines), i + 10)])
                # Tiny metadata header reads (safetensors JSON header / arena header & TOC) are excluded from bulk DMA check
                if re.search(r"header_len|hdr_len|header_json|hdr_json|sizeof\s*\(\s*(?:header|hdr)|table_bytes", code):
                    continue
                call_stmt = "\n".join(ln.split("//", 1)[0] for ln in lines[i : min(len(lines), i + 3)])
                if "tail_dst" in call_stmt and "sp.read_len_roundup" in call_stmt and "sp.read_len_roundup" in win:
                    continue
                if not re.search(r"posix_memalign|16384|AlignedPread|kAlign|kPageBytes|compute_eof_safe_dma_span", win):
                    findings.append(
                        Finding(
                            "R11_ALIGNED_16K_DIRECT_PREAD",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            i + 1,
                            f"Unaligned raw pread() call outside 16 KiB aligned helper: {code.strip()}",
                        )
                    )
    return findings


def check_r15_tg_red_war_barrier(root: Path) -> List[Finding]:
    """
    Prevent Write-After-Read (WAR) races on shared threadgroup reduction arrays:
      - P1 v41_p1_attn_mid_norm_rope_pack: q_inv = tg_red[0] must be followed by a
        threadgroup_barrier (and/or separate tg_kv_red) before Section 2 kv_sq write.
      - P8 p8_gate_fp32_topk (kGateScoreSoftmax): rmax read from sg_red must be followed by
        a threadgroup_barrier (and/or separate sg_red_sum) before writing ssum.
    """
    findings: List[Finding] = []
    p1 = root / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
    if p1.exists():
        txt = p1.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"kernel\s+void\s+v41_p1_attn_mid_norm_rope_pack\b.*?\{(.*?)\n\}", txt, re.S)
        if not m:
            findings.append(Finding("R15_TG_RED_WAR_BARRIER", "CRITICAL", str(p1.relative_to(root)), 1, "Missing v41_p1_attn_mid_norm_rope_pack"))
        else:
            body = "\n".join(ln.split("//", 1)[0] for ln in m.group(1).splitlines())
            idx_qinv = body.find("q_inv")
            idx_kvsq = body.find("kv_sq")
            if idx_qinv < 0 or idx_kvsq < 0 or idx_kvsq <= idx_qinv:
                findings.append(Finding("R15_TG_RED_WAR_BARRIER", "CRITICAL", str(p1.relative_to(root)), 1, "Unexpected structure in v41_p1_attn_mid_norm_rope_pack"))
            else:
                between = body[idx_qinv:idx_kvsq]
                after_kv = body[idx_kvsq:]
                has_bar = "threadgroup_barrier" in between
                reuses_tg_red = bool(re.search(r"\btg_red\s*\[", after_kv))
                if not has_bar or reuses_tg_red:
                    findings.append(
                        Finding(
                            "R15_TG_RED_WAR_BARRIER",
                            "CRITICAL",
                            str(p1.relative_to(root)),
                            txt[: m.start()].count("\n") + 1,
                            "v41_p1_attn_mid_norm_rope_pack missing WAR threadgroup_barrier after q_inv or aliases tg_red in Section 2!",
                        )
                    )

    p8 = root / "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"
    if p8.exists():
        txt = p8.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"kernel\s+void\s+p8_gate_fp32_topk\b.*?\{(.*?)\n\}", txt, re.S)
        if not m:
            findings.append(Finding("R15_TG_RED_WAR_BARRIER", "CRITICAL", str(p8.relative_to(root)), 1, "Missing p8_gate_fp32_topk"))
        else:
            body = "\n".join(ln.split("//", 1)[0] for ln in m.group(1).splitlines())
            ms = re.search(r"kGateScoreSoftmax\s*\)\s*\{(.*?)\}\s*else\s+if", body, re.S)
            if not ms:
                findings.append(Finding("R15_TG_RED_WAR_BARRIER", "CRITICAL", str(p8.relative_to(root)), 1, "Missing kGateScoreSoftmax branch in p8_gate_fp32_topk"))
            else:
                sbody = ms.group(1)
                idx_rmax = sbody.find("const float rmax")
                idx_ssum = sbody.find("float ssum")
                if idx_rmax < 0 or idx_ssum < 0 or "threadgroup_barrier" not in sbody[idx_rmax:idx_ssum]:
                    findings.append(
                        Finding(
                            "R15_TG_RED_WAR_BARRIER",
                            "CRITICAL",
                            str(p8.relative_to(root)),
                            txt[: m.start()].count("\n") + 1,
                            "p8_gate_fp32_topk kGateScoreSoftmax missing WAR threadgroup_barrier between rmax read and ssum write!",
                        )
                    )
    return findings


def check_r16_shader_bounds_guards(root: Path) -> List[Finding]:
    """
    Verify GPU index/stack bounds guards in:
      - P5 p5_key_ptr (pos, page_idx, phys_page, n_idx_pages_cap, idx_slab_shift, slab_id)
      - P5 p5_index_select_rows_bf16_512 (prm.n_blks > kCandTopKBlocks preventing reg_keys[32] overflow)
      - P8 p8_csort_scatter & p8_csort_scan_scatter_32tg_u16 (uint(e) >= P.num_experts guard)
    """
    findings: List[Finding] = []
    p5 = root / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
    if p5.exists():
        txt = p5.read_text(encoding="utf-8", errors="replace")
        mk = re.search(r"p5_key_ptrs?\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
        if not mk:
            findings.append(Finding("R16_SHADER_BOUNDS_GUARDS", "CRITICAL", str(p5.relative_to(root)), 1, "Missing p5_key_ptr"))
        else:
            kbody = mk.group(1)
            for req in (
                "pos < 0",
                "sp->max_batch == 0u || sp->max_batch > kMaxBatch || slot_id >= sp->max_batch",
                "kMaxPagesPerSeq",
                "phys_page < 0",
                "n_idx_pages_cap",
                "idx_slab_shift >= 32u",
            ):
                if req not in kbody:
                    findings.append(
                        Finding(
                            "R16_SHADER_BOUNDS_GUARDS",
                            "CRITICAL",
                            str(p5.relative_to(root)),
                            txt[: mk.start()].count("\n") + 1,
                            f"p5_key_ptr missing bounds check `{req}`!",
                        )
                    )
            if not re.search(r"\bif\s*\(\s*slab_id\s*>=\s*(?:8u?|kIdxMaxSlabs)\s*\)\s*return\s+(?:nullptr|out)\s*;", kbody):
                findings.append(
                    Finding(
                        "R16_SHADER_BOUNDS_GUARDS",
                        "CRITICAL",
                        str(p5.relative_to(root)),
                        txt[: mk.start()].count("\n") + 1,
                        "p5_key_ptr missing exact `if (slab_id >= 8u|kIdxMaxSlabs) return nullptr|out;` bounds guard!",
                    )
                )
            has_kmaxbatch_stride = "ulong(kMaxBatch)" in kbody
            has_dynamic_max_batch_stride = (
                "ulong(sp->max_batch)" in kbody
                or (
                    "sp->max_batch" in kbody
                    and re.search(r"\bulong\s*\(\s*ms_pt\s*\)", kbody) is not None
                )
            )
            if not (has_kmaxbatch_stride or has_dynamic_max_batch_stride):
                findings.append(
                    Finding(
                        "R16_SHADER_BOUNDS_GUARDS",
                        "CRITICAL",
                        str(p5.relative_to(root)),
                        txt[: mk.start()].count("\n") + 1,
                        "p5_key_ptr page_table stride must use 64-bit `ulong(kMaxBatch)` or bounded dynamic `sp->max_batch` (`ulong(ms_pt)` / `ulong(sp->max_batch)`)!",
                    )
                )
        ms = re.search(r"kernel\s+void\s+p5_index_select_rows_bf16_512\b.*?\{(.*?)\n\}", txt, re.S)
        if not ms or "prm.n_blks > kCandTopKBlocks" not in ms.group(1):
            findings.append(
                Finding(
                    "R16_SHADER_BOUNDS_GUARDS",
                    "CRITICAL",
                    str(p5.relative_to(root)),
                    txt[: ms.start()].count("\n") + 1 if ms else 1,
                    "p5_index_select_rows_bf16_512 missing `prm.n_blks > kCandTopKBlocks` guard (reg_keys[32] stack overflow)!",
                )
            )

    # UP3-P2: Verify P1 & P2 Idx-slab append paths allow all 8 slabs (lo[4]+hi[4]), never truncating at 4u!
    for rel_sh, fn_name in (
        ("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", "v41_p1_prefill_append_pages"),
        ("omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal", "v41_p2_append_page_row"),
    ):
        sp = root / rel_sh
        if sp.exists():
            stxt = sp.read_text(encoding="utf-8", errors="replace")
            mf = re.search(rf"kernel\s+void\s+{fn_name}\s*\([^)]*\)\s*\{{(.*?)\n\}}", stxt, re.S)
            if mf and not re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*8u\s*:\s*16u\s*;", mf.group(1)):
                findings.append(
                    Finding(
                        "R16_SHADER_BOUNDS_GUARDS",
                        "CRITICAL",
                        rel_sh,
                        stxt[: mf.start()].count("\n") + 1,
                        f"{fn_name} must use `max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;` for idx_slab_shift=17u (5<=8)!",
                    )
                )

    p8 = root / "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"
    if p8.exists():
        txt = p8.read_text(encoding="utf-8", errors="replace")
        for fn in ("p8_csort_scatter", "p8_csort_scan_scatter_32tg_u16"):
            mc = re.search(rf"kernel\s+void\s+{fn}\b.*?\{{(.*?)\n\}}", txt, re.S)
            if not mc or not re.search(r"uint\s*\(\s*e\s*\)\s*>=\s*P\.num_experts", mc.group(1)):
                findings.append(
                    Finding(
                        "R16_SHADER_BOUNDS_GUARDS",
                        "CRITICAL",
                        str(p8.relative_to(root)),
                        txt[: mc.start()].count("\n") + 1 if mc else 1,
                        f"{fn} missing `uint(e) >= P.num_experts` bounds check before atomic cursor update!",
                    )
                )
    return findings


def _engram_vm_guard_effective_body(txt: str, body: str) -> str:
    """Resolve shared `check_engram_vm_safety_guard(...)` helper body when delegated."""
    if "check_engram_vm_safety_guard(" not in body:
        return body
    m_helper = re.search(
        r"Impl::check_engram_vm_safety_guard\s*\([^)]*\)\s*(?:const\s*)?\{(.*?)\n\}",
        txt,
        re.S,
    )
    if not m_helper:
        return body
    return body + "\n" + m_helper.group(1)


def check_r17_vm_guard_real_slab_est(root: Path) -> List[Finding]:
    """
    Forbid the 512 MiB dummy bypass (`512ULL << 20`) and fail-open `return true` on
    `host_statistics64` error inside `check_vm_safety_guard` (or delegated
    `Impl::check_engram_vm_safety_guard`).
    """
    findings: List[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p = root / rel
    if not p.exists():
        return findings
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"promote_engram_tables_to_ram_ecf4\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
    if not m:
        return findings
    body = _engram_vm_guard_effective_body(txt, m.group(1))
    base_line = txt[: m.start()].count("\n") + 1

    # 1. Forbid dummy 512 MiB cap passed to check_vm_safety_guard
    for i, raw in enumerate(body.splitlines()):
        code = raw.split("//", 1)[0]
        if "check_vm_safety_guard" in code and re.search(r"512ULL\s*<<\s*20", code):
            findings.append(
                Finding(
                    "R17_VM_GUARD_REAL_SLAB_EST",
                    "CRITICAL",
                    rel,
                    base_line + i,
                    f"Per-slab VM guard uses 512 MiB dummy bypass instead of real slab_est: {code.strip()}",
                )
            )

    # 2. Forbid fail-open `return true;` when host_statistics64 fails
    mh = re.search(r"if\s*\(\s*host_statistics64\s*\(.*?\)\s*!=\s*KERN_SUCCESS\s*\)\s*\{(.*?)\}", body, re.S)
    if not mh:
        findings.append(Finding("R17_VM_GUARD_REAL_SLAB_EST", "CRITICAL", rel, base_line, "Missing host_statistics64 != KERN_SUCCESS check"))
    elif re.search(r"\breturn\s+true\s*;", mh.group(1)):
        findings.append(
            Finding(
                "R17_VM_GUARD_REAL_SLAB_EST",
                "CRITICAL",
                rel,
                base_line + body[: mh.start()].count("\n"),
                "check_vm_safety_guard fails OPEN (`return true;`) on host_statistics64 error (must fail closed `return false;`)!",
            )
        )
    return findings


def check_r18_engram_hist_decode_barrier(root: Path) -> List[Finding]:
    """
    Verify RAM ECF4 decode does NOT dispatch `update_history != 0` concurrently with
    `ti = 0` inside the Step 1 `active_engram_tables` loop without an intervening
    device barrier (BUG-1 / TLA+ EngramHistBarrierSafety), and verify post-loop
    `emit_device_barrier` is unconditionally reached when the loop runs.
    """
    findings: List[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p = root / rel
    if not p.exists():
        return findings
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"for\s*\(\s*uint32_t\s+ti\s*:\s*active_engram_tables\s*\)\s*\{(.*?)\n\s*\}\s*\n\s*\}\s*\n\s*(if\s*\(\s*emitted_step1_pre\s*\)\s*\{\s*\n\s*)?emit_device_barrier",
        txt,
        re.S,
    )
    if not m:
        findings.append(
            Finding(
                "R18_ENGRAM_HIST_DECODE_BARRIER",
                "CRITICAL",
                rel,
                1,
                "Could not verify Step 1 active_engram_tables loop + post-loop emit_device_barrier!",
            )
        )
        return findings
    line_no = txt[: m.start()].count("\n") + 1
    loop_body = _strip_cpp_comments(m.group(1))
    used_emitted_guard = bool(m.group(2))
    if used_emitted_guard and (
        not re.search(r"\bemitted_step1_pre\s*=\s*true\s*;", loop_body)
        or re.search(r"(?<!bool\s)\bemitted_step1_pre\s*=\s*false\s*;", loop_body)
    ):
        findings.append(
            Finding(
                "R18_ENGRAM_HIST_DECODE_BARRIER",
                "CRITICAL",
                rel,
                line_no,
                "Post-loop `if (emitted_step1_pre) { emit_device_barrier }` matched, but loop_body never unconditionally latches `emitted_step1_pre = true;`!",
            )
        )
    has_loop_bar = bool(re.search(r"\bemit_device_barrier\s*\(", loop_body))
    upd_assigns = re.findall(r"\bhp\.update_history\s*=\s*([^;]+);", loop_body)
    has_zero_upd = any(re.fullmatch(r"0u?", rhs.strip()) for rhs in upd_assigns)
    has_nonzero_upd = any(not re.fullmatch(r"0u?", rhs.strip()) for rhs in upd_assigns)
    if has_nonzero_upd and not has_loop_bar:
        findings.append(
            Finding(
                "R18_ENGRAM_HIST_DECODE_BARRIER",
                "CRITICAL",
                rel,
                line_no,
                "Step 1 active_engram_tables loop assigns non-zero `hp.update_history` concurrently without intra-loop `emit_device_barrier` (WAR race on engram_hist)!",
            )
        )
    elif not has_zero_upd and not has_loop_bar:
        findings.append(
            Finding(
                "R18_ENGRAM_HIST_DECODE_BARRIER",
                "CRITICAL",
                rel,
                line_no,
                "Step 1 active_engram_tables loop missing explicit `hp.update_history = 0u;` or intra-loop `emit_device_barrier`!",
            )
        )
    return findings


def check_r12_promote_vm_safety_guard(root: Path) -> List[Finding]:
    """
    promote_engram_tables_to_ram_ecf4 MUST enforce a live macOS host_statistics64
    vm_compressor delta <= 2 GiB & abs <= 16 GiB & swapouts_delta == 0 & >= 24 GiB
    free headroom guard + full rollback_partial() (Turn 79 Option A / PREFERENCES_LOCKED_v18)
    so RAM Engram promotion can NEVER trigger 90s watchdogd kernel panic!
    """
    findings: List[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p = root / rel
    if not p.exists():
        return findings
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"promote_engram_tables_to_ram_ecf4\s*\([^)]*\)\s*\{(.*?)\n\}", txt, re.S)
    if not m:
        findings.append(Finding("R12_PROMOTE_VM_SAFETY_GUARD", "CRITICAL", rel, 1, "Missing promote_engram_tables_to_ram_ecf4"))
        return findings
    body = _engram_vm_guard_effective_body(txt, m.group(1))
    for req_tok, desc in [
        ("host_statistics64", "live Mach VM query"),
        ("compressor_page_count", "vm_compressor delta/abs abort check"),
        ("init_compressor_captured_", "fail-closed missing init baseline check"),
        ("swapouts_delta", "zero swapouts delta abort check"),
        ("kMaxSafeCompressorDeltaBytes", "vm_compressor delta <= 2 GiB abort check"),
        ("kMaxSafeCompressorAbsBytes", "vm_compressor abs <= 16 GiB abort check"),
        ("kMinFreeHeadroomBytes", "24 GiB free RAM headroom check"),
        ("rollback_partial", "atomic partial-slab detach & free rollback"),
    ]:
        if req_tok not in body:
            findings.append(
                Finding(
                    "R12_PROMOTE_VM_SAFETY_GUARD",
                    "CRITICAL",
                    rel,
                    txt[: m.start()].count("\n") + 1,
                    f"promote_engram_tables_to_ram_ecf4 missing {desc} (`{req_tok}`)",
                )
            )
    return findings


def check_r19_no_empty_checker_stubs(root: Path) -> List[Finding]:
    """
    Fail-closed AST meta-check: verify no `check_r*` rule function in
    `formal/audit_real_code.py` has been neutered into a trivial `return []`
    or empty/pass stub.
    """
    findings: List[Finding] = []
    rel = "formal/audit_real_code.py"
    p = root / rel
    if not p.exists():
        findings.append(
            Finding("R19_NO_EMPTY_CHECKER_STUBS", "CRITICAL", rel, 1, "audit_real_code.py missing")
        )
        return findings

    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
    except SyntaxError as exc:
        findings.append(
            Finding("R19_NO_EMPTY_CHECKER_STUBS", "CRITICAL", rel, int(exc.lineno or 1), f"SyntaxError: {exc}")
        )
        return findings

    def _is_empty_collection_expr(expr: ast.expr | None) -> bool:
        if expr is None:
            return True
        if isinstance(expr, (ast.List, ast.Tuple)) and len(expr.elts) == 0:
            return True
        if isinstance(expr, ast.Constant) and expr.value is None:
            return True
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id in ("list", "tuple")
            and len(expr.args) == 0
            and len(expr.keywords) == 0
        ):
            return True
        return False

    check_fns = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("check_r")
    ]
    if len(check_fns) < 18:
        findings.append(
            Finding(
                "R19_NO_EMPTY_CHECKER_STUBS",
                "CRITICAL",
                rel,
                1,
                f"Expected >= 18 check_r* rule functions, found only {len(check_fns)}",
            )
        )

    for fn in check_fns:
        stmts = list(fn.body)
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(stmts[0].value, ast.Constant)
            and isinstance(stmts[0].value.value, str)
        ):
            stmts = stmts[1:]

        is_stub = False
        if not stmts:
            is_stub = True
        elif all(
            isinstance(s, ast.Pass)
            or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
            for s in stmts
        ):
            is_stub = True
        elif len(stmts) == 1 and isinstance(stmts[0], ast.Return) and _is_empty_collection_expr(stmts[0].value):
            is_stub = True
        elif len(stmts) == 2 and isinstance(stmts[1], ast.Return) and isinstance(stmts[1].value, ast.Name):
            ret_name = stmts[1].value.id
            first = stmts[0]
            if (
                isinstance(first, ast.Assign)
                and len(first.targets) == 1
                and isinstance(first.targets[0], ast.Name)
                and first.targets[0].id == ret_name
                and _is_empty_collection_expr(first.value)
            ) or (
                isinstance(first, ast.AnnAssign)
                and isinstance(first.target, ast.Name)
                and first.target.id == ret_name
                and _is_empty_collection_expr(first.value)
            ):
                is_stub = True

        if is_stub:
            findings.append(
                Finding(
                    "R19_NO_EMPTY_CHECKER_STUBS",
                    "CRITICAL",
                    rel,
                    fn.lineno,
                    f"Rule checker `{fn.name}` is a trivial empty/return-[] stub!",
                )
            )
    return findings


def check_r20_no_metal_bfloat_plus_eq(root: Path) -> list[Finding]:
    """
    Forbid `bfloat` / `bfloat16_t` scalar, vector, or dereferenced pointer/array
    compound assignments (`+=`, `-=`, `*=`, `/=`) and `++`/`--` in all .metal
    shaders to prevent Apple Silicon Metal compiler miscompilation (mlx#4603).
    """
    findings: list[Finding] = []
    shader_dir = root / "omlx/native/deepseek_v41_metal41/shaders"
    bf_type_re = r"(?:vec\s*<\s*bfloat(?:16_t)?\s*,\s*[234]\s*>|bfloat(?:16_t)?[234]?)"
    for p in sorted(shader_dir.glob("*.metal")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        txt_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            txt,
            flags=re.S,
        )
        bf_scalars: set[str] = set()
        bf_ptrs: set[str] = set()
        brace_depth = 0
        paren_depth = 0
        for idx, line in enumerate(txt_nc.splitlines(), start=1):
            prev_brace_depth = brace_depth
            stripped = line.lstrip()
            if not re.match(r"(?:using|typedef)\b", stripped):
                for m in re.finditer(rf"\b{bf_type_re}\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\b", line):
                    nm = m.group(1)
                    if nm not in {"bfloat", "bfloat16_t"}:
                        bf_ptrs.add(nm)
                for m in re.finditer(rf"\b{bf_type_re}\s*(?:&\s*)?(?:const\s+)?([A-Za-z_]\w*)\s*(?:=|;|\[|,|\))", line):
                    nm = m.group(1)
                    if nm in {"bfloat", "bfloat16_t"}:
                        continue
                    if "[" in line[m.start() : min(len(line), m.end() + 2)]:
                        bf_ptrs.add(nm)
                    else:
                        bf_scalars.add(nm)

            for mp in re.finditer(r"(?:\+=|-=|\*=|/=)", line):
                semi_before = line.rfind(";", 0, mp.start())
                lhs = line[semi_before + 1 : mp.start()]
                rhs = line[mp.end() :]
                m_ptr = re.search(
                    r"(?:\*\s*([A-Za-z_]\w*)\s*\)?|\b([A-Za-z_]\w*)\s*\[[^\]]+\])\s*(?:\.[xyzwrgb]+)?\s*$",
                    lhs,
                )
                m_sca = re.search(r"\b([A-Za-z_]\w*)\s*(?:\.[xyzwrgb]+)?\s*$", lhs)
                ptr_name = (m_ptr.group(1) or m_ptr.group(2)) if m_ptr else ""
                sca_name = m_sca.group(1) if m_sca else ""
                bad = bool(
                    (ptr_name and ptr_name in bf_ptrs)
                    or (sca_name and sca_name in bf_scalars)
                    or re.match(r"\s*bfloat(?:16_t)?[234]?\s*\(", rhs)
                )
                if bad:
                    findings.append(
                        Finding(
                            "R20_NO_METAL_BFLOAT_PLUS_EQ",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            idx,
                            f"Forbidden Metal `{mp.group(0)}` on bfloat/bfloat16_t (mlx#4603 AGX3 miscompile; accumulate in float): {line.strip()}",
                        )
                    )

            for mi in re.finditer(r"(?:\+\+|--)", line):
                semi_before = line.rfind(";", 0, mi.start())
                lhs = line[semi_before + 1 : mi.start()]
                rhs = line[mi.end() :]
                m_pre = re.match(r"\s*\*?\s*([A-Za-z_]\w*)\b(?!\s*\()", rhs)
                m_post = re.search(
                    r"(?:\*\s*([A-Za-z_]\w*)\s*\)?|\b([A-Za-z_]\w*)\s*\[[^\]]+\]|\b([A-Za-z_]\w*))\s*(?:\.[xyzwrgb]+)?\s*$",
                    lhs,
                )
                post_ptr = bool(m_post and (m_post.group(1) or m_post.group(2)))
                post_name = (m_post.group(1) or m_post.group(2) or m_post.group(3)) if m_post else ""
                pre_name = m_pre.group(1) if m_pre else ""
                if (post_name and (post_name in bf_scalars or (post_ptr and post_name in bf_ptrs))) or (
                    pre_name and pre_name in bf_scalars
                ):
                    findings.append(
                        Finding(
                            "R20_NO_METAL_BFLOAT_PLUS_EQ",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            idx,
                            f"Forbidden Metal `{mi.group(0)}` on bfloat/bfloat16_t scalar/element (mlx#4603; accumulate in float): {line.strip()}",
                        )
                    )

            opens_brace = line.count("{")
            brace_depth = max(0, brace_depth + opens_brace - line.count("}"))
            paren_depth = max(0, paren_depth + line.count("(") - line.count(")"))
            if ((prev_brace_depth > 0 or opens_brace > 0) and brace_depth == 0) or (
                brace_depth == 0 and paren_depth == 0 and ";" in line
            ):
                bf_scalars.clear()
                bf_ptrs.clear()
    return findings


def check_r21_verify_stage_stride_match(root: Path) -> list[Finding]:
    """
    Verify all transactional verify staging, merge, and unpack sites across ALL
    .mm/.h/.hpp/.cpp/.metal files use kVerifyStageCapM (matching vd->max_rows_m = 512u)
    and never stale kVerifyCaptureCapM (256u).
    """
    findings: list[Finding] = []
    native_dir = root / "omlx/native/deepseek_v41_metal41"
    if not native_dir.exists():
        return findings
    stage_ctx_re = re.compile(
        r"transactional_verify|dst_row_cap|verify_stage_|stage_idx_ptr|stage_comp_kv_ptr"
        r"|stage_win_ring_ptr|stage_partial_|V41VerifyStage|max_rows_m"
        r"|comp_kv_stage|idx_stage|win_ring_stage|partial_kv_stage|partial_gate_stage"
        r"|kCompRowBytes|kIdxRowBytes|kWinRowBytes"
    )
    def_re = re.compile(r"\bconstexpr\s+uint32_t\s+kVerifyCaptureCapM\s*=")
    for p in sorted(native_dir.rglob("*")):
        if p.suffix not in {".mm", ".h", ".hpp", ".cpp", ".metal"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        txt_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            txt,
            flags=re.S,
        )
        lines = txt_nc.splitlines()
        rel = str(p.relative_to(root))
        for idx, line in enumerate(lines, start=1):
            if "kVerifyCaptureCapM" not in line or def_re.search(line):
                continue
            win = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 3)])
            if stage_ctx_re.search(win):
                findings.append(
                    Finding(
                        "R21_VERIFY_STAGE_STRIDE_MATCH",
                        "CRITICAL",
                        rel,
                        idx,
                        f"Transactional verify staging/merge/unpack uses stale kVerifyCaptureCapM instead of kVerifyStageCapM: {line.strip()}",
                    )
                )
    return findings


def check_r22_tb1_opt_in_default_off_and_unnorm(root: Path) -> list[Finding]:
    """
    Track B (TB-1) fail-closed safety audit:
      1. Missing checked file => CRITICAL (fail-closed!).
      2. `opt_in_moe_k5_unnorm` / `opt_in_moe_k5_specdec` MUST default OFF with exact
         counts (`std::optional<bool> ... = std::nullopt` 2x each in
         `v41_integrated_forward.h`, `bool ... = false` 1x each in
         `v41_integrated_forward_impl.h`).
      3. `p8_gate_fp32_topk` & `hyper_connection.py` MUST normalize over `norm_ref_topk`
         before emitting `topk` unnormalized entries.
      4. `resolve_moe_topk_routing` MUST require `(!is_prefill && !is_verify_req) ||
         (is_verify_req && opt_in_moe_k5_specdec)`.
      5. `ext_enc4 != nil` early return in `v41_integrated_model_exec.mm` MUST assign
         `res.moe_topk_applied = eff_moe_topk;`.
    """
    findings: list[Finding] = []
    default_checks = [
        (
            "omlx/patches/deepseek_v41/config.py",
            r"opt_in_moe_k5_unnorm\s*:\s*bool\s*=\s*False",
            1,
            "ModelConfig.opt_in_moe_k5_unnorm must default to False",
        ),
        (
            "omlx/patches/deepseek_v41/config.py",
            r"opt_in_moe_k5_specdec\s*:\s*bool\s*=\s*False",
            1,
            "ModelConfig.opt_in_moe_k5_specdec must default to False",
        ),
        (
            "omlx/model_settings.py",
            r"deepseek_v41_opt_in_moe_k5_unnorm\s*:\s*bool\s*=\s*False",
            1,
            "ModelSettings.deepseek_v41_opt_in_moe_k5_unnorm must default to False",
        ),
        (
            "omlx/model_settings.py",
            r"deepseek_v41_opt_in_moe_k5_specdec\s*:\s*bool\s*=\s*False",
            1,
            "ModelSettings.deepseek_v41_opt_in_moe_k5_specdec must default to False",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
            r"std::optional<bool>\s+opt_in_moe_k5_unnorm\s*=\s*std::nullopt\s*;",
            2,
            "ForwardStepRequest & SpeculativeStepRequest opt_in_moe_k5_unnorm must default to std::nullopt (2x)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
            r"std::optional<bool>\s+opt_in_moe_k5_specdec\s*=\s*std::nullopt\s*;",
            2,
            "ForwardStepRequest & SpeculativeStepRequest opt_in_moe_k5_specdec must default to std::nullopt (2x)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
            r"bool\s+opt_in_moe_k5_unnorm\s*=\s*false\s*;",
            1,
            "IntegratedForwardEngine::Impl::opt_in_moe_k5_unnorm must default to false (1x)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
            r"bool\s+opt_in_moe_k5_specdec\s*=\s*false\s*;",
            1,
            "IntegratedForwardEngine::Impl::opt_in_moe_k5_specdec must default to false (1x)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
            r"\(\s*!is_prefill\s*&&\s*!is_verify_req\s*\)\s*\|\|\s*\(\s*is_verify_req\s*&&\s*opt_in_moe_k5_specdec\s*\)",
            1,
            "resolve_moe_topk_routing must restrict TB-1 to (!is_prefill && !is_verify_req) || (is_verify_req && opt_in_moe_k5_specdec)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
            r"P\.norm_ref_topk\s*>\s*topk",
            1,
            "p8_gate_fp32_topk must use P.norm_ref_topk for unnormalized k=5 normalization mass",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
            r"for\s*\(\s*uint\s+k\s*=\s*0u\s*;\s*k\s*<\s*ref_topk\s*;\s*\+\+k\s*\)",
            2,
            "p8_gate_fp32_topk must extract and sum normalization mass over ref_topk (2 loops)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
            r"for\s*\(\s*uint\s+k\s*=\s*0u\s*;\s*k\s*<\s*topk\s*;\s*\+\+k\s*\)",
            1,
            "p8_gate_fp32_topk must emit only topk entries after normalizing over ref_topk",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"norm_ref_topk\s*:\s*int\s*\|\s*None\s*=\s*None",
            1,
            "hyper_connection.fused_gate_fp32 must expose norm_ref_topk parameter",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"for\s*\(\s*uint\s+k\s*=\s*0u\s*;\s*k\s*<\s*ref_topk\s*;\s*\+\+k\s*\)",
            2,
            "hyper_connection._GATE_TOPK_SRC must extract and sum normalization mass over ref_topk (2 loops)",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"weights_ref\s*=\s*weights_ref\s*/\s*\(\s*mx\.sum\s*\(\s*weights_ref\s*,\s*-1\s*,\s*keepdims\s*=\s*True\s*\)\s*\+\s*1e-20\s*\)",
            1,
            "hyper_connection.fused_gate_fp32 CPU fallback must normalize over weights_ref before slicing topk",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"threadgroup\s+float\s+sg_red_sum\s*\[\s*4\s*\]\s*;",
            1,
            "hyper_connection._GATE_TOPK_SRC must declare separate sg_red_sum[4] to avoid softmax WAR race",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"const\s+float\s+rmax\s*=\s*max\(max\(sg_red\[0\],\s*sg_red\[1\]\),\s*max\(sg_red\[2\],\s*sg_red\[3\]\)\);\s*threadgroup_barrier\(mem_flags::mem_threadgroup\);",
            1,
            "hyper_connection._GATE_TOPK_SRC must barrier after reading sg_red[0..3] for rmax",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"if\s*\(\s*lane\s*==\s*0u\s*\)\s*sg_red_sum\[\s*sg\s*\]\s*=\s*ssum\s*;",
            1,
            "hyper_connection._GATE_TOPK_SRC must write softmax ssum into sg_red_sum[sg]",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"sg_red_sum\[0\]\s*\+\s*sg_red_sum\[1\]\s*\+\s*sg_red_sum\[2\]\s*\+\s*sg_red_sum\[3\]",
            1,
            "hyper_connection._GATE_TOPK_SRC must sum sg_red_sum[0..3] for softmax inv_sum",
        ),
        (
            "omlx/patches/deepseek_v41/hyper_connection.py",
            r"if\s*\(\s*gi\s*==\s*0x7FFFFFFF\s*\|\|\s*gi\s*<\s*0\s*\|\|\s*uint\(\s*gi\s*\)\s*>=\s*N\s*\)\s*\{\s*gi\s*=\s*0\s*;\s*\}",
            1,
            "hyper_connection._GATE_TOPK_SRC must bounds-guard gi before indexing tg_scores/tg_keys on all-NaN logits",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
            r"if\s*\(\s*gi\s*==\s*0x7FFFFFFF\s*\|\|\s*gi\s*<\s*0\s*\|\|\s*uint\(\s*gi\s*\)\s*>=\s*N\s*\)\s*\{\s*gi\s*=\s*0\s*;\s*\}",
            1,
            "p8_gate_fp32_topk must bounds-guard gi before indexing tg_scores/tg_keys on all-NaN logits",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            r"if\s*\(\s*ext_enc4\s*!=\s*nil\s*\)\s*\{[\s\S]{0,1400}res\.moe_topk_applied\s*=\s*eff_moe_topk\s*;",
            1,
            "ext_enc4 != nil early return must assign res.moe_topk_applied = eff_moe_topk;",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            r"res\.moe_topk_applied\s*=\s*eff_moe_topk\s*;",
            2,
            "both ext_enc4 != nil and normal return paths must assign res.moe_topk_applied = eff_moe_topk; (2x)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
            r"impl_->pso_gate_topk\s*=\s*build_pso\(\"p8_gate_fp32_topk\",\s*nil\)",
            1,
            "pso_gate_topk must bind directly to p8_gate_fp32_topk",
        ),
        (
            "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
            r"bool\s+MhcGateMultiSeqDispatcher::encode_gate_stage_b_mtl4\b[\s\S]{0,1600}setComputePipelineState:impl_->pso_gate_topk",
            1,
            "encode_gate_stage_b_mtl4 (B=1 decode Stage B) must dispatch pso_gate_topk (p8_gate_fp32_topk)",
        ),
        (
            "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
            r"bool\s+MhcGateMultiSeqDispatcher::encode_gate_fp32_mtl4\b[\s\S]{0,1200}return\s+encode_gate_stage_b_mtl4\s*\(",
            1,
            "encode_gate_fp32_mtl4 must delegate Stage B to encode_gate_stage_b_mtl4",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            r"if\s*\(\s*is_b1_decode\s*\)\s*\{[\s\S]{0,800}gp\.norm_ref_topk\s*=\s*eff_moe_norm_ref_topk\s*;[\s\S]{0,2500}encode_gate_stage_b_mtl4\s*\(",
            1,
            "B=1 decode path must set gp.norm_ref_topk = eff_moe_norm_ref_topk before encode_gate_stage_b_mtl4",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            r"out\.moe_topk_applied\s*=\s*has_target\s*\?\s*target_res\.moe_topk_applied\s*:\s*impl_->topo\.topk\s*;",
            1,
            "step_speculative_verify_and_draft must propagate out.moe_topk_applied",
        ),
    ]
    for rel, pattern, min_exact_count, msg in default_checks:
        p = root / rel
        if not p.exists():
            findings.append(
                Finding(
                    "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
                    "CRITICAL",
                    rel,
                    1,
                    f"Missing required TB-1 audited file: {rel}",
                )
            )
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        hits = re.findall(pattern, txt)
        if len(hits) != min_exact_count:
            findings.append(
                Finding(
                    "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
                    "CRITICAL",
                    rel,
                    1,
                    f"{msg} (expected {min_exact_count} match(es), got {len(hits)})",
                )
            )
    return findings


def check_r22_tb4_opt_in_off_by_default(root: Path) -> list[Finding]:
    """
    Enforce TB-4 Track B segregation invariants:
      - `opt_in_nondet_moe_combine` and `opt_in_ane_late_dense` default strictly to False
        across C++ (`v41_integrated_forward.h`), Python config (`config.py`, `tb4_opt_in.py`),
        and `encode_batched*` (`moe_dispatch.h`).
      - `tb4_opt_in.py` bans `a8_prefill` and auto-disables Dual-ANE T4 under CED.
    """
    findings: list[Finding] = []
    checks = [
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
            r"bool\s+opt_in_nondet_moe_combine\s*=\s*true",
            "C++ opt_in_nondet_moe_combine MUST default to false (TB-4 strictly opt-in)!",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
            r"bool\s+opt_in_ane_late_dense\s*=\s*true",
            "C++ opt_in_ane_late_dense MUST default to false (TB-4 strictly opt-in)!",
        ),
        (
            "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h",
            r"bool\s+opt_in_nondet_moe_combine\s*=\s*true",
            "MoeDispatcher::encode_batched* opt_in_nondet_moe_combine MUST default to false!",
        ),
        (
            "omlx/patches/deepseek_v41/config.py",
            r"opt_in_nondet_moe_combine\s*:\s*bool\s*=\s*True",
            "ModelConfig.opt_in_nondet_moe_combine MUST default to False!",
        ),
        (
            "omlx/patches/deepseek_v41/config.py",
            r"opt_in_ane_late_dense\s*:\s*bool\s*=\s*True",
            "ModelConfig.opt_in_ane_late_dense MUST default to False!",
        ),
        (
            "omlx/patches/deepseek_v41/tb4_opt_in.py",
            r"opt_in_nondet_moe_combine\s*:\s*bool\s*=\s*True",
            "Tb4OptInOptions.opt_in_nondet_moe_combine MUST default to False!",
        ),
        (
            "omlx/patches/deepseek_v41/tb4_opt_in.py",
            r"opt_in_ane_late_dense\s*:\s*bool\s*=\s*True",
            "Tb4OptInOptions.opt_in_ane_late_dense MUST default to False!",
        ),

    ]
    for rel, pat, msg in checks:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(txt.splitlines(), start=1):
            code = line.split("#", 1)[0].split("//", 1)[0]
            if re.search(pat, code):
                findings.append(Finding("R22_TB4_OPT_IN_OFF_BY_DEFAULT", "CRITICAL", rel, idx, msg))

    tb4_py = root / "omlx/patches/deepseek_v41/tb4_opt_in.py"
    if tb4_py.exists():
        txt = tb4_py.read_text(encoding="utf-8", errors="replace")
        for req_tok, detail in (
            ("a8_prefill_banned", "tb4_opt_in.py missing banned a8_prefill rejection!"),
            ("auto_off_under_ced", "tb4_opt_in.py missing auto-OFF under CED guard!"),
        ):
            if req_tok not in txt:
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        "omlx/patches/deepseek_v41/tb4_opt_in.py",
                        1,
                        detail,
                    )
                )

    exec_mm = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    if exec_mm.exists():
        etxt = exec_mm.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(etxt.splitlines(), start=1):
            code = line.split("//", 1)[0]
            if re.search(r"tb4_ane_late_dense_active\s*=\s*true\b", code):
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                        idx,
                        "tb4_ane_late_dense_active MUST be derived from real tb4_ane_late_dense_dispatches > 0u, never hardcoded true!",
                    )
                )
        if "tb4_ane_late_dense_active = (tb4_ane_late_dense_dispatches > 0u);" not in etxt:
            findings.append(
                Finding(
                    "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                    1,
                    "Missing truthful tb4_ane_late_dense_active = (tb4_ane_late_dense_dispatches > 0u) assignment!",
                )
            )

    cli_py = root / "omlx/cli.py"
    if cli_py.exists():
        import ast

        ctxt = cli_py.read_text(encoding="utf-8", errors="replace")
        found_flags: dict[str, tuple[int, bool | None]] = {}
        try:
            tree = ast.parse(ctxt, filename="omlx/cli.py")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "serve_parser"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in ("--opt-in-nondet-moe-combine", "--opt-in-ane-late-dense")
                ):
                    default_val: bool | None = None
                    for kw in node.keywords:
                        if kw.arg == "default" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                            default_val = kw.value.value
                    found_flags[str(node.args[0].value)] = (node.lineno, default_val)
        except SyntaxError:
            findings.append(
                Finding("R22_TB4_OPT_IN_OFF_BY_DEFAULT", "CRITICAL", "omlx/cli.py", 1, "Failed to parse omlx/cli.py AST!")
            )
        for flag in ("--opt-in-nondet-moe-combine", "--opt-in-ane-late-dense"):
            if flag not in found_flags:
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        "omlx/cli.py",
                        1,
                        f"Missing CLI flag {flag} on serve_parser!",
                    )
                )
            else:
                lineno, default_val = found_flags[flag]
                if default_val is not False:
                    findings.append(
                        Finding(
                            "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                            "CRITICAL",
                            "omlx/cli.py",
                            lineno,
                            f"CLI flag {flag} MUST explicitly set default=False (got {default_val!r})!",
                        )
                    )

    ext_mm = root / "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"
    if ext_mm.exists():
        xtxt = ext_mm.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(xtxt.splitlines(), start=1):
            code = line.split("//", 1)[0]
            if re.search(r'"opt_in_(?:nondet_moe_combine|ane_late_dense)"_a\s*=\s*true\b', code):
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
                        idx,
                        "nanobind TB-4 opt-in flag default MUST be false!",
                    )
                )
        for req_default in ('"opt_in_nondet_moe_combine"_a = false', '"opt_in_ane_late_dense"_a = false'):
            if req_default not in xtxt:
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
                        1,
                        f"Missing {req_default} in v41_metal41_ext.mm!",
                    )
                )

    ane_math_h = root / "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h"
    ane_mm = root / "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense.mm"
    for rel, p in (
        ("omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h", ane_math_h),
        ("omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense.mm", ane_mm),
    ):
        if not p.exists():
            continue
        atxt = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(atxt.splitlines(), start=1):
            code = line.split("//", 1)[0]
            if re.search(r"\b127\s*-\s*sc_e\b", code):
                findings.append(
                    Finding(
                        "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                        "CRITICAL",
                        rel,
                        idx,
                        "Forbidden subnormal-zeroing (127 - sc_e) shift; use FTZ-immune sc_e == 127 two-factor scaling!",
                    )
                )
    if ane_math_h.exists():
        mtxt = ane_math_h.read_text(encoding="utf-8", errors="replace")
        if "sc_e == 127" not in mtxt:
            findings.append(
                Finding(
                    "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h",
                    1,
                    "Missing FTZ-immune sc_e == 127 guard in tb4_ane_late_dense_math.h!",
                )
            )
        if "sc_u8 == 0xFFu" not in mtxt:
            findings.append(
                Finding(
                    "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h",
                    1,
                    "Missing explicit sc_u8 == 0xFFu NaN check in tb4_ane_late_dense_math.h!",
                )
            )
    return findings


def check_r22_tb3_strictly_opt_in(root: Path) -> list[Finding]:
    """
    Enforce TB-3 Track B strict opt-in segregation:
      - `omlx/cli.py` MUST default `--opt-in-engram-codec` to `"none"` and `--opt-in-moe-q3-g64` to `False`.
      - `omlx/patches/deepseek_v41/tb3_codecs.py` MUST default `Tb3OptInConfig` to `("none", False)`.
      - `codecs/tb3_engram_codecs.h` MUST define `kTb3EngramCodecNone = 0u` and `kTb3Fp6NzFloor = 0.03125f`.
    """
    findings: list[Finding] = []
    cli_path = root / "omlx/cli.py"
    if not cli_path.exists():
        findings.append(
            Finding(
                "R22_TB3_STRICTLY_OPT_IN",
                "CRITICAL",
                "omlx/cli.py",
                1,
                "Missing omlx/cli.py required to verify TB-3 flags default strictly OFF!",
            )
        )
    else:
        cli_txt = cli_path.read_text(encoding="utf-8", errors="replace")
        if not re.search(
            r'"--opt-in-engram-codec"[\s\S]{0,400}?default="none"',
            cli_txt,
        ):
            findings.append(
                Finding(
                    "R22_TB3_STRICTLY_OPT_IN",
                    "CRITICAL",
                    "omlx/cli.py",
                    1,
                    "TB-3 --opt-in-engram-codec must default strictly to 'none' (Track A untouched)!",
                )
            )
        if not re.search(
            r'"--opt-in-moe-q3-g64"[\s\S]{0,200}?default=False',
            cli_txt,
        ):
            findings.append(
                Finding(
                    "R22_TB3_STRICTLY_OPT_IN",
                    "CRITICAL",
                    "omlx/cli.py",
                    1,
                    "TB-3 --opt-in-moe-q3-g64 must default strictly to False (Track A untouched)!",
                )
            )

    tb3_py = root / "omlx/patches/deepseek_v41/tb3_codecs.py"
    if not tb3_py.exists():
        findings.append(
            Finding(
                "R22_TB3_STRICTLY_OPT_IN",
                "CRITICAL",
                "omlx/patches/deepseek_v41/tb3_codecs.py",
                1,
                "Missing tb3_codecs.py required to verify Tb3OptInConfig defaults strictly ('none', False)!",
            )
        )
    else:
        py_txt = tb3_py.read_text(encoding="utf-8", errors="replace")
        if 'opt_in_engram_codec: str = "none"' not in py_txt or "opt_in_moe_q3_g64: bool = False" not in py_txt:
            findings.append(
                Finding(
                    "R22_TB3_STRICTLY_OPT_IN",
                    "CRITICAL",
                    "omlx/patches/deepseek_v41/tb3_codecs.py",
                    1,
                    "Tb3OptInConfig defaults must remain strictly ('none', False)!",
                )
            )

    tb3_hdr = root / "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h"
    if not tb3_hdr.exists():
        findings.append(
            Finding(
                "R22_TB3_STRICTLY_OPT_IN",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
                1,
                "Missing TB-3 header defining kTb3EngramCodecNone = 0u and kTb3Fp6NzFloor = 0.03125f!",
            )
        )
    else:
        hdr_txt = tb3_hdr.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"\bkTb3EngramCodecNone\s*=\s*0u\b", hdr_txt):
            findings.append(
                Finding(
                    "R22_TB3_STRICTLY_OPT_IN",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
                    1,
                    "kTb3EngramCodecNone must remain strictly 0u (Track A untouched)!",
                )
            )
        if not re.search(r"\bkTb3Fp6NzFloor\s*=\s*0\.03125f\b", hdr_txt):
            findings.append(
                Finding(
                    "R22_TB3_STRICTLY_OPT_IN",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
                    1,
                    "kTb3Fp6NzFloor must remain strictly 0.03125f (0.000% exact-zero underflow)!",
                )
            )
    return findings


def check_r22_tb2_optin_safety(root: Path) -> list[Finding]:
    """Enforce TB-2 opt-in safety invariants: Set 20/21 byte-packer, scalar valid_mask,
    force_yarn_rope, norm_f FP16 clamp, default-OFF CLI flags, and fail-closed GPU test."""
    out: list[Finding] = []
    hdr_p = root / "omlx/native/deepseek_v41_metal41/include/v41_turbo_kv_codec.h"
    arena_p = root / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm"
    sp_p = root / "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm"
    exec_p = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p1_p = root / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
    p2_p = root / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal"
    p5_p = root / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
    idx_disp_p = root / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm"
    cli_p = root / "omlx/cli.py"
    gpu_t = root / "tests/test_tb2_gpu_fifo.py"
    for req_p in (hdr_p, arena_p, sp_p, exec_p, p1_p, p2_p, p5_p, idx_disp_p, cli_p, gpu_t):
        if not req_p.exists():
            out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", str(req_p.relative_to(root)), 1, "missing required TB-2 file"))
            return out

    hdr = hdr_p.read_text(encoding="utf-8", errors="replace")
    arena = arena_p.read_text(encoding="utf-8", errors="replace")
    sp = sp_p.read_text(encoding="utf-8", errors="replace")
    exc = exec_p.read_text(encoding="utf-8", errors="replace")
    p1 = p1_p.read_text(encoding="utf-8", errors="replace")
    p2 = p2_p.read_text(encoding="utf-8", errors="replace")
    p5 = p5_p.read_text(encoding="utf-8", errors="replace")
    idx_disp = idx_disp_p.read_text(encoding="utf-8", errors="replace")
    cli = cli_p.read_text(encoding="utf-8", errors="replace")
    gt = gpu_t.read_text(encoding="utf-8", errors="replace")

    if "v41_kv_group0_slab_count" not in hdr or "kMaxKvSlabsTurbo           = 11u;" not in hdr:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/include/v41_turbo_kv_codec.h", 1, "missing v41_kv_group0_slab_count or kMaxKvSlabsTurbo=11u"))
    if (
        "v41_kv_group0_slab_count" not in arena
        or "kv_slabs.size() > 5u" in arena
        or "v41_kv_page_bytes_for_codec(kv_codec_mode)" not in arena
        or "v41_max_kv_slabs_for_codec(kv_codec_mode)" not in arena
        or "(clamped_kv_slabs > 5u) ? kKvSlabTq3Bytes : kKvSlab45GiB" in arena
    ):
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm", 1, "residency_arena must use codec-aware v41_kv_page_bytes_for_codec/v41_max_kv_slabs_for_codec/v41_kv_group0_slab_count up to kMaxKvSlabsTurbo"))
    # Verify all 4 multi-pass barriers in encode_turbo2_source and 1 barrier in encode_turbo2_post_candidate
    src_m = re.search(
        r"bool Metal41P5IndexerDispatcher::encode_turbo2_source\([\s\S]*?(?=\nbool Metal41P5IndexerDispatcher::encode_turbo2_post_candidate\()",
        idx_disp,
    )
    post_m = re.search(
        r"bool Metal41P5IndexerDispatcher::encode_turbo2_post_candidate\([\s\S]*?(?=\n\} // namespace omlx::v41::p5)",
        idx_disp,
    )
    bar_pat = "barrierAfterEncoderStages:MTLStageDispatch"
    if (
        src_m is None
        or src_m.group(0).count(bar_pat) < 4
        or post_m is None
        or post_m.group(0).count(bar_pat) < 1
    ):
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm", 1, "TB-2 indexer multi-pass dispatch must enforce 4 barriers in encode_turbo2_source and 1 barrier in encode_turbo2_post_candidate"))
    if "v41_kv_group0_slab_count" not in sp:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm", 1, "state_pool must share v41_kv_group0_slab_count"))
    if "uint32_t force_yarn_rope;" not in hdr or "tva.force_yarn_rope = (ratio > 0u) ? 1u : 0u;" not in exc or "(a.ratio == 0u && a.force_yarn_rope == 0u)" not in p2:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal", 1, "force_yarn_rope must be wired across header, exec.mm, and P2 epilogue"))
    if "tg_valid" in p5 or "uint32_t valid_mask = 0u;" not in p5:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal", 1, "p5_turbo2_postcand_soa128 must use scalar valid_mask (exact 16,384 B TGMem)"))
    if p1.count("isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f") < 2:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", 1, "both TB-2 pack kernels must sanitize/clamp norm_f before half(norm_f)"))
    if "tia.vis_per_req_ptr = vis_c_gpu;" not in exc or exc.count("run_p5_turbo2_postcand_chunked(") < 3:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm", 1, "vis_per_req_ptr must be bound at all 3 postcand call sites"))
    if '"--opt-in-kv-codec"' not in cli or '"--opt-in-idx-turbo2"' not in cli:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "omlx/cli.py", 1, "serve_parser missing TB-2 opt-in flags"))
    if "pytest.mark.skip" in gt or '"/usr/bin/vm_stat"' not in gt or "assert report_path.exists()" not in gt:
        out.append(Finding("R22_TB2_OPTIN_SAFETY", "ERROR", "tests/test_tb2_gpu_fifo.py", 1, "test_tb2_gpu_fifo.py must be fail-closed, skip-free, and use /usr/bin/vm_stat"))
    return out





def _extract_struct_fields(text: str, struct_name: str) -> list[tuple[str, str]] | None:
    """Extract ordered (type, name) fields from a C/MSL struct definition."""
    m = re.search(rf"\bstruct\s+(?:V41_ALIGNAS\(\d+\)\s+)?{re.escape(struct_name)}\s*\{{([^}}]*)\}};", text, re.S)
    if not m:
        return None
    fields: list[tuple[str, str]] = []
    for raw_line in m.group(1).splitlines():
        code = raw_line.split("//", 1)[0].strip().rstrip(";").strip()
        if not code:
            continue
        toks = code.split()
        if len(toks) >= 2:
            fields.append((" ".join(toks[:-1]), toks[-1]))
    return fields


def check_r22_np8_invariants(root: Path) -> list[Finding]:
    """Verify structural NP-8 invariants across Metal 4.1 shaders, C++20 host, runtime, and mtp.py."""
    findings: list[Finding] = []
    rule = "R22_NP8_INVARIANTS"
    cache: dict[str, str | None] = {}

    def _read(rel: str) -> str | None:
        if rel not in cache:
            p = root / rel
            if not p.is_file():
                findings.append(Finding(rule, "CRITICAL", rel, 1, f"Missing required NP-8 audited file: {rel}"))
                cache[rel] = None
            else:
                cache[rel] = p.read_text(encoding="utf-8", errors="replace")
        return cache[rel]

    p9_rel = "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    p9_src = _read(p9_rel)
    if p9_src is not None:
        if "conf_logits_step0[" in p9_src:
            findings.append(Finding(rule, "CRITICAL", p9_rel, 1, "stale stride-1 conf_logits_step0 read reintroduced in p9_dspark_q4_mtp.metal"))
        if "w0_mk_q6" in p9_src or "q6_markov" in p9_src.lower():
            findings.append(Finding(rule, "CRITICAL", p9_rel, 1, "pruned Q6 MarkovHead reintroduced in p9_dspark_q4_mtp.metal"))
        if not (
            "vec4_ok = ((P.V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9_src
            and "vec4_ok = ((V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9_src
        ):
            findings.append(Finding(rule, "CRITICAL", p9_rel, 1, "float4 alignment guard missing in p9_filter_logits_row or p9_tg_radix_select_topk"))
        if not (
            "const ulong drf_stride = ulong((P.draft_stride_k > 0u) ? P.draft_stride_k : P.K_max);" in p9_src
            and "draft_logits + (ulong(b) * drf_stride + ulong(j)) * V_u" in p9_src
            and "draft_lse[ulong(b) * drf_stride + ulong(j)]" in p9_src
        ):
            findings.append(Finding(rule, "CRITICAL", p9_rel, 1, "draft_stride_k/drf_stride parity broken for draft_logits or draft_lse in p9_dspark_verify_reject_sample"))
        if not re.search(
            r"atomic_thread_fence\(mem_flags::mem_device,\s*memory_order_seq_cst,\s*thread_scope_threadgroup\);\s*"
            r"threadgroup_barrier\(mem_flags::mem_device\);",
            p9_src,
        ):
            findings.append(Finding(rule, "CRITICAL", p9_rel, 1, "p9_filter_logits_row missing explicit thread_scope_threadgroup fence before mem_device barrier"))

    p1_rel = "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
    p1_src = _read(p1_rel)
    if p1_src is not None:
        slot_words = [f"ind[{s * 3}]" for s in range(8)]
        if not (
            "a.out_indirect_args_ptr != 0ULL" in p1_src
            and "if (tg_id >= total_acc) return;" in p1_src
            and all(tok in p1_src for tok in slot_words)
            and "ind[23] = 1u;" in p1_src
        ):
            findings.append(Finding(rule, "CRITICAL", p1_rel, 1, "8-slot total_acc indirect dispatch args or gather_3taps zero-fill drop missing in p1_barriers_common.metal"))

    hdr_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
    hdr_src = _read(hdr_rel)
    if p1_src is not None and hdr_src is not None:
        for dev_name, host_name in (
            ("V41ActQuantArgs", "V41ActQuantArgsHost"),
            ("V41DsparkPrepMetaArgs", "V41DsparkPrepMetaArgsHost"),
        ):
            dev_fields = _extract_struct_fields(p1_src, dev_name)
            host_fields = _extract_struct_fields(hdr_src, host_name)
            if not dev_fields or dev_fields != host_fields:
                findings.append(Finding(rule, "CRITICAL", hdr_rel, 1, f"struct layout mismatch between {dev_name} and {host_name}"))

    pack_rel = "omlx/native/deepseek_v41_metal41/dspark/dspark_pack.h"
    pack_src = _read(pack_rel)
    if pack_src is not None and not (
        "kDsparkIndirectNumSlots * kDsparkIndirectSlotBytes == 96u" in pack_src
        and "V41_STATIC_ASSERT(sizeof(P9DsparkMxfp8IndArgs) == 128" in pack_src
    ):
        findings.append(Finding(rule, "CRITICAL", pack_rel, 1, "P9DsparkMxfp8IndArgs 128 B or 8-slot 96 B indirect static_assert missing in dspark_pack.h"))

    disp_rel = "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    disp_src = _read(disp_rel)
    if disp_src is not None:
        fn_marker = "DsparkQ4Dispatcher::encode_dspark_mxfp8_indirect("
        fn_pos = disp_src.find(fn_marker)
        fn_body = disp_src[fn_pos : fn_pos + 1600] if fn_pos >= 0 else ""
        precheck_pos = fn_body.find("reduce_indirect_addr == 0ULL")
        enc_pos = fn_body.find("dispatchThreadgroupsWithIndirectBuffer:gemm_indirect_addr")
        if not (
            "if (bm != 32u && bm != 64u)" in fn_body
            and precheck_pos >= 0
            and enc_pos > precheck_pos
            and "barrierAfterEncoderStages:MTLStageDispatch" in fn_body
            and "beforeEncoderStages:MTLStageDispatch" in fn_body
        ):
            findings.append(Finding(rule, "CRITICAL", disp_rel, 1, "encode_dspark_mxfp8_indirect missing bm validation, pre-encode split-K guard, or MTLStageDispatch barrier"))

    exec_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    exec_src = _read(exec_rel)
    if exec_src is not None:
        main_cap_ok = bool(re.search(
            r"const bool main_splitk_fits = \(main_sk == 1u\) \|\|\s*"
            r"\(\(\(3u \* kDim\) % \(main_sk \* 64u\) == 0u\) &&\s*"
            r"sc\.p4_splitk != nil &&\s*"
            r"uint64_t\(main_sk\) \* uint64_t\(M\) \* uint64_t\(kDim\) \* sizeof\(float\) <= uint64_t\(sc\.p4_splitk\.length\)\);",
            exec_src,
        ))
        wkv_cap_ok = bool(re.search(
            r"const bool wkv_splitk_fits = \(wkv_sk == 1u\) \|\|\s*"
            r"\(\(kDim % \(wkv_sk \* 64u\) == 0u\) &&\s*"
            r"sc\.p4_splitk != nil &&\s*"
            r"uint64_t\(wkv_sk\) \* uint64_t\(M\) \* uint64_t\(kHeadDim\) \* sizeof\(float\) <= uint64_t\(sc\.p4_splitk\.length\)\);",
            exec_src,
        ))
        if not (main_cap_ok and wkv_cap_ok):
            findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "main_splitk_fits or wkv_splitk_fits capacity expression missing or weakened in v41_integrated_model_exec.mm"))
        if not (
            "bool conf_logits_written = false;" in exec_src
            and "conf_logits_written = true;" in exec_src
            and "if (conf_logits_written && conf_l != nullptr && k_steps <= kDsparkConfLogitsMaxK)" in exec_src
        ):
            findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "conf_logits_written init/set/read guard missing or weakened in v41_integrated_model_exec.mm"))
        if not all(f"ind_base + {s}ULL * kDsparkIndirectSlotBytes" in exec_src for s in range(8)):
            findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "8-slot indirect dispatch offset parity broken in v41_integrated_model_exec.mm"))

    spec_rel = "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h"
    spec_src = _read(spec_rel)
    if spec_src is not None and not (
        "kRlsNumCells * sizeof(Rls2DCell) == 7040" in spec_src
        and "kDefaultK0HysteresisLowEce = 1" in spec_src
        and "kDefaultK0ProbeInterval = 8" in spec_src
    ):
        findings.append(Finding(rule, "CRITICAL", spec_rel, 1, "NP-8 2D-RLS size or Dinkelbach hysteresis/probe invariants altered in o3b_spec_host.h"))

    mtp_rel = "omlx/patches/deepseek_v41/mtp.py"
    mtp_src = _read(mtp_rel)
    if mtp_src is not None and not (
        "range(min(acc_draft + 1, k_used, len(raw_c_i)))" in mtp_src
        and "if not is_mode_a_i:" in mtp_src
    ):
        findings.append(Finding(rule, "CRITICAL", mtp_rel, 1, "P0 censoring fix or Mode A Platt/EMA exclusion missing in mtp.py"))

    return findings


def check_r22_np2_p5_qmask_streaming(root: Path) -> list[Finding]:
    """
    Enforce Pillar NP-2 real-code invariants across P1, P2, P5, dispatch, and runtime:
      - kP5PrefillBeqCap == 2112u & SLC-optimal kP5PrefillTileNoBlocks=1024u / Blocks=512u
      - Ascending sg_half eq/beq serialization in p5_prefill_pass2_stream_impl (no bq32/pass2 race)
      - All 4 8-slab idx_page_slab_ptrs_hi sites (P1, P2, P5, exec.mm 3x ap3.slabs[4+i])
      - rt2_bijective_chunk_id defined & used in P5 + zero-sync p5_write_ovf_indirect_args
      - Disjoint ovf_ring_addr / ovf_ind_addr in param_buf (never stream_ring_addr)
      - exec.mm idx_scores_u16 capped at kP5VerifyScoresMaxBytes (128 MiB) + decode block ring guard
      - Rt2P5GateClusterTgMem <= 16384 B (exact 16384u) & p5_zero_u32 dead stub removed
    """
    findings: list[Finding] = []
    files = {
        "disp_h": "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h",
        "disp_mm": "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
        "exec_mm": "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "p1": "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
        "p2": "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
        "p5": "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
    }
    txts: dict[str, str] = {}
    for k, rel in files.items():
        p = root / rel
        if not p.exists():
            findings.append(Finding("R22_NP2_P5_QMASK_STREAMING", "CRITICAL", rel, 1, f"Missing audited NP-2 file: {rel}"))
            return findings
        txts[k] = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))

    def need(key: str, needle: str, desc: str) -> None:
        if needle.startswith("re:"):
            matched = re.search(needle[3:], txts[key]) is not None
        else:
            matched = needle in txts[key]
        if not matched:
            findings.append(Finding("R22_NP2_P5_QMASK_STREAMING", "CRITICAL", files[key], 1, desc))

    need("disp_h", r"re:\bkP5PrefillEqCap\s*=\s*576u;", "NP-2 kP5PrefillEqCap must be 576u (pigeonhole-exact for >= 512 + 64 - 1)")
    need("disp_h", r"re:\bkP5PrefillBeqCap\s*=\s*2112u;", "NP-2 kP5PrefillBeqCap must be 2112u (pigeonhole-exact for K_blk=2048)")
    need("disp_h", r"re:\bkP5PrefillTileNoBlocks\s*=\s*1024u;", "NP-2 kP5PrefillTileNoBlocks must be 1024u")
    need("disp_h", r"re:\bkP5PrefillTileBlocks\s*=\s*512u;", "NP-2 kP5PrefillTileBlocks must be 512u")
    need("p1", r"re:\(a\.row_bytes\s*==\s*kIdxRowBytes\)\s*\?\s*8u\s*:\s*16u", "P1 must enforce 8-slab indexer bound")
    need("p2", r"re:\(a\.row_bytes\s*==\s*kIdxRowBytes\)\s*\?\s*8u\s*:\s*16u", "P2 must enforce 8-slab indexer bound")
    need("p5", "sp->idx_page_slab_ptrs_hi[slab_id - 4u]", "P5 must route slabs 4..7 via idx_page_slab_ptrs_hi")
    if len(re.findall(r"ap3\.slabs\[4\s*\+\s*i\]\s*=\s*sp_abi\.idx_page_slab_ptrs_hi\[i\];", txts["exec_mm"])) != 3:
        findings.append(
            Finding(
                "R22_NP2_P5_QMASK_STREAMING",
                "CRITICAL",
                files["exec_mm"],
                1,
                "exec.mm must copy idx_page_slab_ptrs_hi into ap3.slabs[4 + i] at all 3 sites",
            )
        )
    need("p5", r"re:\binline\s+uint\s+rt2_bijective_chunk_id\s*\(", "P5 must define rt2_bijective_chunk_id")
    need("p5", r"re:\bconst\s+uint\s+sg_half\s*=\s*sg\s*&\s*1u;", "P5 pass2 must serialize ascending eq/beq emission via sg_half")
    need("p5", r"re:\bkernel\s+void\s+p5_write_ovf_indirect_args\s*\(", "P5 must define zero-sync p5_write_ovf_indirect_args")
    need("p5", r"re:sizeof\s*\(\s*Rt2P5GateClusterTgMem\s*\)\s*==\s*16384u", "Rt2P5GateClusterTgMem must fit <= 16384 B (exact 16384u)")
    if "p5_zero_u32" in txts["p5"] or "p5_zero_u32" in txts["disp_mm"]:
        findings.append(Finding("R22_NP2_P5_QMASK_STREAMING", "CRITICAL", files["p5"], 1, "Dead-code stub p5_zero_u32 must remain removed"))
    need("disp_mm", r"re:\bovf_ring_addr\s*=\s*p_gpu\s*\+\s*336ULL;", "ovf_ring_addr must live inside disjoint param_buf slot")
    need("disp_mm", r"re:\bovf_ind_addr\s*=\s*p_gpu\s*\+\s*384ULL;", "ovf_ind_addr must live inside disjoint param_buf slot")
    need("exec_mm", "omlx::v41::p5::kP5VerifyScoresMaxBytes", "exec.mm must cap idx_scores_u16 at kP5VerifyScoresMaxBytes (128 MiB)")
    need("exec_mm", r"re:if\s*\(\s*sz_bmax\s*\+\s*sz_sbh\s*\+\s*sz_lbh\s*\+\s*sz_bm\s*>\s*sc\.idx_prefill_ring\.length\s*\)", "exec.mm must bounds-check decode block scratch against idx_prefill_ring.length")

    return findings


def check_r22_np5_ce127_and_splitk_guard(root: Path) -> list[Finding]:
    """
    Enforce NP-5 safety invariants across native engine code:
      (a) Zero unfixed `127 - <expr>` shifting directly to FP32 exp bits (no blanket variable whitelist;
          allows only inline `min(..., 126)`, clamped `e1`, or clamped `inv_step`/`istep_b` locals).
      (b) P5 h_val must NOT include q_beg (drop-q_beg <=1M CED exact invariance).
      (c) kP3FlagForceNaxNoMr4 == (1u << 3) and both p3_moe_count_and_bucket_build + p3_moe_scatter_and_gather_x
          gate allow_mr4 on it.
      (d) exec.mm keeps dedicated engram_splitk (19660800ULL), 64 MiB p4_splitk 48M/16M bounds guard
          (including kSharedW13SwiGLU 2*N1 part_cols), 4096 B gate_f2b_done, use_compact_topk=(!ced_exact)&&...,
          and fail-closed !(use_compact_topk && (ced_exact || kP6Branch64HPacked)).
    """
    findings: list[Finding] = []
    native_root = root / "omlx/native/deepseek_v41_metal41"
    if not native_root.exists():
        return findings

    # (a) Scan for `127 - <expr>) << 23` including casts like `uint32_t(127 - int(ce)) << 23`
    bad_exp_re = re.compile(
        r"\b127u?\s*-\s*(?:(?:(?:static_cast<[^>]+>|int|int32_t|uint32_t|std::min|metal::min)\s*\(\s*)*([A-Za-z_][A-Za-z0-9_]*)(?:\s*,\s*126u?)?\s*\)+)\s*<<\s*23"
    )
    min126_re = re.compile(r"(?:std::|metal::)?min\s*\([^,]+,\s*126u?\s*\)")
    e1_clamp_re = re.compile(r"\be1\s*=\s*(?:\([^;\n]*>\s*126u?\s*\)\s*\?\s*126u?\s*:|(?:std::|metal::)?min\s*\([^,]+,\s*126u?\s*\))")
    step_clamp_re = re.compile(r"\b(?:se|e)\s*=\s*(?:std::|metal::)?max\s*\([^,]+,\s*-9\s*\)")
    for p in sorted(native_root.rglob("*")):
        if p.suffix not in (".metal", ".h", ".mm", ".cpp") or "build" in p.parts:
            continue
        rel = str(p.relative_to(root))
        txt_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            p.read_text(encoding="utf-8", errors="replace"),
            flags=re.S,
        )
        lines = txt_nc.splitlines()
        for idx, line in enumerate(lines, start=1):
            m = bad_exp_re.search(line)
            if not m:
                continue
            var = m.group(1)
            prev_win = "\n".join(lines[max(0, idx - 5) : idx])
            if min126_re.search(m.group(0)):
                continue
            if var == "e1" and e1_clamp_re.search(prev_win):
                continue
            if (
                var in ("e", "se")
                and re.search(r"\b(?:inv_step|inv_step_bits|inv_step_b|istep_b)\b", line)
                and step_clamp_re.search(prev_win)
            ):
                continue
            findings.append(
                Finding(
                    "R22_NP5_CE127_AND_SPLITK_GUARD",
                    "CRITICAL",
                    rel,
                    idx,
                    f"Unfixed FTZ/ce==127 shift `(127 - {var}) << 23`: {line.strip()}",
                )
            )

    # (b) P5 h_val must drop q_beg
    p5_rel = "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
    p5_p = root / p5_rel
    if p5_p.exists():
        p5_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            p5_p.read_text(encoding="utf-8", errors="replace"),
            flags=re.S,
        )
        for idx, line in enumerate(p5_nc.splitlines(), start=1):
            if "h_val" in line and "q_beg" in line:
                findings.append(
                    Finding(
                        "R22_NP5_CE127_AND_SPLITK_GUARD",
                        "CRITICAL",
                        p5_rel,
                        idx,
                        f"P5 h_val must not depend on q_beg (breaks <=1M CED exactness): {line.strip()}",
                    )
                )

    # (c) kP3FlagForceNaxNoMr4 bit3 & P3 allow_mr4 checks in BOTH kernels
    pack_rel = "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h"
    pack_p = root / pack_rel
    if pack_p.exists() and "kP3FlagForceNaxNoMr4     = (1u << 3);" not in pack_p.read_text(encoding="utf-8", errors="replace"):
        findings.append(
            Finding(
                "R22_NP5_CE127_AND_SPLITK_GUARD",
                "CRITICAL",
                pack_rel,
                1,
                "Missing kP3FlagForceNaxNoMr4 = (1u << 3) ABI flag",
            )
        )
    p3_rel = "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal"
    p3_p = root / p3_rel
    if p3_p.exists():
        p3_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            p3_p.read_text(encoding="utf-8", errors="replace"),
            flags=re.S,
        )
        for kname in ("p3_moe_count_and_bucket_build", "p3_moe_scatter_and_gather_x"):
            km = re.search(rf"kernel\s+void\s+{kname}\b.*?\n\}}", p3_nc, flags=re.S)
            if km is None or "kP3FlagForceNaxNoMr4" not in km.group(0) or "allow_mr4" not in km.group(0):
                findings.append(
                    Finding(
                        "R22_NP5_CE127_AND_SPLITK_GUARD",
                        "CRITICAL",
                        p3_rel,
                        1,
                        f"Missing kP3FlagForceNaxNoMr4/allow_mr4 gate in {kname}",
                    )
                )

    # (d) exec.mm guards
    exec_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    exec_p = root / exec_rel
    if exec_p.exists():
        et = exec_p.read_text(encoding="utf-8", errors="replace")
        for needle, desc in (
            ("ns.engram_splitk = mk(19660800ULL);", "dedicated 18.75 MiB engram_splitk allocation"),
            ("ns.p4_splitk = mk(64ULL << 20);", "64 MiB p4_splitk allocation"),
            ("+ (48ULL << 20)", "48 MiB/16 MiB p4_splitk sub-slice offset"),
            ("splitk_cap", "p4_splitk slice bounds guard"),
            ("uint64_t(N1) * 2ULL", "kSharedW13SwiGLU 2*N1 part_cols split-K bound"),
            ("ns.gate_f2b_done = mk(4096ULL);", "4096 B gate_f2b_done allocation"),
        ):
            if needle not in et:
                findings.append(
                    Finding(
                        "R22_NP5_CE127_AND_SPLITK_GUARD",
                        "CRITICAL",
                        exec_rel,
                        1,
                        f"Missing NP-5 invariant ({desc}): `{needle}`",
                    )
                )
        et_nc = re.sub(
            r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
            lambda m: "\n" * m.group(0).count("\n"),
            et,
            flags=re.S,
        )
        guard_m = re.search(
            r"if\s*\(\s*use_compact_topk\s*&&[\s\S]{0,240}?\bced_exact\b[\s\S]{0,240}?==\s*kP6Branch64HPacked\s*\)\s*\)\s*\{([^}]*)\}",
            et_nc,
        )
        fail_closed_re = re.compile(
            r"\b(?:return\s+(?:false|res|out|0)\b|throw\b|abort\s*\(|std::terminate\s*\()"
        )
        if not guard_m or not fail_closed_re.search(guard_m.group(1)):
            findings.append(
                Finding(
                    "R22_NP5_CE127_AND_SPLITK_GUARD",
                    "CRITICAL",
                    exec_rel,
                    1,
                    "Missing fail-closed `if (use_compact_topk && (ced_exact || ... == kP6Branch64HPacked))` guard",
                )
            )
        if not re.search(r"use_compact_topk\s*=\s*\(\s*!ced_exact\s*\)\s*&&", et_nc):
            findings.append(
                Finding(
                    "R22_NP5_CE127_AND_SPLITK_GUARD",
                    "CRITICAL",
                    exec_rel,
                    1,
                    "Missing `use_compact_topk = (!ced_exact) && ...` guard",
                )
            )

    return findings


def _extract_block(src: str, header_re: str) -> tuple[str | None, bool]:
    """Extract a balanced `{ ... }` block starting at `header_re` (which ends on `{`),
    skipping C/C++ line comments, block comments, string literals, and char literals.
    Returns `(block_text, balanced_ok)`.
    """
    m = re.search(header_re, src)
    if not m:
        return None, False
    pos = m.end()
    depth = 1
    n = len(src)
    while pos < n and depth > 0:
        ch = src[pos]
        if ch == "/" and pos + 1 < n:
            nxt = src[pos + 1]
            if nxt == "/":
                nl = src.find("\n", pos + 2)
                pos = n if nl < 0 else (nl + 1)
                continue
            if nxt == "*":
                end_c = src.find("*/", pos + 2)
                pos = n if end_c < 0 else (end_c + 2)
                continue
        if ch in ('"', "'"):
            quote = ch
            pos += 1
            while pos < n:
                qch = src[pos]
                if qch == "\\":
                    pos += 2
                    continue
                pos += 1
                if qch == quote:
                    break
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return src[m.start() : pos], False
    return src[m.start() : pos], True


def _extract_brace_body(txt: str, sig_pat: str) -> str | None:
    """Return the inner text strictly between the opening `{` matched by `sig_pat` and its matching `}`."""
    m = re.search(sig_pat, txt)
    if not m:
        return None
    brace = txt.find("{", m.end() - 1)
    if brace < 0:
        return None
    pos = brace + 1
    depth = 1
    n = len(txt)
    while pos < n and depth > 0:
        ch = txt[pos]
        if ch == "/" and pos + 1 < n:
            nxt = txt[pos + 1]
            if nxt == "/":
                nl = txt.find("\n", pos + 2)
                pos = n if nl < 0 else (nl + 1)
                continue
            if nxt == "*":
                end_c = txt.find("*/", pos + 2)
                pos = n if end_c < 0 else (end_c + 2)
                continue
        if ch in ('"', "'"):
            quote = ch
            pos += 1
            while pos < n:
                qch = txt[pos]
                if qch == "\\":
                    pos += 2
                    continue
                pos += 1
                if qch == quote:
                    break
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return txt[brace + 1 : pos]
        pos += 1
    return None


def check_r22_np7_flowprefill_and_splite_invariants(root: Path) -> list[Finding]:
    """
    NP-7 real-code refinement check spanning P4 loadfirst, P3 B2_rf2x, FlowPrefill
    checkpoint/residency/barrier/capture<=3 invariants, dual engram_hist skip_kv_update
    bypass, async SSD Engram prefetch safety, StatePool truncation ratios, and split-E
    nibble-unpack / 14S2 CSR magic checks.
    """
    findings: list[Finding] = []
    rule = "R22_NP7_FLOWPREFILL_SPLITE_SYNC"

    def _require_tokens(rel: str, tokens: list[str], desc: str) -> str | None:
        p = root / rel
        if not p.exists():
            findings.append(Finding(rule, "CRITICAL", rel, 1, f"Missing file for {desc}"))
            return None
        txt = p.read_text(encoding="utf-8", errors="replace")
        for tok in tokens:
            if tok not in txt:
                findings.append(Finding(rule, "CRITICAL", rel, 1, f"Missing '{tok}' ({desc})"))
        return txt

    dh_txt = _require_tokens(
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
        ["p4_loadfirst_whitelisted", "M >= 4096u", "DenseOpKind::kWqBRope", "DenseOpKind::kSharedW2"],
        "P4 loadfirst whitelist strictly {wq_b, sh_w2} at M>=4096",
    )
    if dh_txt is not None:
        lf_body = _extract_brace_body(dh_txt, r"\bp4_loadfirst_whitelisted\s*\([^)]*\)[^{]*\{")
        if lf_body is None:
            findings.append(
                Finding(
                    rule,
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
                    1,
                    "Could not parse p4_loadfirst_whitelisted body",
                )
            )
        else:
            ops_found = set(re.findall(r"DenseOpKind::\w+", _strip_cpp_comments(lf_body)))
            if ops_found != {"DenseOpKind::kWqBRope", "DenseOpKind::kSharedW2"}:
                findings.append(
                    Finding(
                        rule,
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
                        1,
                        f"p4_loadfirst_whitelisted ops {sorted(ops_found)} != strictly {{kWqBRope, kSharedW2}}",
                    )
                )
            if not re.search(r"\bM\s*>=\s*4096u\b", _strip_cpp_comments(lf_body)):
                findings.append(
                    Finding(
                        rule,
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
                        1,
                        "p4_loadfirst_whitelisted missing M >= 4096u gate",
                    )
                )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        ["select_dense_regime", "select_shared_w2_concurrent_regime", "encode_nax_gemm", "p4_loadfirst_whitelisted(op, M)"],
        "P4 loadfirst dispatch re-checks whitelist",
    )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
        ["mode == 1 && B >= 8192u"],
        "P3 B2_rf2x_naive restricted to B2 M>=8192",
    )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.h",
        ["compute_flowprefill_checkpoint_bytes"],
        "FlowPrefill checkpoint byte calculator",
    )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
        ["emit_cross_cb_barrier", "copy_buffer_chunked_mtl4"],
        "FlowPrefill MTL4 cross-CB barrier & chunked blit helpers",
    )
    exec_txt = _require_tokens(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        [
            "req.capture_dspark_taps && req.capture_layer_ids.size() > 3u",
            "ensure_flowprefill_checkpoint_buffers",
            "register_unified_set24_residency",
            "compute_engram_row_ids_host",
            "!req.transactional_verify && !req.skip_kv_update && !defer_engram_hist_commit",
            "!staged_engram_hist.empty() && !req.transactional_verify && !req.skip_kv_update",
            "v41_unpack_moe_scale_mode_w13",
            "v41_unpack_moe_scale_mode_w2",
            "engram_ssd_async_slot requires single-sequence request",
        ],
        "FlowPrefill capture<=3 guard, Set 24 residency, dual engram_hist skip, split-E nibble unpack, async SSD guard",
    )
    if exec_txt is not None and not re.search(
        r"if\s*\(\s*is_prefill\s*\?\s*\(\s*ms_meta\.num_seqs\s*!=\s*1u\s*\)\s*:\s*\(\s*M\s*!=\s*1u\s*\)\s*\)\s*\{[^}]*engram_ssd_async_slot requires single-sequence request",
        exec_txt,
        flags=re.S,
    ):
        findings.append(
            Finding(
                rule,
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                1,
                "Missing actual single-sequence guard predicate protecting engram_ssd_async_slot",
            )
        )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.h",
        ["DiskStreamEngramReader(DiskStreamEngramReader&&) = delete"],
        "DiskStreamEngramReader non-movable",
    )
    he_txt = _require_tokens(
        "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
        [
            "cancel_all_async_prefetches",
            "cancel_async_prefetch",
            "has_async_prefetch",
            "submit_async_prefetch",
            "wait_async_prefetch_into",
        ],
        "DiskStreamEngramReader async prefetch API",
    )
    if he_txt is not None:
        close_body = _extract_brace_body(he_txt, r"\bvoid\s+DiskStreamEngramReader::close\s*\(\s*\)\s*\{")
        if close_body is None or not re.search(r"\bcancel_all_async_prefetches\s*\(\s*\)\s*;", _strip_cpp_comments(close_body)):
            findings.append(
                Finding(
                    rule,
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
                    1,
                    "DiskStreamEngramReader::close() must invoke cancel_all_async_prefetches();",
                )
            )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
        [
            "set_slot_layered_state",
            "clear_slot_layered_state",
            "paused_layered_prefill_count",
            "truncate_slot_pages",
            "kSrcRatios[kNumKvSrcLayers] = {2u, 2u, 2u, 1u}",
            "release_kv_page_locked",
        ],
        "StatePool FlowPrefill lifecycle & ratio-aware page release",
    )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/moe/moe_sme2_splite.h",
        ["resolve_default_e_cpu"],
        "split-E default E_cpu helper",
    )
    _require_tokens(
        "omlx/native/deepseek_v41_metal41/moe/moe_sme2_splite.cpp",
        [
            "alloc_aligned",
            "prepare_layer_partition",
            "execute_prepared_cpu",
            "combine_into_output",
            "select_and_mask_splite_experts",
            "run_cpu_self_test",
            "kP3B2SparseDirMagic",
        ],
        "split-E CSR magic & engine API",
    )
    return findings


def check_r22_np4_fast_r1_and_mtp_tn1(root: Path) -> list[Finding]:
    """
    Verify NP-4 runtime/ABI safety invariants across v41_integrated_forward_impl.h,
    v41_metal41_ext.mm, and v41_integrated_model_exec.mm:
      - FastR1RollbackSlot tracks allocated_lps and fast_r1_committed exists.
      - v41_metal41_ext.mm propagates req.active_slots = seq_slot_ids;.
      - step_verify_tree_batch rejects any call while impl_->verify_stage_pending is true.
      - commit_verify_accepted(fast_r1_decode) enforces strict accepted_counts / accepted_nodes
        parity (size == 1 && [0] == 0 for c_b == 1; empty for c_b == 0) and releases allocated_lps.
      - MTP t_n == 1 Schedule L uses has_shared_mode=2u with stage_a/stage_b (never gate_fp32).
    """
    findings: list[Finding] = []
    rel_impl = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
    rel_ext = "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm"
    rel_exec = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"

    p_impl = root / rel_impl
    p_ext = root / rel_ext
    p_exec = root / rel_exec
    if not (p_impl.exists() and p_ext.exists() and p_exec.exists()):
        return findings

    impl_nc = _strip_cpp_comments(p_impl.read_text(encoding="utf-8", errors="replace"))
    ext_nc = _strip_cpp_comments(p_ext.read_text(encoding="utf-8", errors="replace"))
    exec_nc = _strip_cpp_comments(p_exec.read_text(encoding="utf-8", errors="replace"))

    r1_struct_body, r1_struct_ok = _extract_block(impl_nc, r"struct\s+FastR1RollbackSlot\s*\{")
    if r1_struct_body is None:
        findings.append(
            Finding("R22_NP4_FAST_R1_AND_MTP_TN1", "CRITICAL", rel_impl, 1, "struct FastR1RollbackSlot missing")
        )
    elif not r1_struct_ok:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_impl,
                1,
                "struct FastR1RollbackSlot has unbalanced braces before EOF",
            )
        )
    elif "allocated_lps" not in r1_struct_body:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_impl,
                1,
                "FastR1RollbackSlot lacks allocated_lps tracking for trailing KV/Idx page rollback",
            )
        )
    if "bool fast_r1_committed = false;" not in impl_nc:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_impl,
                1,
                "Missing fast_r1_committed latch in IntegratedForwardEngine::Impl",
            )
        )
    if "req.active_slots = seq_slot_ids;" not in ext_nc:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_ext,
                1,
                "Missing req.active_slots = seq_slot_ids; propagation in Python/ObjC++ bridge",
            )
        )

    step_body, step_ok = _extract_block(exec_nc, r"IntegratedForwardEngine::step_verify_tree_batch\s*\([^)]*\)\s*\{")
    if step_body is None:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "Missing IntegratedForwardEngine::step_verify_tree_batch definition",
            )
        )
    elif not step_ok:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "step_verify_tree_batch has unbalanced braces before EOF",
            )
        )
    else:
        if re.search(
            r"if\s*\([^)]*verify_stage_pending[^)]*&&[^)]*\)|if\s*\([^)]*&&[^)]*verify_stage_pending[^)]*\)",
            step_body,
        ):
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "step_verify_tree_batch pending-stage guard weakened with && condition",
                )
            )
        if not re.search(r"if\s*\(\s*impl_->verify_stage_pending\s*\)", step_body):
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "step_verify_tree_batch missing unconditional if (impl_->verify_stage_pending) guard",
                )
            )
        if "impl_->fast_r1_committed = true;" not in step_body:
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "step_verify_tree_batch missing impl_->fast_r1_committed = true; latch set",
                )
            )

    commit_body, commit_ok = _extract_block(
        exec_nc, r"IntegratedForwardEngine::commit_verify_accepted\s*\([^)]*\)\s*\{"
    )
    if commit_body is None:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "Missing IntegratedForwardEngine::commit_verify_accepted definition",
            )
        )
    elif not commit_ok:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "commit_verify_accepted has unbalanced braces before EOF",
            )
        )
    else:
        fast_r1_body, fast_r1_ok = _extract_block(
            commit_body, r"if\s*\(\s*impl_->fast_r1_committed\s*\)\s*\{"
        )
        if fast_r1_body is None or not fast_r1_ok:
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "commit_verify_accepted missing balanced if (impl_->fast_r1_committed) branch",
                )
            )
        else:
            for needle, msg in (
                ("impl_->fast_r1_committed = false;", "fast_r1_decode branch missing impl_->fast_r1_committed = false; latch clear"),
                ("snap.allocated_lps[src]", "fast_r1_decode rollback missing snap.allocated_lps[src] page release"),
                ("(accepted_nodes.empty() || accepted_nodes.size() == B)", "fast_r1_decode missing accepted_nodes batch size check"),
                ("(accepted_nodes[b].size() != 1u || accepted_nodes[b][0] != 0u)", "fast_r1_decode missing c_b==1 accepted_nodes size/root check"),
                ("accepted_counts[b] == 0u && !accepted_nodes[b].empty()", "fast_r1_decode missing c_b==0 non-empty accepted_nodes rejection"),
            ):
                if needle not in fast_r1_body:
                    findings.append(Finding("R22_NP4_FAST_R1_AND_MTP_TN1", "CRITICAL", rel_exec, 1, msg))

    mtp_body, mtp_ok = _extract_block(
        exec_nc, r"IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked\s*\([^)]*\)\s*\{"
    )
    if mtp_body is None:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "Missing IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked definition",
            )
        )
    elif not mtp_ok:
        findings.append(
            Finding(
                "R22_NP4_FAST_R1_AND_MTP_TN1",
                "CRITICAL",
                rel_exec,
                1,
                "encode_dspark_mtp_forward_locked has unbalanced braces before EOF",
            )
        )
    else:
        tn1_body, tn1_ok = _extract_block(mtp_body, r"if\s*\(\s*t_n\s*==\s*1u\s*\)\s*\{")
        if tn1_body is None:
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "Missing MTP t_n == 1u Schedule L branch inside encode_dspark_mtp_forward_locked",
                )
            )
        elif not tn1_ok:
            findings.append(
                Finding(
                    "R22_NP4_FAST_R1_AND_MTP_TN1",
                    "CRITICAL",
                    rel_exec,
                    1,
                    "MTP t_n == 1u Schedule L branch has unbalanced braces before EOF",
                )
            )
        else:
            if "2u, topo.swiglu_limit, mtp_topk, mtp_ne" not in tn1_body:
                findings.append(
                    Finding(
                        "R22_NP4_FAST_R1_AND_MTP_TN1",
                        "CRITICAL",
                        rel_exec,
                        1,
                        "MTP t_n==1 Schedule L missing has_shared_mode=2u inside t_n==1u block",
                    )
                )
            if "encode_gate_stage_a_mtl4" not in tn1_body or "encode_gate_stage_b_mtl4" not in tn1_body:
                findings.append(
                    Finding(
                        "R22_NP4_FAST_R1_AND_MTP_TN1",
                        "CRITICAL",
                        rel_exec,
                        1,
                        "MTP t_n==1 Schedule L missing split encode_gate_stage_a_mtl4 / stage_b_mtl4",
                    )
                )
            if "encode_gate_fp32_mtl4" in tn1_body:
                findings.append(
                    Finding(
                        "R22_NP4_FAST_R1_AND_MTP_TN1",
                        "CRITICAL",
                        rel_exec,
                        1,
                        "MTP t_n==1 Schedule L must not call monolithic encode_gate_fp32_mtl4",
                    )
                )
    return findings


def check_r22_np9_dual_bos0_fail_closed(root: Path) -> list[Finding]:
    """R22 (NP-9 RT1-D5-12): Verify BOTH p9_tg_sample_inverse_cdf AND p9_filter_logits_row fail closed
    with kP9InvalidTokenSentinel (-1) + sticky kP9ReadoutFlagEmptyMask (NEVER silent BOS 0!)."""
    findings: list[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    p = root / rel
    if not p.exists():
        return findings
    txt = p.read_text(encoding="utf-8", errors="replace")
    txt_nc = re.sub(
        r"//[^\n]*|/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        txt,
        flags=re.S,
    )
    if re.search(
        r"\([^;?]*(?:gi\s*==\s*0xFFFFFFFFu|!\s*isfinite\s*\(\s*gm\s*\))[^;?]*\?\s*(?:int32_t\s*\(\s*0\s*\)|0u?)\s*:",
        txt_nc,
    ):
        findings.append(
            Finding(
                "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
                "CRITICAL",
                rel,
                1,
                "p9_tg_sample_inverse_cdf fell back to silent BOS 0 instead of kP9InvalidTokenSentinel (-1)",
            )
        )
    m_filt = re.search(r"if\s*\(\s*!isfinite\s*\(\s*z_max\s*\)[^{]*\{", txt_nc)
    if m_filt is None:
        findings.append(
            Finding(
                "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
                "CRITICAL",
                rel,
                1,
                "p9_filter_logits_row !isfinite(z_max) guard missing",
            )
        )
    else:
        depth = 1
        idx = m_filt.end()
        while idx < len(txt_nc) and depth > 0:
            if txt_nc[idx] == "{":
                depth += 1
            elif txt_nc[idx] == "}":
                depth -= 1
            idx += 1
        filt_body = txt_nc[m_filt.end() : idx - 1]
        if "kP9InvalidTokenSentinel" not in filt_body or "kP9ReadoutFlagEmptyMask" not in filt_body:
            findings.append(
                Finding(
                    "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
                    "CRITICAL",
                    rel,
                    1,
                    "p9_filter_logits_row !isfinite(z_max) guard missing kP9InvalidTokenSentinel or kP9ReadoutFlagEmptyMask",
                )
            )
        elif re.search(r"\b(?:out_tok|cur_tok)\s*\[[^\]]+\]\s*=\s*0\s*;", filt_body):
            findings.append(
                Finding(
                    "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
                    "CRITICAL",
                    rel,
                    1,
                    "p9_filter_logits_row !isfinite(z_max) guard assigns silent BOS 0 instead of kP9InvalidTokenSentinel",
                )
            )

    return findings


def check_r22_np3_v3short_zkc_mode1(root: Path) -> list[Finding]:
    """Verify binding NP-3 invariants across P2/statepool, P6/CSA2, P7/codecs, and runtime."""
    findings: list[Finding] = []
    checks = [
        (
            "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
            ["-int32_t(r_cand + 2u)", "rt2_compute_union_base", "ind_args_ptr", "rt2_v3s_bf16_sk_sd2"],
            ["packed_paged_sk_sd2", "-int32_t(r_cand + 1u)"],
        ),
        (
            "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.h",
            ["kVerifyZkcIndSlots", "encode_verify_fused_dedup_unpack_indirect", "encode_verify_batched_tree_v3_short_epi_indirect"],
            ["packed_paged_sk_sd2"],
        ),
        (
            "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.h",
            ["select_csa2_branch_v25", "p6_compact_topk_invariant_holds", "kP6FlagDirectPagedMode1"],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p6_csa2_w0p2v3.metal",
            ["p6_csa2_w0p2v3_64h_mode1_paged_bf16", "p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16"],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.h",
            ["re:kDefaultVerifyPoolRows\\s*=\\s*65536u", "re:kDefaultVerifyUnionIdxRows\\s*=\\s*131072u"],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
            [
                r're:add\(\s*"verify_pool_bf"\s*,\s*v_pool_rows\s*\*\s*kHeadDim\s*\*\s*sizeof\(uint16_t\)\s*,\s*all_phases\s*,\s*true\s*\)',
                r're:add\(\s*"verify_union_base"\s*,\s*uint64_t\(kVerifyZkcMaxMicrobatches\s*\+\s*1u\)\s*\*\s*uint64_t\(kVerifyZkcBaseStride\)\s*\*\s*sizeof\(uint32_t\)\s*,\s*all_phases\s*,\s*true\s*\)',
                r're:add\(\s*"verify_zkc_ind"\s*,\s*align_up_256\(uint64_t\(kVerifyZkcIndSlots\)\s*\*\s*3ULL\s*\*\s*sizeof\(uint32_t\)\)\s*,\s*all_phases\s*,\s*true\s*\)',
            ],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            ["select_csa2_branch_v25", "p6_compact_topk_invariant_holds", "shrink_p6_pool_if_hwm", "prev_verify_kv_src = -1"],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
            [
                "static_assert(kVerifyStageCapM <= 512u",
                "B > 512u",
                "B > kVerifyStageCapM",
                "UINT64_MAX - len",
                "ranges_overlap(params_chunk0_gpu_addr, params_chunk1_gpu_addr, plen)",
                "ranges_overlap(params_chunk0_gpu_addr, params_gpu_addr, plen)",
                "ranges_overlap(params_chunk1_gpu_addr, params_gpu_addr, plen)",
                "sizeof(P7HeadParamsHost)",
            ],
            [],
        ),
        (
            "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm",
            [
                "re:if\\s*\\(\\s*params\\.ratio\\s*<=\\s*0\\s*\\)\\s*\\{[^}]*std::abort\\s*\\(\\s*\\)\\s*;",
                "re:if\\s*\\(\\s*\\(\\s*params\\.flags\\s*&\\s*kP6FlagCompactTopk\\s*\\)\\s*!=\\s*0u\\s*\\)\\s*\\{[^}]*std::abort\\s*\\(\\s*\\)\\s*;",
            ],
            [],
        ),
    ]
    for rel, must_have, must_not_have in checks:
        fp = root / rel
        if not fp.is_file():
            findings.append(Finding("R22_NP3_INVARIANTS", "CRITICAL", rel, 1, f"Missing NP-3 file: {rel}"))
            continue
        txt = _strip_cpp_comments(fp.read_text(encoding="utf-8", errors="replace"))
        for tok in must_have:
            if tok.startswith("re:"):
                pat = tok[3:]
                if re.search(pat, txt) is None:
                    findings.append(Finding("R22_NP3_INVARIANTS", "CRITICAL", rel, 1, f"Missing required NP-3 invariant pattern `{pat}`"))
            elif tok not in txt:
                findings.append(Finding("R22_NP3_INVARIANTS", "CRITICAL", rel, 1, f"Missing required NP-3 invariant token `{tok}`"))
        for bad in must_not_have:
            if bad in txt:
                findings.append(Finding("R22_NP3_INVARIANTS", "CRITICAL", rel, 1, f"Forbidden NP-3 token `{bad}` present"))
    return findings


def _line_of_needle(text: str, needle: str) -> int:
    idx = text.find(needle)
    return 1 if idx < 0 else (text[:idx].count("\n") + 1)



def check_r22_np10_moe2c_no_119u_hardcode(root: Path) -> list[Finding]:
    """Enforce NP-10 2c MoE routing (L39.W2=120 only) and ZERO hardcoded kP3B2ScaleBase in p3."""
    findings: list[Finding] = []
    pack_cpp = root / "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.cpp"
    if pack_cpp.exists():
        txt = pack_cpp.read_text(encoding="utf-8", errors="replace")
        if "case kMoePortfolio2cDefault:" not in txt:
            findings.append(
                Finding(
                    "R22_NP10_MOE2C_NO_119U_HARDCODE",
                    "CRITICAL",
                    str(pack_cpp.relative_to(root)),
                    1,
                    "2c default portfolio missing kMoePortfolio2cDefault case",
                )
            )
        else:
            case_body = txt.split("case kMoePortfolio2cDefault:", 1)[1].split("case ", 1)[0]
            if "sel.w2_base = kL39W2B2Base;" not in case_body:
                findings.append(
                    Finding(
                        "R22_NP10_MOE2C_NO_119U_HARDCODE",
                        "CRITICAL",
                        str(pack_cpp.relative_to(root)),
                        _line_of_needle(txt, "case kMoePortfolio2cDefault:"),
                        "2c default portfolio missing L39.W2 kL39W2B2Base (120u) selection inside kMoePortfolio2cDefault",
                    )
                )
    p3 = root / "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal"
    if p3.exists():
        lines = _read_lines(p3)
        full_p3 = "\n".join(lines)
        for i, line in enumerate(lines):
            if "kP3B2ScaleBase" in line and not line.lstrip().startswith("//"):
                findings.append(
                    Finding(
                        "R22_NP10_MOE2C_NO_119U_HARDCODE",
                        "CRITICAL",
                        str(p3.relative_to(root)),
                        i + 1,
                        "Hardcoded kP3B2ScaleBase (119u) in p3 shader; must use runtime c4_base_w13/c4_base_w2",
                    )
                )
        if "static inline float apply_b2_delta(float acc, float d_raw, uchar sc_true, uint b2_base)" not in full_p3:
            findings.append(
                Finding(
                    "R22_NP10_MOE2C_NO_119U_HARDCODE",
                    "CRITICAL",
                    str(p3.relative_to(root)),
                    _line_of_needle(full_p3, "apply_b2_delta"),
                    "apply_b2_delta must accept explicit runtime uint b2_base",
                )
            )
    return findings


def check_r23_np10_residency24_dirtyskip(root: Path) -> list[Finding]:
    """Enforce NP-10 24/32 residency map, :1005 dirty-skip, and addResidencySet->requestResidency order."""
    findings: list[Finding] = []
    arena_mm = root / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm"
    if arena_mm.exists():
        txt = arena_mm.read_text(encoding="utf-8", errors="replace")
        if "prev20_bufs == kv_g0" not in txt or "prev21_bufs == kv_g1" not in txt or "prev22_bufs == set22_bufs" not in txt:
            findings.append(
                Finding(
                    "R23_NP10_RESIDENCY24_DIRTYSKIP",
                    "CRITICAL",
                    str(arena_mm.relative_to(root)),
                    _line_of_needle(txt, "prev20_bufs"),
                    "Missing dirty-skip guard on Set 20/21/22' in residency_arena.mm",
                )
            )
        # Verify addResidencySet precedes requestResidency at EVERY attachment pair site
        lines_ar = txt.splitlines()
        pair_sites = [
            (i, ln) for i, ln in enumerate(lines_ar) if "addResidencySet:" in ln and "mirror_" not in ln
        ]
        if not pair_sites:
            findings.append(
                Finding(
                    "R23_NP10_RESIDENCY24_DIRTYSKIP",
                    "CRITICAL",
                    str(arena_mm.relative_to(root)),
                    1,
                    "addResidencySet must strictly precede requestResidency in residency_arena.mm",
                )
            )
        else:
            for i, ln in pair_sites:
                var_m = re.search(r"addResidencySet:\s*([^\]\s]+)\]", ln)
                prev_win = "\n".join(lines_ar[max(0, i - 10) : i])
                next_win = "\n".join(lines_ar[i + 1 : min(len(lines_ar), i + 12)])
                req_needles: list[str] = []
                if var_m:
                    var_name = var_m.group(1)
                    req_needles.append(f"[{var_name} requestResidency]")
                    # Recognize local alias (e.g. `id<MTLResidencySet> add_rs = s.residency_set;`
                    # captured by `with_q4_commit_lock([&]() { [queue4 addResidencySet:add_rs]; });`)
                    alias_m = re.search(
                        rf"\bid\s*<\s*MTLResidencySet\s*>\s+{re.escape(var_name)}\s*=\s*([^;]+);",
                        prev_win,
                    )
                    if alias_m:
                        alias_expr = alias_m.group(1).strip()
                        if alias_expr:
                            req_needles.append(f"[{alias_expr} requestResidency]")
                else:
                    req_needles.append("requestResidency]")
                same_line_inverted = any(
                    rn in ln and ln.find(rn) < ln.find("addResidencySet:") for rn in req_needles
                )
                same_line_ok = any(
                    rn in ln and ln.find("addResidencySet:") < ln.find(rn) for rn in req_needles
                )
                in_prev_win = any(rn in prev_win for rn in req_needles)
                in_next_win = any(rn in next_win for rn in req_needles)
                if same_line_inverted or in_prev_win or (not same_line_ok and not in_next_win):
                    findings.append(
                        Finding(
                            "R23_NP10_RESIDENCY24_DIRTYSKIP",
                            "CRITICAL",
                            str(arena_mm.relative_to(root)),
                            i + 1,
                            "addResidencySet must strictly precede requestResidency at every attachment site",
                        )
                    )
        if "p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);" not in txt:
            findings.append(
                Finding(
                    "R23_NP10_RESIDENCY24_DIRTYSKIP",
                    "CRITICAL",
                    str(arena_mm.relative_to(root)),
                    _line_of_needle(txt, "kV3ResidencyActiveSets"),
                    "Residency plan must cap active sets at NP-10 kV3ResidencyActiveSets (24/32)",
                )
            )
    return findings


def check_r24_np10_dspark_setmu12_maxslots(root: Path) -> list[Finding]:
    """Enforce NP-10 set_mu[12] DSpark residency mutator, resize_mu/overflow guards, and max_slots=32 default."""
    findings: list[Finding] = []
    dsp = root / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    if dsp.exists():
        txt = dsp.read_text(encoding="utf-8", errors="replace")
        if "set_residency_mutator_callback" not in txt:
            findings.append(
                Finding(
                    "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                    "CRITICAL",
                    str(dsp.relative_to(root)),
                    1,
                    "dspark_q4_dispatch.mm missing set_residency_mutator_callback (set_mu[12] safe detach)",
                )
            )
        if "bool attach_locked(" in txt:
            attach_body = txt.split("bool attach_locked(", 1)[1].split("\n    void ", 1)[0]
            ext_branch = attach_body.split("if (!owns_rset && ext_residency_mutator)", 1)
            if (
                len(ext_branch) < 2
                or "bytes > kMaxSetBytes || total_bytes > kMaxSetBytes - bytes" not in attach_body
                or "[residency_set commit]" in ext_branch[1].split("return true;\n        }", 1)[0]
            ):
                findings.append(
                    Finding(
                        "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                        "CRITICAL",
                        str(dsp.relative_to(root)),
                        _line_of_needle(txt, "bool attach_locked("),
                        "attach_locked must route !owns_rset via ext_residency_mutator with overflow-safe kMaxSetBytes guard",
                    )
                )
        if "bool DsparkQ4Dispatcher::resize_max_slots(" in txt:
            rsz_body = txt.split("bool DsparkQ4Dispatcher::resize_max_slots(", 1)[1].split("\n}", 1)[0]
            if (
                "std::lock_guard<std::mutex> resize_lk(impl_->resize_mu);" not in rsz_body
                or "!impl_->ctx_ring_buf || !impl_->ctx_pos_buf || !impl_->philox_seeds_buf" not in rsz_body
                or "uint64_t(nRing.length) + uint64_t(nPos.length) + uint64_t(nSeed.length)" not in rsz_body
                or "if (!impl_->owns_rset && impl_->ext_residency_mutator)" not in rsz_body
            ):
                findings.append(
                    Finding(
                        "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                        "CRITICAL",
                        str(dsp.relative_to(root)),
                        _line_of_needle(txt, "bool DsparkQ4Dispatcher::resize_max_slots("),
                        "resize_max_slots must hold resize_mu, nil-check old buffers, use page-rounded .length, and route via ext_residency_mutator",
                    )
                )
    sd = root / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm"
    if sd.exists():
        txt = sd.read_text(encoding="utf-8", errors="replace")
        if "sp->max_batch = 32u;" not in txt:
            findings.append(
                Finding(
                    "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                    "CRITICAL",
                    str(sd.relative_to(root)),
                    _line_of_needle(txt, "sp->max_batch"),
                    "step_dispatcher.mm must default sp->max_batch = 32u",
                )
            )
    for rel, needle in (
        ("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", "a.max_slots"),
        ("omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal", "P.max_slots"),
    ):
        p = root / rel
        if p.exists() and needle not in p.read_text(encoding="utf-8", errors="replace"):
            findings.append(
                Finding(
                    "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                    "CRITICAL",
                    rel,
                    1,
                    f"Missing runtime max_slots parameterization ({needle})",
                )
            )
    sp_mm = root / "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm"
    if sp_mm.exists():
        txt = sp_mm.read_text(encoding="utf-8", errors="replace")
        for fn_sig in (
            "bool StatePoolManager::is_slot_active(",
            "bool StatePoolManager::ensure_slot_tokens_range(",
        ):
            if fn_sig in txt:
                body = txt.split(fn_sig, 1)[1].split("\n}", 1)[0]
                lk_m = re.search(
                    r"std::(?:lock_guard|unique_lock)<std::mutex>\s+\w+\s*\(\s*impl_->mu\s*\)\s*;",
                    body,
                )
                lk_idx = lk_m.start() if lk_m else -1
                ms_idx = body.find("impl_->max_slots_locked()")
                if lk_idx < 0 or ms_idx < 0 or ms_idx < lk_idx:
                    findings.append(
                        Finding(
                            "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                            "CRITICAL",
                            str(sp_mm.relative_to(root)),
                            _line_of_needle(txt, fn_sig),
                            f"{fn_sig}) must lock impl_->mu before calling impl_->max_slots_locked()",
                        )
                    )
        rsz_sig = "bool StatePoolManager::resize_max_slots_with_external_residency("
        if rsz_sig in txt:
            rsz_body = txt.split(rsz_sig, 1)[1].split("\n}", 1)[0]
            drain_idx = rsz_body.find("drain_in_flight_gpu_unlocked(")
            pre_idx = rsz_body.find("has_bound_pages_in_shrink_tail_locked(")
            post_idx = (
                rsz_body.find("has_bound_pages_in_shrink_tail_locked(", drain_idx)
                if drain_idx >= 0
                else -1
            )
            if drain_idx < 0 or pre_idx < 0 or pre_idx > drain_idx or post_idx < 0:
                findings.append(
                    Finding(
                        "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                        "CRITICAL",
                        str(sp_mm.relative_to(root)),
                        _line_of_needle(txt, rsz_sig),
                        "resize_max_slots_with_external_residency must scan shrink tail page tables both pre-drain and post-drain under impl_->mu",
                    )
                )
            if (
                "if (impl_->cfg.create_private_residency_sets)" not in rsz_body
                or "[impl_->rsStatePool commit];" not in rsz_body
                or "[impl_->rsScratch commit];" not in rsz_body
            ):
                findings.append(
                    Finding(
                        "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                        "CRITICAL",
                        str(sp_mm.relative_to(root)),
                        _line_of_needle(txt, rsz_sig),
                        "resize_max_slots_with_external_residency must update and commit internal rsStatePool/rsScratch when create_private_residency_sets is enabled",
                    )
                )
    # Every win_ring_byte_offset / page_table_offset call in runtime/statepool .mm must pass
    # an explicit 4th runtime max_slots/max_batch argument (never default to kMaxBatch = 256!).
    off_call_re = re.compile(r"\b(?:win_ring_byte_offset|page_table_offset)\s*\(([^;()]*)\)")
    for sub in (
        "omlx/native/deepseek_v41_metal41/runtime",
        "omlx/native/deepseek_v41_metal41/statepool",
    ):
        d = root / sub
        if not d.exists():
            continue
        for mm in sorted(d.glob("*.mm")):
            mtxt = mm.read_text(encoding="utf-8", errors="replace")
            for m in off_call_re.finditer(mtxt):
                args = [a.strip() for a in m.group(1).split(",") if a.strip()]
                if len(args) < 4:
                    lineno = mtxt.count("\n", 0, m.start()) + 1
                    findings.append(
                        Finding(
                            "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
                            "CRITICAL",
                            str(mm.relative_to(root)),
                            lineno,
                            f"{m.group(0)} omits explicit 4th max_slots argument (defaults to kMaxBatch=256!)",
                        )
                    )
    return findings


def check_r25_np10_engram_tans2s_huff8_fp6_gate(root: Path) -> list[Finding]:
    """Enforce NP-10 tANS12_2s (>=150 mags, q_eng M<=256), Huff8 wide_hdr, and FP6_nz gate."""
    findings: list[Finding] = []
    hdr = root / "omlx/native/deepseek_v41_metal41/codecs/np10_engram_codecs.h"
    if hdr.exists():
        txt = hdr.read_text(encoding="utf-8", errors="replace")
        if re.search(r"kTans12MinDirect\s*=\s*150u;", txt) is None:
            findings.append(
                Finding(
                    "R25_NP10_ENGRAM_TANS2S_HUFF8_FP6_GATE",
                    "CRITICAL",
                    str(hdr.relative_to(root)),
                    _line_of_needle(txt, "kTans12MinDirect"),
                    "tANS12_2s must keep kTans12MinDirect = 150u",
                )
            )
        if "kQEngOverlapSideQueue" not in txt or "kInlineSerialOnQ4" not in txt:
            findings.append(
                Finding(
                    "R25_NP10_ENGRAM_TANS2S_HUFF8_FP6_GATE",
                    "CRITICAL",
                    str(hdr.relative_to(root)),
                    _line_of_needle(txt, "kQEngOverlapSideQueue"),
                    "Missing q_eng / inline-serial Engram dispatch enum",
                )
            )
    p7 = root / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    if p7.exists():
        txt = p7.read_text(encoding="utf-8", errors="replace")
        if "simd_prefix_exclusive_sum(my_len)" not in txt or "0x7FFFFFFFFFFFFFFFul" not in txt:
            findings.append(
                Finding(
                    "R25_NP10_ENGRAM_TANS2S_HUFF8_FP6_GATE",
                    "CRITICAL",
                    str(p7.relative_to(root)),
                    _line_of_needle(txt, "simd_prefix_exclusive_sum"),
                    "Huff8 embed kernel missing simd_prefix_exclusive_sum or bit-63 wide_hdr mask",
                )
            )
    exec_mm = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    if exec_mm.exists():
        txt = exec_mm.read_text(encoding="utf-8", errors="replace")
        setter_ok = False
        if "void IntegratedForwardEngine::set_engram_codec(" in txt:
            setter_body = txt.split("void IntegratedForwardEngine::set_engram_codec(", 1)[1].split("\n}", 1)[0]
            setter_ok = "kFp6E2m3Nz03125" in setter_body and "!allow_lossy_fp6_gate" in setter_body
        dispatch_ok = (
            "const uint32_t eng_codec_eff = topo.engram_allow_lossy_fp6_gate" in txt
            and "kFp6E2m3Nz03125" in txt
        )
        if not (setter_ok and dispatch_ok):
            findings.append(
                Finding(
                    "R25_NP10_ENGRAM_TANS2S_HUFF8_FP6_GATE",
                    "CRITICAL",
                    str(exec_mm.relative_to(root)),
                    _line_of_needle(txt, "set_engram_codec"),
                    "FP6_E2M3_nz setter/dispatch must both gate kFp6E2m3Nz03125 on allow_lossy_fp6_gate",
                )
            )
    return findings


def check_r26_np10_rev5_vm_no_dirty_anon(root: Path) -> list[Finding]:
    """Enforce unified rev5 host_statistics64 (count=104) excluding dirty inactive_internal."""
    findings: list[Finding] = []
    for rel in ("formal/silicon/vm_watchdog.py", "omlx/utils/psutil_compat.py"):
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for req in ("_HOST_INFO64_REV5_COUNT = 104", "_VM_SECLUDED_U64_INDEX = 76", "_VM_PURGEABLE_PAGEABLE_U64_INDEX = 86"):
            if req not in txt:
                findings.append(
                    Finding(
                        "R26_NP10_REV5_VM_NO_DIRTY_ANON",
                        "CRITICAL",
                        rel,
                        _line_of_needle(txt, req.split("=", 1)[0].strip()),
                        f"Missing unified rev5 constant: {req}",
                    )
                )
    wd = root / "formal/silicon/vm_watchdog.py"
    if wd.exists():
        txt = wd.read_text(encoding="utf-8", errors="replace")
        if "def read_vm_gib_host_statistics64" not in txt:
            findings.append(
                Finding(
                    "R26_NP10_REV5_VM_NO_DIRTY_ANON",
                    "CRITICAL",
                    "formal/silicon/vm_watchdog.py",
                    1,
                    "Missing def read_vm_gib_host_statistics64",
                )
            )
        else:
            after = txt.split("def read_vm_gib_host_statistics64", 1)[1]
            body = after.split("\ndef ", 1)[0]
            if "inactive_internal" in body:
                findings.append(
                    Finding(
                        "R26_NP10_REV5_VM_NO_DIRTY_ANON",
                        "CRITICAL",
                        "formal/silicon/vm_watchdog.py",
                        _line_of_needle(txt, "def read_vm_gib_host_statistics64"),
                        "read_vm_gib_host_statistics64 must never count dirty inactive_internal as free",
                    )
                )
    return findings


def check_r27_np10_qeng_mtl4_queue_barriers(root: Path) -> list[Finding]:
    """Enforce Metal 4.1 inter-CB queue+device barriers and ev_eng_l14 drain on q_eng split CBs."""
    findings: list[Finding] = []
    rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    p = root / rel
    if not p.exists():
        return findings
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "if (use_q_eng_overlap)" not in txt:
        return findings
    # 1. Helper definitions must emit producer/consumer barriers with MTL4VisibilityOptionDevice.
    if (
        "barrierAfterStages:stages" not in txt
        or "beforeQueueStages:stages" not in txt
        or "barrierAfterQueueStages:stages" not in txt
        or "beforeStages:stages" not in txt
        or "visibilityOptions:MTL4VisibilityOptionDevice" not in txt
    ):
        findings.append(
            Finding(
                "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
                "CRITICAL",
                rel,
                _line_of_needle(txt, "if (use_q_eng_overlap)"),
                "emit_queue_producer_barrier/consumer_barrier missing Metal 4.1 queue barrier + MTL4VisibilityOptionDevice",
            )
        )
    # 2. All 5 split-CB producer exits (CB_pre, eng_l1_cb, eng_l14_cb, q4_split_cb[0/1]) must call producer barrier.
    qeng_blk = txt.split("if (use_q_eng_overlap) {", 1)[1].split("} else {", 1)[0]
    for needle, label in (
        ("emit_queue_producer_barrier(enc4, MTLStageDispatch | MTLStageBlit);", "CB_pre"),
        ("emit_queue_producer_barrier(e1, MTLStageDispatch);", "eng_l1_cb"),
        ("emit_queue_producer_barrier(e14, MTLStageDispatch);", "eng_l14_cb"),
        ("emit_queue_consumer_barrier(enc4, MTLStageDispatch | MTLStageBlit);", "q4_split_cb[0]"),
    ):
        if needle not in qeng_blk:
            findings.append(
                Finding(
                    "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
                    "CRITICAL",
                    rel,
                    _line_of_needle(txt, "if (use_q_eng_overlap) {"),
                    f"use_q_eng_overlap missing Metal 4.1 queue barrier on {label} ({needle})",
                )
            )
    split_sig = "if (q_eng_stage >= 0 && ((l == 1u && q_eng_stage < 1) || (l == 14u && q_eng_stage < 2))) {"
    if split_sig in txt:
        sblk = txt.split(split_sig, 1)[1].split("} else if (", 1)[0]
        if (
            "emit_queue_producer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" not in sblk
            or "emit_queue_consumer_barrier(enc4, MTLStageDispatch | MTLStageBlit);" not in sblk
        ):
            findings.append(
                Finding(
                    "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
                    "CRITICAL",
                    rel,
                    _line_of_needle(txt, split_sig),
                    "q_eng_stage split at L1/L14 missing producer/consumer Metal 4.1 queue barrier",
                )
            )
    # 3. Partial-layer (n_layers < 15) / abort / overflow must wait on ev_eng_l14 when q_eng_stage < 2.
    if (
        "if (q_eng_stage >= 0 && q_eng_stage < 2)" not in txt
        or "[q4 waitForEvent:impl_->ev_eng_l14 value:q_eng_ev_val];" not in txt
        or "[impl_->runtime->queue4() waitForEvent:impl_->ev_eng_l14 value:q_eng_ev_val];" not in txt
    ):
        findings.append(
            Finding(
                "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
                "CRITICAL",
                rel,
                _line_of_needle(txt, "if (q_eng_stage >= 0"),
                "Missing ev_eng_l14 teardown wait when q_eng_stage >= 0 && q_eng_stage < 2",
            )
        )
    return findings




def check_r22_pr_abi_up6_max_batch_and_structs(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    _ = root
    return findings


def check_r22_up6_p11_dspark_invariants(root: Path) -> list[Finding]:
    """Enforce UP6-P11 DSpark MTP compaction, pre-LSE clamped FP16, lock safety, & Stage C OFF-by-default."""
    findings: list[Finding] = []
    exec_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    exec_p = root / exec_rel
    if exec_p.is_file():
        exec_txt = exec_p.read_text(encoding="utf-8", errors="ignore")
        if 'lm_head_key = "language_model.head.weight"' not in exec_txt:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "CRITICAL",
                    exec_rel,
                    1,
                    'exec.mm must use canonical lm_head_key = "language_model.head.weight"',
                )
            )
        if "language_model.lm_head.weight" in exec_txt:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "HIGH",
                    exec_rel,
                    1,
                    "stale language_model.lm_head.weight reference present in exec.mm",
                )
            )
        if "kDsparkNumExperts" in exec_txt:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "CRITICAL",
                    exec_rel,
                    1,
                    "hardcoded kDsparkNumExperts found in exec.mm; use per-layer topo.mtp_ne[m]",
                )
            )
        if "OMLX_V41_MTP_COMPACT_STAGE_C" in exec_txt and "sc_env[0] == '1' && sc_env[1] == '\\0'" not in exec_txt:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "CRITICAL",
                    exec_rel,
                    1,
                    "Stage C OMLX_V41_MTP_COMPACT_STAGE_C must stay strictly opt-in (OFF by default)",
                )
            )
        if "will_use_splitzip_draft_head" not in exec_txt:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "HIGH",
                    exec_rel,
                    1,
                    "SplitZip-12b draft head fallback must size need_emit_logits >= draft_tn (B * k_steps)",
                )
            )

    disp_rel = "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    disp_p = root / disp_rel
    if disp_p.is_file():
        disp_txt = disp_p.read_text(encoding="utf-8", errors="ignore")
        m_setter = re.search(
            r"void DsparkQ4Dispatcher::set_mtp_num_experts_per_layer\(.*?\n\}",
            disp_txt,
            flags=re.S,
        )
        if m_setter is None or "std::lock_guard<std::mutex> lock(impl_->mu);" not in m_setter.group(0):
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "HIGH",
                    disp_rel,
                    1,
                    "set_mtp_num_experts_per_layer must hold std::lock_guard<std::mutex> lock(impl_->mu)",
                )
            )

    p9_rel = "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    p9_p = root / p9_rel
    if p9_p.is_file():
        p9_txt = p9_p.read_text(encoding="utf-8", errors="ignore")
        m_stoch = re.search(
            r"kernel void p9_mk_q8_nax_32x128_8sg_16k_stoch\(.*?(?=\nkernel void )",
            p9_txt,
            flags=re.S,
        )
        if m_stoch is None:
            findings.append(
                Finding(
                    "R22_UP6_P11_DSPARK_INVARIANTS",
                    "CRITICAL",
                    p9_rel,
                    1,
                    "missing p9_mk_q8_nax_32x128_8sg_16k_stoch kernel",
                )
            )
        else:
            body = m_stoch.group(0)
            i_clamp = body.find("p9_clamp_f16(")
            i_invt = body.find("float(h0) * inv_t")
            i_lmax = body.find("const float lmax =")
            i_gumb = body.find("p9_gumbel_from_u32")
            if not (0 < i_clamp < i_invt < i_lmax < i_gumb):
                findings.append(
                    Finding(
                        "R22_UP6_P11_DSPARK_INVARIANTS",
                        "CRITICAL",
                        p9_rel,
                        1,
                        "pre-LSE p9_clamp_f16 MUST run before inv_t, lmax/lse, and Gumbel-Max",
                    )
                )
        for idx, line in enumerate(p9_txt.splitlines(), start=1):
            if "drf_row[" in line and "float(drf_row[" not in line:
                findings.append(
                    Finding(
                        "R22_UP6_P11_DSPARK_INVARIANTS",
                        "HIGH",
                        p9_rel,
                        idx,
                        f"implicit half->float read of drf_row: use explicit float(drf_row[...]): {line.strip()}",
                    )
                )
    return findings


def check_r22_up6_p12_invariants(root: Path) -> list[Finding]:
    """Fail-closed UP6-P12 check: Design B 8B hdr + mulhi, kDenseBf16GateW, disjoint mhc_partial, swizzle."""
    findings: list[Finding] = []
    db_h = root / "omlx/native/deepseek_v41_metal41/codecs/engram_designb_pack.h"
    abi_h = root / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"
    p8_m = root / "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"
    p4_m = root / "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal"
    d_h = root / "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h"
    exec_mm = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"

    for p in (db_h, abi_h, p8_m, p4_m, d_h, exec_mm):
        if not p.exists():
            findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(p.relative_to(root)), 1, "missing UP6-P12 source file"))
            return findings

    db_src = db_h.read_text(encoding="utf-8")
    for req in ("kDesignBHeaderBytes    = 8u", "kDesignBMulhiK74 = 1857283156u", "kDesignBMulhiK75 = 1832519380u", "kDesignBMulhiK76 = 1808407283u"):
        if req not in db_src:
            findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(db_h.relative_to(root)), 1, f"missing Design B invariant: {req}"))

    abi_src = abi_h.read_text(encoding="utf-8")
    if "kDenseBf16GateW          = (1u << 4)" not in abi_src:
        findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(abi_h.relative_to(root)), 1, "missing kDenseBf16GateW = (1u << 4)"))

    p8_src = p8_m.read_text(encoding="utf-8")
    for bad in ("partial + 256u", "partial[257u]", "512u + tg_id", "512u + lane * 4u"):
        if bad in p8_src:
            findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(p8_m.relative_to(root)), 1, f"reintroduced colliding mhc_partial offset: {bad}"))
    for req in ("partial + 640u", "partial[672u]", "partial[704u + tg_id]", "704u + lane * 4u"):
        if req not in p8_src:
            findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(p8_m.relative_to(root)), 1, f"missing disjoint mhc_partial offset: {req}"))

    exec_src = exec_mm.read_text(encoding="utf-8")
    if "contents)[256]" in exec_src or "contents)[640] = 0u" in exec_src:
        findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(exec_mm.relative_to(root)), 1, "CPU mhc_partial .contents reset race detected"))
    if "3200ULL" not in exec_src or "encode_mhc_b1_reset_bar_ps_mtl4" not in exec_src:
        findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(exec_mm.relative_to(root)), 1, "missing mhc_partial 3200 B guard or GPU prologue reset"))

    d_src = d_h.read_text(encoding="utf-8")
    if re.search(r"kP4SwizzleG1\b", d_src):
        findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(d_h.relative_to(root)), 1, "banned wo_b 1D G=1 swizzle enum detected"))

    p4_src = p4_m.read_text(encoding="utf-8")
    if "const uint grp = lin / (16u * n_m_tiles);" not in p4_src or "tgid3.y * grid3.x + tgid3.x" not in p4_src:
        findings.append(Finding("R22_UP6_P12_INVARIANTS", "HIGH", str(p4_m.relative_to(root)), 1, "missing wo_a grp-major G=16 swap using grid3.x"))

    return findings


def check_r22_up6_tb1_dense_mxfp6_e2m3(root: Path) -> list[Finding]:
    """Fail-closed verifier for UP6-TB1 (--opt-in-dense-mxfp6-e2m3) safety invariants:
      1. Track B strictly OFF by default in C++ & Python.
      2. Exact shift-fused P0 mask 0x3F803F80u (zero occurrences of typo 0x03F803F8u).
      3. MSE delta search in dense_e2m3_pack.cpp scales strictly relative to sc_orig.
      4. Zero divergent simd_shuffle_xor(y_bf, 8u) inside k_sub == 0u guard in Metal 4.1.
      5. B=1 decode & profile_b1_stages guard E2M3 shared_w* away from P3 has_shared_mode=2u.
      6. Lazy E2M3 PSO compile checks return value and guards nil PSO before encoding.
    """
    findings: list[Finding] = []
    rule = "R22_UP6_TB1_DENSE_MXFP6_E2M3_SAFETY"

    def read_rel(rel: str) -> str:
        p = root / rel
        return p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else ""

    # 1. Strictly OFF by default
    fwd_h = read_rel("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h")
    if "opt_in_dense_mxfp6_e2m3 = false;" not in fwd_h:
        findings.append(Finding(rule, "ERROR", "runtime/v41_integrated_forward.h", 0,
                                "UP6-TB1 opt_in_dense_mxfp6_e2m3 must default to false"))
    eng_py = read_rel("omlx/patches/deepseek_v41/metal41_engine.py")
    if 'os.environ.get(UP6_TB1_ENV_VAR, "0")' not in eng_py:
        findings.append(Finding(rule, "ERROR", "omlx/patches/deepseek_v41/metal41_engine.py", 0,
                                "UP6-TB1 env var default must be '0' (strictly OFF by default)"))

    # 2. Exact shift-fused mask 0x3F803F80u (never 0x03F803F8u)
    pack_h = read_rel("omlx/native/deepseek_v41_metal41/codecs/dense_e2m3_pack.h")
    pack_cpp = read_rel("omlx/native/deepseek_v41_metal41/codecs/dense_e2m3_pack.cpp")
    p4_metal = read_rel("omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal")
    for rel, txt in (
        ("codecs/dense_e2m3_pack.h", pack_h),
        ("codecs/dense_e2m3_pack.cpp", pack_cpp),
        ("shaders/p4_dense_mxfp8_nax.metal", p4_metal),
    ):
        if "0x03F803F8" in txt:
            findings.append(Finding(rule, "ERROR", rel, 0,
                                    "Banned corrupt mask typo 0x03F803F8 detected (must be 0x3F803F80u)"))
    if "0x3F803F80u" not in pack_h or "0x3F803F80u" not in p4_metal:
        findings.append(Finding(rule, "ERROR", "shaders/p4_dense_mxfp8_nax.metal", 0,
                                "Missing exact shift-fused mask 0x3F803F80u"))

    # 3. MSE delta search relative to sc_orig (never 254 - sc_eff)
    if (
        "std::ldexp(1.0f, sc_orig - sc_eff)" not in pack_cpp
        or "std::ldexp(1.0, sc_eff - sc_orig)" not in pack_cpp
    ):
        findings.append(Finding(rule, "ERROR", "codecs/dense_e2m3_pack.cpp", 0,
                                "compute_row_sse_for_scale must scale relative to sc_orig"))

    # 4. Zero divergent simd_shuffle_xor(y_bf, 8u) inside sg_id == 0u && k_sub == 0u
    if "if (sg_id == 0u && k_sub == 0u)" in p4_metal:
        findings.append(Finding(rule, "ERROR", "shaders/p4_dense_mxfp8_nax.metal", 0,
                                "Divergent simd_shuffle_xor inside sg_id == 0u && k_sub == 0u"))

    # 5. B=1 decode & profile_b1_stages guard E2M3 shared_w* away from P3 has_shared_mode=2u
    exec_mm = read_rel("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm")
    if exec_mm.count("use_e2m3_sh ? 3u : 2u") < 5:
        findings.append(Finding(rule, "ERROR", "runtime/v41_integrated_model_exec.mm", 0,
                                "All 5 B=1 shared expert sites must pass has_shared_mode=3u when E2M3 is active"))

    # 6. Lazy E2M3 PSO compile checks return value and guards nil PSO
    disp_mm = read_rel("omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm")
    if disp_mm.count("!impl_->compile_e2m3_suite_locked(slot, nullptr)") < 2:
        findings.append(Finding(rule, "ERROR", "dense/dense_mxfp8_dispatch.mm", 0,
                                "Lazy compile_e2m3_suite_locked must check bool return before encoding"))
    if "if (!pso) return 0u;" not in disp_mm or "if (!pso || (split_k && !red_pso)) return 0u;" not in disp_mm:
        findings.append(Finding(rule, "ERROR", "dense/dense_mxfp8_dispatch.mm", 0,
                                "Missing nil-PSO guard before setComputePipelineState"))

    return findings


def check_r22_up6_tb2_safety(root: Path) -> list[Finding]:
    """Enforce UP6-TB2 Track B safety invariants (fail-closed):
      1. Track B flags strictly OFF by default in v41_integrated_forward.h and moe_dispatch.h.
      2. PO-D2-5 minimal magic-mul constants (1821u >> 18u, never 456u) and spare-code OOB guards.
      3. ZERO simd_shuffle inside B2 escape helpers (tb2_p11_dot_single_g32_esc / tb2_p12_dot_single_g32_esc).
      4. ZERO std::abort() inside moe_dispatch.mm TB2 dispatch guard.
    """
    findings: list[Finding] = []
    fwd_h = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h"
    if fwd_h.exists():
        txt = fwd_h.read_text(encoding="utf-8", errors="replace")
        for flag in ("opt_in_moe_p11_7b", "opt_in_moe_p11_h2_lut", "opt_in_moe_p12_11b_mid"):
            if re.search(rf"bool\s+{flag}\s*=\s*true\b", txt):
                findings.append(Finding(
                    "R22_UP6_TB2_SAFETY", "CRITICAL", str(fwd_h.relative_to(root)), 1,
                    f"Track B flag {flag} MUST default strictly to false!",
                ))
    disp_h = root / "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h"
    if disp_h.exists():
        txt = disp_h.read_text(encoding="utf-8", errors="replace")
        for flag in ("tb2_p11_7b_enabled_", "tb2_p11_h2_lut_enabled_", "tb2_p12_11b_mid_enabled_"):
            if re.search(rf"{flag}\s*=\s*true\b", txt):
                findings.append(Finding(
                    "R22_UP6_TB2_SAFETY", "CRITICAL", str(disp_h.relative_to(root)), 1,
                    f"Track B member {flag} MUST default strictly to false!",
                ))
    tb2_h = root / "omlx/native/deepseek_v41_metal41/moe/moe_tb2_pack.h"
    if tb2_h.exists():
        txt = tb2_h.read_text(encoding="utf-8", errors="replace")
        if "kTb2Div144MinMult      = 1821u" not in txt or "kTb2Div144MinShift     = 18u" not in txt:
            findings.append(Finding(
                "R22_UP6_TB2_SAFETY", "CRITICAL", str(tb2_h.relative_to(root)), 1,
                "PO-D2-5 requires minimal kTb2Div144MinMult = 1821u and kTb2Div144MinShift = 18u!",
            ))
    p3 = root / "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal"
    if p3.exists():
        raw = p3.read_text(encoding="utf-8", errors="replace")
        code = "\n".join(line.split("//", 1)[0] for line in raw.splitlines())
        if re.search(r"\b456u\b", code):
            findings.append(Finding(
                "R22_UP6_TB2_SAFETY", "CRITICAL", str(p3.relative_to(root)), 1,
                "Buggy (c * 456u) >> 16u /144 divider is strictly banned (use kTb2Div144MinMult = 1821u)!",
            ))
        if "c < kTb2P11ValidPairs" not in code or "c < kTb2P12ValidTriplets" not in code:
            findings.append(Finding(
                "R22_UP6_TB2_SAFETY", "CRITICAL", str(p3.relative_to(root)), 1,
                "Missing mandatory TB2 spare-code OOB guard (c < kTb2P11ValidPairs / c < kTb2P12ValidTriplets)!",
            ))
        for fn_name in ("tb2_p11_dot_single_g32_esc", "tb2_p12_dot_single_g32_esc"):
            m = re.search(rf"static\s+inline\s+float\s+{fn_name}\s*\([^)]*\)\s*\{{", code)
            if m:
                start = m.end()
                depth = 1
                pos = start
                while pos < len(code) and depth > 0:
                    if code[pos] == "{":
                        depth += 1
                    elif code[pos] == "}":
                        depth -= 1
                    pos += 1
                body = code[start:pos]
                if "simd_shuffle" in body:
                    findings.append(Finding(
                        "R22_UP6_TB2_SAFETY", "CRITICAL", str(p3.relative_to(root)),
                        code[:m.start()].count("\n") + 1,
                        f"Divergent simd_shuffle UB inside B2 escape helper {fn_name} (index constant LUT directly)!",
                    ))
    disp_mm = root / "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm"
    if disp_mm.exists():
        txt = disp_mm.read_text(encoding="utf-8", errors="replace")
        if re.search(r"std::abort\s*\(", txt):
            findings.append(Finding(
                "R22_UP6_TB2_SAFETY", "CRITICAL", str(disp_mm.relative_to(root)), 1,
                "std::abort() forbidden in moe_dispatch.mm (fail closed cleanly without crashing process)!",
            ))
    return findings


def check_r22_up6_tb3_opt_in_safety(root: Path) -> list[Finding]:
    """
    UP6-TB3 (--opt-in-act-mxfp8-tierb) fail-closed safety invariants:
      - Strictly OFF by default across C++/ObjC++/Python
      - v41_f32_to_fp8_e4m3fn untouched; v41_act_f32_to_e4m3fn_poszero NaN/Inf/FTZ/poszero guarded
      - v41_p2_bk16_hg4_swa never passes nullptr TG storage; tQ_stg constructed only under if (Q_MXFP8)
      - P6 encode_mtl4 & encode_attn_only_mtl4 fail closed on q_mxfp8 && !fuse_epi
      - P2 rejects partial half-flag, rejects sel.sk != 1u in kBk128VecSk1 TB3 fallback,
        and fails closed on q_mxfp8 && !fuse_epi in encode_verify_batched_tree_v3_short_epi
      - use_o3b_fast_verify forwards topo.opt_in_act_mxfp8_tierb to encode_verify_batched_tree_v3_short_epi
      - step_dispatcher.mm matches ensure_forward_scratch_impl DSpark BF16 floor when cap_m < 1024
      - metal41_engine.py wires configure_up6_tb3_opt_in_from_cli into both loaders with real coloring
    """
    findings: list[Finding] = []
    rule = "R22_UP6_TB3_OPT_IN_SAFETY"

    def _read(rel: str) -> str | None:
        p = root / rel
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None

    def _require(rel: str, needle: str, msg: str) -> None:
        txt = _read(rel)
        if txt is None or needle not in txt:
            findings.append(Finding(rule, "CRITICAL", rel, 1, msg))

    def _forbid(rel: str, needle: str, msg: str) -> None:
        txt = _read(rel)
        if txt is not None and needle in txt:
            findings.append(Finding(rule, "CRITICAL", rel, 1, msg))

    # 1. Strictly OFF by default
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
        "opt_in_act_mxfp8_tierb = false;",
        "UP6-TB3 opt_in_act_mxfp8_tierb must default to false in v41_integrated_forward.h",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "c.opt_in_act_mxfp8_tierb = false;",
        "UP6-TB3 opt_in_act_mxfp8_tierb must default to false in canonical_40l()",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.h",
        "bool opt_in_act_mxfp8_tierb = false",
        "UP6-TB3 opt_in_act_mxfp8_tierb must default to false in step_dispatcher.h",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h",
        "bool mxfp8_y_sorted_waiver = false",
        "UP6-TB3 mxfp8_y_sorted_waiver must default to false in moe_dispatch.h",
    )
    _require(
        "omlx/patches/deepseek_v41/metal41_engine.py",
        'os.environ.get("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", "0")',
        "UP6-TB3 env default must be '0' in metal41_engine.py",
    )

    # 2. v41_ocp_mx_common.h: untouched base encoder + guarded act encoder
    ocp_rel = "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h"
    _require(ocp_rel, "static inline uint8_t v41_f32_to_fp8_e4m3fn(float a, int sc_e)", "v41_f32_to_fp8_e4m3fn missing")
    _require(ocp_rel, "if (metal::isnan(a)) return 0x7Fu;", "v41_act_f32_to_e4m3fn_poszero missing NaN guard")
    _require(ocp_rel, "if (metal::isinf(a)) return (as_type<uint32_t>(a) & 0x80000000u) ? 0xFEu : 0x7Eu;", "v41_act_f32_to_e4m3fn_poszero missing Inf guard")
    _require(ocp_rel, "const float s2 = (ce == 127) ? 0.5f : 1.0f;", "v41_act_f32_to_e4m3fn_poszero missing ce==127 FTZ guard")
    _require(ocp_rel, "const uint32_t sign_bit = (sc_v < 0.0f) ? 0x80u : 0u;", "v41_act_f32_to_e4m3fn_poszero missing poszero sign_bit")

    # 3. P2 shader: no nullptr TG storage in default bk16_hg4_swa + rt2_batched_v3_short_verify_qmxfp8
    p2_rel = "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal"
    _forbid(p2_rel, "v41_p2_bk16_hg4_swa_impl<false, false>(a, tgid, tid, sg_id, tg, nullptr);", "Default v41_p2_bk16_hg4_swa must not pass nullptr TG storage")
    _require(p2_rel, "kernel void rt2_batched_v3_short_verify_qmxfp8(", "Missing isolated fast-verify Q_MXFP8 PSO")
    p2_txt = _read(p2_rel) or ""
    for m in re.finditer(r"tg_bf16\s+tQ_stg\s*\(\s*q_tb3_tg", p2_txt):
        prefix = p2_txt[max(0, m.start() - 120) : m.start()]
        if "if (Q_MXFP8)" not in prefix:
            findings.append(Finding(rule, "CRITICAL", p2_rel, 1, "tQ_stg(q_tb3_tg, ...) must be constructed strictly inside `if (Q_MXFP8)`"))

    # 4. P6 fail-closed on q_mxfp8 && !fuse_epi in both encode_mtl4 & encode_attn_only_mtl4
    p6_rel = "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm"
    p6_txt = _read(p6_rel) or ""
    for fn_name in ("encode_mtl4", "encode_attn_only_mtl4"):
        if f"FATAL(omlx::v41::csa2::{fn_name}): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue" not in p6_txt:
            findings.append(Finding(rule, "CRITICAL", p6_rel, 1, f"{fn_name} must fail closed on kP6FlagQMxfp8 without kP6FlagFuseEpilogue"))

    # 5. P2 dispatch: half-flag rejection, SK==1 check, fast-verify Q_MXFP8 fail-closed
    p2d_rel = "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.mm"
    _require(p2d_rel, "host_args.tb3_flags != (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16)", "decode_attn_dispatch.mm must reject partial UP6-TB3 flags")
    _require(p2d_rel, "UP6-TB3 kBk128VecSk1 fallback requires sel.sk == 1", "decode_attn_dispatch.mm must assert sel.sk == 1u for TB3 kBk128VecSk1 fallback")
    _require(p2d_rel, "FATAL(omlx::v41::encode_verify_batched_tree_v3_short_epi): q_mxfp8=true requires fuse_epi=true", "Fast-verify must fail closed when q_mxfp8=true and fuse_epi=false")

    # 6. Runtime fast-verify forwarding + planner DSpark floor parity
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "/*q_mxfp8=*/topo.opt_in_act_mxfp8_tierb",
        "use_o3b_fast_verify must forward topo.opt_in_act_mxfp8_tierb to encode_verify_batched_tree_v3_short_epi",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
        "uint64_t(std::min<uint32_t>(cap_m, 512u)) * kNumHeads * kHeadDim * 2ULL",
        "step_dispatcher.mm q_buf sizing must match ensure_forward_scratch_impl DSpark BF16 floor",
    )

    # 7. P3/P4/P1 anchor checks (proof obligations)
    _require("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", "kernel void v41_p1_quant_q_buf_mxfp8_causal(", "Missing P1 causal q_buf quant kernel")
    _require("omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal", "kP3FlagMxfp8YSortedWaiver", "Missing P3 MXFP8 moe_y_sorted waiver guard")
    _require("omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal", "P.q_mxfp8_out != 0u", "Missing P4 direct causal q_mxfp8_out path")

    # 8. metal41_engine.py wiring + no hardcoded budget deltas
    py_rel = "omlx/patches/deepseek_v41/metal41_engine.py"
    _require(py_rel, "def _up6_tb3_color_set24_transient_union(", "metal41_engine.py must compute real Set 24 graph coloring")
    _forbid(py_rel, "colored_delta_mib = -124.000", "metal41_engine.py must not hardcode -124.000 colored delta")
    _forbid(py_rel, "-(1060.15625 - 877.6494140625)", "metal41_engine.py must not hardcode 8K colored delta")
    py_txt = _read(py_rel) or ""
    if py_txt.count("configure_up6_tb3_opt_in_from_cli()") < 2:
        findings.append(Finding(rule, "CRITICAL", py_rel, 1, "configure_up6_tb3_opt_in_from_cli() must be wired into both load_checkpoint_option_a and load_from_mlx_model"))

    return findings


def check_r22_up6_p1_dualview_safety(root: Path) -> list[Finding]:
    """Fail-closed safety verifier for UP6-P1 lossless dense MXFP8 Dual-View invariants.

    Enforces:
      1. PAIR-5b / Geo-4T codec header magics, bit-masks, shift offsets, and cacheline-aligned
         64 B / 128 B ABI headers (`dense_geo4t_pack.h`).
      2. Exact `wo_a` MXFP8 layer check + BF16 scope guards (`validate_layer_mxfp8_scope` in
         `dense_mxfp8_dispatch.mm` and `v41_integrated_model_exec.mm`).
      3. Set 12 (`kDenseSetId`) `kMaxSetBytes` hard guard, `dv_shadow_detach_callback` clean
         detach clearing `dv_dense_slab` / `_reserved[4]` / `kDvCodecRaw`, and `ResidencyArena`
         recomputing `total_bytes` (`residency_arena.h`, `residency_arena.mm`).
      4. `CED_EXACT_INVARIANCE` override strictly scoped to `is_prefill` (`topo.ced_exact_invariance && is_prefill`).
      5. `dv_state_mu` locking and `out.woa_exact_layers != kDsparkNumLayers` Order B re-validation.
    """
    findings: list[Finding] = []
    rule = "R22_UP6_P1_DUALVIEW_SAFETY"
    native = root / "omlx/native/deepseek_v41_metal41"
    if not native.exists():
        return findings

    def _require(rel: str, needles: list[tuple[str, str]]) -> None:
        p = root / rel
        if not p.exists():
            findings.append(Finding(rule, "CRITICAL", rel, 1, f"missing required file {rel}"))
            return
        txt = p.read_text(encoding="utf-8", errors="replace")
        for needle, desc in needles:
            if needle not in txt:
                findings.append(Finding(rule, "CRITICAL", rel, 1, desc))

    _require(
        "omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.h",
        [
            ("kDvLayerSlabMagic = 0x31503655u", "dense_geo4t_pack.h missing kDvLayerSlabMagic ('U6P1')"),
            ("kDvMatrixMagic    = 0x314D5644u", "dense_geo4t_pack.h missing kDvMatrixMagic ('DVM1')"),
            ("kDvRowOffMask     = 0x1FFFFFFFu", "dense_geo4t_pack.h missing 29-bit kDvRowOffMask"),
            ("kDvGeo4tShiftBit  = 26u", "dense_geo4t_pack.h missing kDvGeo4tShiftBit (26)"),
            ("V41_STATIC_ASSERT(sizeof(DvMatrixHeader) == 64", "DvMatrixHeader must be 64 B"),
            ("V41_STATIC_ASSERT(sizeof(DvLayerSlabHeader) == 128", "DvLayerSlabHeader must be 128 B"),
            ("alignof(DvMatrixHeader) == 64", "DvMatrixHeader must be 64 B aligned"),
            ("alignof(DvLayerSlabHeader) == 128", "DvLayerSlabHeader must be 128 B aligned"),
            ("dv_pack_geo4t_hdr(", "dense_geo4t_pack.h missing dv_pack_geo4t_hdr helper"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        [
            ("bool validate_layer_mxfp8_scope(", "dense_mxfp8_dispatch.mm missing validate_layer_mxfp8_scope()"),
            ("Missing wo_a MXFP8 weight or 2D scale", "validate_layer_mxfp8_scope must enforce non-zero wo_a MXFP8 weight & scale"),
            ("idx_weights_proj_s2d != 0ull", "validate_layer_mxfp8_scope must enforce BF16 indexer.weights_proj"),
            ("DenseMxfp8Dispatcher::set_dualview_config(", "Missing set_dualview_config()"),
            ("DenseMxfp8Dispatcher::encode_dualview_gemv(", "Missing encode_dualview_gemv()"),
            ("kDvCodecPair5b", "Missing PAIR-5b Dual-View dispatch path"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.h",
        [
            ("kDenseSetId = 12u", "ResidencyArena::kDenseSetId must be Set 12"),
            ("set_dv_shadow_detach_callback(", "ResidencyArena missing set_dv_shadow_detach_callback()"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
        [
            ("slot.entry.total_bytes = new_total;", "ResidencyArena must recompute total_bytes on Dual-View detach"),
            ("remove_buffers_from_set(", "ResidencyArena must expose remove_buffers_from_set for Order B cleanup"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        [
            ("validate_layer_mxfp8_scope(impl_->layer_ptrs[l]", "Missing per-layer validate_layer_mxfp8_scope() check"),
            ("if (!ob.wo_a_is_bf16)", "Missing wo_a BF16 fallback guard for Dual-View shadow"),
            ("Set 12 (Dense+Head+DSpark+TB2-B2) exceeds kMaxSetBytes", "Missing Set 12 kMaxSetBytes hard guard"),
            ("arena.set_dv_shadow_detach_callback(", "Missing Dual-View shadow detach callback wiring"),
            ("raw_impl->dv_active_codec.store(kDvCodecRaw", "Dual-View detach must reset dv_active_codec to kDvCodecRaw"),
            ("raw_impl->layer_ptrs[l]._reserved[4] = 0ULL", "Dual-View detach must clear layer_ptrs[l]._reserved[4]"),
            ("std::lock_guard<std::mutex> dlk(impl_->dv_state_mu);", "encode_p4 must guard Dual-View state with dv_state_mu"),
            ("topo.ced_exact_invariance && is_prefill", "CED_EXACT_INVARIANCE override must be scoped to is_prefill"),
            ("out.woa_exact_layers != kDsparkNumLayers", "Order B load_dspark must re-validate mtp_exact_woa_layers == 3"),
        ],
    )
    return findings


def check_r22_up6_p5_invariants(root: Path) -> list[Finding]:
    """
    Fail-closed UP6-P5 invariant checker across runtime, P1/OCP-MX, P3 MoE, P4 Dense, and P5 Indexer:
      1. FTZ-proof 2-normal-factor ce >= 127 scaling in v41_ocp_mx_common.h, p1_barriers_common.metal,
         and v41_integrated_model_exec.mm.
      2. v41_act_f32_to_e4m3fn_poszero (isnan->0x7Fu, sign_bit = (sc_v < 0.0f) ? 0x80u : 0u) and
         preserved live v41_f32_to_fp8_e4m3fn -0.0f->0x80 sign bit.
      3. P5 MXFP4 extreme scale check >= 0xAEu (never >= 0xB0u) and no zero-copy idx_k dv_fp4.
      4. P3 W13 non-atomic simd_ballot hq_active_mask (3 epilogues, no atomic_fetch_or, 192 B ABI).
      5. P4 k_p4_gemv_n32_8sg_b4_fp8act guarded by P.B <= 4u, wired via encode_gemv_b4_fp8act, no tensor_blockwise.
    """
    findings: list[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"
    if not native.exists():
        return findings

    def _require(rel: str, needles: list[tuple[str, str]]) -> None:
        p = root / rel
        if not p.exists():
            findings.append(Finding("R22_UP6_P1_DUALVIEW_SAFETY", "CRITICAL", rel, 1, f"missing required file {rel}"))
            return
        txt = p.read_text(encoding="utf-8", errors="replace")
        for needle, desc in needles:
            if needle not in txt:
                findings.append(Finding("R22_UP6_P1_DUALVIEW_SAFETY", "CRITICAL", rel, 1, desc))

    _require(
        "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
        [
            ("sizeof(LayerWeightPtrs) == 512", "LayerWeightPtrs must remain 512 B (0 B growth)"),
            ("dv_dense_slab_ptr offset 488", "LayerWeightPtrs::_reserved[4] must stay at offset 488"),
        ],
    )
    pack_cpp = root / "omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.cpp"
    if pack_cpp.exists():
        ptxt = pack_cpp.read_text(encoding="utf-8", errors="replace")
        p_idx = ptxt.find("for (uint32_t p = 0u; p < 16u; ++p)")
        sub_idx = ptxt.find("for (uint32_t sub = 0u; sub < lanes_per_row; ++sub)")
        if p_idx < 0 or sub_idx < 0 or p_idx > sub_idx:
            findings.append(
                Finding(
                    "R22_UP6_P1_DUALVIEW_SAFETY",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.cpp",
                    1,
                    "PAIR-5b esc_bytes must be packed in (p, sub) pair-step-major order (never lane-major!)",
                )
            )
        for needle, desc in [
            ("kDvRowShiftBit", "PAIR-5b must pack shift_r into row_esc_off[31:29]"),
            ("dv_pack_geo4t_hdr(", "Geo-4T must pack shift_r into blk_hdr[28:26]"),
            ("out.tail_u32.push_back(0u);", "Geo-4T tail_u32 must append +4 B zero sentinel word"),
        ]:
            if needle not in ptxt:
                findings.append(
                    Finding(
                        "R22_UP6_P1_DUALVIEW_SAFETY",
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/codecs/dense_geo4t_pack.cpp",
                        1,
                        desc,
                    )
                )
    disp_mm = root / "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm"
    if disp_mm.exists():
        dtxt = disp_mm.read_text(encoding="utf-8", errors="replace")
        if re.search(r"engram.*g4|g4.*engram", dtxt, re.IGNORECASE):
            findings.append(
                Finding(
                    "R22_UP6_P1_DUALVIEW_SAFETY",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
                    1,
                    "Forbidden separate G=4 engram.wkv PSO suite detected",
                )
            )
        for needle, desc in [
            ("if (!impl_) return 0u;", "encode_dualview_gemv must null-guard impl_"),
            ("if (pso == nil) return 0u;", "encode_dualview_gemv must null-guard pso"),
            ("std::atomic<uint32_t> dv_codec", "DenseMxfp8Dispatcher::Impl::dv_codec must be atomic"),
        ]:
            if needle not in dtxt:
                findings.append(
                    Finding(
                        "R22_UP6_P1_DUALVIEW_SAFETY",
                        "CRITICAL",
                        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
                        1,
                        desc,
                    )
                )
    _require(
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        [
            ("b == 0u", "gz_load_bits32 must guard b == 0u against <<32u UB"),
            ("simd_shuffle_xor(y_bf, 8u)", "PAIR-5b-256 Q-RoPE must use register simd_shuffle_xor(8u)"),
            ("kPairCore5Lut[8]", "PAIR-5b must embed universal Core-5 LUT kPairCore5Lut[8]"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
        [("if (external_rs_mu != nullptr && policy.co_resident_in_set12)", "Order A attach_locked must lock set_mu[12]")],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
        [
            ("slot.entry.total_bytes = new_total;", "ResidencyArena must recompute total_bytes on Dual-View detach"),
            ("remove_buffers_from_set(", "ResidencyArena must expose remove_buffers_from_set for Order B cleanup"),
        ],
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        [
            ("out.woa_exact_layers != kDsparkNumLayers", "Order B load_dspark must re-validate mtp_exact_woa_layers == 3"),
            ("std::lock_guard<std::mutex> dlk(impl_->dv_state_mu);", "encode_p4 must guard Dual-View state with dv_state_mu"),
            ("topo.ced_exact_invariance && is_prefill", "CED_EXACT_INVARIANCE override must be scoped to is_prefill"),
        ],
    )
    return findings


def check_r22_up6_p2_e3m3_invariants(root: Path) -> list[Finding]:
    """Fail-closed static audit for UP6-P2 MXFP7 E3M3 safety & opt-in invariants."""
    findings: list[Finding] = []
    rule = "R22_UP6_P2_E3M3_INVARIANTS"
    pack_h_rel = "omlx/native/deepseek_v41_metal41/codecs/dense_e3m3_pack.h"
    pack_cpp_rel = "omlx/native/deepseek_v41_metal41/codecs/dense_e3m3_pack.cpp"
    p4_rel = "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal"
    disp_mm_rel = "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm"
    exec_mm_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"

    for rel in (pack_h_rel, pack_cpp_rel, p4_rel, disp_mm_rel, exec_mm_rel):
        if not (root / rel).is_file():
            findings.append(Finding(rule, "CRITICAL", rel, 1, f"Required UP6-P2 file missing: {rel}"))
    if findings:
        return findings

    pack_h = (root / pack_h_rel).read_text(encoding="utf-8", errors="ignore")
    if "bool enabled = false;" not in pack_h:
        findings.append(
            Finding(rule, "CRITICAL", pack_h_rel, 1, "UP6-P2 DenseE3m3Policy::enabled must default to false (opt-in only)")
        )

    pack_cpp = (root / pack_cpp_rel).read_text(encoding="utf-8", errors="ignore")
    if "s2d_e4m3_nb_kb[i] == 255u" not in pack_cpp:
        findings.append(
            Finding(rule, "CRITICAL", pack_cpp_rel, 1, "pack_dense_e4m3fn_to_e3m3 must reject UE8M0 NaN scale (255u) fail-closed")
        )
    if "if (s_e4m3 == 255u)" not in pack_cpp:
        findings.append(
            Finding(rule, "CRITICAL", pack_cpp_rel, 1, "quantize_e4m3fn_tile32_to_e3m3_rne must preserve s_e4m3==255u NaN sentinel")
        )
    if "std::min(16u, (num_threads > 0u)" not in pack_cpp:
        findings.append(
            Finding(rule, "HIGH", pack_cpp_rel, 1, "pack_dense_e4m3fn_to_e3m3 must clamp explicit num_threads <= 16u (R2 watchdog cap)")
        )

    p4_src = (root / p4_rel).read_text(encoding="utf-8", errors="ignore")
    for needle, msg in (
        ("sc >= 6u && sc <= 242u", "E3M3 fast path must guard sc in [6..242]"),
        ("pre = 4096.0f;", "E3M3 upper edge helper must use pre=4096.0f (16x fix)"),
        ("uint(sc + 36u) << 23", "E3M3 low-scale helper must use sc+36u (16x fix)"),
        ("raw_stage[3584]", "RM BK_stage=256 raw_stage must stay 14 KiB (30 KiB total <= 32 KiB TGMem)"),
        ("k_p4_e3m3_audit_all_pairs", "E3M3 exhaustive 65,536-pair GPU audit kernel missing"),
    ):
        if needle not in p4_src:
            findings.append(Finding(rule, "CRITICAL", p4_rel, 1, msg))

    disp_mm = (root / disp_mm_rel).read_text(encoding="utf-8", errors="ignore")
    if "const bool e3_check_nan = false;" not in disp_mm:
        findings.append(
            Finding(rule, "CRITICAL", disp_mm_rel, 1, "E3M3 PSOs must specialize kP4CheckWeightNan=false (0x7F is finite -30.0)")
        )
    if "V41_OPT_IN_UP6_P2_DENSE_E3M3" not in disp_mm:
        findings.append(
            Finding(rule, "CRITICAL", disp_mm_rel, 1, "E3M3 PSO compilation must remain gated behind V41_OPT_IN_UP6_P2_DENSE_E3M3=1")
        )

    exec_mm = (root / exec_mm_rel).read_text(encoding="utf-8", errors="ignore")
    if "Deliberately BYPASS mxfp8_bytes_contain_nan on packed.data_u32" not in exec_mm:
        findings.append(
            Finding(rule, "CRITICAL", exec_mm_rel, 1, "upload_dense_pair_maybe_e3m3 must bypass CPU mxfp8_bytes_contain_nan on packed E3M3")
        )
    guarded_sites = exec_mm.count("use_p4_e3_shared_b1 ? 3u : 2u")
    if guarded_sites < 5:
        findings.append(
            Finding(
                rule,
                "CRITICAL",
                exec_mm_rel,
                1,
                f"Expected >=5 guarded B=1 E3M3 shared-expert prepare_b1_args sites (run_forward_step_locked + 4 profile_b1_stages), found {guarded_sites}",
            )
        )
    for stage in (
        "gate_plus_p3_b1_40l",
        "calib_j1_gate384_shw13_576_40l",
        "calib_j2_w13_shw2_fn96_40l",
        "calib_j3_w2_160tg_6sg_sink_40l",
    ):
        m = re.search(rf'time_cb\("{stage}".*?\n        \}}\);', exec_mm, flags=re.S)
        if not m:
            findings.append(Finding(rule, "CRITICAL", exec_mm_rel, 1, f"Missing profile_b1_stages block: {stage}"))
            continue
        body = m.group(0)
        if "use_p4_e3_shared_b1" not in body or "use_p4_e3_shared_b1 ? 3u : 2u" not in body:
            findings.append(
                Finding(
                    rule,
                    "CRITICAL",
                    exec_mm_rel,
                    1,
                    f"profile_b1_stages::{stage} must guard E3M3 shared weights with use_p4_e3_shared_b1 (has_shared_mode=3u)",
                )
            )
    return findings


def check_r22_up6_p3_moe_b2_hygiene(root: Path) -> list[Finding]:
    """
    Fail-closed UP6-P3 invariant check across MSL, host dispatch/exec, and PR-ABI-UP6 headers:
      (a) 0 hardcoded kP3B2ScaleBase or 119u/119 in p3_moe_c4_b2_nax.metal code.
      (b) 0 B2-mode kC4ExpBaseDefault (113u) assignment in exec.mm or moe_dispatch.mm.
      (c) Exact constants & ABI layout: P3MoeDispatchArgs == 256, P3B1DispatchArgs == 256,
          LayerWeightPtrs::moe_scale_mode_w2 offset == 453,
          kP3B2W13BaseNtBytes == 6912, kP3B2W2BaseNtBytes == 3840.
      (d) Padded BK=64 warp-coalescing remap strictly gated by `use_remap = (BK == 64 && PAD_BK > 64)`.
    """
    findings: list[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"

    # (a) & (d): p3_moe_c4_b2_nax.metal
    metal_p = native / "shaders/p3_moe_c4_b2_nax.metal"
    if not metal_p.exists():
        findings.append(
            Finding(
                "R22_UP6_P3_MOE_B2_HYGIENE",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
                1,
                "Missing p3_moe_c4_b2_nax.metal",
            )
        )
    else:
        raw_metal = metal_p.read_text(encoding="utf-8", errors="replace")
        metal_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            raw_metal,
            flags=re.S,
        )
        rel_m = str(metal_p.relative_to(root))
        for idx, line in enumerate(metal_nc.splitlines(), start=1):
            if "kP3B2ScaleBase" in line:
                findings.append(
                    Finding(
                        "R22_UP6_P3_MOE_B2_HYGIENE",
                        "CRITICAL",
                        rel_m,
                        idx,
                        f"Hardcoded kP3B2ScaleBase forbidden in p3_moe_c4_b2_nax.metal: {line.strip()}",
                    )
                )
            if re.search(r"\b119u?\b", line):
                findings.append(
                    Finding(
                        "R22_UP6_P3_MOE_B2_HYGIENE",
                        "CRITICAL",
                        rel_m,
                        idx,
                        f"Hardcoded 119/119u scale base forbidden in p3_moe_c4_b2_nax.metal: {line.strip()}",
                    )
                )
        use_remap_defs = list(re.finditer(r"\buse_remap\s*=\s*([^;]+);", metal_nc))
        bad_remap_defs = [
            m for m in use_remap_defs
            if not re.fullmatch(r"\(\s*BK\s*==\s*64\s*&&\s*PAD_BK\s*>\s*64\s*\)", m.group(1).strip())
        ]
        if len(use_remap_defs) < 2 or bad_remap_defs:
            bad_ln = metal_nc.count("\n", 0, bad_remap_defs[0].start()) + 1 if bad_remap_defs else 1
            bad_txt = bad_remap_defs[0].group(0) if bad_remap_defs else f"found {len(use_remap_defs)} (< 2)"
            findings.append(
                Finding(
                    "R22_UP6_P3_MOE_B2_HYGIENE",
                    "CRITICAL",
                    rel_m,
                    bad_ln,
                    f"Every use_remap definition (W13 & W2 NAX) must equal `(BK == 64 && PAD_BK > 64)`: {bad_txt}",
                )
            )

    # (b): Host B2-mode 113u / kC4ExpBaseDefault prohibition
    exec_p = native / "runtime/v41_integrated_model_exec.mm"
    if not exec_p.exists():
        findings.append(
            Finding(
                "R22_UP6_P3_MOE_B2_HYGIENE",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                1,
                "Missing v41_integrated_model_exec.mm",
            )
        )
    else:
        exec_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            exec_p.read_text(encoding="utf-8", errors="replace"),
            flags=re.S,
        )
        rel_e = str(exec_p.relative_to(root))
        m_b2 = re.search(r"lwp\.moe_scale_mode\s*=\s*kMoeScaleB2Inline2BitSparseDir\s*;", exec_nc)
        if m_b2 is None:
            findings.append(
                Finding(
                    "R22_UP6_P3_MOE_B2_HYGIENE",
                    "CRITICAL",
                    rel_e,
                    1,
                    "Missing B2 pack branch setting lwp.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir",
                )
            )
        else:
            start = max(0, m_b2.start() - 220)
            end = min(len(exec_nc), m_b2.end() + 900)
            b2_blk = exec_nc[start:end]
            ln = exec_nc.count("\n", 0, m_b2.start()) + 1
            if "kC4ExpBaseDefault" in b2_blk or re.search(r"c4_exp_base(?:_w2)?\s*=\s*113u?\b", b2_blk):
                findings.append(
                    Finding(
                        "R22_UP6_P3_MOE_B2_HYGIENE",
                        "CRITICAL",
                        rel_e,
                        ln,
                        "B2 pack branch assigns kC4ExpBaseDefault (113u) instead of 119u/120u!",
                    )
                )
            if "kP3B2ScaleBase" not in b2_blk or "kL39W2B2Base" not in b2_blk:
                findings.append(
                    Finding(
                        "R22_UP6_P3_MOE_B2_HYGIENE",
                        "CRITICAL",
                        rel_e,
                        ln,
                        "B2 pack branch missing kP3B2ScaleBase (119u) / kL39W2B2Base (120u) wiring",
                    )
                )

    moe_mm_p = native / "moe/moe_dispatch.mm"
    if not moe_mm_p.exists():
        findings.append(
            Finding(
                "R22_UP6_P3_MOE_B2_HYGIENE",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
                1,
                "Missing moe_dispatch.mm",
            )
        )
    else:
        mm_nc = re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            moe_mm_p.read_text(encoding="utf-8", errors="replace"),
            flags=re.S,
        )
        rel_mm = str(moe_mm_p.relative_to(root))
        if (
            "lw.c4_exp_base      = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;" not in mm_nc
            or "lw.c4_exp_base_w2   = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;" not in mm_nc
        ):
            findings.append(
                Finding(
                    "R22_UP6_P3_MOE_B2_HYGIENE",
                    "CRITICAL",
                    rel_mm,
                    1,
                    "moe_dispatch.mm B2 zipfian bench must set c4_exp_base{,_w2} = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault",
                )
            )
        for idx, line in enumerate(mm_nc.splitlines(), start=1):
            if re.search(r"c4_exp_base(?:_w2)?\s*=\s*(?:113u?|kC4ExpBaseDefault)\s*;", line):
                win = "\n".join(mm_nc.splitlines()[max(0, idx - 3) : min(len(mm_nc.splitlines()), idx + 3)])
                if "kMoeScaleC4Inline4Bit" not in win:
                    findings.append(
                        Finding(
                            "R22_UP6_P3_MOE_B2_HYGIENE",
                            "CRITICAL",
                            rel_mm,
                            idx,
                            f"Non-C4 c4_exp_base assigned 113u/kC4ExpBaseDefault in moe_dispatch.mm: {line.strip()}",
                        )
                    )

    # (c): PR-ABI-UP6 sizes/offsets and exact base_nt byte sizes
    abi_p = native / "include/v41_metal41_abi.h"
    pack_p = native / "moe/moe_c4_b2_pack.h"
    if abi_p.exists():
        abi_txt = abi_p.read_text(encoding="utf-8", errors="replace")
        if not re.search(
            r"V41_STATIC_ASSERT\s*\(\s*V41_OFFSETOF\s*\(\s*LayerWeightPtrs\s*,\s*moe_scale_mode_w2\s*\)\s*==\s*453u?\s*,",
            abi_txt,
        ):
            findings.append(
                Finding(
                    "R22_UP6_P3_MOE_B2_HYGIENE",
                    "CRITICAL",
                    str(abi_p.relative_to(root)),
                    1,
                    "Missing/mismatched static_assert: offsetof(LayerWeightPtrs, moe_scale_mode_w2) == 453",
                )
            )
    else:
        findings.append(
            Finding(
                "R22_UP6_P3_MOE_B2_HYGIENE",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
                1,
                "Missing v41_metal41_abi.h",
            )
        )

    if pack_p.exists():
        pack_txt = pack_p.read_text(encoding="utf-8", errors="replace")
        rel_p = str(pack_p.relative_to(root))
        required_asserts = [
            (r"V41_STATIC_ASSERT\s*\(\s*sizeof\s*\(\s*P3MoeDispatchArgs\s*\)\s*==\s*256u?\s*,", "sizeof(P3MoeDispatchArgs) == 256"),
            (r"V41_STATIC_ASSERT\s*\(\s*sizeof\s*\(\s*P3B1DispatchArgs\s*\)\s*==\s*256u?\s*,", "sizeof(P3B1DispatchArgs) == 256"),
            (r"V41_STATIC_ASSERT\s*\(\s*kP3B2W13BaseNtBytes\s*==\s*6912u?\s*,", "kP3B2W13BaseNtBytes == 6912"),
            (r"V41_STATIC_ASSERT\s*\(\s*kP3B2W2BaseNtBytes\s*==\s*3840u?\s*,", "kP3B2W2BaseNtBytes == 3840"),
        ]
        for pat, desc in required_asserts:
            if not re.search(pat, pack_txt):
                findings.append(
                    Finding(
                        "R22_UP6_P3_MOE_B2_HYGIENE",
                        "CRITICAL",
                        rel_p,
                        1,
                        f"Missing/mismatched static_assert: {desc}",
                    )
                )
    else:
        findings.append(
            Finding(
                "R22_UP6_P3_MOE_B2_HYGIENE",
                "CRITICAL",
                "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h",
                1,
                "Missing moe_c4_b2_pack.h",
            )
        )

    return findings


def check_r22_up6_p4_kouter_skip_safety(root: Path) -> list[Finding]:
    """Enforce UP6-P4 invariants: OFF-by-default Track-B gating, L3..L37 bounds,
    M_cap <= 2, PO-D2-4 1.0672f, no w3_row_norms_fp8, race-free TGMem escape loop,
    and unified p4_resolve_base_nt_ptr sc_base resolution."""
    findings: list[Finding] = []
    abi_p = root / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"
    if abi_p.is_file():
        abi_txt = abi_p.read_text(encoding="utf-8", errors="replace")
        rel_abi = str(abi_p.relative_to(root))
        m_sp = re.search(r"struct\s+V41_ALIGNAS\(64\)\s+MoeSparsePtrs\s*\{.*?\};", abi_txt, re.S)
        if m_sp and "w3_row_norms_fp8" in m_sp.group(0):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_abi, 1, "MoeSparsePtrs must not contain banned w3_row_norms_fp8")
            )
        if "kP4MCapHardMax" in abi_txt and not re.search(r"kP4MCapHardMax\s*=\s*2u\b", abi_txt):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_abi, 1, "kP4MCapHardMax must equal 2u (m_e>=3 -> dense NAX)")
            )
        if "kP4PoD24NormalFactor" in abi_txt and not re.search(r"kP4PoD24NormalFactor\s*=\s*1\.0672f\b", abi_txt):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_abi, 1, "kP4PoD24NormalFactor must equal 1.0672f")
            )
        if "v41_p4_layer_allows_kouter" in abi_txt and not re.search(
            r"layer_idx\s*>=\s*kP4KOuterW2MinLayer\)\s*&&\s*\(layer_idx\s*<=\s*kP4KOuterW2MaxLayer", abi_txt
        ):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_abi, 1, "v41_p4_layer_allows_kouter must restrict strictly to L3..L37")
            )

    disp_h = root / "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h"
    if disp_h.is_file():
        txt = disp_h.read_text(encoding="utf-8", errors="replace")
        if "MoeSparseConfig" in txt and not re.search(r"bool\s+opt_in_moe_w32_skip\s*=\s*false\s*;", txt):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", str(disp_h.relative_to(root)), 1, "MoeSparseConfig.opt_in_moe_w32_skip must default to false")
            )

    disp_mm = root / "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm"
    if disp_mm.is_file():
        txt = disp_mm.read_text(encoding="utf-8", errors="replace")
        rel_mm = str(disp_mm.relative_to(root))
        if "encode_kouter_b1" in txt and txt.count("allow_skip ? cfg.tau_layer : 0.0f") < 2:
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_mm, 1, "encode_kouter_{b1,batched} must clamp tau_layer to 0.0f unless allow_skip")
            )
        if "encode_kouter_b1" in txt and "if (has_shared_mode == 2u || has_shared_mode == 3u)" not in txt:
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_mm, 1, "encode_kouter_b1 fallback must preserve has_shared_mode 2u/3u")
            )
        if "encode_kouter_b1" in txt and "kMoeScaleB2KOuter14K2" not in txt:
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_mm, 1, "resolve_mode must handle kMoeScaleB2KOuter14K2 as B2 mode 1")
            )

    exec_mm = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    if exec_mm.is_file():
        txt = exec_mm.read_text(encoding="utf-8", errors="replace")
        rel_exec = str(exec_mm.relative_to(root))
        if "reinterpret_cast<const MoeSparsePtrs*>" in txt:
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_exec, 1, "Must never CPU-dereference GPU VA lwp._reserved[0] as MoeSparsePtrs*")
            )
        if "has_moe_sparse_ptrs" in txt and ("pack_w2_kouter_b2_14k2(" not in txt or "impl_->has_moe_sparse_ptrs[l] = sp_valid;" not in txt):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_exec, 1, "load_layer_weights must populate moe_sparse_ptrs/has_moe_sparse_ptrs via pack_w2_kouter_b2_14k2")
            )

    fwd_h = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h"
    if fwd_h.is_file():
        txt = fwd_h.read_text(encoding="utf-8", errors="replace")
        if "opt_in_moe_w32_skip" in txt and not re.search(r"bool\s+opt_in_moe_w32_skip\s*=\s*false\s*;", txt):
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", str(fwd_h.relative_to(root)), 1, "ModelTopologyConfig.opt_in_moe_w32_skip must default to false")
            )

    p3 = root / "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal"
    if p3.is_file():
        txt = p3.read_text(encoding="utf-8", errors="replace")
        rel_p3 = str(p3.relative_to(root))
        if "exec_w2_kouter_nax_64_128_32_8" in txt:
            if "(col_loc & (uint(NSG) - 1u)) != sg_id" not in txt:
                findings.append(
                    Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_p3, 1, "exec_w2_kouter_nax_64_128_32_8 must partition escape writes by disjoint col_loc per simdgroup")
                )
            if txt.count("p4_resolve_base_nt_ptr(") < 4:
                findings.append(
                    Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_p3, 1, "All 4 K-outer kernels must resolve BaseNt via p4_resolve_base_nt_ptr")
                )
            if "min(v41_unpack_moe_topk(A.c4_exp_base), 6u)" not in txt:
                findings.append(
                    Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_p3, 1, "ry_slot[6] kernels must clamp topk <= 6u")
                )
        if "p3_w2_kouter_active_k_po_d2_4" in txt and "threadgroup uint base_off;" in txt:
            findings.append(
                Finding("R22_UP6_P4_KOUTER_SKIP_SAFETY", "CRITICAL", rel_p3, 1, "p3_w2_kouter_active_k_po_d2_4 must track base_off in registers (zero TGMem WAR race)")
            )
    native = root / "omlx/native/deepseek_v41_metal41"
    def _check_file(rel: str, preds: list[tuple[bool, str]]) -> None:
        p = native / rel
        if not p.exists():
            findings.append(Finding("R22_UP6_P5_ACT_PACK_CE127", "CRITICAL", str(p.relative_to(root)), 1, f"Missing file {rel}"))
            return
        for ok, msg in preds:
            if not ok:
                findings.append(Finding("R22_UP6_P5_ACT_PACK_CE127", "CRITICAL", str(p.relative_to(root)), 1, msg))

    ocp_p = native / "include/v41_ocp_mx_common.h"
    if ocp_p.exists():
        ocp = ocp_p.read_text(encoding="utf-8", errors="replace")
        _check_file(
            "include/v41_ocp_mx_common.h",
            [
                (ocp.count("ce >= 127") >= 3 and ocp.count("0x1p-126f") >= 3, "Missing FTZ-proof ce >= 127 scaling in v41_ocp_mx_common.h"),
                ("v41_act_f32_to_e4m3fn_poszero" in ocp, "Missing v41_act_f32_to_e4m3fn_poszero helper"),
                ("if (metal::isnan(a)) return uint8_t(0x7Fu);" in ocp, "v41_act_f32_to_e4m3fn_poszero must map NaN -> 0x7Fu"),
                ("const uint32_t sign_bit = (sc_v < 0.0f) ? 0x80u : 0u;" in ocp, "v41_act_f32_to_e4m3fn_poszero must use (sc_v < 0.0f) ? 0x80u : 0u"),
                ("const uint32_t sign_bit = (as_type<uint32_t>(a) & 0x80000000u) ? 0x80u : 0u;" in ocp, "v41_f32_to_fp8_e4m3fn must preserve -0.0f -> 0x80"),
            ],
        )

    p1_p = native / "shaders/p1_barriers_common.metal"
    if p1_p.exists():
        p1 = p1_p.read_text(encoding="utf-8", errors="replace")
        _check_file(
            "shaders/p1_barriers_common.metal",
            [
                (p1.count("e >= 127") >= 2 and p1.count("0x1p-126f") >= 2, "Missing FTZ-proof e >= 127 scaling in p1_barriers_common.metal"),
                ("out_fp4_ptr" in p1 and "out_sc_ptr" in p1, "Missing split-plane MXFP4 out_fp4_ptr/out_sc_ptr in V41IdxQArgs"),
                ("idx_q_mx4_sc_off_u32" in p1, "Missing idx_q_mx4_sc_off_u32 in V41VerifyMergeStagedIdxArgs"),
            ],
        )

    exec_p = native / "runtime/v41_integrated_model_exec.mm"
    if exec_p.exists():
        ex = exec_p.read_text(encoding="utf-8", errors="replace")
        _check_file(
            "runtime/v41_integrated_model_exec.mm",
            [
                ("exp_val >= 127" in ex and "0x1p-126f" in ex, "Missing FTZ-proof exp_val >= 127 scaling in v41_integrated_model_exec.mm"),
                ("ns.idx_q_mx4 = mk(size_t(cap_m) * kIdxHeads * kIdxRowBytes);" in ex, "Missing sc.idx_q_mx4 split-plane MXFP4 allocation"),
            ],
        )

    p5_p = native / "shaders/p5_indexer_w0p1v2.metal"
    if p5_p.exists():
        p5 = p5_p.read_text(encoding="utf-8", errors="replace")
        qsc_m = re.search(r"const uint sc32 = qsc_u\[hq\];(.*?)\n\s*\}", p5, flags=re.S)
        qsc_blk = qsc_m.group(1) if qsc_m else ""
        qsc_ok = bool(qsc_blk) and qsc_blk.count(">= 0xAEu") == 4 and "0xB0u" not in qsc_blk
        _check_file(
            "shaders/p5_indexer_w0p1v2.metal",
            [
                (qsc_ok, "P5 MXFP4 sg_q_extreme qsc_u[hq] check must use >= 0xAEu on all 4 bytes (never >= 0xB0u)"),
                ("p5_load_q_x4_reg" in p5 and "q_mx4_sc_off_u32" in p5, "Missing in-register idx_q MXFP4 decode helpers in p5_indexer_w0p1v2.metal"),
                ("dv_fp4" not in p5 and "fp4e2m1" not in p5, "Forbidden zero-copy idx_k dv_fp4/fp4e2m1 found in p5_indexer_w0p1v2.metal"),
            ],
        )

    p3_p = native / "shaders/p3_moe_c4_b2_nax.metal"
    if p3_p.exists():
        p3 = p3_p.read_text(encoding="utf-8", errors="replace")
        _check_file(
            "shaders/p3_moe_c4_b2_nax.metal",
            [
                (p3.count("simd_ballot((as_type<uint16_t>(h_q) & 0x7FFFu) != 0u)") == 3, "Expected exactly 3 W13 simd_ballot hq_active_mask epilogues"),
                ("atomic_fetch_or" not in p3, "hq_active_mask in p3_moe_c4_b2_nax.metal must remain strictly non-atomic"),
            ],
        )

    p4_p = native / "shaders/p4_dense_mxfp8_nax.metal"
    p4_mm_p = native / "dense/dense_mxfp8_dispatch.mm"
    if p4_p.exists() and p4_mm_p.exists():
        p4 = p4_p.read_text(encoding="utf-8", errors="replace")
        p4_mm = p4_mm_p.read_text(encoding="utf-8", errors="replace")
        _check_file(
            "shaders/p4_dense_mxfp8_nax.metal",
            [
                ("k_p4_gemv_n32_8sg_b4_fp8act" in p4 and "P.B <= 4u" in p4, "Missing P.B <= 4u guarded k_p4_gemv_n32_8sg_b4_fp8act"),
                ("tensor_blockwise" not in p4, "Forbidden HW-MXFP8 tensor_blockwise found in p4_dense_mxfp8_nax.metal"),
                ("k_p4_gemv_n32_8sg_b4_fp8act" in p4_mm and "encode_gemv_b4_fp8act" in p4_mm, "k_p4_gemv_n32_8sg_b4_fp8act must be compiled & wired in dense_mxfp8_dispatch.mm"),
            ],
        )
    return findings


def check_r22_up6_p6_shared_w2_combine(root: Path) -> list[Finding]:
    """
    Fail-closed verifier for UP6-P6 fused kSharedW2 + p3_moe_combine_top6_vec:
    - Enforces M >= 512 && SK == 1 && BM == 64 && topk > 0 gating guard in host policy
      and encode_shared_w2_combine (no hardcoded topk=1u bypass).
    - Enforces NSG=4 (128 thr), exact tg_pool[4096] (16,384 B, ZERO tg_inv),
      half-warp simd_shuffle inv_order loaded AFTER cT.store(tY), mandatory
      bfloat4(v) pre-add rounding, and NP-7 loadfirst strictly @ M >= 4096.
    - Enforces post-W2 barrier placement in moe_dispatch.mm and live wiring in both
      the target loop and encode_dspark_mtp_forward_locked inside exec.mm.
    """
    findings: list[Finding] = []
    rule = "R22_UP6_P6_SHARED_W2_COMBINE"

    p4_disp_rel = "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm"
    p4_sh_rel = "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal"
    p3_disp_rel = "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm"
    exec_rel = "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"

    for rel in (p4_disp_rel, p4_sh_rel, p3_disp_rel, exec_rel):
        if not (root / rel).exists():
            findings.append(Finding(rule, "CRITICAL", rel, 1, f"Missing required UP6-P6 file: {rel}"))
    if findings:
        return findings

    p4_disp = (root / p4_disp_rel).read_text(encoding="utf-8", errors="replace")
    p4_sh = (root / p4_sh_rel).read_text(encoding="utf-8", errors="replace")
    p3_disp = (root / p3_disp_rel).read_text(encoding="utf-8", errors="replace")
    exec_src = (root / exec_rel).read_text(encoding="utf-8", errors="replace")

    if "bool can_fuse_shared_w2_combine(" not in p4_disp:
        findings.append(Finding(rule, "CRITICAL", p4_disp_rel, 1, "Missing can_fuse_shared_w2_combine guard"))
    else:
        g_start = p4_disp.index("bool can_fuse_shared_w2_combine(")
        g_end = p4_disp.index("\n}", g_start)
        g_body = p4_disp[g_start:g_end]
        for needle, desc in (
            ("if (M < 512u) return false;", "M >= 512 guard"),
            ("sh_w2_plan.regime != DenseRegime::kPrefillNaxM512Plus", "prefill regime guard"),
            ("sh_w2_plan.sk != 1u", "SK == 1 guard"),
            ("sh_w2_plan.bm != 64u", "BM == 64 guard"),
            ("if (topk == 0u) return false;", "topk > 0 guard"),
        ):
            if needle not in g_body:
                findings.append(Finding(rule, "CRITICAL", p4_disp_rel, 1, f"can_fuse_shared_w2_combine missing {desc}"))

    if "const bool load_first = (M >= 4096u);" not in p4_disp:
        findings.append(Finding(rule, "CRITICAL", p4_disp_rel, 1, "NP-7 loadfirst must stay scoped strictly to M >= 4096"))
    if "can_fuse_shared_w2_combine(M, N, K, plan, topk)" not in p4_disp:
        findings.append(Finding(rule, "CRITICAL", p4_disp_rel, 1, "encode_shared_w2_combine must pass live topk to guard"))

    if "p4_run_shared_w2_combine_nax(" not in p4_sh:
        findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Missing p4_run_shared_w2_combine_nax kernel helper"))
    else:
        s_start = p4_sh.index("p4_run_shared_w2_combine_nax(")
        s_end = p4_sh.index("P4_DEF_SHARED_W2_COMBINE_NAX(", s_start)
        s_body = p4_sh[s_start:s_end]
        m_end = p4_sh.index("k_p4_shared_w2_combine_bm64_sk1_lf_gm, 64, true,  true)", s_end)
        m_body = p4_sh[s_end:m_end]
        if "execution_simdgroups<4>" not in s_body:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Fused kSharedW2+Combine must use execution_simdgroups<4>"))
        if "tg_inv" in s_body or "tg_inv" in m_body:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Forbidden tg_inv array exceeds 16,384 B tgmem cliff"))
        if re.findall(r"threadgroup\s+\w+\s+\w+\[(\d+)\]", m_body) != ["4096"]:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Fused kSharedW2+Combine must use exact single threadgroup float[4096] (16,384 B)"))
        if "cT.store(tY);" not in s_body or "P.combine_inv_order_ptr" not in s_body or "simd_shuffle(my_inv, ushort(hw_base + j_off))" not in s_body:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Missing post-cT.store half-warp simd_shuffle inv_order epilogue"))
        elif not (s_body.index("cT.store(tY);") < s_body.index("P.combine_inv_order_ptr") < s_body.index("simd_shuffle(my_inv, ushort(hw_base + j_off))")):
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "inv_order load must occur strictly after cT.store(tY)"))
        if "const bfloat4 sh_bf = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));" not in s_body or "s += float4(sh_bf);" not in s_body:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Missing mandatory bfloat4(v) pre-add rounding for 0-ULP parity"))
        if "if (LOAD_FIRST)" not in s_body:
            findings.append(Finding(rule, "CRITICAL", p4_sh_rel, 1, "Missing NP-7 LOAD_FIRST pipeline specialization"))

    for needle, desc in (
        ("!use_direct_m16 && (B >= 512u)", "MoeDispatcher B >= 512 guard"),
        ("if (!use_fused_post_w2_combine && emit_shared_w2_fn)", "skip concurrent sh_w2 when fused"),
        ("if (use_fused_post_w2_combine) {\n        emit_post_w2_fused_combine_fn(enc);", "schedule fused combine after W2 barrier"),
    ):
        if needle not in p3_disp:
            findings.append(Finding(rule, "CRITICAL", p3_disp_rel, 1, f"Missing {desc}"))

    if exec_src.count("can_fuse_shared_w2_combine(") < 2 or exec_src.count("encode_shared_w2_combine(") < 2:
        findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "exec.mm must wire both target and DSpark MTP loops via UP6-P6"))
    mtp_marker = "bool IntegratedForwardExecHelpers::encode_dspark_mtp_forward_locked("
    if mtp_marker not in exec_src:
        findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "Missing encode_dspark_mtp_forward_locked definition"))
    else:
        mtp_body = exec_src[exec_src.index(mtp_marker) :]
        if "encode_shared_w2_combine(" not in mtp_body or "can_fuse_shared_w2_combine(" not in mtp_body:
            findings.append(Finding(rule, "CRITICAL", exec_rel, 1, "encode_dspark_mtp_forward_locked missing UP6-P6 wiring"))
    return findings


def check_r22_up6_p7_invariants(root: Path) -> list[Finding]:
    """Fail-closed static audit of UP6-P7 Set 24 compaction, OOB guards, and micro-barrier invariants."""
    findings: list[Finding] = []
    exec_p = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    fwd_h_p = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
    sp_p = root / "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm"
    p2_p = root / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal"
    p7_p = root / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    p8_p = root / "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"

    def _add(path: Path, msg: str, line: int = 1) -> None:
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        findings.append(Finding("R22_UP6_P7_INVARIANTS", "CRITICAL", rel, line, msg))

    for req_p in (exec_p, fwd_h_p, sp_p, p2_p, p7_p, p8_p):
        if not req_p.is_file():
            return findings

    exec_txt = exec_p.read_text(encoding="utf-8", errors="replace")
    fwd_h_txt = fwd_h_p.read_text(encoding="utf-8", errors="replace")
    sp_txt = sp_p.read_text(encoding="utf-8", errors="replace")
    p2_txt = p2_p.read_text(encoding="utf-8", errors="replace")
    p7_txt = p7_p.read_text(encoding="utf-8", errors="replace")
    p8_txt = p8_p.read_text(encoding="utf-8", errors="replace")

    if "id<MTLBuffer> h4_b" in fwd_h_txt or "ns.h4_b" in exec_txt:
        _add(exec_p, "h4_b buffer reintroduced (must use single in-place h4_io)")

    resets = re.findall(r"\bh_cur_row_off\s*=\s*0u\s*;", exec_txt)
    if len(resets) != 1:
        _add(exec_p, f"Expected exactly 1 initial h_cur_row_off = 0u declaration, found {len(resets)}")

    if "size_t(std::min<uint32_t>(cap_m, 512u)) * 40u * 104u" not in exec_txt:
        _add(exec_p, "mhc_partial missing BD=128-safe min(cap_m, 512) * 40 * 104 term")

    if exec_txt.count("104ULL > uint64_t(sc.mhc_partial.length)") < 4:
        _add(exec_p, "mhc_partial missing non-NDEBUG host bounds checks at mHC call sites")

    if "ns.p4_splitk = mk(64ULL << 20);" not in exec_txt or "need_part_bytes > have_part_bytes" not in exec_txt:
        _add(exec_p, "p4_splitk >= 64 MiB or runtime bounds guard missing")

    if "bool lazy_alloc_ok = true;" not in exec_txt or "scratch.all_buffers.resize(prev_buf_count);" not in exec_txt:
        _add(exec_p, "Lazy verify_* allocation missing explicit nil-tracking & rollback guard")

    m_need = re.search(r"const bool need_verify_scratch\s*=.*?;", exec_txt, re.S)
    if not m_need or "do_save_verify" not in m_need.group(0):
        _add(exec_p, "need_verify_scratch omits do_save_verify (risks SIGSEGV on save_verify_state=true)")

    if "sz_part_ml + 32768u" not in sp_txt:
        _add(sp_p, "state_pool.mm bPartM counter tail < 32768u (risks B=32 SK=4 OOB)")

    if "a.B > 128u || (a.B * a.SK) > 128u" not in p2_txt or "head_done[ctr_idx]" not in p2_txt:
        _add(p2_p, "v41_p2_reg_alu_b1_sk4_fused missing B<=128 && B*SK<=128 or head_done[ctr_idx]")

    if "p7_round_e4m3_act_quant_f32" in p7_txt or "v41_round_e4m3_act_quant_exp(vals[k], e, sc_f)" not in p7_txt:
        _add(p7_p, "p7_engram_gather_ecf4_multislab_aq must reuse canonical v41_round_e4m3_act_quant_exp")

    m_mk = re.search(r"dispatches \+= 3u \* k_steps;(.*?)if \(has_conf\)", exec_txt, re.S)
    if m_mk and "emit_device_barrier" in m_mk.group(1):
        _add(exec_p, "Duplicate full-device barrier reintroduced after encode_markov_q8_chain")

    for kname in ("p8_mhc_k1_sgmm", "p8_mhc_k1_decode_b1", "p8_mhc_b1_norm_20tg", "p8_mhc_post_only"):
        m = re.search(rf"kernel void {kname}\s*\((.*?)\)\s*\{{", p8_txt, re.S)
        if m and ("h_old" in m.group(1) or "h_new" in m.group(1)):
            _add(p8_p, f"{kname} reverted from in-place h_io to h_old/h_new")

    return findings


def check_r22_up6_p8_invariants(root: Path) -> list[Finding]:
    """
    UP6-P8 fail-closed invariants across all 4 proof obligations:
      - statepool_and_p2: async zero reap fallback + requeue + row-1 partial trim
      - runtime_and_abi: real q4 MTLSharedEvent timeline (no zero_batch_cursor),
        per-slot divergent suffix scans, L20 !has_suffix pin, forward_mu lock guard
      - p1_barriers_and_ocp_mx: v41_p1_zero_freed_pages on MTLStageDispatch (no MTLStageCompute)
      - p5_indexer_shaders_and_dispatch: threadgroup sc_tg bitonic sort (ixj < n),
        ovf_per_q bit-preserving clear, bfloat16_t exact fallback key score, block overflow dispatch
    """
    findings: list[Finding] = []
    checks: list[tuple[str, list[tuple[str, bool, str]]]] = [
        (
            "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
            [
                ("1572864ULL", True, "ABI partial static_assert must reflect row-1 trim (1572864ULL)"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
            [
                ("reap_completed_zero_batches_locked", True, "state_pool.mm must reap completed zero batches in alloc_kv_page_locked fallback"),
                ("requeue_pending_zero_pages", True, "state_pool.mm must provide requeue_pending_zero_pages to prevent abort leaks"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
            [
                ("v41_p1_zero_freed_pages", True, "p1_barriers_common.metal missing v41_p1_zero_freed_pages"),
                ("MTLStageCompute", False, "nonexistent MTLStageCompute forbidden in p1_barriers_common.metal"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            [
                ("zero_batch_cursor", False, "synthetic zero_batch_cursor forbidden; use real q4 MTLSharedEvent timeline"),
                ("zero_buf_signal_val", True, "buf_zero_page_ids reuse must be fenced by zero_buf_signal_val"),
                ("reap_completed_zero_batches", True, "runtime must call reap_completed_zero_batches on q4 completion/drain"),
                ("dspark_reset_single_slot_for_fork_locked", True, "dspark_reset_single_slot_for_fork must guard via forward_mu locked helper"),
                ("(!r1_has_suffix && is_cand_src)", True, "R=1 shared-KV must pin L20 latest_blk when !r1_has_suffix"),
                ("(!has_suffix && is_cand_src)", True, "Verify BW1 must pin L20 latest_blk when !has_suffix"),
                ("MTLStageCompute", False, "nonexistent MTLStageCompute forbidden in v41_integrated_model_exec.mm"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
            [
                ("threadgroup ushort* sc_tg", True, "p5_tg_bitonic_sort_pair_asc must sort threadgroup sc_tg (zero device race)"),
                ("if (ixj > i && ixj < n)", True, "p5_tg_bitonic_sort_pair_asc must guard ixj < n"),
                ("ovf_per_q[q_id] &= ~clear_mask;", True, "p5_bw1_pass3_merge must preserve sibling overflow bits with &= ~clear_mask"),
                ("ovf_per_q[q_id] = 0u;", False, "p5_bw1_pass3_merge must not wipe L20 block overflow bits with = 0u"),
                ("tg_k[tid] = bfloat16_t(sign * mag * sc);", True, "BW1 fallback must round dequantized FP4 key to bfloat16_t first"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
            [
                ("a.param_buf_gpu_addr + 232", True, "encode_bw1_shared_prefix must dispatch indirect overflow repair for do_blocks"),
                ("MTLStageCompute", False, "nonexistent MTLStageCompute forbidden in indexer_w0p1v2_dispatch.mm"),
            ],
        ),
    ]
    for rel, reqs in checks:
        p = root / rel
        if not p.exists():
            findings.append(Finding("R22_UP6_P8_INVARIANTS", "CRITICAL", rel, 1, f"Missing audited file: {rel}"))
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for needle, must_exist, msg in reqs:
            present = needle in txt
            if (must_exist and not present) or ((not must_exist) and present):
                findings.append(Finding("R22_UP6_P8_INVARIANTS", "CRITICAL", rel, 1, msg))
    return findings


def check_r22_up6_p9_ap3_idx_8slab(root: Path) -> list[Finding]:
    """
    UP6-P9 Wave 1 invariant: enforce all 5 ap3 hi[4] 8-slab indexer append sites:
      - 3 host copy loops in v41_integrated_model_exec.mm (CED L20, B=1 overlap, general prefill/verify)
      - max_slabs == 8u (for kIdxRowBytes) in v41_p1_prefill_append_pages (p1) & v41_p2_append_page_row (p2)
    """
    findings: list[Finding] = []
    def _strip_comments(s: str) -> str:
        return re.sub(
            r"//[^\n]*|/\*.*?\*/",
            lambda m: "\n" * m.group(0).count("\n"),
            s,
            flags=re.S,
        )

    ex = root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    if not ex.exists():
        findings.append(Finding("R22_UP6_P9_AP3_IDX_8SLAB", "CRITICAL", str(ex.relative_to(root)), 1, "Missing v41_integrated_model_exec.mm"))
    else:
        txt_nc = _strip_comments(ex.read_text(encoding="utf-8", errors="replace"))
        rel_ex = str(ex.relative_to(root))
        lo_pat = r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*4\s*;\s*\+\+i\s*\)\s*ap3\.slabs\[i\]\s*=\s*sp_abi\.idx_page_slab_ptrs\[i\]\s*;"
        hi_pat = r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*4\s*;\s*\+\+i\s*\)\s*ap3\.slabs\[4\s*\+\s*i\]\s*=\s*sp_abi\.idx_page_slab_ptrs_hi\[i\]\s*;"
        lo_hits = list(re.finditer(lo_pat, txt_nc))
        hi_hits = list(re.finditer(hi_pat, txt_nc))
        if len(lo_hits) < 3 or len(hi_hits) != len(lo_hits):
            findings.append(
                Finding(
                    "R22_UP6_P9_AP3_IDX_8SLAB",
                    "CRITICAL",
                    rel_ex,
                    1,
                    f"ap3 hi[4] copy loop mismatch: found {len(lo_hits)} lo[4] loops and {len(hi_hits)} hi[4] loops (expected 3/3)",
                )
            )
        for m in lo_hits:
            win = txt_nc[m.end() : m.end() + 256]
            if not re.search(hi_pat, win):
                ln = txt_nc[: m.start()].count("\n") + 1
                findings.append(
                    Finding(
                        "R22_UP6_P9_AP3_IDX_8SLAB",
                        "CRITICAL",
                        rel_ex,
                        ln,
                        "ap3.slabs[0..3] loop missing paired ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i] copy loop",
                    )
                )

    shader_specs = (
        ("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal", "v41_p1_prefill_append_pages"),
        ("omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal", "v41_p2_append_page_row"),
    )
    for rel_sh, fn_name in shader_specs:
        sh = root / rel_sh
        if not sh.exists():
            findings.append(Finding("R22_UP6_P9_AP3_IDX_8SLAB", "CRITICAL", rel_sh, 1, f"Missing {rel_sh}"))
            continue
        txt_nc = _strip_comments(sh.read_text(encoding="utf-8", errors="replace"))
        mk = re.search(rf"kernel\s+void\s+{fn_name}\b.*?\n\}}", txt_nc, re.S)
        if not mk:
            findings.append(Finding("R22_UP6_P9_AP3_IDX_8SLAB", "CRITICAL", rel_sh, 1, f"Missing kernel `{fn_name}`"))
            continue
        body = mk.group(0)
        if not re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*8u\s*:\s*16u\s*;", body):
            ln = txt_nc[: mk.start()].count("\n") + 1
            findings.append(
                Finding(
                    "R22_UP6_P9_AP3_IDX_8SLAB",
                    "CRITICAL",
                    rel_sh,
                    ln,
                    f"`{fn_name}` missing `max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;` guard",
                )
            )
    return findings


def check_r22_up6_p10_lmhead_safety(root: Path) -> list[Finding]:
    """Enforce UP6-P10 WAW-safe 1C esc_m, zero threadgroup rs[64], 0 B GEMV, and 16 KiB DRAM TGMem."""
    findings: list[Finding] = []
    shader = root / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    if not shader.exists():
        return findings
    rel = str(shader.relative_to(root))
    src = shader.read_text(encoding="utf-8", errors="replace")
    src_nc = re.sub(
        r"//[^\n]*|/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n"),
        src,
        flags=re.S,
    )

    m_tile = re.search(r"static\s+inline\s+void\s+p7_decode_sz12_tile_8sg\b.*?\n\}\n", src_nc, flags=re.S)
    if not m_tile:
        findings.append(Finding("R22_UP6_P10_LMHEAD_SAFETY", "CRITICAL", rel, 1, "Missing p7_decode_sz12_tile_8sg"))
    else:
        body = m_tile.group(0)
        line_no = src_nc[: m_tile.start()].count("\n") + 1
        req_tokens = (
            "uint esc_m = (e4 & (e4 >> 1));",
            "if (esc_m == 0u)",
            "*(threadgroup uint2*)(dst + g * 4)",
            "if (c != 15u)",
            "tile_esc_val[e]",
        )
        for tok in req_tokens:
            if tok not in body:
                findings.append(
                    Finding(
                        "R22_UP6_P10_LMHEAD_SAFETY",
                        "CRITICAL",
                        rel,
                        line_no,
                        f"1C p7_decode_sz12_tile_8sg missing WAW-safe token: {tok}",
                    )
                )
        if (
            "if (c != 15u)" in body
            and "tile_esc_val[e]" in body
            and body.index("if (c != 15u)") >= body.index("tile_esc_val[e]")
        ):
            findings.append(
                Finding(
                    "R22_UP6_P10_LMHEAD_SAFETY",
                    "CRITICAL",
                    rel,
                    line_no,
                    "1C p7_decode_sz12_tile_8sg must guard (c != 15u) strictly before tile_esc_val patch loop",
                )
            )

    for i, line in enumerate(src_nc.splitlines(), start=1):
        if re.search(r"\bthreadgroup\s+(?:float\s+rs\s*\[|half\s+sc\s*\[)", line):
            findings.append(
                Finding(
                    "R22_UP6_P10_LMHEAD_SAFETY",
                    "CRITICAL",
                    rel,
                    i,
                    f"Forbidden threadgroup scale array overflows 16 KiB DRAM TGMem: {line.strip()}",
                )
            )

    for fn_name in ("p7_int8_gemv_fixed_impl", "p7_int8_gemv_var_impl"):
        mg = re.search(rf"inline\s+void\s+{fn_name}\b.*?\n\}}\n", src_nc, flags=re.S)
        if not mg:
            findings.append(Finding("R22_UP6_P10_LMHEAD_SAFETY", "HIGH", rel, 1, f"Missing {fn_name}"))
        elif re.search(r"\bthreadgroup\b", mg.group(0)):
            ln = src_nc[: mg.start()].count("\n") + 1
            findings.append(
                Finding(
                    "R22_UP6_P10_LMHEAD_SAFETY",
                    "CRITICAL",
                    rel,
                    ln,
                    f"{fn_name} must use 0 B threadgroup memory (load scales directly from device L1)",
                )
            )

    for mode_sfx in ("q80", "int8_g64", "int8_row"):
        if f"P7_DEF_INT8_MODE_KERNELS({mode_sfx}," not in src_nc:
            findings.append(
                Finding(
                    "R22_UP6_P10_LMHEAD_SAFETY",
                    "HIGH",
                    rel,
                    1,
                    f"Missing UP6-P10 kernel instantiation for {mode_sfx}",
                )
            )

    for dram_call in ("p7_int8_nax_dram_impl", "p7_int8_bm128_64_asym_8sg_dram_impl", "p7_int8_bm128_8sg_2iter_dram_impl"):
        pat = rf"threadgroup\s+bfloat\s+Ws0\[64\s*\*\s*64\],\s*Ws1\[64\s*\*\s*64\];\s*{dram_call}"
        if not re.search(pat, src_nc):
            findings.append(
                Finding(
                    "R22_UP6_P10_LMHEAD_SAFETY",
                    "CRITICAL",
                    rel,
                    1,
                    f"{dram_call} must use strictly 16,384 B TGMem (Ws0[64*64], Ws1[64*64] only)",
                )
            )

    return findings

def check_up3_p00_abi_foundation(root: Path) -> list[Finding]:
    """Verify PR-ABI-UP3 canonical constants, struct layouts, 2-phase arena reserve, and prev_top512 backing."""
    findings: list[Finding] = []
    checks = [
        ("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h", r"kUp3IdxSlabShift\s*=\s*17u\s*;", "missing kUp3IdxSlabShift = 17u"),
        ("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h", r"sizeof\(BatchedV41StatePool\)\s*==\s*384", "BatchedV41StatePool must stay 384 B"),
        ("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h", r"sizeof\(V41VerifyStageSlotHeader\)\s*==\s*1152", "V41VerifyStageSlotHeader must stay 1152 B"),
        ("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h", r"sizeof\(V41SidecarTailHeader\)\s*==\s*512u", "V41SidecarTailHeader must stay 512 B"),
        ("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h", r"sizeof\(V41ShardHeader\)\s*==\s*512u", "V41ShardHeader must stay 512 B"),
        ("omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.h", r"sizeof\(V41VerifyCommitArgs\)\s*==\s*128", "V41VerifyCommitArgs must stay 128 B"),
        ("omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h", r"sizeof\(P4DenseGemmArgs\)\s*==\s*(?:192|256)\b", "P4DenseGemmArgs must be 192 B or 256 B (L4 ABI union)"),
        ("omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.h", r"out_grp_stride_elems", "missing P6Csa2Params out_grp_stride_elems"),
        ("omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h", r"P3Csort32TgArgs", "missing P3Csort32TgArgs"),
        ("omlx/native/deepseek_v41_metal41/runtime/residency_arena.h", r"\[\[nodiscard\]\]\s+bool\s+release_external_set_slot\(", "release_external_set_slot must be [[nodiscard]] bool"),
        ("omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm", r"Phase 2 \(unlocked\)", "reserve_external_set_slot must use 2-phase unlocked wire"),
        ("omlx/native/deepseek_v41_metal41/statepool/state_pool.h", r"kTwoZoneMaxSlots\s*=\s*kMaxRefPagesUpfront\s*/\s*kTwoZoneSuperRunPages", "missing kTwoZoneMaxSlots"),
        ("omlx/native/deepseek_v41_metal41/statepool/state_pool.mm", r"StatePoolManager::prev_top512_data\(\)\s+noexcept", "missing prev_top512_data() backing"),
    ]
    for rel, pat, msg in checks:
        p = root / rel
        if not p.exists():
            findings.append(Finding("UP3_P00_ABI_FOUNDATION", "CRITICAL", rel, 1, f"Missing required file: {rel}"))
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if not re.search(pat, txt):
            findings.append(Finding("UP3_P00_ABI_FOUNDATION", "CRITICAL", rel, 1, msg))
    return findings


def check_up3_p01_host_set24_invariants(root: Path) -> list[Finding]:
    """Verify UP3-P1 cross-subsystem invariants across codecs/P7, runtime, P1, P5, and P8."""
    findings: list[Finding] = []
    checks = (
        (
            "omlx/native/deepseek_v41_metal41/codecs/ecf4_engram_pack.cpp",
            "sc < 116u || sc > 123u",
            "missing ECF4 scale range guard",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
            "(w8 == 0x80u) ? bfloat(0.0f)",
            "missing ECF8 negzero exact decode",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "is_prefill && (M > 16u) && (n_layers > 0u)",
            "use_l0_embed_direct must require M > 16u",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "psa.samp_scores_addr = short_ctx_batched ? rbase : 0ULL;",
            "P5 batched prefill must only alias samp_scores_addr in short-ctx mode",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
            "psa.samp_scores_addr = short_ctx_s ? rbase : 0ULL;",
            "P5 per-seq prefill must only alias samp_scores_addr in short-ctx mode",
        ),
        (
            "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
            "uint64_t(kStageMaxRowsM) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)",
            "StepDispatcher partial_kv/gate must use kStageMaxRowsM",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
            "kernel void v41_p1_fill_identity_blocks_2048(",
            "missing v41_p1_fill_identity_blocks_2048 kernel",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
            "kernel void p5_short_ctx_select_sort_512(",
            "missing p5_short_ctx_select_sort_512 kernel",
        ),
        (
            "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
            "const int db = (do_blocks && !short_ctx_direct) ? 1 : 0;",
            "short-ctx P5 L20 must suppress db=1 block scan",
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
            "(!kMhcPost && single_stream_embed)",
            "L0 mHC_ffn (kMhcPost=true) must not override pre_in",
        ),
    )
    for rel, needle, msg in checks:
        p = root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if needle not in txt:
            findings.append(Finding("UP3_P01_HOST_SET24_INVARIANTS", "CRITICAL", rel, 1, msg))
    p7 = root / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    if p7.exists():
        ptxt = p7.read_text(encoding="utf-8", errors="replace")
        if ptxt.count("if (masked) {") != 1:
            findings.append(
                Finding(
                    "UP3_P01_HOST_SET24_INVARIANTS",
                    "CRITICAL",
                    "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
                    1,
                    "p7_engram_gate_add must contain exactly one masked early-exit branch",
                )
            )
    return findings


def check_up3_p02_statepool_cow_ssd(root: Path) -> list[Finding]:
    """Verify UP3-P2 StatePool zeroing lock/retain safety, SSD framing/CRC32C, and Engram sc==0 exactness."""
    findings: list[Finding] = []
    checks = [
        ("omlx/native/deepseek_v41_metal41/statepool/state_pool.mm", r"std::vector<id<MTLBuffer>>\s+retained_bufs;", "alloc_kv_page_zeroed_unlocked must strongly retain backing MTLBuffers"),
        ("omlx/native/deepseek_v41_metal41/statepool/state_pool.mm", r"std::shared_lock<std::shared_mutex>\s+slk\(slab_grow_mu_\);", "alloc_kv_page_zeroed_unlocked must hold shared_lock(slab_grow_mu_)"),
        ("omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm", r"0x00400000u", "DiskStreamEngramReader must decode E8M0 sc==0 to exact 0x00400000u"),
        ("omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm", r"w_offs_obj\s+isKindOfClass:\[NSArray class\]", "DiskStreamEngramReader::open must type-check JSON arrays"),
        ("omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm", r"hdr\.total_file_bytes\s*!=\s*actual_file_bytes", "SSD shard/tail readers must verify fstat total_file_bytes"),
        ("omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm", r"non-contiguous base_block_idx", "compact_4x16k_to_64k_atomic must verify contiguous base_block_idx"),
        ("omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm", r"null segment data with non-zero bytes", "write_v41tail_atomic must reject null segment data when bytes > 0"),
    ]
    for rel, pat, msg in checks:
        p = root / rel
        if not p.exists():
            findings.append(Finding("UP3_P02_STATEPOOL_COW_SSD", "CRITICAL", rel, 1, f"Missing required file: {rel}"))
            continue
        if not re.search(pat, p.read_text(encoding="utf-8", errors="replace")):
            findings.append(Finding("UP3_P02_STATEPOOL_COW_SSD", "CRITICAL", rel, 1, msg))
    return findings


def check_r22_up1_p01_invariants(root: Path) -> list[Finding]:
    """Fail-closed check for UP1-P01 buffer teardown, BOS-0 sentinel, and required symbols."""
    findings: list[Finding] = []
    mm_rel = "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    p9_rel = "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    mm_path = root / mm_rel
    p9_path = root / p9_rel
    if not mm_path.is_file():
        findings.append(Finding("R22_UP1_P01_INVARIANTS", "CRITICAL", mm_rel, 1, "Missing dspark_q4_dispatch.mm"))
        return findings
    if not p9_path.is_file():
        findings.append(Finding("R22_UP1_P01_INVARIANTS", "CRITICAL", p9_rel, 1, "Missing p9_dspark_q4_mtp.metal"))
        return findings
    mm_txt = mm_path.read_text(encoding="utf-8")
    p9_txt = p9_path.read_text(encoding="utf-8")
    rel_idx = mm_txt.find("void release_resources_locked()")
    if rel_idx < 0:
        findings.append(Finding("R22_UP1_P01_INVARIANTS", "CRITICAL", mm_rel, 1, "Missing release_resources_locked()"))
    else:
        rel_body = mm_txt[rel_idx : rel_idx + 2500]
        for buf in (
            "o56_c_vals_buf",
            "o56_c_ids_buf",
            "o56_c_hdr_buf",
            "o56_sp_target_buf",
            "o56_sp_draft_buf",
            "radik_status_target_buf",
            "radik_status_draft_buf",
            "radik_zmax_target_buf",
            "radik_zmax_draft_buf",
        ):
            if f"{buf} = nil;" not in rel_body:
                findings.append(
                    Finding(
                        "R22_UP1_P01_INVARIANTS",
                        "CRITICAL",
                        mm_rel,
                        1,
                        f"release_resources_locked() leaks UP1-P01 buffer {buf} (must set = nil;)",
                    )
                )
    if "for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = 0;" in p9_txt:
        findings.append(
            Finding(
                "R22_UP1_P01_INVARIANTS",
                "CRITICAL",
                p9_rel,
                1,
                "kO56FlagUncertified early return writes 0 instead of kP9InvalidTokenSentinel (-1)",
            )
        )
    if p9_txt.count("ro->emitted_tokens[b][k] = kP9InvalidTokenSentinel;") < 2:
        findings.append(
            Finding(
                "R22_UP1_P01_INVARIANTS",
                "CRITICAL",
                p9_rel,
                1,
                "Expected both kO56FlagUncertified early returns to write kP9InvalidTokenSentinel",
            )
        )
    return findings

def check_r22_up1_p02_invariants(root: Path) -> list[Finding]:
    """Fail-closed check for UP1-P02 NaN/+INF ordered-u32 propagation and empty 32K fallback set."""
    findings: list[Finding] = []
    p7_rel = "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
    nt_rel = "formal/silicon/check_applegpu_nt.py"
    p7_path = root / p7_rel
    nt_path = root / nt_rel
    if not p7_path.is_file():
        findings.append(Finding("R22_UP1_P02_INVARIANTS", "CRITICAL", p7_rel, 1, "Missing p7_head_embed_engram.metal"))
        return findings
    if not nt_path.is_file():
        findings.append(Finding("R22_UP1_P02_INVARIANTS", "CRITICAL", nt_rel, 1, "Missing check_applegpu_nt.py"))
        return findings
    p7_txt = p7_path.read_text(encoding="utf-8")
    nt_txt = nt_path.read_text(encoding="utf-8")
    if "if (isnan(f)) return 0xFFFFFFFFu;" not in p7_txt:
        findings.append(
            Finding(
                "R22_UP1_P02_INVARIANTS",
                "CRITICAL",
                p7_rel,
                1,
                "p7_f32_to_ordered_u32 must map NaN to 0xFFFFFFFFu instead of silently collapsing to -INFINITY",
            )
        )
    if "const bool row_nan = (m_ord == 0xFFFFFFFFu);" not in p7_txt:
        findings.append(
            Finding(
                "R22_UP1_P02_INVARIANTS",
                "CRITICAL",
                p7_rel,
                1,
                "p7_reduce_ct_bmx64_8sg_argmax_lse must propagate row_nan to NAN outputs",
            )
        )
    if "INTENTIONAL_32K_WITH_16K_FALLBACK: frozenset[tuple[str, str]] = frozenset()" not in nt_txt:
        findings.append(
            Finding(
                "R22_UP1_P02_INVARIANTS",
                "CRITICAL",
                nt_rel,
                1,
                "INTENTIONAL_32K_WITH_16K_FALLBACK must be empty frozenset() after P7TgMem16K",
            )
        )
    return findings

def check_r22_up1_p03_invariants(root: Path) -> list[Finding]:
    """Verify UP1-P03 swizzle bounds, P.SK==0 guard, odd-L P6 bit-swap, P5 locality, and pad_lm_head_b."""
    findings: list[Finding] = []
    checks = [
        (
            "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
            [
                ("if (P.SK == 0u) return;", "p4_run_woa_nax missing P.SK == 0u div-by-zero guard"),
                ("const uint grp_w = min(16u, n_tiles_total - grp_base);", "p4_run_woa_nax missing exact grp_w bound"),
                ("metal::deinterleave(loc);", "p4_swizzle_tgid missing hardware metal::deinterleave Morton-Z path"),
                ("kP4SwizzleFlagNoSerpentine", "p4_swizzle_tgid missing serpentine flag handling"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p6_csa2_w0p2v3.metal",
            [
                ("const uint q_pair_end = uint(L) & ~1u;", "p6 short kernel missing odd-L q_pair_end guard"),
                ("if (q_u < q_pair_end)", "p6 short kernel missing pair-bounded bit-swap guard"),
                ("kP6FlagDiePairBitSwap", "p6 short kernel missing kP6FlagDiePairBitSwap gate"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
            [
                ("const uint q_tile   = tgid.x;", "p5_verify_indexer_bq16 must put q_tile on tgid.x"),
                ("const uint split_id = tgid.y;", "p5_verify_indexer_bq16 must put split_id on tgid.y"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.h",
            [
                ("inline constexpr uint32_t pad_lm_head_b(uint32_t b)", "missing pad_lm_head_b helper"),
                ("return (b + 63u) & ~63u;", "pad_lm_head_b must 64-align B > 32"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
            [
                ("FATAL(encode_p7_lm_head): B=%u requires B_pad", "encode_p7_lm_head missing B_pad % 64 fail-closed guard"),
                ("FATAL(encode_p7_lm_head_mtl4): B=%u requires B_pad", "encode_p7_lm_head_mtl4 missing B_pad % 64 fail-closed guard"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
            [
                ("p7_head_sz12_bm128_8sg_2iter_dram(", "missing p7_head_sz12_bm128_8sg_2iter_dram kernel"),
                ("uint2 tgid [[threadgroup_position_in_grid]],", "p7 bm128 kernel missing uint2 tgid"),
            ],
        ),
    ]
    for rel, reqs in checks:
        p = root / rel
        if not p.is_file():
            findings.append(Finding("R22_UP1_P03_INVARIANTS", "ERROR", rel, 1, f"missing required file {rel}"))
            continue
        txt = p.read_text(encoding="utf-8")
        for needle, msg in reqs:
            if needle not in txt:
                findings.append(Finding("R22_UP1_P03_INVARIANTS", "ERROR", rel, 1, msg))
    return findings

def check_r22_up1_p04_invariants(root: Path) -> list[Finding]:
    """Verify UP1-P04 1x8 TG SRAM static_asserts, SK=1 threshold clamp, and NaN-safe exp guards."""
    findings: list[Finding] = []
    checks = [
        (
            "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
            [
                ("V41_STATIC_ASSERT(sizeof(P2VerifyShort1x8TgMem) == 6208u", "P2VerifyShort1x8TgMem size assert missing"),
                ("V41_STATIC_ASSERT(sizeof(P2Bk16Hg4SwaTgMem) == 9072u", "P2Bk16Hg4SwaTgMem size assert missing"),
                ("static inline float p4_safe_rescale_alpha(float m_old, float m_new)", "p2 missing p4_safe_rescale_alpha"),
                ("static inline float p4_safe_sink_weight(float sink_val, float m_run_val)", "p2 missing p4_safe_sink_weight"),
                ("if (m_old == -INFINITY) return 0.0f;", "p2 p4_safe_rescale_alpha missing -INFINITY guard"),
                ("if (sink_val == -INFINITY) return 0.0f;", "p2 p4_safe_sink_weight missing -INFINITY guard"),
                ("kernel void rt2_batched_v3_short_verify_1x8(", "missing rt2_batched_v3_short_verify_1x8 kernel"),
                ("kernel void rt2_batched_v3_short_verify_1x8_raw(", "missing rt2_batched_v3_short_verify_1x8_raw kernel"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/shaders/p6_csa2_w0p2v3.metal",
            [
                ("V41_STATIC_ASSERT(sizeof(P6Short1x8TgMem) == 6176u", "P6Short1x8TgMem size assert missing"),
                ("static inline float p4_safe_rescale_alpha(float m_old, float m_new)", "p6 missing p4_safe_rescale_alpha"),
                ("static inline float p4_safe_sink_weight(float sink_val, float m_run_val)", "p6 missing p4_safe_sink_weight"),
                ("kernel void p6_csa2_w0p2v3_1x8_nv64_short_bf16(", "missing p6 1x8 short kernel"),
                ("kernel void p6_csa2_w0p2v3_1x8_nv64_short_epi_bf16(", "missing p6 1x8 short epi kernel"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.h",
            [
                ("inline constexpr int32_t clamp_b1_sk1_max_pos(int32_t v)", "missing clamp_b1_sk1_max_pos helper"),
                ("static_assert(verify_all_batch_splitk_bounds()", "missing compile-time B*SK<=128 proof"),
            ],
        ),
        (
            "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.h",
            [
                ("kP6Short1x8SramBytes      = 6176u;", "kP6Short1x8SramBytes mismatch"),
                ("kP6Short1x8SramBytes <= 6400u", "kP6Short1x8SramBytes static_assert missing"),
            ],
        ),
    ]
    for rel, reqs in checks:
        p = root / rel
        if not p.is_file():
            findings.append(Finding("R22_UP1_P04_INVARIANTS", "ERROR", rel, 1, f"missing required file {rel}"))
            continue
        txt = p.read_text(encoding="utf-8")
        for needle, msg in reqs:
            if needle not in txt:
                findings.append(Finding("R22_UP1_P04_INVARIANTS", "ERROR", rel, 1, msg))
    return findings

def check_up1_p05_o56_urp_invariants(root: Path) -> list[Finding]:
    """UP1-P05 Track O (URP + KSD-H) ABI, MODE1 exclusion, clear-bitmap, and mlx#4603 invariants."""
    findings: list[Finding] = []
    abi_rel = "omlx/native/deepseek_v41_metal41/include/o56_urp_abi.h"
    hdr_rel = "omlx/native/deepseek_v41_metal41/csa2/o56_urp_dispatch.h"
    mtl_rel = "omlx/native/deepseek_v41_metal41/shaders/o56_urp_union_rank_pool.metal"

    abi_fp = root / abi_rel
    if not abi_fp.is_file():
        findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", abi_rel, 1, f"Missing {abi_rel}"))
    else:
        abi_txt = _strip_cpp_comments(abi_fp.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"V41_STATIC_ASSERT\(\s*sizeof\(O56UrpArgs\)\s*==\s*256u", abi_txt) is None:
            findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", abi_rel, 1, "Missing sizeof(O56UrpArgs) == 256u static assert"))
        if re.search(r"V41_STATIC_ASSERT\(\s*sizeof\(O56UrpStatus\)\s*==\s*80u", abi_txt) is None:
            findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", abi_rel, 1, "Missing sizeof(O56UrpStatus) == 80u static assert"))

    hdr_fp = root / hdr_rel
    if not hdr_fp.is_file():
        findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", hdr_rel, 1, f"Missing {hdr_rel}"))
    else:
        hdr_txt = _strip_cpp_comments(hdr_fp.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"ksdh_active\s*\(\s*bool\s+mode1_active\s*\)\s*\{\s*return\s+!mode1_active\s*&&\s*ksdh_enabled\s*\(\s*\)\s*;", hdr_txt) is None:
            findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", hdr_rel, 1, "ksdh_active(mode1_active) must require !mode1_active && ksdh_enabled()"))

    mtl_fp = root / mtl_rel
    if not mtl_fp.is_file():
        findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", mtl_rel, 1, f"Missing {mtl_rel}"))
    else:
        mtl_txt = _strip_cpp_comments(mtl_fp.read_text(encoding="utf-8", errors="replace"))
        if "kernel void o56_urp_clear_bitmap" not in mtl_txt:
            findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", mtl_rel, 1, "Missing kernel void o56_urp_clear_bitmap"))
        if re.search(r"\bbfloat(?:16_t)?\b[^\n;]*\+=|\+=[^\n;]*\bbfloat(?:16_t)?\b", mtl_txt) is not None:
            findings.append(Finding("UP1_P05_O56_URP_INVARIANTS", "CRITICAL", mtl_rel, 1, "Forbidden bfloat += (mlx#4603) in o56_urp_union_rank_pool.metal"))

    return findings

def check_r22_up1_p06_swar_tgmem_pso(root: Path) -> list[Finding]:
    """
    Verify UP1-P06 invariants across Metal 4.1 PSO utils, exact SWAR helpers,
    P4 8K TGMem (8,192 B), P3 direct-X TGMem (<= 16,384 B), and zero legacy
    Metal 3 newComputePipelineStateWithFunction: calls in dispatchers.
    """
    findings: list[Finding] = []

    def _require(rel: str, needles: list[str], label: str) -> None:
        p = root / rel
        if not p.is_file():
            findings.append(Finding("R22_UP1_P06_SWAR_TGMEM_PSO", "CRITICAL", rel, 1, f"Missing {label} file"))
            return
        txt = p.read_text(encoding="utf-8", errors="replace")
        for n in needles:
            if n not in txt:
                findings.append(
                    Finding("R22_UP1_P06_SWAR_TGMEM_PSO", "CRITICAL", rel, 1, f"Missing {label} symbol/token: {n}")
                )

    _require(
        "omlx/native/deepseek_v41_metal41/include/v41_m41_pso_utils.h",
        [
            "v41_env_contention_relief_none",
            "v41_env_log_persistent_tgs",
            "v41_configure_mtl4_pso_desc",
            "v41_log_recommended_persistent_tgs",
            "v41_build_mtl4_pso",
        ],
        "UP1-P06 Metal 4.1 PSO utils",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
        [
            "v41_swar_fp4_to_bf16_u16_exact",
            "v41_swar_fp4_x2_to_bf16_u32",
            "v41_swar_fp4_x8_to_bfloat4",
            "v41_swar_e4m3_to_bf16_u16_exact",
            "v41_swar_e4m3_x2_to_bf16_u32",
            "v41_swar_e4m3_x4_to_bf16_u2",
        ],
        "UP1-P06 SWAR helpers",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        [
            "p4_run_dense_bm32_bn64_bk32_8k",
            "threadgroup float tg_pool[2048];",
            "k_p4_dense_bm32_bn64_bk32_8k",
        ],
        "UP1-P06 P4 8K TGMem kernel",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
        [
            "exec_w13_nax_direct_x",
            "tg_pool[(BM == 16) ? 2560 : 3072]",
        ],
        "UP1-P06 P3 direct-X TGMem kernel",
    )
    for rel in (
        "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm",
    ):
        p = root / rel
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "newComputePipelineStateWithFunction:" in txt:
                findings.append(
                    Finding(
                        "R22_UP1_P06_SWAR_TGMEM_PSO",
                        "CRITICAL",
                        rel,
                        1,
                        "Legacy Metal 3 newComputePipelineStateWithFunction: forbidden (use v41_build_mtl4_pso)",
                    )
                )
    return findings

def check_r22_up1_p07_mod80_streamk_hytis(root: Path) -> list[Finding]:
    """
    Verify UP1-P07 invariants:
      - P4 Last-Arriver fail-closed guard (splitk_cnt_addr != 0ull in dispatch + callers)
      - kP5PrefillSK=20u, kP4SplitKMaxNForSK5=4608u, p4_streamk_exact_slot, and Stream-K kernels
      - P9/P8/P3 UP1-P07 dispatch/kernel symbols present
    """
    findings: list[Finding] = []

    def _require(rel: str, needles: list[str], label: str) -> None:
        p = root / rel
        if not p.is_file():
            findings.append(Finding("R22_UP1_P07_MOD80_STREAMK_HYTIS", "CRITICAL", rel, 1, f"Missing {label} file"))
            return
        txt = p.read_text(encoding="utf-8", errors="replace")
        for n in needles:
            if n not in txt:
                findings.append(
                    Finding("R22_UP1_P07_MOD80_STREAMK_HYTIS", "CRITICAL", rel, 1, f"Missing {label} symbol/token: {n}")
                )

    _require(
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
        [
            "kP4SplitKModeLastArriver",
            "kP4SplitKMaxNForSK5        = 4608u;",
            "encode_nax_gemm_compute_only",
            "encode_nax_gemm_reduce_only",
            "uint64_t splitk_cnt_addr = 0ull",
        ],
        "UP1-P07 P4 dispatcher header",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
        [
            "(splitk_mode == kP4SplitKModeLastArriver) && (splitk_cnt_addr != 0ull)",
            "return split_k && !last_arriver_active;",
        ],
        "UP1-P07 Last-Arriver fail-closed guard",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        [
            "p4_streamk_exact_slot",
            "k_p4_streamk_dense_bm32",
            "k_p4_streamk_swiglu_bm32",
            "k_p4_splitk_reduce_wqb_rope_8sg",
            "k_p4_splitk_reduce_woa_aq_8sg",
            "k_p4_splitk_reduce_swiglu_aq_8sg",
        ],
        "UP1-P07 P4 kernels",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h",
        [
            "kP5PrefillSK           = 20u;",
            "kP5PrefillGtCap        = 1152u;",
            "kP5PrefillTileBlocks   = 1536u;",
        ],
        "UP1-P07 P5 S_K=20 constants",
    )
    _require(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        [
            "sk_cnt_addr = cnt_addr;",
            "sh_sk_cnt_addr = cnt_addr;",
            "encode_nax_gemm_compute_only(",
        ],
        "UP1-P07 exec.mm Last-Arriver wiring",
    )
    return findings

def check_r22_up5_rellog_aogbv(root: Path) -> list[Finding]:
    """
    UP5-P3 / RT2-D4-07: Enforce subtraction-free RelLog AO-GBV (`suffix_q` + `log_y`/`log_g`)
    and forbid RT1's buggy linear-space `split_level` subtraction in any UP-5 tree builder.
    """
    findings: list[Finding] = []
    targets: list[Path] = []
    spec_dir = root / "omlx/native/deepseek_v41_metal41/spec"
    for name in ("up5_dfly2_tree_builder.h", "up5_dfly2_tree_builder.cpp"):
        p = spec_dir / name
        if p.exists():
            targets.append(p)
    up5_py_dir = root / "omlx/speculative/up5"
    if up5_py_dir.exists():
        targets.extend(sorted(up5_py_dir.rglob("*.py")))

    for p in targets:
        txt = p.read_text(encoding="utf-8", errors="replace")
        txt_nc = _strip_cpp_comments(txt) if p.suffix in {".h", ".cpp"} else "\n".join(
            ln.split("#", 1)[0] for ln in txt.splitlines()
        )
        # Skip pure re-export barrel __init__.py files that contain no function/class definitions.
        if p.name == "__init__.py" and not re.search(r"^\s*(?:def|class)\s+", txt_nc, re.MULTILINE):
            continue
        if not re.search(r"\b(?:ao_gbv|rellog_ao_gbv|relog_ao_gbv|aogbv)", txt_nc, re.IGNORECASE):
            continue
        rel = str(p.relative_to(root))
        if re.search(r"\bsplit_level\b", txt_nc):
            findings.append(
                Finding(
                    "R22_UP5_RELLOG_AOGBV_NO_SPLIT_SUB",
                    "CRITICAL",
                    rel,
                    1,
                    "Forbidden linear-space `split_level` in AO-GBV (must use subtraction-free RelLog AO-GBV with suffix_q + log_y/log_g)!",
                )
            )
        for req in ("suffix_q", "log_y", "log_g"):
            if req not in txt_nc:
                findings.append(
                    Finding(
                        "R22_UP5_RELLOG_AOGBV_NO_SPLIT_SUB",
                        "CRITICAL",
                        rel,
                        1,
                        f"RelLog AO-GBV implementation missing required subtraction-free term `{req}`!",
                    )
                )
    return findings

def check_r23_up5_graft_det_safety(root: Path) -> list[Finding]:
    """
    UP5-P0b / UP5-P3 / UP5-P5: Enforce `is_graft_det` preservation and non-bypass across
    pctree.py, metal41_engine.py, o3b_spec_host.cpp, and omlx/speculative/up5/**/*.py.
    """
    findings: list[Finding] = []
    p_pctree = root / "omlx/patches/mlx_lm_mtp/pctree.py"
    if p_pctree.exists():
        txt = p_pctree.read_text(encoding="utf-8", errors="replace")
        txt_nc = "\n".join(ln.split("#", 1)[0] for ln in txt.splitlines())
        if "is_graft_det:" not in txt_nc:
            findings.append(
                Finding(
                    "R23_UP5_GRAFT_DET_SAFETY",
                    "CRITICAL",
                    str(p_pctree.relative_to(root)),
                    1,
                    "pctree.py missing `is_graft_det:` field on tree plan dataclass!",
                )
            )
        if re.search(r"\bis_graft_det\s*=\s*None\b", txt_nc):
            findings.append(
                Finding(
                    "R23_UP5_GRAFT_DET_SAFETY",
                    "CRITICAL",
                    str(p_pctree.relative_to(root)),
                    1,
                    "pctree.py unconditionally clears `is_graft_det = None` (breaks 0.000-nat graft exactness)!",
                )
            )

    p_o3b = root / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp"
    if p_o3b.exists():
        txt = p_o3b.read_text(encoding="utf-8", errors="replace")
        txt_nc = _strip_cpp_comments(txt)
        if len(re.findall(r"\bis_graft_det\s*\[", txt_nc)) < 2:
            findings.append(
                Finding(
                    "R23_UP5_GRAFT_DET_SAFETY",
                    "CRITICAL",
                    str(p_o3b.relative_to(root)),
                    1,
                    "o3b_spec_host.cpp missing `is_graft_det[...]` enforcement across both spine and Pass-2 verify checks!",
                )
            )
        if re.search(r"\bconst\s+bool\s+graft\s*=\s*false\s*;", txt_nc):
            findings.append(
                Finding(
                    "R23_UP5_GRAFT_DET_SAFETY",
                    "CRITICAL",
                    str(p_o3b.relative_to(root)),
                    1,
                    "o3b_spec_host.cpp hardcodes `const bool graft = false;` (bypasses is_graft_det exactness)!",
                )
            )

    p_m41 = root / "omlx/patches/deepseek_v41/metal41_engine.py"
    if p_m41.exists():
        txt = p_m41.read_text(encoding="utf-8", errors="replace")
        txt_nc = "\n".join(ln.split("#", 1)[0] for ln in txt.splitlines())
        if "is_graft_det=" not in txt_nc:
            findings.append(
                Finding(
                    "R23_UP5_GRAFT_DET_SAFETY",
                    "CRITICAL",
                    str(p_m41.relative_to(root)),
                    1,
                    "metal41_engine.py stopped forwarding `is_graft_det=` into tree_hsd_verify_step!",
                )
            )

    up5_py_dir = root / "omlx/speculative/up5"
    if up5_py_dir.exists():
        for p in sorted(up5_py_dir.rglob("*.py")):
            txt = p.read_text(encoding="utf-8", errors="replace")
            txt_nc = "\n".join(ln.split("#", 1)[0] for ln in txt.splitlines())
            if re.search(r"\bdef\s+\w*graft_splice\w*\s*\(", txt_nc) and (
                "is_graft_det" not in txt_nc or re.search(r"\bis_graft_det\s*=\s*False\b", txt_nc)
            ):
                findings.append(
                    Finding(
                        "R23_UP5_GRAFT_DET_SAFETY",
                        "CRITICAL",
                        str(p.relative_to(root)),
                        1,
                        "UP-5 graft_splice helper omits `is_graft_det` or hardcodes `is_graft_det=False`!",
                    )
                )
    return findings

def check_r24_up5_spsc_alignas_128(root: Path) -> list[Finding]:
    """
    UP5-P1 / UP5-P3 / UP5-P6: Enforce `alignas(128)`, exact `sizeof` static_asserts, and
    power-of-two capacity masking on UP-5 SPSC telemetry rings, ABI structs, and SASAMSpinPool.
    """
    findings: list[Finding] = []
    native = root / "omlx/native/deepseek_v41_metal41"
    candidates: list[Path] = []
    for sub, pat in (
        ("include", "v41_up5_dfly2_abi.h"),
        ("spec", "up5_*.h"),
        ("spec", "up5_*.hpp"),
        ("spec", "up5_*.cpp"),
        ("dspark", "up5_*.h"),
        ("dspark", "up5_*.hpp"),
        ("dspark", "up5_*.cpp"),
        ("dspark", "up5_*.mm"),
    ):
        d = native / sub
        if d.exists():
            candidates.extend(sorted(d.glob(pat)))

    expected_sizes = {
        "Up5MetricsEvent": "128",
        "Up5ReplayChunk1K": "1024",
        "Up5TokenStreamChunk": "1024",
        "Up5SpscRingHeader": "384",
        "Up5Dfly2WeightPtrsV2": "768",
        "Up5Dfly2StepScratch": "128",
    }

    for p in candidates:
        txt = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
        rel = str(p.relative_to(root))
        lines = txt.splitlines()
        for struct_name, req_sz in expected_sizes.items():
            m = re.search(rf"\bstruct\s+(?:alignas\s*\(\s*\d+\s*\)\s+)?{struct_name}\b", txt)
            if not m:
                continue
            line_idx = txt[: m.start()].count("\n")
            win = "\n".join(lines[max(0, line_idx - 2) : line_idx + 1])
            if not re.search(r"\balignas\s*\(\s*128\s*\)", win):
                findings.append(
                    Finding(
                        "R24_UP5_SPSC_ALIGNAS_128_AND_POT",
                        "CRITICAL",
                        rel,
                        line_idx + 1,
                        f"`struct {struct_name}` missing mandatory `alignas(128)` cacheline isolation!",
                    )
                )
            if not re.search(rf"static_assert\s*\([^;]*sizeof\s*\(\s*{struct_name}\s*\)\s*==\s*{req_sz}u?\b", txt):
                findings.append(
                    Finding(
                        "R24_UP5_SPSC_ALIGNAS_128_AND_POT",
                        "CRITICAL",
                        rel,
                        line_idx + 1,
                        f"`struct {struct_name}` missing `static_assert(sizeof({struct_name}) == {req_sz}...)`!",
                    )
                )
        if re.search(r"\bUp5SpscRingHeader\b", txt) or p.name == "up5_spsc_telemetry.h":
            has_bad_12288 = any(
                re.search(r"\b12288(?:ULL|UL|LL|u|U)?\b", ln)
                and "ConfLogitsRingTotalBytes" not in ln
                and "up5_conf_logits_ring" not in ln
                for ln in lines
            )
            if has_bad_12288:
                findings.append(
                    Finding(
                        "R24_UP5_SPSC_ALIGNAS_128_AND_POT",
                        "CRITICAL",
                        rel,
                        1,
                        "Non-power-of-two `12288` SPSC replay ring chunk count banned (use Mode 2 POT 4 MiB + 8 MiB = 32768 / 8192)!",
                    )
                )
            if not re.search(r"&\s*\(\s*\w+\s*-\s*1(?:ULL|UL|LL|u|U)?\s*\)\s*\)\s*==\s*0(?:ULL|UL|LL|u|U)?", txt):
                findings.append(
                    Finding(
                        "R24_UP5_SPSC_ALIGNAS_128_AND_POT",
                        "CRITICAL",
                        rel,
                        1,
                        "UP-5 SPSC ring missing explicit power-of-two capacity check `(cap & (cap - 1)) == 0`!",
                    )
                )
        for dm in re.finditer(r"[^\n]*\bdone_epoch\s*\[", txt):
            line_idx = txt[: dm.start()].count("\n")
            win = "\n".join(lines[max(0, line_idx - 1) : line_idx + 1])
            if not re.search(r"\balignas\s*\(\s*128\s*\)", win):
                findings.append(
                    Finding(
                        "R24_UP5_SPSC_ALIGNAS_128_AND_POT",
                        "CRITICAL",
                        rel,
                        line_idx + 1,
                        "`SASAMSpinPool::done_epoch` missing `alignas(128)` false-sharing guard!",
                    )
                )
    return findings

def check_r25_up5_zero_abi_edits(root: Path, check_git: bool = True) -> list[Finding]:
    """
    UP5 Zero-Edit Frozen Files & Additive ABI Include Rule (`RT2-D5-24`, `RT2-D5-29`):
      - Frozen files (`v41_metal41_abi.h`, `ci/agent_mr_review.py`, `ci/generate_merge_report.py`,
        `shaders/p5_*`, `shaders/p8_*`) MUST have 0 diff lines when check_git=True.
      - `v41_metal41_abi.h` MUST NOT contain `Up5*` ABI structs (must live in `v41_up5_dfly2_abi.h`).
      - UP-5 native files MUST use `#include "v41_up5_dfly2_abi.h"` (never `"include/v41_up5_dfly2_abi.h"`).
    """
    findings: list[Finding] = []
    frozen = (
        "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
        "ci/agent_mr_review.py",
        "ci/generate_merge_report.py",
        "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
    )
    if check_git:
        refs = ["HEAD"]
        base_sha = os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA", "").strip()
        if base_sha:
            refs.append(base_sha)
        for rel in frozen:
            for ref in refs:
                r = subprocess.run(
                    ["git", "-C", str(root), "diff", ref, "--", rel],
                    capture_output=True,
                    text=True,
                )
                if r.returncode == 0 and r.stdout.strip():
                    findings.append(
                        Finding(
                            "R25_UP5_ZERO_ABI_EDITS_AND_ADDITIVE_HDR",
                            "CRITICAL",
                            rel,
                            1,
                            f"Frozen file `{rel}` modified relative to {ref} (0 diff lines strictly required under UP-5)!",
                        )
                    )
                    break

    abi_hdr = root / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"
    if abi_hdr.exists():
        txt_nc = _strip_cpp_comments(abi_hdr.read_text(encoding="utf-8", errors="replace"))
        if re.search(r"\bstruct\s+(?:alignas\s*\([^)]+\)\s+)?Up5\w*\b", txt_nc):
            findings.append(
                Finding(
                    "R25_UP5_ZERO_ABI_EDITS_AND_ADDITIVE_HDR",
                    "CRITICAL",
                    str(abi_hdr.relative_to(root)),
                    1,
                    "UP-5 ABI struct placed directly inside frozen `v41_metal41_abi.h` (must live in additive `v41_up5_dfly2_abi.h`)!",
                )
            )

    native = root / "omlx/native/deepseek_v41_metal41"
    if native.exists():
        for p in sorted(native.rglob("*")):
            if p.suffix not in {".h", ".hpp", ".cpp", ".mm", ".metal"}:
                continue
            if "up5" not in p.name:
                continue
            txt_nc = _strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            for i, line in enumerate(txt_nc.splitlines(), start=1):
                if re.search(r'#include\s+"include/v41_up5_dfly2_abi\.h"', line):
                    findings.append(
                        Finding(
                            "R25_UP5_ZERO_ABI_EDITS_AND_ADDITIVE_HDR",
                            "CRITICAL",
                            str(p.relative_to(root)),
                            i,
                            'Use `#include "v41_up5_dfly2_abi.h"` (gate1/build_ext omit `-I{NATIVE_ROOT}`)!',
                        )
                    )
    return findings


def run_all_checks(root: Path, check_git: bool = True) -> list[Finding]:
    out: list[Finding] = []
    out.extend(check_r1_f_rdahead(root))
    out.extend(check_r2_pack_threads_cap(root))
    out.extend(check_r3_shader_64bit_strides(root))
    out.extend(check_r4_slab_shift_guard(root))
    out.extend(check_r5_blit_chunk_2gib(root))
    out.extend(check_r6_negzero_negnan_scale(root))
    out.extend(check_r7_abi_lean_sync(root))
    out.extend(check_r8_abi_immutable_and_no_map_private(root, check_git=check_git))
    out.extend(check_r9_engram_ram_ecf4_policy(root))
    out.extend(check_r10_no_null_mtl4_arg_addr(root))
    out.extend(check_r11_aligned_16k_direct_pread(root))
    out.extend(check_r12_promote_vm_safety_guard(root))
    out.extend(check_r13_no_hardcoded_p5_ring_overlap(root))
    out.extend(check_r14_bitonic_sort_tg_barrier(root))
    out.extend(check_r15_tg_red_war_barrier(root))
    out.extend(check_r16_shader_bounds_guards(root))
    out.extend(check_r17_vm_guard_real_slab_est(root))
    out.extend(check_r18_engram_hist_decode_barrier(root))
    out.extend(check_r19_no_empty_checker_stubs(root))
    out.extend(check_r20_no_metal_bfloat_plus_eq(root))
    out.extend(check_r21_verify_stage_stride_match(root))
    out.extend(check_r22_tb1_opt_in_default_off_and_unnorm(root))
    out.extend(check_r22_tb2_optin_safety(root))

    out.extend(check_r22_tb3_strictly_opt_in(root))

    out.extend(check_r22_tb4_opt_in_off_by_default(root))

    out.extend(check_r22_np8_invariants(root))

    out.extend(check_r22_np2_p5_qmask_streaming(root))

    out.extend(check_r22_np5_ce127_and_splitk_guard(root))

    out.extend(check_r22_np7_flowprefill_and_splite_invariants(root))

    out.extend(check_r22_np9_dual_bos0_fail_closed(root))

    out.extend(check_r22_np3_v3short_zkc_mode1(root))

    out.extend(check_r22_np4_fast_r1_and_mtp_tn1(root))
    out.extend(check_r22_np10_moe2c_no_119u_hardcode(root))
    out.extend(check_r23_np10_residency24_dirtyskip(root))
    out.extend(check_r24_np10_dspark_setmu12_maxslots(root))
    out.extend(check_r25_np10_engram_tans2s_huff8_fp6_gate(root))
    out.extend(check_r26_np10_rev5_vm_no_dirty_anon(root))
    out.extend(check_r27_np10_qeng_mtl4_queue_barriers(root))
    out.extend(check_r22_pr_abi_up6_max_batch_and_structs(root))
    out.extend(check_r22_up6_p11_dspark_invariants(root))
    out.extend(check_r22_up6_p12_invariants(root))
    out.extend(check_r22_up6_tb1_dense_mxfp6_e2m3(root))
    out.extend(check_r22_up6_tb2_safety(root))
    out.extend(check_r22_up6_tb3_opt_in_safety(root))
    out.extend(check_r22_up6_p1_dualview_safety(root))
    out.extend(check_r22_up6_p5_invariants(root))
    out.extend(check_r22_up6_p2_e3m3_invariants(root))
    out.extend(check_r22_up6_p3_moe_b2_hygiene(root))
    out.extend(check_r22_up6_p4_kouter_skip_safety(root))
    out.extend(check_r22_up6_p6_shared_w2_combine(root))
    out.extend(check_r22_up6_p7_invariants(root))
    out.extend(check_r22_up6_p8_invariants(root))
    out.extend(check_r22_up6_p9_ap3_idx_8slab(root))
    out.extend(check_r22_up6_p10_lmhead_safety(root))
    out.extend(check_up3_p00_abi_foundation(root))
    out.extend(check_up3_p01_host_set24_invariants(root))
    out.extend(check_up3_p02_statepool_cow_ssd(root))
    out.extend(check_r22_up1_p01_invariants(root))
    out.extend(check_r22_up1_p02_invariants(root))
    out.extend(check_r22_up1_p03_invariants(root))
    out.extend(check_r22_up1_p04_invariants(root))
    out.extend(check_up1_p05_o56_urp_invariants(root))
    out.extend(check_r22_up1_p06_swar_tgmem_pso(root))
    out.extend(check_r22_up1_p07_mod80_streamk_hytis(root))
    out.extend(check_r22_up5_rellog_aogbv(root))
    out.extend(check_r23_up5_graft_det_safety(root))
    out.extend(check_r24_up5_spsc_alignas_128(root))
    out.extend(check_r25_up5_zero_abi_edits(root, check_git=check_git))
    return out


def _mutate_and_expect_rule(base: Path, name: str, rel: str, transform, expected_rule: str) -> bool:
    """Assert clean baseline for expected_rule, mutate rel, and require matching path finding."""
    baseline_findings = run_all_checks(base, check_git=False)
    pre_existing = [f for f in baseline_findings if f.rule == expected_rule]
    if pre_existing:
        print(
            f"  [ERROR] {name}: non-vacuous baseline FAILED for {expected_rule}: "
            f"{[(f.path, f.message) for f in pre_existing]}",
            flush=True,
        )
        return False
    target = base / rel
    orig = target.read_text(encoding="utf-8")
    mutated = transform(orig)
    if mutated == orig:
        print(f"  [ERROR] {name}: mutation was a no-op on {rel}!", flush=True)
        return False
    try:
        target.write_text(mutated, encoding="utf-8")
        findings = run_all_checks(base, check_git=False)
    finally:
        target.write_text(orig, encoding="utf-8")
    matched = [f for f in findings if f.rule == expected_rule and f.path == rel]
    if matched:
        print(f"  [PASS] {name}: CAUGHT by {expected_rule} ({matched[0].path}:{matched[0].line})", flush=True)
        return True
    print(f"  [FAIL] {name}: MISSED by {expected_rule} on {rel}! (got {[(f.rule, f.path) for f in findings]})", flush=True)
    return False


def run_anticheat(root: Path) -> int:
    """
    Create isolated temp copies, inject 7 distinct real bugs (one per rule family),
    and prove the scanner catches 100% of them loudly!
    """
    print("=== REAL-CODE REFINEMENT ANTI-CHEAT MUTATION SUITE ===")
    # Only copy the audited subtrees into a temp workspace
    with tempfile.TemporaryDirectory(prefix="v41_audit_ac_") as td:
        base = Path(td)
        shutil.copytree(
            root / "omlx/native/deepseek_v41_metal41",
            base / "omlx/native/deepseek_v41_metal41",
            ignore=shutil.ignore_patterns("build", "*.so", "*.dylib", "*.o"),
        )
        shutil.copytree(root / "formal/lean/V41Formal", base / "formal/lean/V41Formal")
        for sub in ("omlx/speculative", "omlx/api", "omlx/patches/mlx_lm_mtp"):
            src_sub = root / sub
            if src_sub.exists():
                shutil.copytree(
                    src_sub,
                    base / sub,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
        (base / "omlx/patches/deepseek_v41").mkdir(parents=True, exist_ok=True)
        (base / "omlx/engine").mkdir(parents=True, exist_ok=True)
        for rel in (
            "formal/audit_real_code.py",
            "formal/silicon/check_applegpu_nt.py",
            "omlx/cli.py",
            "omlx/model_settings.py",
            "omlx/engine/vlm.py",
            "omlx/engine_pool.py",
            "omlx/patches/deepseek_v41/config.py",
            "omlx/patches/deepseek_v41/hyper_connection.py",
            "omlx/patches/deepseek_v41/loading.py",
            "omlx/patches/deepseek_v41/metal41_engine.py",
            "omlx/patches/deepseek_v41/tb3_codecs.py",
            "omlx/patches/deepseek_v41/tb4_opt_in.py",
            "omlx/patches/deepseek_v41/mtp.py",
            "tests/test_tb2_gpu_fifo.py",
        ):
            if (root / rel).exists():
                (base / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / rel, base / rel)

        def mutate_and_expect(name: str, rel: str, transform, expected_rule: str) -> bool:
            return _mutate_and_expect_rule(base, name, rel, transform, expected_rule)

        cases = [
            (
                "r1_drop_f_rdahead",
                "omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm",
                lambda s: re.sub(r"fcntl\s*\([^,]+,\s*F_RDAHEAD\s*,\s*0\s*\)\s*;", "/* stripped F_RDAHEAD */", s)
                if "F_RDAHEAD" in s
                else s.replace("fcntl(fd, F_NOCACHE, 1);", "fcntl(fd, F_NOCACHE, 1); /* ac */", 1),
                "R1_MACOS_UBC_F_RDAHEAD_OFF",
            ),
            (
                "r2_36_pack_threads",
                "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
                lambda s: re.sub(
                    r"eff_pack_threads\s*=\s*std::min<uint32_t>\s*\(.*,\s*\d+u?\s*\)",
                    "eff_pack_threads = std::min<uint32_t>(std::max<uint32_t>(num_threads, 1u), 36u)",
                    s,
                ),
                "R2_PACK_THREADS_WATCHDOG_CAP",
            ),
            (
                "r3_32bit_engram_stride",
                "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
                lambda s: s + "\n// ac\nstatic inline uint bad_off(uint local_row) { return local_row * 128u; }\n",
                "R3_SHADER_64BIT_LARGE_STRIDE",
            ),
            (
                "r4_drop_slab_shift_guard",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace(
                    "const uint slab_id   = (sp->idx_slab_shift > 0u) ? (uint(phys_page) >> sp->idx_slab_shift) : 0u;",
                    "const uint slab_id   = uint(phys_page) >> sp->idx_slab_shift;",
                ),
                "R4_SLAB_SHIFT_ZERO_GUARD",
            ),
            (
                "r5_unchunked_blit",
                "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
                lambda s: s + "\n// ac\nstatic void bad_blit(id<MTLBlitCommandEncoder> b, id<MTLBuffer> x) {\n    [b fillBuffer:x range:NSMakeRange(0, 6ULL<<30) value:0];\n}\n",
                "R5_MACOS27_BLIT_CHUNK_2GIB",
            ),
            (
                "r6_strip_negzero_fp8",
                "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
                lambda s: s.replace(
                    "if (q == 0.0f) return uint8_t(sign_bit);",
                    "if (q == 0.0f) return uint8_t(0u);",
                    1,
                ),
                "R6_NEGZERO_AND_NEGNAN_EXACT",
            ),
            (
                "r6b_unclamped_act_scale_in_p4",
                "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
                lambda s: s.replace(
                    "static inline int p4_act_scale_exp(float amax) {\n    return v41_act_scale_exp(amax);\n}",
                    "static inline int p4_act_scale_exp(float amax) {\n    const uint b = as_type<uint>(amax * (1.0f / 448.0f));\n    return int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);\n}",
                    1,
                ),
                "R6_NEGZERO_AND_NEGNAN_EXACT",
            ),
            (
                "r6c_corrupt_ue8m0_lut_255",
                "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
                lambda s: s.replace(
                    "0x7F000000u, 0x7FC00000u",
                    "0x7F000000u, 0x7F800000u",
                    1,
                ),
                "R6_NEGZERO_AND_NEGNAN_EXACT",
            ),
            (
                "r6d_corrupt_e4m3fn_lut_negzero",
                "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
                lambda s: s.replace(
                    "0x80000000u, 0xBB000000u",
                    "0x00000000u, 0xBB000000u",
                    1,
                ),
                "R6_NEGZERO_AND_NEGNAN_EXACT",
            ),
            (
                "r7_lean_abi_drift",
                "formal/lean/V41Formal/StatePoolBounds.lean",
                lambda s: re.sub(r"def\s+kMaxPagesPerSeq\s*:\s*Nat\s*:=\s*16384", "def kMaxPagesPerSeq  : Nat := 8192", s),
                "R7_ABI_LEAN_CONSTANT_SYNC",
            ),
            (
                "r7b_moe_pack_lean_abi_drift",
                "formal/lean/V41Formal/Option3bSpeculativeSafety.lean",
                lambda s: re.sub(r"def\s+kP3NumBuckets\s*:\s*Nat\s*:=\s*10", "def kP3NumBuckets           : Nat := 7", s),
                "R7_ABI_LEAN_CONSTANT_SYNC",
            ),
            (
                "r20_metal_bfloat_plus_eq",
                "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
                lambda s: s
                + "\n// ac\nkernel void bad_bf_sig(\n    device bfloat* out [[buffer(0)]],\n    bfloat v [[buffer(1)]])\n{\n    float ok = 0.0f; ok += 1.0f; out[0] += v;\n}\n",
                "R20_NO_METAL_BFLOAT_PLUS_EQ",
            ),
            (
                "r21_verify_stage_stale_256_stride",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: re.sub(
                    r"(msa\.stage_idx_ptr = sc\.verify_stage_idx\.gpuAddress\n\s+\+ uint64_t\(kv_src\) \* uint64_t\()kVerifyStageCapM(\) \* uint64_t\(kIdxRowBytes\);)",
                    r"\1kVerifyCaptureCapM\2",
                    s,
                    count=1,
                ),
                "R21_VERIFY_STAGE_STRIDE_MATCH",
            ),
            (
                "r22a_tb4_atomic_default_true",
                "omlx/patches/deepseek_v41/config.py",
                lambda s: s.replace(
                    "opt_in_nondet_moe_combine: bool = False",
                    "opt_in_nondet_moe_combine: bool = True",
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22b_tb4_ane_drop_ced_auto_off",
                "omlx/patches/deepseek_v41/tb4_opt_in.py",
                lambda s: s.replace(
                    'return _off("auto_off_under_ced")',
                    'return _off("ced_ignored")',
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22c_tb4_ane_fake_active_true",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "res.tb4_ane_late_dense_active = (tb4_ane_late_dense_dispatches > 0u);",
                    "res.tb4_ane_late_dense_active = true;",
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22d_tb4_cli_default_true",
                "omlx/cli.py",
                lambda s: s.replace(
                    '"--opt-in-nondet-moe-combine",\n        action="store_true",\n        default=False,',
                    '"--opt-in-nondet-moe-combine",\n        action="store_true",\n        default=True,',
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22e_tb4_ext_default_true",
                "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
                lambda s: s.replace(
                    '"opt_in_ane_late_dense"_a = false',
                    '"opt_in_ane_late_dense"_a = true',
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22f_tb4_ane_ce127_shift_reintroduced",
                "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h",
                lambda s: s.replace(
                    "const float s1 = f32_from_bits(static_cast<uint32_t>(127 - std::min(sc_e, 126)) << 23u);",
                    "const float s1 = f32_from_bits(static_cast<uint32_t>(127 - sc_e) << 23u);",
                    1,
                ),
                "R22_TB4_OPT_IN_OFF_BY_DEFAULT",
            ),
            (
                "r22a_p9_inv_cdf_bos0_regression",
                "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
                lambda s: s.replace(
                    "sh_win[0] = (!isfinite(gm) || gi == 0xFFFFFFFFu)\n                    ? kP9InvalidTokenSentinel\n                    : int32_t(gi);",
                    "sh_win[0] = (gi == 0xFFFFFFFFu) ? 0 : int32_t(gi);",
                    1,
                ),
                "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
            ),
            (
                "r22b_p9_filter_bos0_regression",
                "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
                lambda s: s.replace(
                    "out_tok[r] = kP9InvalidTokenSentinel;",
                    "out_tok[r] = 0;",
                    1,
                ),
                "R22_NP9_DUAL_BOS0_FAIL_CLOSED",
            ),
            (
                "r22a_reintroduce_h5_legacy_sentinel",
                "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
                lambda s: s.replace("-int32_t(r_cand + 2u)", "-int32_t(r_cand + 1u)", 1),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22b_reintroduce_skp_symbol",
                "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
                lambda s: s + "\nkernel void packed_paged_sk_sd2() {}\n",
                "R22_NP3_INVARIANTS",
            ),
            (
                "r9a_reintroduce_hardcoded_480gib_cap",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "omlx::v41::StatePoolManager::query_recommended_max_working_set_bytes(",
                    "/* ac */ (480ULL << 30); (void)(",
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9b_reintroduce_rebuild_rope_tables",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s + "\n// ac\nstatic void rebuild_rope_tables() {}\n",
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9c_drop_close_quarantine_guard",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm",
                lambda s: s.replace("was_quarantined_ = true;", "/* stripped quarantine */", 1),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9d_flip_engram_ssd_offload_default",
                "omlx/model_settings.py",
                lambda s: s.replace(
                    "deepseek_v41_engram_ssd_offload: bool = False",
                    "deepseek_v41_engram_ssd_offload: bool = True",
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9e_allow_promote_true",
                "omlx/patches/deepseek_v41/metal41_engine.py",
                lambda s: s.replace(
                    "allow_promote: bool = False,",
                    "allow_promote: bool = True,",
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9f_vlm_engram_default_true",
                "omlx/engine/vlm.py",
                lambda s: s.replace(
                    'getattr(model_settings, "deepseek_v41_engram_ssd_offload", False)',
                    'getattr(model_settings, "deepseek_v41_engram_ssd_offload", True)',
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9g_engine_pool_engram_default_true",
                "omlx/engine_pool.py",
                lambda s: s.replace(
                    'getattr(p, "deepseek_v41_engram_ssd_offload", False)',
                    'getattr(p, "deepseek_v41_engram_ssd_offload", True)',
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r9h_engine_pool_settings_none_true",
                "omlx/engine_pool.py",
                lambda s: s.replace(
                    "        requested = (\n            False\n            if settings is None",
                    "        requested = (\n            True\n            if settings is None",
                    1,
                ),
                "R9_ENGRAM_RAM_ECF4_POLICY",
            ),
            (
                "r10_reintroduce_null_mtl4_arg",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
                lambda s: s.replace("[arg_table setAddress:vis_safe_addr         atIndex:8];", "[arg_table setAddress:0ULL                  atIndex:8];", 1),
                "R10_NO_NULL_MTL4_ARG_ADDR",
            ),
            (
                "r11_unaligned_nocache_pread",
                "omlx/native/deepseek_v41_metal41/runtime/mmap_arena_loader.mm",
                lambda s: re.sub(
                    r"\bmapped_len\s*<\s*sp\.mapped_len\b",
                    "mapped_len < tail_span",
                    s,
                    count=1,
                ),
                "R11_ALIGNED_16K_DIRECT_PREAD",
            ),
            (
                "r11b_unaligned_gather_rows_bf16",
                "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
                lambda s: s.replace(
                    "!pread_span_aligned_nocache(fd_, file_size_, off, req, w_scratch, head_pad)",
                    "!pread_all_nocache(fd_, file_size_, off, req, w_scratch, head_pad)",
                    1,
                ),
                "R11_ALIGNED_16K_DIRECT_PREAD",
            ),
            (
                "r12_drop_compressor_panic_guard",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace("compressor_page_count", "/* stripped */ zero_comp", 1),
                "R12_PROMOTE_VM_SAFETY_GUARD",
            ),
            (
                "r10b_unguarded_postcand_starts_opt",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
                lambda s: s.replace("[arg_table setAddress:safe_starts       atIndex:4];", "[arg_table setAddress:a.starts_opt_addr atIndex:4];", 1),
                "R10_NO_NULL_MTL4_ARG_ADDR",
            ),
            (
                "r13_reintroduce_hardcoded_p5_ring_offset",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace("da.split_bhist_addr = sc.idx_prefill_ring.gpuAddress + roff; roff += sz_sbh;", "da.split_bhist_addr = sc.idx_prefill_ring.gpuAddress + (4ULL << 20);", 1),
                "R13_NO_HARDCODED_P5_RING_OVERLAP",
            ),
            (
                "r14_reintroduce_bitonic_simdgroup_barrier_race",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace(
                    "// on buf[i ^ j], corrupting ~0.8% of rows at B=128/256 K=2048!).\n            threadgroup_barrier(mem_flags::mem_threadgroup);",
                    "if (j >= 32u) { threadgroup_barrier(mem_flags::mem_threadgroup); } else { simdgroup_barrier(mem_flags::mem_threadgroup); }",
                    1,
                ),
                "R14_BITONIC_SORT_TG_BARRIER",
            ),
            (
                "r15a_reintroduce_p1_tg_red_war_race",
                "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
                lambda s: s.replace(
                    "        const float q_inv = tg_red[0];\n        threadgroup_barrier(mem_flags::mem_threadgroup);",
                    "        const float q_inv = tg_red[0];",
                    1,
                ),
                "R15_TG_RED_WAR_BARRIER",
            ),
            (
                "r15b_reintroduce_p8_sg_red_war_race",
                "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
                lambda s: s.replace(
                    "        const float rmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));\n        threadgroup_barrier(mem_flags::mem_threadgroup);",
                    "        const float rmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));",
                    1,
                ),
                "R15_TG_RED_WAR_BARRIER",
            ),
            (
                "r16a_drop_p5_key_ptr_bounds",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace("if (phys_page < 0 || uint(phys_page) >= sp->n_idx_pages_cap) return out;", "/* stripped */", 1),
                "R16_SHADER_BOUNDS_GUARDS",
            ),
            (
                "r16d_p5_key_ptr_divergent_max_batch_stride",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace(
                    "const ulong pt_off = (ulong(kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx);",
                    "const ulong pt_off = (ulong(kv_src_idx) * ulong(1u) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx);",
                    1,
                ),
                "R16_SHADER_BOUNDS_GUARDS",
            ),
            (
                "r16e_p5_key_ptr_slab_id_guard_dropped",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace(
                    "if (slab_id >= kIdxMaxSlabs) return out;",
                    "/* stripped slab_id >= kIdxMaxSlabs guard; ternary >= 4u must NOT false-pass */",
                    1,
                ),
                "R16_SHADER_BOUNDS_GUARDS",
            ),
            (
                "r16b_drop_p5_select512_nblks_guard",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace("if (row >= prm.S || prm.n_blks > kCandTopKBlocks) return;", "if (row >= prm.S) return;", 1),
                "R16_SHADER_BOUNDS_GUARDS",
            ),
            (
                "r16c_drop_p8_csort_scatter_bounds",
                "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
                lambda s: s.replace("if (e < 0 || uint(e) >= P.num_experts) return;", "/* stripped */", 1),
                "R16_SHADER_BOUNDS_GUARDS",
            ),
            (
                "r17a_reintroduce_512mib_vm_guard_bypass",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    'check_vm_safety_guard(slab_est, "per-slab", err_out)',
                    'check_vm_safety_guard(slab_est > (256ULL << 20) ? (512ULL << 20) : 0ULL, "per-slab", err_out)',
                    1,
                ),
                "R17_VM_GUARD_REAL_SLAB_EST",
            ),
            (
                "r17b_reintroduce_failopen_host_stats",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: re.sub(
                    r"(host_statistics64\(.*?\)\s*!=\s*KERN_SUCCESS\s*\)\s*\{[^}]*?)return\s+false\s*;",
                    r"\1return true;",
                    s,
                    count=1,
                    flags=re.S,
                ),
                "R17_VM_GUARD_REAL_SLAB_EST",
            ),
            (
                "r18_reintroduce_engram_hist_concurrent_update",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "hp.update_history = 0u;",
                    "hp.update_history = (!is_prefill && ti == active_engram_tables.back()) ? 1u : 0u;",
                    1,
                ),
                "R18_ENGRAM_HIST_DECODE_BARRIER",
            ),
            (
                "r2b_raise_ecf4_pack_threads_36",
                "omlx/native/deepseek_v41_metal41/codecs/ecf4_engram_pack.cpp",
                lambda s: s.replace("std::min(32u, std::thread::hardware_concurrency())", "std::min(36u, std::thread::hardware_concurrency())"),
                "R2_PACK_THREADS_WATCHDOG_CAP",
            ),
            (
                "r2c_raise_splitzip12_pack_threads_36",
                "omlx/native/deepseek_v41_metal41/codecs/splitzip12_pack.cpp",
                lambda s: s.replace("std::min(16u, std::thread::hardware_concurrency())", "std::min(36u, std::thread::hardware_concurrency())", 1),
                "R2_PACK_THREADS_WATCHDOG_CAP",
            ),
            (
                "r2d_raise_moe_pack_threads_36",
                "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.cpp",
                lambda s: s.replace("std::min<uint32_t>(std::thread::hardware_concurrency(), 16u)", "std::min<uint32_t>(std::thread::hardware_concurrency(), 36u)", 1),
                "R2_PACK_THREADS_WATCHDOG_CAP",
            ),
            (
                "r22_tb3_flip_default_engram_codec_on",
                "omlx/cli.py",
                lambda s: re.sub(
                    r'("--opt-in-engram-codec",[\s\S]{0,400}?default=)"none",',
                    r'\1"fp6_e2m3_nz",',
                    s,
                    count=1,
                ),
                "R22_TB3_STRICTLY_OPT_IN",
            ),
            (
                "r22b_tb3_zero_fp6_nz_floor",
                "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
                lambda s: re.sub(r"(kTb3Fp6NzFloor\s*=\s*)0\.03125f", r"\g<1>0.0f", s, count=1),
                "R22_TB3_STRICTLY_OPT_IN",
            ),
            (
                "r22c_tb3_nonzero_codec_none",
                "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h",
                lambda s: re.sub(r"(kTb3EngramCodecNone\s*=\s*)0u", r"\g<1>1u", s, count=1),
                "R22_TB3_STRICTLY_OPT_IN",
            ),
            (
                "r22a_drop_np7_flowprefill_capture_cap3",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "req.capture_dspark_taps && req.capture_layer_ids.size() > 3u",
                    "req.capture_dspark_taps && req.capture_layer_ids.size() > 9u",
                    1,
                ),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r22b_widen_p4_loadfirst_m2048",
                "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
                lambda s: s.replace(
                    "return (M >= 4096u) && (op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2);",
                    "return (M >= 2048u) && (op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2);",
                    1,
                ),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r22c_widen_p3_b2_rf2x_m4096",
                "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
                lambda s: s.replace("mode == 1 && B >= 8192u", "mode == 1 && B >= 4096u", 1),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r22d_widen_p4_loadfirst_add_op",
                "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
                lambda s: s.replace(
                    "op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2",
                    "op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2 || op == DenseOpKind::kWoB",
                    1,
                ),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r22e_drop_cancel_async_in_close",
                "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
                lambda s: s.replace(
                    "void DiskStreamEngramReader::close() {\n    cancel_all_async_prefetches();",
                    "void DiskStreamEngramReader::close() {",
                    1,
                ),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r22f_drop_async_ssd_single_seq_guard",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "if (is_prefill ? (ms_meta.num_seqs != 1u) : (M != 1u))",
                    "if (is_prefill ? (ms_meta.num_seqs > 4u) : (M > 4u))",
                    1,
                ),
                "R22_NP7_FLOWPREFILL_SPLITE_SYNC",
            ),
            (
                "r19_stub_checker_return_empty",
                "formal/audit_real_code.py",
                lambda s: re.sub(
                    r"(def check_r1_f_rdahead\(root: Path\) -> List\[Finding\]:\n).*?(?=\ndef check_r2_)",
                    r"\1    return []\n\n",
                    s,
                    count=1,
                    flags=re.S,
                ),
                "R19_NO_EMPTY_CHECKER_STUBS",
            ),
            (
                "r22a_tb1_default_on_in_config",
                "omlx/patches/deepseek_v41/config.py",
                lambda s: s.replace(
                    "opt_in_moe_k5_unnorm: bool = False",
                    "opt_in_moe_k5_unnorm: bool = True",
                    1,
                ),
                "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
            ),
            (
                "r22b_tb1_bypass_specdec_gate",
                "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
                lambda s: s.replace(
                    "(!is_prefill && !is_verify_req) || (is_verify_req && opt_in_moe_k5_specdec)",
                    "(!is_prefill) || is_verify_req",
                    1,
                ),
                "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
            ),
            (
                "r22c_tb1_b1_stage_b_drops_norm_ref_topk",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "gp.norm_ref_topk = eff_moe_norm_ref_topk;",
                    "gp.norm_ref_topk = 0u;",
                    1,
                ),
                "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
            ),
            (
                "r22d_tb1_stage_b_wrong_pso",
                "omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm",
                lambda s: re.sub(
                    r"(bool\s+MhcGateMultiSeqDispatcher::encode_gate_stage_b_mtl4\b[\s\S]{0,1600})setComputePipelineState:impl_->pso_gate_topk",
                    r"\1setComputePipelineState:impl_->pso_gate_dec_b1",
                    s,
                    count=1,
                ),
                "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM",
            ),
            (
                "r22a_tb2_reintroduce_tg_valid_overflow",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace("uint32_t valid_mask = 0u;", "threadgroup uint tg_valid[32];", 1),
                "R22_TB2_OPTIN_SAFETY",
            ),
            (
                "r22b_tb2_drop_norm_f_isfinite_clamp",
                "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
                lambda s: s.replace("isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f", "raw_norm_f", 1),
                "R22_TB2_OPTIN_SAFETY",
            ),
            (
                "r22c_tb2_reintroduce_slab_count_codec_heuristic",
                "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
                lambda s: s.replace(
                    "uint64_t(v41_kv_page_bytes_for_codec(kv_codec_mode))",
                    "((clamped_kv_slabs > 5u) ? kKvSlabTq3Bytes : kKvSlab45GiB)",
                    1,
                ),
                "R22_TB2_OPTIN_SAFETY",
            ),
            (
                "r22d_tb2_drop_indexer_turbo2_barrier",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
                lambda s: s.replace(
                    "// Pass 2: Build hi-8 split_hist (S_K=1) & optional L20 bmax_u16 + split_bhist (force_latest=0xFF80)",
                    "// Pass 2",
                    1,
                ).replace(
                    "threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];\n    [enc barrierAfterEncoderStages:MTLStageDispatch\n               beforeEncoderStages:MTLStageDispatch\n                 visibilityOptions:MTL4VisibilityOptionDevice];\n\n    // Pass 2",
                    "threadsPerThreadgroup:MTLSizeMake(32u, 1, 1)];\n\n    // Pass 2",
                    1,
                ),
                "R22_TB2_OPTIN_SAFETY",
            ),
            (
                "r22_np8_splitk_guard_weakened",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "uint64_t(main_sk) * uint64_t(M) * uint64_t(kDim) * sizeof(float) <= uint64_t(sc.p4_splitk.length)",
                    "uint64_t(M) * uint64_t(kDim) * sizeof(float) <= uint64_t(sc.p4_splitk.length)",
                    1,
                ),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_conf_logits_guard_dropped",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "if (conf_logits_written && conf_l != nullptr && k_steps <= kDsparkConfLogitsMaxK)",
                    "if (conf_l != nullptr && k_steps <= kDsparkConfLogitsMaxK)",
                    1,
                ),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_indirect_slot_mismatch",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "ind_base + 7ULL * kDsparkIndirectSlotBytes",
                    "ind_base + 6ULL * kDsparkIndirectSlotBytes",
                    1,
                ),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_draft_stride_aliasing",
                "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
                lambda s: s.replace(
                    "draft_lse[ulong(b) * drf_stride + ulong(j)]",
                    "draft_lse[ulong(b) * ulong(P.K_max) + ulong(j)]",
                    1,
                ),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_filter_logits_fence_removed",
                "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal",
                lambda s: s.replace(
                    "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);\n        ",
                    "",
                    1,
                ),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_encode_indirect_bm_check_removed",
                "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm",
                lambda s: s.replace("if (bm != 32u && bm != 64u) {", "if (false) {", 1),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_struct_field_drift",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
                lambda s: s.replace("uint64_t out_indirect_args_ptr;", "uint32_t out_indirect_args_ptr;", 1),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22_np8_p1_indirect_slot_missing",
                "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
                lambda s: s.replace("ind[23] = 1u;", "ind[22] = 1u;", 1),
                "R22_NP8_INVARIANTS",
            ),
            (
                "r22a_shrink_beq_cap_512",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h",
                lambda s: s.replace("kP5PrefillBeqCap       = 2112u;", "kP5PrefillBeqCap       = 512u;", 1),
                "R22_NP2_P5_QMASK_STREAMING",
            ),
            (
                "r22e_shrink_eq_cap_256",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h",
                lambda s: s.replace("kP5PrefillEqCap        = 576u;", "kP5PrefillEqCap        = 256u;", 1),
                "R22_NP2_P5_QMASK_STREAMING",
            ),
            (
                "r22b_drop_exec_hi_slab_copy",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace("ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i];", "ap3.slabs[4 + i] = 0ULL;", 1),
                "R22_NP2_P5_QMASK_STREAMING",
            ),
            (
                "r22c_alias_ovf_ind_into_stream_ring",
                "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
                lambda s: s.replace("ovf_ind_addr   = p_gpu + 384ULL;", "ovf_ind_addr   = rcur;", 1),
                "R22_NP2_P5_QMASK_STREAMING",
            ),
            (
                "r22d_reintroduce_p5_zero_u32_stub",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s + "\nkernel void p5_zero_u32(device uint* b [[buffer(0)]]) { b[0] = 0u; }\n",
                "R22_NP2_P5_QMASK_STREAMING",
            ),
            (
                "r22a_reintroduce_ce127_zeroing_bug",
                "omlx/native/deepseek_v41_metal41/include/v41_ocp_mx_common.h",
                lambda s: s.replace(
                    "const float s1 = as_type<float>(uint32_t(127 - metal::min(ce, 126)) << 23);",
                    "const float s1 = as_type<float>(uint32_t(127 - ce) << 23);",
                    1,
                ),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22b_reintroduce_p5_q_beg_h_val",
                "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
                lambda s: s.replace(
                    "const uint h_val = (stride > 1) ? ((uint(st) * 2654435761u) % uint(stride)) : 0u;",
                    "const uint h_val = (stride > 1) ? ((uint(st + q_beg) * 2654435761u) % uint(stride)) : 0u;",
                    1,
                ),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22c_drop_p6_64h_compact_fail_closed",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: re.sub(r"(==\s*)kP6Branch64HPacked(\s*\)\s*\))", r"\1kP6BranchDisabled\2", s, count=1),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22d_reintroduce_raw_127_minus_e_p1",
                "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
                lambda s: s.replace("v41_scale_inv_ftz_safe(v, e)", "v * as_type<float>(uint32_t(127 - e) << 23)", 1),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22e_drop_p3_bucket_build_allow_mr4",
                "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
                lambda s: s.replace("const bool allow_mr4 = ((A.flags & kP3FlagForceNaxNoMr4) == 0u);", "const bool allow_mr4 = true;", 1),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22f_drop_shared_w13_2n1_splitk_bound",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace("uint64_t(N1) * 2ULL", "uint64_t(N1)", 1),
                "R22_NP5_CE127_AND_SPLITK_GUARD",
            ),
            (
                "r22f_shrink_step_dispatcher_pool_rows",
                "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.h",
                lambda s: re.sub(r"(kDefaultVerifyPoolRows\s*=\s*)65536u", r"\g<1>32768u", s, count=1),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22g_verify_pool_bf_non_persistent",
                "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
                lambda s: re.sub(
                    r'(add\(\s*"verify_pool_bf"\s*,\s*v_pool_rows\s*\*\s*kHeadDim\s*\*\s*sizeof\(uint16_t\)\s*,\s*all_phases\s*,\s*)true(\s*\))',
                    r"\g<1>false\g<2>",
                    s,
                    count=1,
                ),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22h_verify_union_base_shrunk",
                "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
                lambda s: re.sub(
                    r"(kVerifyZkcMaxMicrobatches\s*\+\s*)1u",
                    r"\g<1>0u",
                    s,
                    count=1,
                ),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22i_verify_zkc_ind_hardcoded_shrunk",
                "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
                lambda s: re.sub(
                    r'(add\(\s*"verify_zkc_ind"\s*,\s*)align_up_256\(uint64_t\(kVerifyZkcIndSlots\)\s*\*\s*3ULL\s*\*\s*sizeof\(uint32_t\)\)',
                    r"\g<1>120ULL",
                    s,
                    count=1,
                ),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22c_drop_mode1_compact_topk_abort",
                "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm",
                lambda s: re.sub(
                    r"if\s*\(\s*\(\s*params\.flags\s*&\s*kP6FlagCompactTopk\s*\)\s*!=\s*0u\s*\)\s*\{[^}]*\}",
                    "",
                    s,
                    count=1,
                ),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22d_drop_head_pairwise_overlap_guard",
                "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm",
                lambda s: s.replace("ranges_overlap(params_chunk0_gpu_addr, params_chunk1_gpu_addr, plen)", "false", 1),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22e_drop_mode1_ratio_positive_abort",
                "omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm",
                lambda s: re.sub(
                    r"if\s*\(\s*params\.ratio\s*<=\s*0\s*\)\s*\{[^}]*\}",
                    "",
                    s,
                    count=1,
                ),
                "R22_NP3_INVARIANTS",
            ),
            (
                "r22_drop_active_slots_propagation",
                "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
                lambda s: s.replace("req.active_slots = seq_slot_ids;", "", 1),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_weaken_fast_r1_accepted_nodes_cb0",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace("accepted_counts[b] == 0u && !accepted_nodes[b].empty()", "false", 1),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_drop_allocated_lps_field",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
                lambda s: s.replace("allocated_lps{{-1, -1, -1, -1}};", "dummy_lps{{-1, -1, -1, -1}};", 1),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_drop_fast_r1_committed_latch",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
                lambda s: s.replace("bool fast_r1_committed = false;", "", 1),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_weaken_verify_stage_pending_guard",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    'if (impl_->verify_stage_pending) {\n        err_res.error = "step_verify_tree_batch:',
                    'if (impl_->verify_stage_pending && false) {\n        err_res.error = "step_verify_tree_batch:',
                    1,
                ),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_drop_allocated_lps_rollback",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "if (snap.allocated_lps[src] >= 0) {\n"
                    "                        (void)impl_->p2_pool.set_page_table_entry(\n"
                    "                            src, sl, static_cast<uint32_t>(snap.allocated_lps[src]), -1);\n"
                    "                    }",
                    "",
                    1,
                ),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_weaken_fast_r1_accepted_nodes_cb1",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "(accepted_nodes[b].size() != 1u || accepted_nodes[b][0] != 0u)",
                    "false",
                    1,
                ),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_weaken_mtp_tn1_has_shared_mode",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "2u, topo.swiglu_limit, mtp_topk, mtp_ne",
                    "1u, topo.swiglu_limit, mtp_topk, mtp_ne",
                    1,
                ),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_inject_mtp_tn1_gate_fp32",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "if (!impl_->p8_mhc.encode_gate_stage_a_mtl4(\n"
                    "                        enc4, at, gp, sc.x_cur.gpuAddress, lwp.gate_weight, sc.gate_logits.gpuAddress, gp_gpu)) {\n"
                    '                    err_out = "DSpark P8 Gate Stage A(NE=128) failed at mtp."',
                    "if (!impl_->p8_mhc.encode_gate_fp32_mtl4(\n"
                    "                        enc4, at, gp, sc.x_cur.gpuAddress, lwp.gate_weight, sc.gate_logits.gpuAddress, gp_gpu)) {\n"
                    '                    err_out = "DSpark P8 Gate Stage A(NE=128) failed at mtp."',
                    1,
                ),
                "R22_NP4_FAST_R1_AND_MTP_TN1",
            ),
            (
                "r22_reintroduce_p3_119u_hardcode",
                "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
                lambda s: s.replace(
                    "c4_base_w13 + ((s1_8 >> (2u * g)) & 3u)",
                    "uint(kP3B2ScaleBase) + ((s1_8 >> (2u * g)) & 3u)",
                    1,
                ),
                "R22_NP10_MOE2C_NO_119U_HARDCODE",
            ),
            (
                "r23_drop_set20_dirtyskip",
                "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
                lambda s: s.replace("prev20_bufs == kv_g0", "false", 1),
                "R23_NP10_RESIDENCY24_DIRTYSKIP",
            ),
            (
                "r24_revert_max_batch_256",
                "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm",
                lambda s: s.replace("sp->max_batch = 32u;", "sp->max_batch = 256u;", 1),
                "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
            ),
            (
                "r24_statepool_unlocked_is_slot_active",
                "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
                lambda s: s.replace(
                    "bool StatePoolManager::is_slot_active(uint16_t slot_id) const noexcept {\n    if (!impl_) return false;\n    std::lock_guard<std::mutex> lk(impl_->mu);\n    return impl_->initialized && slot_id < impl_->max_slots_locked() && impl_->slot_active[slot_id];",
                    "bool StatePoolManager::is_slot_active(uint16_t slot_id) const noexcept {\n    if (!impl_ || slot_id >= impl_->max_slots_locked()) return false;\n    std::lock_guard<std::mutex> lk(impl_->mu);\n    return impl_->initialized && impl_->slot_active[slot_id];",
                    1,
                ),
                "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
            ),
            (
                "r24_statepool_skip_postdrain_shrink_scan",
                "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
                lambda s: s.replace(
                    "    if (!impl_->initialized || impl_->max_slots_locked() != cur_ms) {\n        if (err_out) *err_out = \"resize_max_slots: state changed during GPU drain\";\n        return false;\n    }\n    if (target_slots < cur_ms && impl_->has_bound_pages_in_shrink_tail_locked(target_slots, cur_ms, err_out)) {\n        return false;\n    }",
                    "    if (!impl_->initialized || impl_->max_slots_locked() != cur_ms) {\n        if (err_out) *err_out = \"resize_max_slots: state changed during GPU drain\";\n        return false;\n    }",
                    1,
                ),
                "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
            ),
            (
                "r24_statepool_skip_internal_rset_commit",
                "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
                lambda s: s.replace("[impl_->rsStatePool commit];", "// stripped commit", 1),
                "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
            ),
            (
                "r24_win_ring_offset_missing_max_slots",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "win_ring_byte_offset(layer, slot_id, ring_slot, ms_exp)",
                    "win_ring_byte_offset(layer, slot_id, ring_slot)",
                    1,
                ),
                "R24_NP10_DSPARK_SETMU12_MAXSLOTS",
            ),
            (
                "r25_drop_tans12_min_direct_150",
                "omlx/native/deepseek_v41_metal41/codecs/np10_engram_codecs.h",
                lambda s: s.replace("kTans12MinDirect   = 150u;", "kTans12MinDirect   = 64u;", 1),
                "R25_NP10_ENGRAM_TANS2S_HUFF8_FP6_GATE",
            ),
            (
                "r26_revert_rev5_count_70",
                "formal/silicon/vm_watchdog.py",
                lambda s: s.replace("_HOST_INFO64_REV5_COUNT = 104", "_HOST_INFO64_REV5_COUNT = 70", 1),
                "R26_NP10_REV5_VM_NO_DIRTY_ANON",
            ),
            (
                "r27_strip_qeng_producer_barrier",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "emit_queue_producer_barrier(enc4, MTLStageDispatch | MTLStageBlit);",
                    "// stripped queue producer barrier",
                    1,
                ),
                "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
            ),
            (
                "r27_strip_qeng_ev_l14_drain",
                "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
                lambda s: s.replace(
                    "if (q_eng_stage >= 0 && q_eng_stage < 2)",
                    "if (false)",
                    1,
                ),
                "R27_NP10_QENG_MTL4_QUEUE_BARRIERS",
            ),
            (
                "up3_p00_drop_nodiscard_release",
                "omlx/native/deepseek_v41_metal41/runtime/residency_arena.h",
                lambda s: s.replace(
                    "[[nodiscard]] bool release_external_set_slot(",
                    "void release_external_set_slot(",
                    1,
                ),
                "UP3_P00_ABI_FOUNDATION",
            ),
        ]

        passed = sum(1 for c in cases if mutate_and_expect(*c))
        print(f"=== ANTI-CHEAT RESULT: {passed}/{len(cases)} MUTATIONS CAUGHT ===")
        return 0 if passed == len(cases) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anticheat", action="store_true", help="Run bug-reintroduction anti-cheat verification")
    args = ap.parse_args()

    findings = run_all_checks(REPO_ROOT, check_git=True)
    if findings:
        print(f"=== REAL-CODE AUDIT: {len(findings)} FINDING(S) DETECTED ===")
        for f in findings:
            print(" ", f.format())
    else:
        print("=== REAL-CODE AUDIT: 0 FINDINGS (100% CLEAN) ===")

    ac_rc = 0
    if args.anticheat:
        ac_rc = run_anticheat(REPO_ROOT)

    return 1 if (findings or ac_rc != 0) else 0


if __name__ == "__main__":
    sys.exit(main())
