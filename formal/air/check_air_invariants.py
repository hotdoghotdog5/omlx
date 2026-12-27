#!/usr/bin/env python3
"""
Metal 4.1 AIR (`air64_v29`) Static Verifier for DeepSeek-V4.1.

Grounded in TensorRace, WarpDRF, M2K, and TensorLean invariants.
Compiles `.metal` shaders offline with Apple's `metal` compiler:
  metal -std=metal4.1 -fmetal-math-mode=safe -S -emit-llvm
Zero GPU runtime calls, zero Metal buffer allocations.

Passes:
  A — Spill & Hardware-Trap Gate:
      * Fail-closed on compile errors
      * Assert `!air.compile.fast_math_disable` is present on every module
      * Detect non-debug dynamic-indexed / unpromoted `alloca` (small documented
        allowlist for proven static-index-only promoted allocas)
      * Detect `bfloat` arithmetic/RMW patterns (`mlx#4603`)
      * Detect `shl i32 ..., 23` FTZ `ce == 127` (`127 - ce`) traps under
        `!air.compile.denorms_disable`
  B — Threadgroup (`addrspace(3)`) Barrier-Phase WAR/RAW/WAW & WarpDRF Checker:
      * CFG basic-block dataflow (including loop back-edges!) over `addrspace(3)`
        globals/GEPs/loads/stores/atomics and `@air.wg.barrier(mem_flags, ...)`
      * Flags intra-phase WAR/RAW/WAW conflicts on non-private slots lacking an
        intervening `air.wg.barrier` with `mem_threadgroup` (bit 2, value 2)
      * Exact iterative post-dominator WarpDRF check flagging `@air.wg.barrier`
        control-dependent on thread/lane/simdgroup ID and `@air.simd_*` /
        `@air.simdgroup.barrier` control-dependent on thread/lane ID
  C — M2K Cross-Boundary AIR-to-C++ Struct ABI & Binding Contract Check:
      * Compiles & runs `formal/air/dump_host_abi.cpp` with `clang++ -std=c++20`
      * Checks every `!air.kernel` struct parameter matches host `sizeof`,
        `alignof`, and key `offsetof` values with 0-byte drift
      * Checks for duplicate `air.location_index` bindings within a kernel

Usage:
  python3 formal/air/check_air_invariants.py --all-shaders
  python3 formal/air/check_air_invariants.py --file path/to/shader.metal --pass a,b,c --json-out out.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
SHADER_DIR = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders"
INCLUDE_DIR = REPO_ROOT / "omlx/native/deepseek_v41_metal41/include"
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
DUMP_HOST_ABI_CPP = pathlib.Path(__file__).resolve().parent / "dump_host_abi.cpp"

# Documented allowlist for proven static-index-only allocas verified zero-spill
# by AGX3 lowering (`formal/silicon/check_applegpu_nt.py`).
# Entries are (shader_filename, function_name_substring, reason).
ALLOWLISTED_STATIC_ALLOCAS: List[Tuple[str, str, str]] = []

# Documented allowlist for proven benign threadgroup barrier patterns.
# Entries are (shader_filename, kernel_name, tg_symbol_substring, reason).
ALLOWLISTED_TG_RACES: List[Tuple[str, str, str, str]] = []

# Scalar / vector builtin types skipped during Pass C struct lookup.
BUILTIN_METAL_TYPES: FrozenSet[str] = frozenset({
    "bool", "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong",
    "half", "bfloat", "float", "size_t", "ptrdiff_t", "void",
    "bool2", "bool3", "bool4",
    "char2", "char3", "char4",
    "uchar2", "uchar3", "uchar4",
    "short2", "short3", "short4",
    "ushort2", "ushort3", "ushort4",
    "int2", "int3", "int4",
    "uint2", "uint3", "uint4",
    "long2", "long3", "long4",
    "ulong2", "ulong3", "ulong4",
    "half2", "half3", "half4",
    "bfloat2", "bfloat3", "bfloat4",
    "float2", "float3", "float4",
})

# Internal Metal / MPP wrapper types whose stack allocas are lowered away by AGX3
# (only flagged if dynamically indexed with a runtime SSA register!).
MPP_WRAPPER_PREFIXES = (
    '%"class.mpp::',
    '%"struct.mpp::',
    '%"struct.metal::cooperative_tensor',
    '%"struct.metal::tensor',
    '%"struct.metal::_atomic',
    '%class.anon',
)

# Thread/lane/simdgroup ID kernel metadata tags
WG_DIVERGENT_ARG_TAGS = frozenset({
    "air.thread_index_in_threadgroup",
    "air.thread_position_in_threadgroup",
    "air.thread_index_in_simdgroup",
    "air.simdgroup_index_in_threadgroup",
    "air.thread_position_in_grid",
    "air.thread_index_in_grid",
})
SIMD_DIVERGENT_ARG_TAGS = frozenset({
    "air.thread_index_in_threadgroup",
    "air.thread_position_in_threadgroup",
    "air.thread_index_in_simdgroup",
    "air.thread_position_in_grid",
    "air.thread_index_in_grid",
})
WG_DIVERGENT_INTRINSICS = (
    "@air.get_thread_position_in_threadgroup",
    "@air.get_thread_index_in_threadgroup",
    "@air.get_thread_index_in_simdgroup",
    "@air.get_simdgroup_index_in_threadgroup",
    "@air.get_thread_position_in_grid",
)
SIMD_DIVERGENT_INTRINSICS = (
    "@air.get_thread_position_in_threadgroup",
    "@air.get_thread_index_in_threadgroup",
    "@air.get_thread_index_in_simdgroup",
    "@air.get_thread_position_in_grid",
)

# Metal mem_flags::mem_threadgroup bit
METAL_MEM_THREADGROUP_BIT = 2


@dataclass
class Finding:
    pass_name: str      # "A", "B", "C", or "COMPILE"
    severity: str       # "ERROR" or "WARN"
    code: str
    shader: str
    function: str
    detail: str
    line: int = 0

    def format(self) -> str:
        loc = f"{self.shader}:{self.function}" + (f":{self.line}" if self.line else "")
        return f"[{self.severity}] [{self.pass_name}:{self.code}] {loc} — {self.detail}"


@dataclass
class KernelArgMeta:
    arg_idx: int
    kind: str = ""
    location_index: Optional[int] = None
    address_space: Optional[int] = None
    type_size: Optional[int] = None
    type_align: Optional[int] = None
    type_name: str = ""
    arg_name: str = ""
    struct_fields: List[Tuple[int, int, str, str]] = field(default_factory=list)  # (off, sz, ty, name)


@dataclass
class KernelMeta:
    name: str
    args: List[KernelArgMeta] = field(default_factory=list)


@dataclass
class ParsedFunction:
    name: str
    params: List[Tuple[str, str]]  # (type_str, ssa_name)
    body_lines: List[Tuple[int, str]]  # (1-based line in .ll, text)
    is_kernel: bool = False


@dataclass
class AccessEvent:
    kind: str       # "R", "W", "A" (atomic)
    sym: str        # base addrspace(3) symbol
    ptr_expr: str   # normalized GEP index signature (e.g. "0,0" or "0,%tid")
    line: int
    is_tid_private: bool = False  # indexed strictly by thread-ID
    guard: Optional[Tuple[str, str]] = None  # ("eq", const) if guarded by tid == const


# ---------------------------------------------------------------------------
# Compiler discovery
# ---------------------------------------------------------------------------

def find_metal_toolchain_bin() -> pathlib.Path:
    cryptex_root = pathlib.Path("/private/var/run/com.apple.security.cryptexd/mnt")
    try:
        if cryptex_root.is_dir():
            for mnt in sorted(cryptex_root.glob("com.apple.MobileAsset.MetalToolchain-*"), reverse=True):
                cand = mnt / "Metal.xctoolchain" / "usr" / "bin"
                if (cand / "metal").is_file() and (cand / "metallib").is_file():
                    return cand
    except OSError:
        pass
    try:
        rc_xb = subprocess.run(["xcodebuild", "-showComponent", "MetalToolchain"], capture_output=True, text=True)
    except FileNotFoundError:
        rc_xb = None
    if rc_xb is not None and rc_xb.returncode == 0:
        for line in rc_xb.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                base = pathlib.Path(line.split("Toolchain Search Path:", 1)[1].strip())
                cand = base / "Metal.xctoolchain" / "usr" / "bin"
                if (cand / "metal").is_file() and (cand / "metallib").is_file():
                    return cand
    r = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f"metal compiler not found: {r.stderr.strip()}")
    return pathlib.Path(r.stdout.strip()).parent


def find_macos_sdk() -> Optional[pathlib.Path]:
    sdk_path = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
    if sdk_path.is_dir():
        return sdk_path
    try:
        r = subprocess.run(["xcrun", "--sdk", "macosx", "--show-sdk-path"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            p = pathlib.Path(r.stdout.strip())
            if p.is_dir():
                return p
    except FileNotFoundError:
        pass
    return None


def compile_metal_to_air_ll(
    tc_bin: pathlib.Path,
    sdk: Optional[pathlib.Path],
    shader_path: pathlib.Path,
    out_ll: pathlib.Path,
    include_dirs: List[pathlib.Path],
) -> Tuple[bool, str]:
    cmd = [
        str(tc_bin / "metal"),
        "-std=metal4.1",
        "-fmetal-math-mode=safe",
    ]
    if sdk is not None:
        cmd.extend(["-isysroot", str(sdk)])
    for inc in include_dirs:
        if inc.is_dir():
            cmd.extend(["-I", str(inc)])
    cmd.extend(["-S", "-emit-llvm", str(shader_path), "-o", str(out_ll)])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err_lines = [ln for ln in r.stderr.splitlines() if "error:" in ln or "fatal error:" in ln]
        summary = " | ".join(err_lines[:4]) if err_lines else r.stderr.strip()[:400]
        return False, summary
    return True, ""


# ---------------------------------------------------------------------------
# LLVM IR & Metadata Parsers
# ---------------------------------------------------------------------------

_MD_DEF_RE = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!\{(.*)\}$")
_MD_REF_RE = re.compile(r"!(\d+)")
_FUNC_DEF_RE = re.compile(r"^define\s+.*?\s+@(?:\"([^\"]+)\"|([^\s(]+))\s*\((.*)\)\s*(?:local_unnamed_addr\s*)?(?:#\d+\s*)?\{$")
_BB_LABEL_RE = re.compile(r"^(?:\"?([^\":\s]+)\"?):(?:\s*;.*)?$")
_ALLOCA_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*alloca\s+([^,\n]+)")
_GEP_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*getelementptr\s+(?:inbounds\s+)?[^,]+,\s*([^,\n]+)(?:,\s*(.*))?$")
_CAST_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*(?:bitcast|addrspacecast)\s+.*?\s+((?:%|@)[\w.$]+)\s+to\s+")
_PHI_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*phi\s+")
_SELECT_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*select\s+i1\s+([^,]+),\s*[^,]+?\s+((?:%|@)[\w.$]+),\s*[^,]+?\s+((?:%|@)[\w.$]+)")
_LOAD_RE = re.compile(r"^\s*(?:%[\w.$]+\s*=\s*)?load\s+(?:atomic\s+|volatile\s+)*([^,]+),\s*([^,\n]+?)(?:\s+((?:%|@)[\w.$]+|getelementptr\s*\([^)]+\)|bitcast\s*\([^)]+\)))?(?:,|$)")
_STORE_RE = re.compile(r"^\s*store\s+(?:atomic\s+|volatile\s+)*[^,]+,\s*[^,]+?\s+((?:%|@)[\w.$]+|getelementptr\s*\([^)]+\)|bitcast\s*\([^)]+\))(?:,|$)")
_ATOMICRMW_RE = re.compile(r"^\s*(?:%[\w.$]+\s*=\s*)?atomicrmw\s+(?:volatile\s+)?(\w+)\s+[^,]+?\s+((?:%|@)[\w.$]+|getelementptr\s*\([^)]+\)|bitcast\s*\([^)]+\)),")
_SHL23_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*shl\s+(?:nsw\s+|nuw\s+)*i32\s+(%[\w.$]+),\s*23\b")
_SUB_CONST_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*sub\s+(?:nsw\s+|nuw\s+)*i32\s+(\d+),\s*(%[\w.$]+)")
_ADD_CONST_RE = re.compile(r"^\s*(%[\w.$]+)\s*=\s*(?:add|zext|and|or|xor)\s+.*")
_BFLOAT_ARITH_RE = re.compile(r"\b(?:fadd|fsub|fmul)\s+(?:fast\s+|nnan\s+|ninf\s+|nsz\s+|arcp\s+|contract\s+|afn\s+|reassoc\s+)*(?:<\d+\s+x\s+)?bfloat\b")
_CONST_INT_RE = re.compile(r"^(?:-?\d+|true|false|undef|poison|null|zeroinitializer)$")
_SSA_REF_RE = re.compile(r"%[\w.$]+")
_GLOBAL_REF_RE = re.compile(r"@[\w.$]+")


def _parse_md_tokens(body: str) -> List[str]:
    """Tokenize LLVM metadata tuple body respecting quoted strings and ()/[]/{} nesting."""
    tokens: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " ,\t":
            i += 1
        if i >= n:
            break
        if body.startswith('!"', i):
            j = i + 2
            while j < n and body[j] != '"':
                if body[j] == "\\" and j + 1 < n:
                    j += 2
                else:
                    j += 1
            tokens.append(body[i : j + 1])
            i = j + 1
        else:
            j = i
            depth = 0
            while j < n:
                ch = body[j]
                if ch == '"':
                    j += 1
                    while j < n and body[j] != '"':
                        j += 2 if body[j] == "\\" else 1
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
                elif ch == "," and depth == 0:
                    break
                j += 1
            tokens.append(body[i:j].strip())
            i = j + 1
    return tokens


def _unquote_md_str(tok: str) -> Optional[str]:
    if tok.startswith('!"') and tok.endswith('"'):
        return tok[2:-1]
    return None


def _parse_md_i32(tok: str) -> Optional[int]:
    m = re.match(r"^i(?:32|64)\s+(-?\d+)$", tok)
    return int(m.group(1)) if m else None


def parse_module_metadata(lines: List[str]) -> Tuple[Set[str], Dict[str, KernelMeta], Set[str]]:
    """Return (compile_options, kernels_by_name, tg_globals)."""
    md_defs: Dict[str, str] = {}
    compile_opt_ids: List[str] = []
    kernel_ids: List[str] = []
    tg_globals: Set[str] = set()

    for line in lines:
        if line.startswith("@") and " addrspace(3) global " in line:
            gname = line.split("=", 1)[0].strip()
            tg_globals.add(gname)
        elif line.startswith("!air.compile_options"):
            compile_opt_ids.extend(_MD_REF_RE.findall(line.split("=", 1)[1]))
        elif line.startswith("!air.kernel"):
            kernel_ids.extend(_MD_REF_RE.findall(line.split("=", 1)[1]))
        elif line.startswith("!"):
            m = _MD_DEF_RE.match(line)
            if m:
                md_defs[m.group(1)] = m.group(2)

    compile_opts: Set[str] = set()
    for cid in compile_opt_ids:
        body = md_defs.get(cid, "")
        for tok in _parse_md_tokens(body):
            s = _unquote_md_str(tok)
            if s:
                compile_opts.add(s)

    kernels: Dict[str, KernelMeta] = {}
    for kid in kernel_ids:
        body = md_defs.get(kid, "")
        toks = _parse_md_tokens(body)
        if not toks:
            continue
        mfn = re.search(r'@(?:"([^"]+)"|([^\s,)]+))\s*$', toks[0])
        if not mfn:
            continue
        kname = mfn.group(1) or mfn.group(2)
        km = KernelMeta(name=kname)
        # Arg list is the 3rd element (!NN)
        if len(toks) >= 3:
            am = _MD_REF_RE.match(toks[2])
            if am and am.group(1) in md_defs:
                arg_refs = _MD_REF_RE.findall(md_defs[am.group(1)])
                for aref in arg_refs:
                    abody = md_defs.get(aref, "")
                    atoks = _parse_md_tokens(abody)
                    if not atoks:
                        continue
                    aidx = _parse_md_i32(atoks[0])
                    if aidx is None:
                        continue
                    ameta = KernelArgMeta(arg_idx=aidx)
                    if len(atoks) >= 2:
                        s = _unquote_md_str(atoks[1])
                        if s:
                            ameta.kind = s
                    i = 2
                    while i < len(atoks):
                        key = _unquote_md_str(atoks[i])
                        if key == "air.location_index" and i + 1 < len(atoks):
                            ameta.location_index = _parse_md_i32(atoks[i + 1])
                            i += 2
                        elif key == "air.address_space" and i + 1 < len(atoks):
                            ameta.address_space = _parse_md_i32(atoks[i + 1])
                            i += 2
                        elif key == "air.arg_type_size" and i + 1 < len(atoks):
                            ameta.type_size = _parse_md_i32(atoks[i + 1])
                            i += 2
                        elif key == "air.arg_type_align_size" and i + 1 < len(atoks):
                            ameta.type_align = _parse_md_i32(atoks[i + 1])
                            i += 2
                        elif key == "air.arg_type_name" and i + 1 < len(atoks):
                            ameta.type_name = _unquote_md_str(atoks[i + 1]) or ""
                            i += 2
                        elif key == "air.arg_name" and i + 1 < len(atoks):
                            ameta.arg_name = _unquote_md_str(atoks[i + 1]) or ""
                            i += 2
                        elif key == "air.struct_type_info" and i + 1 < len(atoks):
                            sref = _MD_REF_RE.match(atoks[i + 1])
                            if sref and sref.group(1) in md_defs:
                                stoks = _parse_md_tokens(md_defs[sref.group(1)])
                                # Entries come in groups of 5: offset, size, flags/pad, type, name
                                j = 0
                                while j + 4 < len(stoks):
                                    foff = _parse_md_i32(stoks[j])
                                    fsz = _parse_md_i32(stoks[j + 1])
                                    fty = _unquote_md_str(stoks[j + 3]) or ""
                                    fnm = _unquote_md_str(stoks[j + 4]) or ""
                                    if foff is not None and fsz is not None:
                                        ameta.struct_fields.append((foff, fsz, fty, fnm))
                                    j += 5
                            i += 2
                        else:
                            i += 1
                    km.args.append(ameta)
        kernels[kname] = km
    return compile_opts, kernels, tg_globals


def parse_functions(lines: List[str], kernel_names: Set[str]) -> List[ParsedFunction]:
    funcs: List[ParsedFunction] = []
    cur: Optional[ParsedFunction] = None
    for lineno, line in enumerate(lines, 1):
        if cur is None:
            if line.startswith("define "):
                m = _FUNC_DEF_RE.match(line)
                if m:
                    fname = m.group(1) or m.group(2)
                    params_str = m.group(3)
                    params: List[Tuple[str, str]] = []
                    if params_str.strip():
                        for p in _split_top_level_commas(params_str):
                            p = p.strip()
                            pm = re.search(r"(%[\w.$]+)\s*$", p)
                            if pm:
                                params.append((p[: pm.start()].strip(), pm.group(1)))
                    cur = ParsedFunction(name=fname, params=params, body_lines=[], is_kernel=(fname in kernel_names))
        else:
            if line == "}":
                funcs.append(cur)
                cur = None
            else:
                cur.body_lines.append((lineno, line))
    return funcs


def _split_top_level_commas(s: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _is_allowlisted_alloca(shader_name: str, func_name: str) -> bool:
    for sh, fn_sub, _ in ALLOWLISTED_STATIC_ALLOCAS:
        if sh == shader_name and fn_sub in func_name:
            return True
    return False


def _is_allowlisted_tg(shader_name: str, kernel_name: str, sym: str) -> bool:
    for sh, kn, sym_sub, _ in ALLOWLISTED_TG_RACES:
        if sh == shader_name and kn == kernel_name and sym_sub in sym:
            return True
    return False


# ---------------------------------------------------------------------------
# Pass A — Spill & Hardware-Trap Gate
# ---------------------------------------------------------------------------

def run_pass_a(
    shader_name: str,
    compile_opts: Set[str],
    funcs: List[ParsedFunction],
    strict_allowlist: bool = False,
) -> Tuple[List[Finding], Dict[str, int]]:
    findings: List[Finding] = []
    stats = {
        "total_allocas": 0,
        "mpp_allocas": 0,
        "static_allocas": 0,
        "dynamic_allocas": 0,
        "bfloat_rmw": 0,
        "ftz_ce127": 0,
    }

    if "air.compile.fast_math_disable" not in compile_opts:
        findings.append(Finding(
            "A", "ERROR", "MISSING_FAST_MATH_DISABLE", shader_name, "<module>",
            f"!air.compile.fast_math_disable missing from compile options: {sorted(compile_opts)}",
        ))

    denorms_disabled = "air.compile.denorms_disable" in compile_opts

    for fn in funcs:
        # Track alloca definitions -> type, line
        allocas: Dict[str, Tuple[str, int]] = {}
        # Pointer derivation from allocas: derived_ssa -> root_alloca_ssa
        alloca_alias: Dict[str, str] = {}
        # Track sub/add/and/zext defs for FTZ ce==127 trace
        def_map: Dict[str, Tuple[int, str]] = {}

        for lineno, text in fn.body_lines:
            s = text.strip()
            if not s or s.startswith(";"):
                continue

            # Alloca collection
            am = _ALLOCA_RE.match(text)
            if am:
                var, ty = am.group(1), am.group(2).strip()
                allocas[var] = (ty, lineno)
                alloca_alias[var] = var
                stats["total_allocas"] += 1
                if ty.startswith(MPP_WRAPPER_PREFIXES):
                    stats["mpp_allocas"] += 1

            # Capture def for FTZ trace
            if s.startswith("%") and " = " in s:
                lhs, rhs = s.split(" = ", 1)
                def_map[lhs.strip()] = (lineno, rhs)

            # bfloat arithmetic / RMW (`mlx#4603`)
            if _BFLOAT_ARITH_RE.search(s):
                stats["bfloat_rmw"] += 1
                findings.append(Finding(
                    "A", "ERROR", "BFLOAT_RMW_TRAP", shader_name, fn.name,
                    f"bfloat floating-point op (mlx#4603 hazard): {s[:120]}",
                    lineno,
                ))
            elif "atomicrmw" in s and "bfloat" in s:
                stats["bfloat_rmw"] += 1
                findings.append(Finding(
                    "A", "ERROR", "BFLOAT_RMW_TRAP", shader_name, fn.name,
                    f"bfloat atomicrmw (mlx#4603 hazard): {s[:120]}",
                    lineno,
                ))
            elif "@air.atomic." in s and "bfloat" in s:
                stats["bfloat_rmw"] += 1
                findings.append(Finding(
                    "A", "ERROR", "BFLOAT_RMW_TRAP", shader_name, fn.name,
                    f"bfloat atomic intrinsic (mlx#4603 hazard): {s[:120]}",
                    lineno,
                ))

        # Check alloca uses for dynamic GEP indices
        dynamic_flagged: Set[str] = set()
        for lineno, text in fn.body_lines:
            s = text.strip()
            cm = _CAST_RE.match(text)
            if cm:
                dst, src = cm.group(1), cm.group(2)
                if src in alloca_alias:
                    alloca_alias[dst] = alloca_alias[src]
                continue
            gm = _GEP_RE.match(text)
            if gm:
                dst, ptr_part, idx_part = gm.group(1), gm.group(2), gm.group(3) or ""
                pm = re.search(r"(%[\w.$]+)\s*$", ptr_part.strip())
                if pm and pm.group(1) in alloca_alias:
                    root = alloca_alias[pm.group(1)]
                    alloca_alias[dst] = root
                    # Inspect each GEP index operand for non-constant SSA register
                    for tok in _split_top_level_commas(idx_part):
                        t = tok.strip()
                        if not t:
                            continue
                        val = t.split()[-1]
                        if val.startswith("%") and root not in dynamic_flagged:
                            dynamic_flagged.add(root)
                            ty, aline = allocas[root]
                            if not strict_allowlist and _is_allowlisted_alloca(shader_name, fn.name):
                                continue
                            stats["dynamic_allocas"] += 1
                            findings.append(Finding(
                                "A", "ERROR", "ALLOCA_DYNAMIC_INDEX", shader_name, fn.name,
                                f"dynamic-indexed alloca {root} ({ty}) via '{t}' at line {lineno} (spill risk)",
                                aline,
                            ))

        stats["static_allocas"] += (len(allocas) - len(dynamic_flagged))

        # FTZ ce == 127 trap check under !air.compile.denorms_disable:
        # flag `shl i32 %x, 23` where `%x` derives from `sub i32 127, %ce`
        # AND S-0265 #2 exponent-shift overflow check:
        # flag `shl i32 %x, 23` where `%x` derives from `add i32 %base, C` (C >= 6)
        # without an upper-bound clamp keeping (base + C) <= 254.
        for lineno, text in fn.body_lines:
            sm = _SHL23_RE.match(text)
            if not sm:
                continue
            shl_src = sm.group(2)
            if denorms_disabled and _derives_from_127_minus(shl_src, def_map, max_depth=4):
                stats["ftz_ce127"] += 1
                findings.append(Finding(
                    "A", "ERROR", "FTZ_CE127_TRAP", shader_name, fn.name,
                    f"shl i32 {shl_src}, 23 derived from (127 - ce) under air.compile.denorms_disable (hits 0/FTZ when ce==127)",
                    lineno,
                ))
            ovf = _derives_from_unclamped_exp_add(shl_src, def_map, max_depth=4)
            if ovf is not None:
                add_const, src_line = ovf
                stats.setdefault("exp_shift_overflow", 0)
                stats["exp_shift_overflow"] += 1
                findings.append(Finding(
                    "A", "ERROR", "EXP_SHIFT_OVERFLOW_TRAP", shader_name, fn.name,
                    f"shl i32 {shl_src}, 23 derived from unclamped (x + {add_const}) at L{src_line} (S-0265 #2: overflows IEEE-754 exp >= 255 for x >= {255 - add_const})",
                    lineno,
                ))
            # Also catch LLVM-distributed form: `add i32 (shl i32 %base, 23), (C << 23)`
        for lineno, text in fn.body_lines:
            am = re.match(r"^\s*(%[\w.$]+)\s*=\s*add\s+(?:nsw\s+|nuw\s+)*i32\s+(%[\w.$]+),\s*(\d+)\b", text)
            if not am:
                continue
            lhs, op1, imm_s = am.group(1), am.group(2), am.group(3)
            imm = int(imm_s)
            if imm <= 0 or (imm & 0x7FFFFF) != 0:
                continue
            c = imm >> 23
            if c < 6 or c > 127:
                continue
            op1_def = def_map.get(op1)
            if not op1_def:
                continue
            _, op1_rhs = op1_def
            sm2 = re.match(r"^shl\s+(?:nsw\s+|nuw\s+)*i32\s+(%[\w.$]+),\s*23\b", op1_rhs)
            if not sm2:
                continue
            base_ssa = sm2.group(1)
            if _is_clamped_at_most(base_ssa, 254 - c, def_map, max_depth=4):
                continue
            stats.setdefault("exp_shift_overflow", 0)
            stats["exp_shift_overflow"] += 1
            findings.append(Finding(
                "A", "ERROR", "EXP_SHIFT_OVERFLOW_TRAP", shader_name, fn.name,
                f"add i32 {op1}, {imm} (distributed (x + {c}) << 23) without clamp x <= {254 - c} (S-0265 #2: overflows IEEE-754 exp >= 255 for x >= {255 - c})",
                lineno,
            ))

    return findings, stats


def _is_clamped_at_most(ssa: str, max_val: int, def_map: Dict[str, Tuple[int, str]], max_depth: int) -> bool:
    """Return True if `ssa` is statically guaranteed <= max_val via min/and/select."""
    visited: Set[str] = set()
    q = deque([(ssa, 0)])
    while q:
        cur, depth = q.popleft()
        if cur in visited or depth > max_depth:
            continue
        visited.add(cur)
        entry = def_map.get(cur)
        if not entry:
            continue
        _, rhs = entry
        mm = re.search(r"llvm\.(?:u|s)min\.i32\([^,]+,\s*i32\s+(\d+)\)", rhs)
        if mm and int(mm.group(1)) <= max_val:
            return True
        am = re.match(r"^and\s+i32\s+%[\w.$]+,\s*(\d+)\b", rhs)
        if am and int(am.group(1)) <= max_val:
            return True
        if rhs.startswith("select "):
            sm = re.search(r",\s*i32\s+(\d+)\s*$", rhs)
            if sm and int(sm.group(1)) <= max_val:
                return True
        if re.match(r"^(?:zext|trunc|and)\b", rhs):
            for nxt in _SSA_REF_RE.findall(rhs):
                q.append((nxt, depth + 1))
    return False


def _derives_from_unclamped_exp_add(
    ssa: str,
    def_map: Dict[str, Tuple[int, str]],
    max_depth: int,
) -> Optional[Tuple[int, int]]:
    """Return (add_const, def_line) if `ssa` derives from `add i32 %base, C` (C >= 6)
    without an explicit clamp to <= 254 (or <= 254 - C)."""
    visited: Set[str] = set()
    q = deque([(ssa, 0)])
    while q:
        cur, depth = q.popleft()
        if cur in visited or depth > max_depth:
            continue
        visited.add(cur)
        entry = def_map.get(cur)
        if not entry:
            continue
        dline, rhs = entry
        # Skip if explicitly clamped via min(x, K) where K <= 254
        if "llvm.umin" in rhs or "llvm.smin" in rhs:
            mm = re.search(r",\s*i32\s+(\d+)\)", rhs)
            if mm and int(mm.group(1)) <= 254:
                continue
        if rhs.startswith("select "):
            sm = re.search(r",\s*i32\s+(\d+)\s*$", rhs)
            if sm and int(sm.group(1)) <= 254:
                continue
        am = re.match(r"^add\s+(?:nsw\s+|nuw\s+)*i32\s+(%[\w.$]+),\s*(\d+)\b", rhs)
        if am:
            c = int(am.group(2))
            if c >= 6:
                return (c, dline)
            continue
        if re.match(r"^(?:zext|sext|trunc|and)\b", rhs):
            # Masked with <= 0xFE (254) or smaller cannot reach 255
            mask_m = re.match(r"^and\s+i32\s+%[\w.$]+,\s*(\d+)\b", rhs)
            if mask_m and int(mask_m.group(1)) <= 254:
                continue
            for nxt in _SSA_REF_RE.findall(rhs):
                q.append((nxt, depth + 1))
    return None


def _derives_from_127_minus(ssa: str, def_map: Dict[str, Tuple[int, str]], max_depth: int) -> bool:
    visited: Set[str] = set()
    q = deque([(ssa, 0)])
    while q:
        cur, depth = q.popleft()
        if cur in visited or depth > max_depth:
            continue
        visited.add(cur)
        entry = def_map.get(cur)
        if not entry:
            continue
        _, rhs = entry
        if re.match(r"^sub\s+(?:nsw\s+|nuw\s+)*i32\s+127,\s*%[\w.$]+", rhs):
            return True
        if re.match(r"^(?:zext|sext|trunc|and|or|xor|add|select|phi)\b", rhs):
            # Only follow non-shift/non-float transforms; stop if clamped away from 0
            if re.search(r"\bicmp\b", rhs) and "select" in rhs:
                # Check if select clamps to >= 1
                if re.search(r",\s*i32\s+[1-9]\d*", rhs):
                    continue
            for nxt in _SSA_REF_RE.findall(rhs):
                q.append((nxt, depth + 1))
    return False


# ---------------------------------------------------------------------------
# Pass B — Threadgroup Barrier-Phase WAR/RAW/WAW & WarpDRF Checker
# ---------------------------------------------------------------------------

@dataclass
class BasicBlock:
    label: str
    insns: List[Tuple[int, str]] = field(default_factory=list)
    succs: List[str] = field(default_factory=list)
    preds: List[str] = field(default_factory=list)


def _build_cfg(fn: ParsedFunction) -> Tuple[str, Dict[str, BasicBlock]]:
    blocks: Dict[str, BasicBlock] = {}
    order: List[str] = []
    cur_label = "__entry__"
    blocks[cur_label] = BasicBlock(label=cur_label)
    order.append(cur_label)

    for lineno, line in fn.body_lines:
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        lm = _BB_LABEL_RE.match(line)
        if lm:
            lbl = lm.group(1)
            # If entry block was completely empty, drop placeholder
            if cur_label == "__entry__" and not blocks[cur_label].insns:
                del blocks[cur_label]
                order.pop()
            cur_label = lbl
            if lbl not in blocks:
                blocks[lbl] = BasicBlock(label=lbl)
                order.append(lbl)
            continue
        blocks[cur_label].insns.append((lineno, s))

    # Extract terminator edges
    for lbl, bb in blocks.items():
        if not bb.insns:
            continue
        _, term = bb.insns[-1]
        succs: List[str] = []
        if term.startswith("br "):
            succs = re.findall(r"label\s+%\"?([^\",\s)]+)\"?", term)
        elif term.startswith("switch "):
            succs = re.findall(r"label\s+%\"?([^\",\s)]+)\"?", term)
        elif term.startswith("indirectbr "):
            succs = re.findall(r"label\s+%\"?([^\",\s)]+)\"?", term)
        # Deduplicate while preserving order
        seen: Set[str] = set()
        for sc in succs:
            if sc in blocks and sc not in seen:
                seen.add(sc)
                bb.succs.append(sc)
                blocks[sc].preds.append(lbl)

    entry = order[0] if order else "__entry__"
    return entry, blocks


def _compute_dominators(entry: str, blocks: Dict[str, BasicBlock]) -> Dict[str, Set[str]]:
    """Exact iterative dominators on the CFG."""
    nodes = list(blocks.keys())
    all_nodes = set(nodes)
    dom: Dict[str, Set[str]] = {n: ({entry} if n == entry else set(all_nodes)) for n in nodes}
    changed = True
    iters = 0
    while changed and iters < 200:
        changed = False
        iters += 1
        for n in nodes:
            if n == entry:
                continue
            valid_preds = [p for p in blocks[n].preds if p in dom]
            if not valid_preds:
                new_set = {n}
            else:
                inter = set(dom[valid_preds[0]])
                for p in valid_preds[1:]:
                    inter.intersection_update(dom[p])
                inter.add(n)
                new_set = inter
            if new_set != dom[n]:
                dom[n] = new_set
                changed = True
    return dom


def _build_tid_affine_exprs(
    fn: ParsedFunction,
    direct_tid_ssa: Set[str],
) -> Dict[str, str]:
    """Map SSA values that are strictly injective affine functions of thread ID to a canonical string.

    Handles patterns emitted by Metal for per-thread private threadgroup slots:
      - %tid
      - add %tid, C   /   add C, %tid
      - shl %tid, k   /   mul %tid, C (C != 0)
      - or (shl %tid, k), r   (where 0 <= r < (1 << k))
      - zext/sext of any of the above
    """
    exprs: Dict[str, str] = {t: f"tid({t})" for t in sorted(direct_tid_ssa)}
    changed = True
    iters = 0
    while changed and iters < 8:
        changed = False
        iters += 1
        for _, text in fn.body_lines:
            s = text.strip()
            if not s.startswith("%") or " = " not in s:
                continue
            lhs, rhs = s.split(" = ", 1)
            lhs = lhs.strip()
            if lhs in exprs:
                continue
            m = re.match(r"^(?:zext|sext)\s+i\d+\s+(%[\w.$]+)\s+to\s+i\d+", rhs)
            if m and m.group(1) in exprs:
                exprs[lhs] = exprs[m.group(1)]
                changed = True
                continue
            m = re.match(r"^add\s+(?:nsw\s+|nuw\s+)*i\d+\s+(%[\w.$]+),\s*(-?\d+)\b", rhs)
            if m and m.group(1) in exprs:
                exprs[lhs] = f"({exprs[m.group(1)]}+{m.group(2)})"
                changed = True
                continue
            m = re.match(r"^shl\s+(?:nsw\s+|nuw\s+)*i\d+\s+(%[\w.$]+),\s*(\d+)\b", rhs)
            if m and m.group(1) in exprs:
                exprs[lhs] = f"({exprs[m.group(1)]}<<{m.group(2)})"
                changed = True
                continue
            m = re.match(r"^mul\s+(?:nsw\s+|nuw\s+)*i\d+\s+(%[\w.$]+),\s*([1-9]\d*)\b", rhs)
            if m and m.group(1) in exprs:
                exprs[lhs] = f"({exprs[m.group(1)]}*{m.group(2)})"
                changed = True
                continue
            m = re.match(r"^or\s+(?:disjoint\s+)?i\d+\s+(%[\w.$]+),\s*(\d+)\b", rhs)
            if m and m.group(1) in exprs:
                base = exprs[m.group(1)]
                if "<<" in base:
                    exprs[lhs] = f"({base}|{m.group(2)})"
                    changed = True
                    continue
    return exprs


def _compute_post_dominators(blocks: Dict[str, BasicBlock]) -> Tuple[Dict[str, Set[str]], Dict[str, Optional[str]]]:
    """Exact iterative post-dominators and immediate post-dominators on the CFG."""
    nodes = list(blocks.keys())
    all_nodes = set(nodes)
    exits = [n for n in nodes if not blocks[n].succs]
    if not exits:
        return {n: {n} for n in nodes}, {n: None for n in nodes}

    pdom: Dict[str, Set[str]] = {}
    for n in nodes:
        pdom[n] = {n} if n in exits else set(all_nodes)

    changed = True
    iters = 0
    while changed and iters < 200:
        changed = False
        iters += 1
        for n in nodes:
            if n in exits:
                continue
            valid_succs = [s for s in blocks[n].succs if s in pdom]
            if not valid_succs:
                new_set = {n}
            else:
                inter = set(pdom[valid_succs[0]])
                for s in valid_succs[1:]:
                    inter.intersection_update(pdom[s])
                inter.add(n)
                new_set = inter
            if new_set != pdom[n]:
                pdom[n] = new_set
                changed = True

    ipdom: Dict[str, Optional[str]] = {}
    for n in nodes:
        strict = pdom[n] - {n}
        if not strict:
            ipdom[n] = None
            continue
        # Immediate post-dominator is the strict post-dominator post-dominated by all others
        cand: Optional[str] = None
        for p in strict:
            if all(p in pdom[other] for other in strict if other != p):
                cand = p
                break
        ipdom[n] = cand
    return pdom, ipdom


def _extract_inline_tg_ptr(expr: str, tg_globals: Set[str], tg_alias: Dict[str, Tuple[str, str, bool]]) -> Optional[Tuple[str, str, bool]]:
    expr = expr.strip()
    if expr in tg_alias:
        return tg_alias[expr]
    if expr in tg_globals:
        return (expr, "0", False)
    if expr.startswith("getelementptr"):
        for g in _GLOBAL_REF_RE.findall(expr):
            if g in tg_globals:
                return (g, "gep_inline", False)
        for v in _SSA_REF_RE.findall(expr):
            if v in tg_alias:
                return tg_alias[v]
    if expr.startswith("bitcast") or expr.startswith("addrspacecast"):
        for g in _GLOBAL_REF_RE.findall(expr):
            if g in tg_globals:
                return (g, "cast_inline", False)
        for v in _SSA_REF_RE.findall(expr):
            if v in tg_alias:
                return tg_alias[v]
    return None


def _propagate_id_taint(
    fn: ParsedFunction,
    kmeta: Optional[KernelMeta],
) -> Tuple[Set[str], Set[str]]:
    """Return (wg_tainted_ssa, simd_tainted_ssa)."""
    wg_taint: Set[str] = set()
    simd_taint: Set[str] = set()

    if kmeta is not None:
        for am in kmeta.args:
            if am.arg_idx < len(fn.params):
                _, pname = fn.params[am.arg_idx]
                if am.kind in WG_DIVERGENT_ARG_TAGS:
                    wg_taint.add(pname)
                if am.kind in SIMD_DIVERGENT_ARG_TAGS:
                    simd_taint.add(pname)

    # Seed from intrinsic calls
    defs: List[Tuple[str, str]] = []
    for _, text in fn.body_lines:
        s = text.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("%") and " = " in s:
            lhs, rhs = s.split(" = ", 1)
            lhs = lhs.strip()
            defs.append((lhs, rhs))
            if any(intr in rhs for intr in WG_DIVERGENT_INTRINSICS):
                wg_taint.add(lhs)
            if any(intr in rhs for intr in SIMD_DIVERGENT_INTRINSICS):
                simd_taint.add(lhs)

    # Propagate conservatively through pure SSA ops (NOT through simd_broadcast/reduction unless needed)
    for taint_set in (wg_taint, simd_taint):
        changed = True
        iters = 0
        while changed and iters < 30:
            changed = False
            iters += 1
            for lhs, rhs in defs:
                if lhs in taint_set:
                    continue
                # Stop taint propagation at threadgroup/simd uniform reductions
                if any(u in rhs for u in ("@air.simd_sum", "@air.simd_max", "@air.simd_min", "@air.simd_broadcast", "@air.simd_all", "@air.simd_any")):
                    continue
                # Stop taint at loads from constant/device/threadgroup buffers? Keep only direct index/compare/arithmetic
                if rhs.startswith(("load ", "call ", "tail call ", "alloca ")):
                    continue
                if any(v in taint_set for v in _SSA_REF_RE.findall(rhs)):
                    taint_set.add(lhs)
                    changed = True

    return wg_taint, simd_taint


def _events_conflict(a: AccessEvent, b: AccessEvent) -> bool:
    """Return True if two accesses to the same addrspace(3) base symbol conflict within one phase."""
    if a.sym != b.sym:
        return False
    # Two reads never conflict
    if a.kind == "R" and b.kind == "R":
        return False
    # Two atomics are hardware-serialized
    if a.kind == "A" and b.kind == "A":
        return False
    # Same single-thread guard (e.g., both strictly inside `if (tid == 0)`)
    if a.guard is not None and a.guard == b.guard:
        return False
    # Both strictly indexed by the exact same thread-ID expression (private slot per thread)
    if a.is_tid_private and b.is_tid_private and a.ptr_expr == b.ptr_expr:
        return False
    return True


def _conflict_code(prev: AccessEvent, cur: AccessEvent) -> str:
    if prev.kind == "R" and cur.kind in ("W", "A"):
        return "TG_WAR_RACE"
    if prev.kind in ("W", "A") and cur.kind == "R":
        return "TG_RAW_RACE"
    return "TG_WAW_RACE"


def run_pass_b(
    shader_name: str,
    tg_globals: Set[str],
    kernels: Dict[str, KernelMeta],
    funcs: List[ParsedFunction],
    strict_allowlist: bool = False,
) -> List[Finding]:
    findings: List[Finding] = []
    # Analyze every kernel (and any non-kernel function that touches addrspace(3) or barriers)
    for fn in funcs:
        if not fn.is_kernel:
            continue
        kmeta = kernels.get(fn.name)
        entry, blocks = _build_cfg(fn)
        if not blocks:
            continue

        # 1. ID taint sets (both for WarpDRF and single-thread guard / tid-private tracking)
        wg_taint, simd_taint = _propagate_id_taint(fn, kmeta)

        # Direct tid/lane SSA values for `tid == C` guard detection
        direct_tid_ssa: Set[str] = set()
        if kmeta is not None:
            for am in kmeta.args:
                if am.arg_idx < len(fn.params) and am.kind in (
                    "air.thread_index_in_threadgroup",
                    "air.thread_position_in_threadgroup",
                    "air.thread_index_in_simdgroup",
                ):
                    direct_tid_ssa.add(fn.params[am.arg_idx][1])
        for _, text in fn.body_lines:
            s = text.strip()
            if s.startswith("%") and " = " in s:
                lhs, rhs = s.split(" = ", 1)
                if any(x in rhs for x in ("@air.get_thread_index_in_threadgroup", "@air.get_thread_position_in_threadgroup", "@air.get_thread_index_in_simdgroup")):
                    direct_tid_ssa.add(lhs.strip())

        # 2. Alias map for addrspace(3) pointers -> (base_sym, index_sig, is_tid_private)
        tid_affine = _build_tid_affine_exprs(fn, direct_tid_ssa)
        tg_alias: Dict[str, Tuple[str, str, bool]] = {}
        for pty, pname in fn.params:
            if "addrspace(3)" in pty:
                tg_alias[pname] = (pname, "param", False)

        # Three-pass alias build (handles loop phis cleanly)
        for _ in range(3):
            for _, text in fn.body_lines:
                s = text.strip()
                cm = _CAST_RE.match(s)
                if cm:
                    dst, src = cm.group(1), cm.group(2)
                    if src in tg_alias:
                        tg_alias[dst] = tg_alias[src]
                    elif src in tg_globals:
                        tg_alias[dst] = (src, "0", False)
                    continue
                gm = _GEP_RE.match(s)
                if gm:
                    dst, ptr_part, idx_part = gm.group(1), gm.group(2), gm.group(3) or ""
                    if "addrspace(3)" not in ptr_part and not any(g in ptr_part for g in tg_globals):
                        continue
                    pm = re.search(r"((?:%|@)[\w.$]+)\s*$", ptr_part.strip())
                    if not pm:
                        continue
                    base_ref = pm.group(1)
                    base_info: Optional[Tuple[str, str, bool]] = None
                    if base_ref in tg_globals:
                        base_info = (base_ref, "", False)
                    elif base_ref in tg_alias:
                        base_info = tg_alias[base_ref]
                    if base_info is None:
                        continue
                    idx_toks = [t.strip().split()[-1] for t in _split_top_level_commas(idx_part) if t.strip()]
                    norm_idxs = [tid_affine.get(x, x) for x in idx_toks]
                    sig = ",".join(norm_idxs)
                    # Proven per-thread private if at least one index is an injective affine expr of tid
                    # and all non-constant indices are in tid_affine.
                    non_const_idxs = [x for x in idx_toks if x.startswith("%")]
                    is_priv = bool(non_const_idxs) and all(x in tid_affine for x in non_const_idxs)
                    tg_alias[dst] = (base_info[0], sig, is_priv)
                    continue
                pm = _PHI_RE.match(s)
                if pm and "addrspace(3)" in s:
                    dst = pm.group(1)
                    for ref in _GLOBAL_REF_RE.findall(s) + _SSA_REF_RE.findall(s.split("=", 1)[1]):
                        if ref in tg_globals:
                            tg_alias[dst] = (ref, "phi", False)
                            break
                        if ref in tg_alias:
                            tg_alias[dst] = (tg_alias[ref][0], "phi", False)
                            break
                sm = _SELECT_RE.match(s)
                if sm and "addrspace(3)" in s:
                    dst, tval, fval = sm.group(1), sm.group(3), sm.group(4)
                    for ref in (tval, fval):
                        if ref in tg_globals:
                            tg_alias[dst] = (ref, "sel", False)
                            break
                        if ref in tg_alias:
                            tg_alias[dst] = (tg_alias[ref][0], "sel", False)
                            break

        # 3. Single-thread guard inference: `icmp eq %tid, C` -> branch edge label -> ("eq", C)
        icmp_tid_eq: Dict[str, Tuple[str, str]] = {}
        for _, text in fn.body_lines:
            s = text.strip()
            m = re.match(r"^(%[\w.$]+)\s*=\s*icmp\s+(eq|ne)\s+i32\s+(%[\w.$]+),\s*(\d+)$", s)
            if m and m.group(3) in direct_tid_ssa:
                if m.group(2) == "eq":
                    icmp_tid_eq[m.group(1)] = ("eq", m.group(4))
                else:
                    icmp_tid_eq[m.group(1)] = ("ne", m.group(4))

        edge_guard: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for lbl, bb in blocks.items():
            if not bb.insns:
                continue
            _, term = bb.insns[-1]
            bm = re.match(r"^br\s+i1\s+(%[\w.$]+),\s*label\s+%\"?([^\",\s)]+)\"?,\s*label\s+%\"?([^\",\s)]+)\"?", term)
            if bm and bm.group(1) in icmp_tid_eq:
                op, cval = icmp_tid_eq[bm.group(1)]
                t_lbl, f_lbl = bm.group(2), bm.group(3)
                if op == "eq":
                    edge_guard[(lbl, t_lbl)] = ("eq", cval)
                else:
                    edge_guard[(lbl, f_lbl)] = ("eq", cval)

        # Propagate single-thread guards across ALL blocks strictly dominated by a guarded branch edge
        # (handles multi-block `if (tid == 0) { for (...) sh[i] = ...; }` without false positives!).
        dom = _compute_dominators(entry, blocks)
        guard_roots: Dict[str, Tuple[str, str]] = {}
        for (src_lbl, dst_lbl), g in edge_guard.items():
            # An edge guard controls dst_lbl iff src_lbl is the sole predecessor of dst_lbl
            # (or every pred of dst_lbl carries the exact same guard).
            if all(edge_guard.get((p, dst_lbl)) == g for p in blocks[dst_lbl].preds):
                guard_roots[dst_lbl] = g

        bb_guard: Dict[str, Optional[Tuple[str, str]]] = {}
        for lbl in blocks:
            gset: Set[Tuple[str, str]] = set()
            for d in dom.get(lbl, ()):
                if d in guard_roots:
                    gset.add(guard_roots[d])
            bb_guard[lbl] = next(iter(gset)) if len(gset) == 1 else None

        # 4. Extract per-BB events & barriers
        bb_segments: Dict[str, Tuple[List[AccessEvent], bool, List[AccessEvent], bool]] = {}
        # tuple: (pre_events, has_tg_barrier, post_events, has_non_tg_barrier)
        reported_conflicts: Set[Tuple[str, str, str]] = set()
        barrier_blocks_wg: List[Tuple[str, int, str]] = []
        barrier_blocks_simd: List[Tuple[str, int, str]] = []

        for lbl, bb in blocks.items():
            guard = bb_guard.get(lbl)
            pre_events: List[AccessEvent] = []
            post_events: List[AccessEvent] = []
            cur_phase_events: List[AccessEvent] = pre_events
            has_tg_barrier = False
            has_non_tg_barrier = False

            for lineno, s in bb.insns:
                # Check barriers / simd ops
                bm = re.search(r"call\s+void\s+@air\.wg\.barrier\(\s*i32\s+(\d+)", s)
                if bm:
                    mem_flags = int(bm.group(1))
                    barrier_blocks_wg.append((lbl, lineno, s))
                    if (mem_flags & METAL_MEM_THREADGROUP_BIT) != 0:
                        has_tg_barrier = True
                        post_events = []
                        cur_phase_events = post_events
                    else:
                        has_non_tg_barrier = True
                    continue
                if "@air.simdgroup.barrier" in s or re.search(r"@air\.simd_(?:sum|max|min|and|or|xor|prefix_|shuffle|broadcast|ballot|all|any|vote|is_)", s):
                    barrier_blocks_simd.append((lbl, lineno, s))

                # Extract addrspace(3) accesses
                ev: Optional[AccessEvent] = None
                if "addrspace(3)" in s:
                    if s.startswith("store ") or " store " in s:
                        sm = _STORE_RE.match(s)
                        if sm:
                            info = _extract_inline_tg_ptr(sm.group(1), tg_globals, tg_alias)
                            if info:
                                ev = AccessEvent("W", info[0], info[1], lineno, info[2], guard)
                    elif re.search(r"\batomicrmw\b", s):
                        am = _ATOMICRMW_RE.match(s)
                        if am:
                            info = _extract_inline_tg_ptr(am.group(2), tg_globals, tg_alias)
                            if info:
                                ev = AccessEvent("A", info[0], info[1], lineno, info[2], guard)
                    elif "@air.atomic.threadgroup." in s or "@air.atomic.local." in s:
                        for ref in _SSA_REF_RE.findall(s) + _GLOBAL_REF_RE.findall(s):
                            if ref in tg_alias:
                                info = tg_alias[ref]
                                ev = AccessEvent("A", info[0], info[1], lineno, info[2], guard)
                                break
                            if ref in tg_globals:
                                ev = AccessEvent("A", ref, "atomic", lineno, False, guard)
                                break
                    elif re.search(r"\bload\b", s):
                        # Extract pointer operand (last token after addrspace(3)* or addrspace(3) ptr)
                        pm = re.search(r"addrspace\(3\)\*?\s+(?:nocapture\s+|readonly\s+|nonnull\s+)*((?:%|@)[\w.$]+|getelementptr\s*\([^)]+\)|bitcast\s*\([^)]+\))", s)
                        if pm:
                            info = _extract_inline_tg_ptr(pm.group(1), tg_globals, tg_alias)
                            if info:
                                ev = AccessEvent("R", info[0], info[1], lineno, info[2], guard)
                    elif "@llvm.memcpy." in s or "@llvm.memset." in s:
                        for ref in _SSA_REF_RE.findall(s) + _GLOBAL_REF_RE.findall(s):
                            if ref in tg_alias:
                                ev = AccessEvent("W", tg_alias[ref][0], "memop", lineno, False, guard)
                                break
                            if ref in tg_globals:
                                ev = AccessEvent("W", ref, "memop", lineno, False, guard)
                                break

                if ev is not None:
                    # Intra-phase conflict check against earlier accesses in this exact segment
                    for prev in cur_phase_events:
                        if _events_conflict(prev, ev):
                            key = (ev.sym, prev.kind + ev.kind, lbl)
                            if key not in reported_conflicts:
                                reported_conflicts.add(key)
                                if strict_allowlist or not _is_allowlisted_tg(shader_name, fn.name, ev.sym):
                                    code = _conflict_code(prev, ev)
                                    extra = " (non-mem_threadgroup barrier in between!)" if has_non_tg_barrier else ""
                                    findings.append(Finding(
                                        "B", "ERROR", code, shader_name, fn.name,
                                        f"addrspace(3) {ev.sym} {prev.kind}(L{prev.line}) vs {ev.kind}(L{ev.line}) in BB '{lbl}' without air.wg.barrier(mem_threadgroup){extra}",
                                        ev.line,
                                    ))
                    cur_phase_events.append(ev)

            if not has_tg_barrier:
                post_events = pre_events
            bb_segments[lbl] = (pre_events, has_tg_barrier, post_events, has_non_tg_barrier)

        # 5. Forward CFG dataflow across basic blocks (catches loop back-edge WAR/RAW/WAW!)
        # State: dict[sym, list[AccessEvent]] (keep up to 1 representative event per (sym, kind, ptr_expr, guard))
        def _merge_state(dst: Dict[str, Dict[Tuple[str, str, Optional[Tuple[str, str]]], AccessEvent]], evs: List[AccessEvent]) -> bool:
            changed = False
            for ev in evs:
                bucket = dst.setdefault(ev.sym, {})
                sig = (ev.kind, ev.ptr_expr, ev.guard)
                if sig not in bucket:
                    bucket[sig] = ev
                    changed = True
            return changed

        def _copy_state(src: Dict[str, Dict[Tuple[str, str, Optional[Tuple[str, str]]], AccessEvent]]) -> Dict[str, Dict[Tuple[str, str, Optional[Tuple[str, str]]], AccessEvent]]:
            return {k: dict(v) for k, v in src.items()}

        in_state: Dict[str, Dict[str, Dict[Tuple[str, str, Optional[Tuple[str, str]]], AccessEvent]]] = defaultdict(dict)
        # Seed worklist with ALL blocks so blocks with empty-predecessor incoming state
        # still execute and propagate their own pre_events / post_events!
        work = deque(blocks.keys())
        queued: Set[str] = set(blocks.keys())
        steps = 0
        while work and steps < max(5000, len(blocks) * 20):
            steps += 1
            lbl = work.popleft()
            queued.discard(lbl)
            pre_events, has_tg_barrier, post_events, has_non_tg_barrier = bb_segments[lbl]

            # Check incoming state against pre_events of this BB
            cur_in = in_state[lbl]
            for ev in pre_events:
                for prev in cur_in.get(ev.sym, {}).values():
                    if _events_conflict(prev, ev):
                        key = (ev.sym, prev.kind + ev.kind, lbl)
                        if key not in reported_conflicts:
                            reported_conflicts.add(key)
                            if strict_allowlist or not _is_allowlisted_tg(shader_name, fn.name, ev.sym):
                                code = _conflict_code(prev, ev)
                                extra = " (loop/branch without mem_threadgroup barrier)"
                                findings.append(Finding(
                                    "B", "ERROR", code, shader_name, fn.name,
                                    f"addrspace(3) {ev.sym} {prev.kind}(L{prev.line}) -> {ev.kind}(L{ev.line}) entering BB '{lbl}' without air.wg.barrier(mem_threadgroup){extra}",
                                    ev.line,
                                ))

            # Compute outgoing state
            if has_tg_barrier:
                out_st: Dict[str, Dict[Tuple[str, str, Optional[Tuple[str, str]]], AccessEvent]] = {}
                _merge_state(out_st, post_events)
            else:
                out_st = _copy_state(cur_in)
                _merge_state(out_st, pre_events)

            for sc in blocks[lbl].succs:
                sc_in = in_state[sc]
                flat = [ev for bkt in out_st.values() for ev in bkt.values()]
                if _merge_state(sc_in, flat):
                    if sc not in queued:
                        queued.add(sc)
                        work.append(sc)

        # 6. WarpDRF uniform control-flow check via exact post-dominators
        if barrier_blocks_wg or barrier_blocks_simd:
            pdom, ipdom = _compute_post_dominators(blocks)
            for lbl, bb in blocks.items():
                if not bb.insns:
                    continue
                _, term = bb.insns[-1]
                bm = re.match(r"^br\s+i1\s+(%[\w.$]+),\s*label\s+%\"?([^\",\s)]+)\"?,\s*label\s+%\"?([^\",\s)]+)\"?", term)
                if not bm:
                    continue
                cond = bm.group(1)
                is_wg_div = cond in wg_taint
                is_simd_div = cond in simd_taint
                if not (is_wg_div or is_simd_div):
                    continue
                # Find all blocks reachable from either branch successor before reconverging at ipdom(lbl)
                reconv = ipdom.get(lbl)
                cdep: Set[str] = set()
                for sc in bb.succs:
                    stack = [sc]
                    while stack:
                        u = stack.pop()
                        if u == reconv or u in cdep or u not in blocks:
                            continue
                        if lbl not in pdom.get(u, set()) or u != lbl:
                            # Skip nodes that strictly post-dominate the branch header
                            if u in pdom.get(lbl, set()):
                                continue
                            cdep.add(u)
                            for nx in blocks[u].succs:
                                if nx != reconv and nx not in cdep:
                                    stack.append(nx)
                if is_wg_div:
                    for blbl, bline, _ in barrier_blocks_wg:
                        if blbl in cdep:
                            findings.append(Finding(
                                "B", "ERROR", "WARPDRF_DIVERGENT_WG_BARRIER", shader_name, fn.name,
                                f"air.wg.barrier at BB '{blbl}' (L{bline}) is control-dependent on thread/lane/sg-tainted branch '{cond}' in BB '{lbl}'",
                                bline,
                            ))
                if is_simd_div:
                    for blbl, bline, btext in barrier_blocks_simd:
                        if blbl in cdep:
                            findings.append(Finding(
                                "B", "ERROR", "WARPDRF_DIVERGENT_SIMD_OP", shader_name, fn.name,
                                f"simd collective/barrier at BB '{blbl}' (L{bline}) is control-dependent on thread/lane-tainted branch '{cond}' in BB '{lbl}'",
                                bline,
                            ))

    return findings


# ---------------------------------------------------------------------------
# Pass C — M2K Cross-Boundary AIR-to-C++ Struct ABI Checker
# ---------------------------------------------------------------------------

def build_and_run_host_abi_dump(
    host_header: Optional[pathlib.Path] = None,
    host_structs: Optional[List[str]] = None,
    tmp_dir: Optional[pathlib.Path] = None,
) -> Dict[str, dict]:
    """Compile and execute dump_host_abi.cpp (or synthetic header probe) with clang++ -std=c++20."""
    owns_tmp = tmp_dir is None
    if owns_tmp:
        td_obj = tempfile.TemporaryDirectory(prefix="v41_air_abi_")
        work = pathlib.Path(td_obj.name)
    else:
        td_obj = None
        work = tmp_dir
    try:
        exe = work / "dump_host_abi"
        if host_header is not None and host_structs:
            src = work / "synth_abi.cpp"
            lines = [
                "#include <cstddef>",
                "#include <cstdio>",
                f'#include "{host_header.resolve()}"',
                "int main() {",
                '  std::printf("{\\n");',
            ]
            for idx, st in enumerate(host_structs):
                comma = "," if idx + 1 < len(host_structs) else ""
                lines.append(
                    f'  std::printf("  \\"{st}\\": {{\\"size\\": %zu, \\"align\\": %zu, \\"offsets\\": {{}}}}{comma}\\n", sizeof({st}), alignof({st}));'
                )
            lines.append('  std::printf("}\\n"); return 0; }')
            src.write_text("\n".join(lines) + "\n", encoding="utf-8")
            inc_args = ["-I", str(host_header.resolve().parent)]
        else:
            src = DUMP_HOST_ABI_CPP
            inc_args = ["-I", str(INCLUDE_DIR), "-I", str(NATIVE_ROOT)]

        r = subprocess.run(
            ["clang++", "-std=c++20", "-O2", *inc_args, str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Failed to compile host ABI dumper:\n{r.stderr}")
        run_r = subprocess.run([str(exe)], capture_output=True, text=True)
        if run_r.returncode != 0:
            raise RuntimeError(f"Host ABI dumper failed:\n{run_r.stderr}")
        return json.loads(run_r.stdout)
    finally:
        if td_obj is not None:
            td_obj.cleanup()


def collect_host_buffer_bindings(
    mm_files: List[pathlib.Path],
) -> List[Tuple[str, str, Set[int], int]]:
    """Scan Objective-C++ (.mm) dispatchers for `[arg_table setAddress:... atIndex:k]`
    associated with a PSO dispatch.

    Returns list of (mm_rel_path, kernel_name_or_prefix, bound_indices_set, line_no).
    """
    records: List[Tuple[str, str, Set[int], int]] = []
    set_addr_re = re.compile(r"\[(\w+)\s+set(?:Address|Buffer):[^\]]*?atIndex:\s*(\d+)\s*\]")
    set_pso_re = re.compile(r"\[\w+\s+setComputePipelineState:\s*([A-Za-z_]\w*)")
    # Matches PSO variable -> kernel name literal mappings (e.g. pso_foo = make_pso(@"bar") or pso_b1_w13_[m])
    pso_map_re = re.compile(r"(pso_\w+)\s*(?:\[[^\]]*\])?\s*=\s*[^;\n]*?@?\"([a-z][a-z0-9_]+)\"")
    k_tbl_re = re.compile(r"\b(k\w*Names|\w*knames\w*)\s*\[[^\]]*\]\s*=\s*\{([^}]+)\}", re.S)
    direct_name_re = re.compile(r"\"([a-z][a-z0-9_]{3,})\"")

    for mp in mm_files:
        if not mp.is_file():
            continue
        txt = mp.read_text(encoding="utf-8", errors="replace")
        try:
            rel = str(mp.relative_to(REPO_ROOT))
        except ValueError:
            rel = mp.name

        pso_to_kernels: Dict[str, Set[str]] = defaultdict(set)
        for pm in pso_map_re.finditer(txt):
            pso_to_kernels[pm.group(1)].add(pm.group(2))
        # Also infer pso_X -> X prefix when array loaded via kNames table (e.g. "p3_b1_w13_c4")
        table_names: List[str] = []
        for tm in k_tbl_re.finditer(txt):
            table_names.extend(direct_name_re.findall(tm.group(2)))
        # Collect direct kernel string literals in this .mm for prefix resolution
        all_lits = set(re.findall(r"\"((?:p[1-9]|o56|k_p4|v41_p[12]|rt[12])_[a-z0-9_]+)\"", txt))

        lines = txt.splitlines()
        cur_arg_table: Optional[str] = None
        cur_bound: Set[int] = set()
        cur_bound_line = 0
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            # Reset on function/scope boundaries (top-level closing brace or new function)
            if line.startswith("}"):
                cur_arg_table = None
                cur_bound = set()
                continue
            sm = set_addr_re.search(line)
            if sm:
                tbl, bidx = sm.group(1), int(sm.group(2))
                if cur_arg_table != tbl:
                    cur_arg_table = tbl
                    cur_bound = set()
                cur_bound.add(bidx)
                cur_bound_line = idx
                continue
            # Also catch setArgumentTable reset when switching tables
            am = re.search(r"setArgumentTable:\s*(\w+)", line)
            if am and cur_arg_table is not None and am.group(1) != cur_arg_table:
                cur_arg_table = am.group(1)
                cur_bound = set()
                continue
            pm = set_pso_re.search(line)
            if pm and cur_bound:
                pso_var = pm.group(1)
                targets: Set[str] = set(pso_to_kernels.get(pso_var, ()))
                if not targets:
                    # Try matching PSO variable stem (e.g., pso_b1_w13_ -> "p3_b1_w13_")
                    stem = re.sub(r"^pso_", "", pso_var).rstrip("_")
                    if len(stem) >= 4:
                        for lit in all_lits:
                            if f"_{stem}_" in lit or lit.endswith(f"_{stem}"):
                                targets.add(lit)
                for kn in sorted(targets):
                    records.append((rel, kn, set(cur_bound), cur_bound_line))

    return records


def run_pass_c(
    shader_name: str,
    kernels: Dict[str, KernelMeta],
    host_abi: Dict[str, dict],
    host_bindings: Optional[List[Tuple[str, str, Set[int], int]]] = None,
) -> Tuple[List[Finding], Dict[str, int]]:
    findings: List[Finding] = []
    stats = {"checked_structs": 0, "unmapped_structs": 0, "mismatches": 0, "collisions": 0, "orphan_bindings": 0}
    seen_unmapped: Set[str] = set()
    declared_buffers_by_kernel: Dict[str, Set[int]] = {}

    for kname, kmeta in sorted(kernels.items()):
        seen_locs: Dict[Tuple[int, int], str] = {}
        declared_bufs: Set[int] = set()
        for am in kmeta.args:
            # Check duplicate buffer binding indices within same address space
            if am.kind == "air.buffer" and am.location_index is not None:
                declared_bufs.add(am.location_index)
                key = (am.address_space if am.address_space is not None else -1, am.location_index)
                if key in seen_locs:
                    stats["collisions"] += 1
                    findings.append(Finding(
                        "C", "ERROR", "BINDING_INDEX_COLLISION", shader_name, kname,
                        f"duplicate buffer location_index={am.location_index} (addrspace={key[0]}) between '{seen_locs[key]}' and '{am.arg_name}'",
                    ))
                else:
                    seen_locs[key] = am.arg_name

            tname = am.type_name
            if not tname or tname in BUILTIN_METAL_TYPES or tname.startswith("atomic_") or am.type_size is None:
                continue
            if tname not in host_abi:
                if tname not in seen_unmapped:
                    seen_unmapped.add(tname)
                    stats["unmapped_structs"] += 1
                continue

            stats["checked_structs"] += 1
            hinfo = host_abi[tname]
            hsize = hinfo["size"]
            halign = hinfo["align"]
            if am.type_size != hsize:
                stats["mismatches"] += 1
                findings.append(Finding(
                    "C", "ERROR", "ABI_SIZE_MISMATCH", shader_name, kname,
                    f"struct {tname} arg '{am.arg_name}': AIR size={am.type_size}B != host C++ sizeof={hsize}B (drift={am.type_size - hsize:+d}B)",
                ))
            if am.type_align is not None and am.type_align != halign:
                stats["mismatches"] += 1
                findings.append(Finding(
                    "C", "ERROR", "ABI_ALIGN_MISMATCH", shader_name, kname,
                    f"struct {tname} arg '{am.arg_name}': AIR align={am.type_align}B != host C++ alignof={halign}B",
                ))
            hoffsets = hinfo.get("offsets", {})
            if hoffsets and am.struct_fields:
                air_offs = {fnm: foff for foff, _, _, fnm in am.struct_fields}
                for fname, expected_off in hoffsets.items():
                    if fname in air_offs and air_offs[fname] != expected_off:
                        stats["mismatches"] += 1
                        findings.append(Finding(
                            "C", "ERROR", "ABI_OFFSET_MISMATCH", shader_name, kname,
                            f"struct {tname}.{fname}: AIR offset={air_offs[fname]} != host C++ offsetof={expected_off}",
                        ))
        declared_buffers_by_kernel[kname] = declared_bufs

    # S-0166 #4 & S-0239 #4: Check host-bound argument-table buffer slots against declared [[buffer(k)]]
    if host_bindings:
        reported_orphans: Set[Tuple[str, int]] = set()
        for rel, kn, bound_idxs, bline in host_bindings:
            if kn not in declared_buffers_by_kernel:
                continue
            declared = declared_buffers_by_kernel[kn]
            for bidx in sorted(bound_idxs - declared):
                okey = (kn, bidx)
                if okey in reported_orphans:
                    continue
                reported_orphans.add(okey)
                stats["orphan_bindings"] += 1
                findings.append(Finding(
                    "C", "ERROR", "HOST_BINDING_ORPHAN_SLOT", shader_name, kn,
                    f"{rel}:{bline} binds buffer slot atIndex:{bidx} but kernel '{kn}' declares only {sorted(declared)}",
                ))

    return findings, stats


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pass A Supplement — S-0372 Source/Semantic Safety Gates
# ---------------------------------------------------------------------------

def _collect_constexpr_uints(include_dirs: List[pathlib.Path]) -> Dict[str, int]:
    """Collect `V41_CONSTEXPR / constexpr uint32_t NAME = NUM;` constants from headers."""
    consts: Dict[str, int] = {}
    pat = re.compile(
        r"\b(?:V41_CONSTEXPR|constexpr|static\s+constexpr|constant)\s+"
        r"(?:uint32_t|uint|int32_t|int)\s+(\w+)\s*=\s*(\d+)[uUlL]*\s*;"
    )
    scan_dirs: List[pathlib.Path] = list(include_dirs)
    dspark_dir = NATIVE_ROOT / "dspark"
    if dspark_dir.is_dir() and dspark_dir not in scan_dirs:
        scan_dirs.append(dspark_dir)
    for d in scan_dirs:
        if not d.is_dir():
            continue
        for hp in sorted(d.glob("*.h")):
            ht = hp.read_text(encoding="utf-8", errors="replace")
            for m in pat.finditer(ht):
                consts[m.group(1)] = int(m.group(2))
    return consts


def _iter_metal_functions(src: str) -> List[Tuple[str, int, str]]:
    """Split a `.metal` file into (func_name, start_line_1based, body_text)."""
    lines = src.splitlines()
    results: List[Tuple[str, int, str]] = []
    sig_re = re.compile(r"^\s*(?:kernel|static\s+inline|inline)\s+[\w:<>,\s\*&]+?\b(\w+)\s*\(")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m = sig_re.match(line)
        if m and not line.lstrip().startswith("//"):
            fname = m.group(1)
            # Find opening '{'
            j = i
            while j < n and "{" not in lines[j] and ";" not in lines[j]:
                j += 1
            if j < n and "{" in lines[j]:
                depth = 0
                start_body = j
                while j < n:
                    depth += lines[j].count("{") - lines[j].count("}")
                    if depth <= 0:
                        body = "\n".join(lines[start_body : j + 1])
                        results.append((fname, i + 1, body))
                        i = j
                        break
                    j += 1
        i += 1
    return results


def run_s0372_source_checks(
    shader_path: pathlib.Path,
    include_dirs: List[pathlib.Path],
) -> Tuple[List[Finding], Dict[str, int]]:
    """S-0372 static checks:
      1. TGMEM_OOB_MAX_M: fixed BM-row threadgroup arrays (e.g., Ys[BM * BN], sh_x[16], tg_a[16])
         guarded only by `P.M > MAX_M` where MAX_M > BM without tiling m in chunks of BM.
      2. EMPTY_MASK_GREEDY_V0_GUARD: `empty_mask_rows_out` + `needs_kernel1b` verify/reject kernels
         must guard `P.V == 0u` even for greedy (`is_stochastic == 0u`) and guard writes to
         `empty_mask_rows_out` behind `grammar_enabled` / `kP9VerifyFlagGrammarMask`.
      3. SILENT_BOS0_FALLBACK: forbid collapsing `0xFFFFFFFFu` / `-1` / all-NaN (`!isfinite(z_max)`)
         to token `0u`/`0` (BOS) in sampling/argmax/rejection kernels.
    """
    findings: List[Finding] = []
    stats = {"tgmem_oob_max_m": 0, "silent_bos0_fallback": 0, "empty_mask_greedy_v0": 0}
    src = shader_path.read_text(encoding="utf-8", errors="replace")
    consts = _collect_constexpr_uints(include_dirs)
    # Also pick up file-local constexpr uint/int definitions
    for m in re.finditer(r"\b(?:constexpr|constant)\s+(?:uint32_t|uint|int32_t|int)\s+(\w+)\s*=\s*(\d+)[uUlL]*\s*;", src):
        consts.setdefault(m.group(1), int(m.group(2)))

    sh_name = shader_path.name
    is_sampling_shader = (
        sh_name.startswith(("p9_", "p1_"))
        or "BOS" in src
        or "kP9InvalidTokenSentinel" in src
        or "sh_argmax" in src
        or "blk_idx" in src
        or "empty_mask_rows_out" in src
    )

    for fname, start_line, body in _iter_metal_functions(src):
        body_lines = body.splitlines()
        # 1. S-0372#1: TGMEM_OOB_MAX_M
        bm_m = re.search(r"\bconstexpr\s+(?:int|uint|uint32_t)\s+BM\s*=\s*(\d+)[uU]?\s*;", body)
        if bm_m:
            bm = int(bm_m.group(1))
            has_bm_tg_array = bool(re.search(
                r"\b(?:float|bfloat|half|uint|int)\s+\w+\s*\[\s*(?:BM\s*\*\s*\w+|\w+\s*\*\s*BM|" + str(bm) + r"[uU]?)\s*\]",
                body,
            ))
            # Also catch threadgroup union/array sized by BM*BN
            if not has_bm_tg_array:
                has_bm_tg_array = bool(re.search(r"\b(?:Ys|sh_x|tg_a)\s*\[\s*(?:BM\b|" + str(bm) + r"[uU]?)", body))
            if has_bm_tg_array:
                # Check if m is tiled in chunks of BM (e.g., if (P.M > 32u) ... slice(k0, 32), or for (m0 = 0; m0 < P.M; m0 += BM))
                is_m_tiled = bool(re.search(
                    r"\.slice\s*<[^>]+>\s*\([^,]+,\s*(?:[1-9]\d*|m0|mb)\s*\)|for\s*\([^)]*\+=\s*(?:uint\()?BM\b",
                    body,
                ))
                if not is_m_tiled:
                    for rel_i, bline in enumerate(body_lines):
                        gm = re.search(r"\bP\.M\s*>\s*(\w+)", bline)
                        if not gm:
                            continue
                        rhs_tok = gm.group(1)
                        max_m_val: Optional[int] = None
                        if re.fullmatch(r"\d+[uUlL]*", rhs_tok):
                            max_m_val = int(re.sub(r"[uUlL]+$", "", rhs_tok))
                        elif rhs_tok in consts:
                            max_m_val = consts[rhs_tok]
                        if max_m_val is not None and max_m_val > bm:
                            stats["tgmem_oob_max_m"] += 1
                            findings.append(Finding(
                                "A", "ERROR", "TGMEM_OOB_MAX_M", sh_name, fname,
                                f"BM={bm} threadgroup array is NOT m-tiled, but entry guard allows P.M <= {rhs_tok} ({max_m_val} > {bm}) — OOB TGMem read/write risk (S-0372#1)",
                                start_line + rel_i,
                            ))
                            break

        # 2. S-0372#3: SILENT_BOS0_FALLBACK
        if is_sampling_shader:
            for rel_i, bline in enumerate(body_lines):
                stripped = bline.strip()
                if stripped.startswith("//"):
                    continue
                if re.search(r"==\s*(?:0xFFFFFFFF[uU]?|-1|kP9InvalidTokenSentinel)\s*\)?\s*\?\s*0[uU]?\s*:", stripped):
                    stats["silent_bos0_fallback"] += 1
                    findings.append(Finding(
                        "A", "ERROR", "SILENT_BOS0_FALLBACK", sh_name, fname,
                        f"silent invalid-sentinel -> 0 (BOS) fallback (S-0372#3): {stripped[:120]}",
                        start_line + rel_i,
                    ))
            # Check `if (!isfinite(z_max))` blocks writing `out_tok[...] = 0` or `cur_tok[...] = 0`
            for rel_i, bline in enumerate(body_lines):
                if re.search(r"if\s*\(\s*!\s*isfinite\s*\(\s*\w*max\w*\s*\)\s*\)", bline):
                    window = "\n".join(body_lines[rel_i : min(len(body_lines), rel_i + 16)])
                    if re.search(r"\b(?:out_tok|cur_tok)\s*\[[^\]]+\]\s*=\s*0[uU]?\s*;", window):
                        stats["silent_bos0_fallback"] += 1
                        findings.append(Finding(
                            "A", "ERROR", "SILENT_BOS0_FALLBACK", sh_name, fname,
                            "all-nonfinite (!isfinite(*max*)) branch writes token 0 (BOS) instead of invalid sentinel -1 (S-0372#3)",
                            start_line + rel_i,
                        ))

        # 3. S-0372#2: EMPTY_MASK_GREEDY_V0_GUARD
        if "empty_mask_rows_out" in body and "needs_kernel1b" in body:
            for rel_i, bline in enumerate(body_lines):
                stripped = bline.strip()
                if stripped.startswith("//"):
                    continue
                if re.search(r"\bP\.is_stochastic\s*!=\s*0[uU]?.*&&.*\bP\.V\s*==\s*0[uU]?\b", stripped):
                    stats["empty_mask_greedy_v0"] += 1
                    findings.append(Finding(
                        "A", "ERROR", "EMPTY_MASK_GREEDY_V0_GUARD", sh_name, fname,
                        "P.V == 0u guard is gated behind P.is_stochastic != 0u; greedy (is_stochastic == 0u) with V == 0 is unguarded (S-0372#2)",
                        start_line + rel_i,
                    ))
                if re.search(r"\bempty_mask_rows_out\s*\[[^\]]+\]\s*=", stripped):
                    ctx = "\n".join(body_lines[max(0, rel_i - 2) : rel_i + 1])
                    if "grammar_enabled" not in ctx and "kP9VerifyFlagGrammarMask" not in ctx and "row_bm_on" not in ctx:
                        stats["empty_mask_greedy_v0"] += 1
                        findings.append(Finding(
                            "A", "ERROR", "EMPTY_MASK_GREEDY_V0_GUARD", sh_name, fname,
                            "unguarded write to empty_mask_rows_out[] without grammar_enabled / kP9VerifyFlagGrammarMask check (may clobber dummy buffer, S-0372#2)",
                            start_line + rel_i,
                        ))

    return findings, stats


def analyze_shader(
    tc_bin: pathlib.Path,
    sdk: Optional[pathlib.Path],
    shader_path: pathlib.Path,
    include_dirs: List[pathlib.Path],
    passes: Set[str],
    host_abi: Optional[Dict[str, dict]],
    host_bindings: Optional[List[Tuple[str, str, Set[int], int]]],
    strict_allowlist: bool,
    tmp_dir: pathlib.Path,
) -> Dict:
    ll_path = tmp_dir / f"{shader_path.stem}.ll"
    ok, err = compile_metal_to_air_ll(tc_bin, sdk, shader_path, ll_path, include_dirs)
    if not ok:
        return {
            "shader": shader_path.name,
            "compiled": False,
            "kernels": 0,
            "stats": {},
            "findings": [Finding("COMPILE", "ERROR", "COMPILE_ERROR", shader_path.name, "<compile>", err)],
        }

    lines = ll_path.read_text(encoding="utf-8", errors="replace").splitlines()
    compile_opts, kernels, tg_globals = parse_module_metadata(lines)
    funcs = parse_functions(lines, set(kernels.keys()))

    findings: List[Finding] = []
    stats: Dict[str, dict] = {}
    if "a" in passes:
        fa, sa = run_pass_a(shader_path.name, compile_opts, funcs, strict_allowlist=strict_allowlist)
        findings.extend(fa)
        fs, ss = run_s0372_source_checks(shader_path, include_dirs)
        findings.extend(fs)
        sa.update(ss)
        stats["pass_a"] = sa
    if "b" in passes:
        fb = run_pass_b(shader_path.name, tg_globals, kernels, funcs, strict_allowlist=strict_allowlist)
        findings.extend(fb)
        stats["pass_b"] = {"tg_globals": len(tg_globals), "findings": len(fb)}
    if "c" in passes and host_abi is not None:
        fc, sc = run_pass_c(shader_path.name, kernels, host_abi, host_bindings=host_bindings)
        findings.extend(fc)
        stats["pass_c"] = sc

    return {
        "shader": shader_path.name,
        "compiled": True,
        "kernels": len(kernels),
        "compile_opts": sorted(compile_opts),
        "stats": stats,
        "findings": findings,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Metal 4.1 AIR LLVM-IR Static Verifier (Passes A/B/C)")
    ap.add_argument("--all-shaders", action="store_true", help="Scan all *.metal shaders in deepseek_v41_metal41/shaders")
    ap.add_argument("--file", action="append", default=[], help="Path to a .metal file to scan (repeatable)")
    ap.add_argument("--pass", dest="passes", default="a,b,c", help="Comma-separated passes to run (default: a,b,c)")
    ap.add_argument("--json-out", help="Write structured JSON report to this path")
    ap.add_argument("--include-dir", action="append", default=[], help="Extra -I directory for metal compiler")
    ap.add_argument("--host-header", help="Override C++ host ABI header path (for synthetic anti-cheat tests)")
    ap.add_argument("--host-struct", action="append", default=[], help="Struct name(s) in --host-header to check")
    ap.add_argument("--host-mm", action="append", default=[], help="Override .mm dispatcher file(s) for Pass C buffer-slot completeness check")
    ap.add_argument("--strict-allowlist", action="store_true", help="Disable allowlists and report every match")
    args = ap.parse_args(argv)

    passes = {p.strip().lower() for p in args.passes.split(",") if p.strip()}
    unknown = passes - {"a", "b", "c"}
    if unknown:
        print(f"ERROR: unknown pass(es): {sorted(unknown)}", file=sys.stderr)
        return 2

    targets: List[pathlib.Path] = []
    if args.all_shaders:
        targets.extend(sorted(SHADER_DIR.glob("*.metal")))
    for f in args.file:
        p = pathlib.Path(f)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        targets.append(p)
    if not targets:
        print("ERROR: specify --all-shaders or --file <path.metal>", file=sys.stderr)
        return 2

    include_dirs = [INCLUDE_DIR] + [pathlib.Path(d) for d in args.include_dir]
    tc_bin = find_metal_toolchain_bin()
    sdk = find_macos_sdk()

    with tempfile.TemporaryDirectory(prefix="v41_air_verify_") as td:
        tmp_dir = pathlib.Path(td)
        host_abi: Optional[Dict[str, dict]] = None
        host_bindings: Optional[List[Tuple[str, str, Set[int], int]]] = None
        if "c" in passes:
            host_header = pathlib.Path(args.host_header) if args.host_header else None
            if host_header is not None and not args.host_struct:
                host_abi = {}
            else:
                host_abi = build_and_run_host_abi_dump(
                    host_header=host_header,
                    host_structs=args.host_struct or None,
                    tmp_dir=tmp_dir,
                )
            if args.host_mm:
                mm_files = [pathlib.Path(m) for m in args.host_mm]
            elif args.host_header:
                mm_files = []
            else:
                mm_files = sorted(NATIVE_ROOT.rglob("*.mm"))
            host_bindings = collect_host_buffer_bindings(mm_files) if mm_files else []

        results: List[Dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(targets))) as ex:
            futs = [
                ex.submit(
                    analyze_shader,
                    tc_bin, sdk, sp, include_dirs, passes, host_abi, host_bindings, args.strict_allowlist, tmp_dir
                )
                for sp in targets
            ]
            for fut in futs:
                results.append(fut.result())

    all_findings: List[Finding] = []
    for res in results:
        all_findings.extend(res["findings"])
        status = "OK" if (res["compiled"] and not res["findings"]) else ("FAIL_COMPILE" if not res["compiled"] else f"{len(res['findings'])} FINDING(S)")
        print(f"[AIR] {res['shader']:32s} kernels={res['kernels']:3d} status={status}")
        for f in res["findings"][:40]:
            print(f"    {f.format()}")
        if len(res["findings"]) > 40:
            print(f"    ... ({len(res['findings']) - 40} more)")

    error_count = sum(1 for f in all_findings if f.severity == "ERROR")
    print(f"\n=== AIR VERIFIER RESULT: {len(results)} shader(s), {error_count} ERROR finding(s) ===")

    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "passes": sorted(passes),
            "total_shaders": len(results),
            "total_errors": error_count,
            "shaders": [
                {
                    **{k: v for k, v in r.items() if k != "findings"},
                    "findings": [asdict(f) for f in r["findings"]],
                }
                for r in results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
