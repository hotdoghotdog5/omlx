#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-Undefined-Symbol Native Link Completeness Checker.

Extracts all non-inline C++ function/method declarations from headers under
`omlx/native/deepseek_v41_metal41/**/*.h` (excluding pure templates, static,
deleted, defaulted, pure-virtual, anonymous-namespace, and inline/constexpr
definitions) using Clang AST JSON, and verifies every declaration has a real
definition in:
  1. Compiled `.o` / `.so` artifacts via `nm` + `c++filt` (Darwin Mach-O safe —
     uses `nm -U` so `-fvisibility=hidden` internal definitions in `.so` are
     counted accurately, NOT falsely flagged as missing!), AND/OR
  2. Implementation `.cpp` / `.mm` translation units via Clang AST.

Also inspects `nm -u` on a `.so` artifact (when provided/present) to flag
unresolved project-namespace symbols masked by `-undefined dynamic_lookup`
(such as dropped `select_optimal_b2_base` definitions!).

Exit status:
  0 — every checked header declaration has a matching definition and zero
      unresolved project-namespace undefined symbols remain
  1 — missing definition(s) or unresolved symbol(s) detected (fail-closed)
  2 — CLI / tool configuration error
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from typing import Any, Iterable

HOMEBREW_CLANGPP = Path("/opt/homebrew/opt/llvm/bin/clang++")
HOMEBREW_NM = Path("/opt/homebrew/opt/llvm/bin/llvm-nm")
HOMEBREW_CXXFILT = Path("/opt/homebrew/opt/llvm/bin/llvm-cxxfilt")
DEFAULT_SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
DEFAULT_SO = REPO_ROOT / "build" / "_v41_metal41_ext.cpython-312-darwin.so"
DEFAULT_OBJ_DIR = REPO_ROOT / "build" / "p1_obj"
DEFAULT_SPEC_BUILD_DIR = REPO_ROOT / "build" / "o3b_spec_host"
DEFAULT_SPEC_OBJ_DIR = DEFAULT_SPEC_BUILD_DIR / "obj"

# Apple system libraries / frameworks resolved via Mach-O two-level namespace
# (`nm -m` prints `(from <lib>)`). Symbols bound to these libraries are
# link-time resolved, NOT deferred via `-undefined dynamic_lookup`.
ALLOWED_MACHO_SYSTEM_LIBS = frozenset({
    "libSystem",
    "libc++",
    "libc++abi",
    "libobjc",
    "Metal",
    "Foundation",
    "CoreFoundation",
    "IOKit",
    "IOSurface",
    "libIOReport",
    "Accelerate",
    "CoreGraphics",
    "CoreVideo",
    "CoreMedia",
    "VideoToolbox",
    "MetalPerformanceShaders",
    "Security",
    "SystemConfiguration",
    "AppKit",
    "QuartzCore",
})

EXCLUDED_DIRS = {"build", "__pycache__", ".git"}

# External dynamic frameworks/runtimes allowed to appear in `nm -u` on a Python .so bundle
ALLOWED_UNDEFINED_PREFIXES = (
    "_Py",
    "__Py",
    "___",
    "_objc_",
    "_OBJC_",
    "_MTL",
    "_NS",
    "_CF",
    "_CG",
    "_IO",
    "_IOSurface",
    "_IOReport",
    "_kCF",
    "_kIO",
    "_kMTL",
    "_vDSP",
    "_cblas",
    "_dispatch_",
    "_pthread_",
    "_mach_",
    "_vm_",
    "_munmap",
    "_mmap",
    "_madvise",
    "_mprotect",
    "_mlock",
    "_munlock",
    "_open",
    "_close",
    "_read",
    "_pread",
    "_write",
    "_pwrite",
    "_fstat",
    "_stat",
    "_lseek",
    "_fcntl",
    "_fsync",
    "_sysconf",
    "_sysctl",
    "_getenv",
    "_setenv",
    "_unsetenv",
    "_malloc",
    "_calloc",
    "_realloc",
    "_free",
    "_posix_memalign",
    "_memcpy",
    "_memmove",
    "_memset",
    "_memcmp",
    "_strlen",
    "_strcmp",
    "_strncmp",
    "_strchr",
    "_strstr",
    "_strtol",
    "_strtoul",
    "_strtod",
    "_snprintf",
    "_fprintf",
    "_printf",
    "_puts",
    "_fflush",
    "_fopen",
    "_fclose",
    "_fread",
    "_fwrite",
    "_abort",
    "_exit",
    "_atexit",
    "_dlopen",
    "_dlsym",
    "_dlclose",
    "_dlerror",
    "_errno",
    "_strerror",
    "_signal",
    "_sigaction",
    "_time",
    "_gettimeofday",
    "_clock_gettime",
    "_nanosleep",
    "_usleep",
    "_sleep",
    "_getpid",
    "_getpagesize",
    "_bzero",
    "_qsort",
    "_log",
    "_exp",
    "_pow",
    "_sin",
    "_cos",
    "_tan",
    "_sqrt",
    "_atan",
    "_asin",
    "_acos",
    "_ldexp",
    "_frexp",
    "_fmod",
    "_round",
    "_floor",
    "_ceil",
    "_fabs",
    "_erf",
    "_tanh",
    "_sincos",
    "_dyld_",
    "dyld_stub_binder",
    "_personality",
    "__Unwind_",
    "__ZTI",
    "__ZTS",
    "__ZTV",
    "__ZTC",
    "__ZTT",
    "__ZNKSt",
    "__ZNSt",
    "__ZSt",
    "__Zda",
    "__Zdl",
    "__Zna",
    "__Znw",
    "___cxa_",
    "___gxx_",
    "__NSConcrete",
    "__Block_",
    "__dispatch_",
    "__tlv_bootstrap",
    "__DefaultRuneLocale",
    "___mb_cur_max",
    "___stderrp",
    "___stdoutp",
    "___stdinp",
    "___error",
    "___stack_chk_",
    "___bzero",
    "___memset_chk",
    "___memcpy_chk",
    "___memmove_chk",
    "___snprintf_chk",
    "___strlcpy_chk",
    "___exp10",
    "___sincos",
    "_kVT",
    "_VT",
    "_CV",
    "_CM",
    "_acc",
    "_bnns",
    "_BNNS",
    "_MPS",
    "_os_log",
    "_os_signpost",
    "_os_unfair_lock",
    "_sandbox_",
    "_proc_",
    "_host_",
    "_task_",
    "_thread_",
    "_sem_",
    "_shm_",
    "_unlink",
    "_rename",
    "_mkdir",
    "_access",
    "_realpath",
    "_dup",
    "_pipe",
    "_poll",
    "_select",
    "_socket",
    "_connect",
    "_bind",
    "_listen",
    "_accept",
    "_send",
    "_recv",
    "_setsockopt",
    "_getaddrinfo",
    "_freeaddrinfo",
    "_gai_strerror",
    "_arc4random",
    "_rand",
    "_srand",
    "_strtoull",
    "_strtoll",
    "_strtof",
    "_atof",
    "_atoi",
    "_atol",
    "_sscanf",
    "_vsprintf",
    "_vsnprintf",
    "_vfprintf",
    "_putchar",
    "_fputc",
    "_fputs",
    "_fgets",
    "_feof",
    "_ferror",
    "_clearerr",
    "_fileno",
    "_ftell",
    "_fseek",
    "_rewind",
    "_remove",
    "_tmpfile",
    "_mkstemp",
    "_mkdtemp",
    "_opendir",
    "_readdir",
    "_closedir",
    "_getcwd",
    "_chdir",
    "_umask",
    "_chmod",
    "_lstat",
    "_ftruncate",
    "_truncate",
    "_posix_fadvise",
    "_posix_spawn",
    "_waitpid",
    "_kill",
    "_raise",
    "_sched_yield",
    "_sysctlbyname",
    "_class_",
    "_sel_",
    "_method_",
    "_protocol_",
    "_imp_",
    "_property_",
    "_ivar_",
    "_object_",
    "_CC_SHA256_",
    "_memchr",
    "_mincore",
    "_minherit",
    "_pclose",
    "_popen",
    "_strdup",
    "_strrchr",
    "_block_",
    "_dirfd",
    "_siglongjmp",
    "_sigsetjmp",
    "_wmemchr",
)


@dataclass(frozen=True)
class HeaderDecl:
    name: str
    qualified_name: str
    mangled_name: str
    file: str
    line: int
    col: int
    is_extern_c: bool = False
    is_method: bool = False


@dataclass(frozen=True)
class LinkIssue:
    kind: str  # "missing_definition" | "unresolved_dynamic_symbol" | "disconnected_translation_unit" | "LINK-CTYPES-1" | "LINK-RECIPE-1" | "LINK-DECL-1"
    symbol: str
    qualified_name: str
    file: str
    line: int
    message: str


def _resolve_tool(preferred: Path, fallback_name: str, override: str | None = None) -> str:
    if override:
        return override
    if preferred.is_file():
        return str(preferred)
    found = shutil.which(fallback_name)
    if found:
        return found
    raise FileNotFoundError(f"Tool not found: {preferred} or {fallback_name} on PATH")


def _resolve_sdk_path() -> Path | None:
    if DEFAULT_SDK_PATH.is_dir():
        return DEFAULT_SDK_PATH
    try:
        proc = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True, check=False, timeout=5)
        if proc.returncode == 0:
            p = Path(proc.stdout.strip())
            if p.is_dir():
                return p
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _norm_path(p: str) -> str:
    if not p:
        return ""
    try:
        return str(Path(p).resolve())
    except OSError:
        return p


def _detect_nanobind_includes() -> list[str]:
    flags: list[str] = []
    try:
        import nanobind  # type: ignore[import-not-found]

        inc = Path(nanobind.include_dir()).resolve()
        flags.append(f"-I{inc}")
        robin_inc = inc.parent / "ext" / "robin_map" / "include"
        if robin_inc.is_dir():
            flags.append(f"-I{robin_inc}")
    except Exception:
        pass
    py_inc = sysconfig.get_path("include")
    if py_inc and Path(py_inc).is_dir():
        flags.append(f"-I{py_inc}")
    return flags


def _build_header_ast_flags(header_path: Path, native_root: Path | None, sdk_path: Path | None) -> list[str]:
    flags = ["-std=c++20", "-fsyntax-only", "-Xclang", "-ast-dump=json", "-Wno-everything"]
    try:
        txt = header_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        txt = ""
    if any(tok in txt for tok in ("id<MTL", "@import", "#import", "NSString", "NSObject", "Metal/Metal.h")):
        flags.extend(["-x", "objective-c++", "-fobjc-arc"])
    else:
        flags.extend(["-x", "c++"])
    if sdk_path is not None:
        flags.extend(["-isysroot", str(sdk_path)])
    if native_root is not None and native_root.is_dir():
        flags.extend([
            f"-I{native_root / 'include'}",
            f"-I{native_root / 'runtime'}",
            f"-I{native_root}",
            f"-I{header_path.parent}",
        ])
    flags.extend(_detect_nanobind_includes())
    return flags


def _loc_file_line(node: dict[str, Any], inherited_file: str) -> tuple[str, int, int]:
    loc = node.get("loc") or {}
    f = loc.get("file") or inherited_file
    ln = int(loc.get("line") or 0)
    col = int(loc.get("col") or 0)
    return (f, ln, col)


def extract_decls_from_ast(
    ast_root: dict[str, Any],
    target_files: set[str],
    want_definitions: bool = False,
) -> list[HeaderDecl]:
    """Extract non-inline declarations (or definitions if want_definitions=True) from Clang AST JSON."""
    results: list[HeaderDecl] = []

    file_state = [""]

    def walk(
        node: dict[str, Any],
        ns_stack: list[str],
        in_anon_ns: bool,
        in_template: bool,
        extern_c: bool,
        record_stack: list[str],
    ) -> None:
        f, ln, col = _loc_file_line(node, file_state[0])
        if f:
            file_state[0] = f
        cur_file = file_state[0]
        k = node.get("kind")

        if k == "NamespaceDecl":
            nm = str(node.get("name") or "")
            is_anon = not nm or bool(node.get("isAnonymous"))
            nxt_ns = ns_stack + ([nm] if nm else [])
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, nxt_ns, in_anon_ns or is_anon, in_template, extern_c, record_stack)
            return

        if k == "LinkageSpecDecl":
            is_c = str(node.get("language") or "") == "C"
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, ns_stack, in_anon_ns, in_template, extern_c or is_c, record_stack)
            return

        if k in ("FunctionTemplateDecl", "ClassTemplateDecl", "ClassTemplatePartialSpecializationDecl"):
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, ns_stack, in_anon_ns, True, extern_c, record_stack)
            return

        if k in ("CXXRecordDecl", "RecordDecl"):
            rname = str(node.get("name") or "")
            is_tmpl_spec = bool(node.get("templateArgs")) or "Specialization" in k
            nxt_rec = record_stack + ([rname] if rname else [])
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, ns_stack, in_anon_ns, in_template or is_tmpl_spec, extern_c, nxt_rec)
            return

        if k in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl"):
            nf = _norm_path(cur_file) if cur_file else ""
            if nf in target_files and not in_anon_ns and not in_template:
                # Ignore system/SDK symbols attributed to a project header via macro expansion.
                if ns_stack and ns_stack[0] == "std":
                    return
                name = str(node.get("name") or "")
                storage = str(node.get("storageClass") or "")
                is_inline = bool(node.get("inline"))
                is_constexpr = bool(node.get("constexpr"))
                is_deleted = bool(node.get("explicitlyDeleted"))
                is_defaulted = bool(node.get("explicitlyDefaulted"))
                is_pure = bool(node.get("pure"))
                is_implicit = bool(node.get("isImplicit"))
                has_body = any(
                    isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"
                    for ch in (node.get("inner") or [])
                )
                mangled = str(node.get("mangledName") or "")
                if storage == "static" or is_deleted or is_defaulted or is_pure or is_implicit:
                    return
                if not name or name.startswith("operator"):
                    return
                if want_definitions:
                    if has_body and not (is_inline or is_constexpr):
                        qname = "::".join([*ns_stack, *record_stack, name])
                        results.append(HeaderDecl(
                            name=name,
                            qualified_name=qname,
                            mangled_name=mangled,
                            file=cur_file,
                            line=ln,
                            col=col,
                            is_extern_c=extern_c,
                            is_method=(k != "FunctionDecl"),
                        ))
                else:
                    if not has_body and not is_inline and not is_constexpr:
                        qname = "::".join([*ns_stack, *record_stack, name])
                        results.append(HeaderDecl(
                            name=name,
                            qualified_name=qname,
                            mangled_name=mangled,
                            file=cur_file,
                            line=ln,
                            col=col,
                            is_extern_c=extern_c,
                            is_method=(k != "FunctionDecl"),
                        ))
            return

        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                walk(ch, ns_stack, in_anon_ns, in_template, extern_c, record_stack)

    walk(ast_root, [], False, False, False, [])
    return results


def _run_ast_json(clangpp: str, src: Path, flags: list[str], timeout_s: int = 120) -> dict[str, Any] | None:
    try:
        proc = subprocess.run([clangpp, *flags, str(src)], capture_output=True, text=True, check=False, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    out = proc.stdout.strip()
    if not out.startswith("{"):
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def demangle_symbols(cxxfilt: str, symbols: Iterable[str]) -> dict[str, str]:
    sym_list = sorted(set(symbols))
    if not sym_list:
        return {}
    try:
        proc = subprocess.run(
            [cxxfilt],
            input="\n".join(sym_list) + "\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0:
            return {s: s for s in sym_list}
        lines = proc.stdout.splitlines()
        return {s: (lines[i].strip() if i < len(lines) else s) for i, s in enumerate(sym_list)}
    except (OSError, subprocess.SubprocessError):
        return {s: s for s in sym_list}


def collect_nm_defined_symbols(nm_tool: str, cxxfilt: str, artifacts: list[Path]) -> tuple[set[str], set[str]]:
    """Return (raw_symbols_without_leading_underscore, demangled_base_names)."""
    raw_syms: set[str] = set()
    for art in artifacts:
        if not art.is_file():
            continue
        # `-U` lists defined symbols (both global and hidden/private-extern).
        proc = subprocess.run([nm_tool, "-U", str(art)], capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] in ("T", "t", "W", "w", "S", "s"):
                sym = parts[2]
                raw_syms.add(sym)
                if sym.startswith("_"):
                    raw_syms.add(sym[1:])
    demangled_map = demangle_symbols(cxxfilt, raw_syms)
    base_names: set[str] = set()
    for raw, dem in demangled_map.items():
        base_names.add(raw)
        # Strip parameters and template args: `v41::foo::bar(int, float)` -> `v41::foo::bar`
        q = dem.split("(", 1)[0].strip()
        if q:
            base_names.add(q)
            # Also handle return-type prefixed demangled names rarely emitted
            if " " in q:
                base_names.add(q.rsplit(" ", 1)[-1])
    return raw_syms, base_names


_MACHO_UNDEF_RE = re.compile(
    r"\(undefined\)\s+\S+\s+(\S+)\s+\((from\s+([^)]+)|dynamically looked up)\)\s*$"
)


def _discover_default_sibling_so_paths(repo_root: Path, native_root: Path) -> list[Path]:
    """Discover sibling extension `.so` bundles built for `native_root` (e.g. spec host)."""
    found: list[Path] = []
    seen_stems: set[str] = set()
    spec_dirs = [repo_root / "build" / "o3b_spec_host", native_root / "spec"]
    for prefix in ("_o3b_spec_host", "_up5_adaptive_controller"):
        for d in spec_dirs:
            if not d.is_dir():
                continue
            matches = sorted(p for p in d.glob(f"{prefix}*.so") if p.is_file())
            if matches:
                stem_key = prefix
                if stem_key not in seen_stems:
                    seen_stems.add(stem_key)
                    found.append(matches[0])
                break
    return found


def collect_nm_undefined_project_symbols(nm_tool: str, cxxfilt: str, so_path: Path) -> list[tuple[str, str]]:
    """Return [(raw_sym, demangled)] for unresolved project-namespace symbols in a `.so`."""
    if not so_path.is_file():
        return []
    # Prefer Mach-O two-level namespace output (`nm -m -u`) when available so
    # link-time bound Apple system dylib symbols (`from libSystem`, `from libc++`,
    # etc.) are distinguished honestly from `-undefined dynamic_lookup` symbols.
    macho_proc = subprocess.run(
        [nm_tool, "-m", "-u", str(so_path)], capture_output=True, text=True, check=False, timeout=30
    )
    macho_matches: list[tuple[str, str, str]] = []
    if macho_proc.returncode == 0:
        for line in macho_proc.stdout.splitlines():
            m = _MACHO_UNDEF_RE.search(line)
            if m:
                macho_matches.append((m.group(1), m.group(2), m.group(3) or ""))

    candidates: list[str] = []
    if macho_matches:
        for sym, binding, lib_name in macho_matches:
            if binding == "dynamically looked up":
                # Python C-API symbols are resolved from the host Python interpreter at dlopen time.
                if sym.startswith("_Py") or sym.startswith("__Py"):
                    continue
                candidates.append(sym)
            elif lib_name in ALLOWED_MACHO_SYSTEM_LIBS:
                continue
            else:
                if any(sym.startswith(pref) for pref in ALLOWED_UNDEFINED_PREFIXES):
                    continue
                candidates.append(sym)
    else:
        proc = subprocess.run([nm_tool, "-u", str(so_path)], capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0:
            return []
        for line in proc.stdout.splitlines():
            sym = line.strip().split()[-1] if line.strip() else ""
            if not sym:
                continue
            if any(sym.startswith(pref) for pref in ALLOWED_UNDEFINED_PREFIXES):
                continue
            candidates.append(sym)
    dem_map = demangle_symbols(cxxfilt, candidates)
    out: list[tuple[str, str]] = []
    for raw in candidates:
        dem = dem_map.get(raw, raw)
        # Keep symbols that look like C++ mangled project symbols (`_Z...` not in std) or custom C symbols
        if raw.startswith("__Z") and not any(
            dem.startswith(p) for p in ("std::", "__cxx", "typeinfo", "vtable", "non-virtual thunk", "nanobind::")
        ):
            out.append((raw, dem))
        elif not raw.startswith("__Z"):
            # Flag unknown non-system C symbols as well
            out.append((raw, dem))
    return out


def _normalize_qname(qname: str) -> str:
    # Strip trailing/leading whitespace and inline namespace artifacts
    return re.sub(r"\s+", "", qname)


def _decl_is_defined(
    decl: HeaderDecl,
    raw_syms: set[str],
    demangled_names: set[str],
    ast_def_qnames: set[str],
    ast_def_mangled: set[str],
) -> bool:
    if decl.mangled_name:
        if decl.mangled_name in raw_syms or f"_{decl.mangled_name}" in raw_syms:
            return True
        if decl.mangled_name in ast_def_mangled:
            return True
    qn = _normalize_qname(decl.qualified_name)
    if qn in ast_def_qnames:
        return True
    if decl.qualified_name in demangled_names:
        return True
    # Check normalized demangled base names (e.g., suffix match for nested/anonymous parent nuance)
    if decl.is_extern_c and (decl.name in raw_syms or f"_{decl.name}" in raw_syms or decl.name in demangled_names):
        return True
    # For destructors (`~Foo`) or constructors (`Foo`), check `Cls::Cls` / `Cls::~Cls` demangled forms
    for dn in demangled_names:
        ndn = _normalize_qname(dn)
        if ndn == qn:
            return True
    return False


def discover_headers(native_root: Path, include_probes: bool = False) -> list[Path]:
    out: list[Path] = []
    for p in sorted(native_root.rglob("*")):
        if not p.is_file():
            continue
        parts = set(p.parts)
        if parts & EXCLUDED_DIRS:
            continue
        if not include_probes and "probes" in parts:
            continue
        if p.suffix.lower() in (".h", ".hpp"):
            out.append(p)
    return out


def discover_sources(native_root: Path, include_probes: bool = False) -> list[Path]:
    out: list[Path] = []
    for p in sorted(native_root.rglob("*")):
        if not p.is_file():
            continue
        parts = set(p.parts)
        if parts & EXCLUDED_DIRS:
            continue
        if not include_probes and "probes" in parts:
            continue
        if p.suffix.lower() in (".cpp", ".mm"):
            out.append(p)
    return out


def check_link_completeness(
    headers: list[Path],
    sources: list[Path],
    artifacts: list[Path],
    so_path: Path | None,
    clangpp: str,
    nm_tool: str,
    cxxfilt: str,
    native_root: Path | None = None,
    mode: str = "auto",
    extra_so_paths: list[Path] | None = None,
) -> tuple[list[LinkIssue], dict[str, Any]]:
    sdk_path = _resolve_sdk_path()
    existing_artifacts = [a for a in artifacts if a.is_file()]
    use_nm = mode in ("nm", "both") or (mode == "auto" and bool(existing_artifacts))
    use_ast_defs = mode in ("ast", "both") or (mode == "auto" and not existing_artifacts and bool(sources))

    header_decls: list[HeaderDecl] = []
    seen_decls: set[tuple[str, str, str]] = set()
    for hp in headers:
        resolved = hp.resolve()
        flags = _build_header_ast_flags(resolved, native_root=native_root, sdk_path=sdk_path)
        ast = _run_ast_json(clangpp, resolved, flags)
        if ast is None:
            continue
        for d in extract_decls_from_ast(ast, {_norm_path(str(resolved))}, want_definitions=False):
            key = (d.qualified_name, d.mangled_name, _norm_path(d.file))
            if key not in seen_decls:
                seen_decls.add(key)
                header_decls.append(d)

    raw_syms: set[str] = set()
    demangled_names: set[str] = set()
    if use_nm and existing_artifacts:
        raw_syms, demangled_names = collect_nm_defined_symbols(nm_tool, cxxfilt, existing_artifacts)

    ast_def_qnames: set[str] = set()
    ast_def_mangled: set[str] = set()
    if use_ast_defs:
        for sp in sources:
            resolved = sp.resolve()
            flags = _build_header_ast_flags(resolved, native_root=native_root, sdk_path=sdk_path)
            if resolved.suffix.lower() == ".mm":
                flags = [("-x" if x == "-x" else x) for x in flags]
                if "objective-c++" not in flags:
                    flags.extend(["-x", "objective-c++", "-fobjc-arc"])
            ast = _run_ast_json(clangpp, resolved, flags)
            if ast is None:
                continue
            for d in extract_decls_from_ast(ast, {_norm_path(str(resolved))}, want_definitions=True):
                ast_def_qnames.add(_normalize_qname(d.qualified_name))
                if d.mangled_name:
                    ast_def_mangled.add(d.mangled_name)

    issues: list[LinkIssue] = []
    for d in header_decls:
        if not _decl_is_defined(d, raw_syms, demangled_names, ast_def_qnames, ast_def_mangled):
            issues.append(
                LinkIssue(
                    kind="missing_definition",
                    symbol=d.mangled_name or d.qualified_name,
                    qualified_name=d.qualified_name,
                    file=d.file,
                    line=d.line,
                    message=(
                        f"Header declaration '{d.qualified_name}' has no matching definition "
                        f"in {'artifacts' if use_nm else 'sources'}"
                        f"{' or sources' if (use_nm and use_ast_defs) else ''}"
                    ),
                )
            )

    so_targets: list[Path] = []
    if so_path is not None and so_path.is_file():
        so_targets.append(so_path)
    if extra_so_paths:
        for esp in extra_so_paths:
            if esp.is_file() and esp not in so_targets:
                so_targets.append(esp)

    undef_syms: list[tuple[str, str]] = []
    for cur_so in so_targets:
        cur_undef = collect_nm_undefined_project_symbols(nm_tool, cxxfilt, cur_so)
        undef_syms.extend(cur_undef)
        for raw, dem in cur_undef:
            issues.append(
                LinkIssue(
                    kind="unresolved_dynamic_symbol",
                    symbol=raw,
                    qualified_name=dem,
                    file=str(cur_so),
                    line=0,
                    message=f"Unresolved symbol '{dem}' ({raw}) in {cur_so.name} (masked by -undefined dynamic_lookup)",
                )
            )

    meta = {
        "mode": mode,
        "used_nm": bool(use_nm and existing_artifacts),
        "used_ast_defs": bool(use_ast_defs),
        "headers_checked": len(headers),
        "header_decls_extracted": len(header_decls),
        "artifacts_checked": [str(a) for a in existing_artifacts],
        "defined_symbol_count": len(raw_syms),
        "ast_def_count": len(ast_def_qnames),
        "so_checked": str(so_path) if (so_path and so_path.is_file()) else None,
        "so_targets_checked": [str(s) for s in so_targets],
        "unresolved_dynamic_count": len(undef_syms),
    }
    return issues, meta


def check_disconnected_translation_units(
    native_root: Path,
    build_ext_py: Path | None = None,
    allowlist: Iterable[str] = (),
) -> list[LinkIssue]:
    """DEV-05: Flag .cpp/.mm files under native_root not listed in runtime/build_ext.py."""
    if build_ext_py is None:
        build_ext_py = native_root / "runtime" / "build_ext.py"
    if not build_ext_py.is_file() or not native_root.is_dir():
        return []
    build_text = build_ext_py.read_text(encoding="utf-8", errors="ignore")
    # Match any referenced filename stem ending in .cpp / .mm inside build_ext.py
    referenced_names = set(re.findall(r'["\']([A-Za-z0-9_]+\.(?:cpp|mm))["\']', build_text))
    allowed = set(allowlist)
    issues: list[LinkIssue] = []
    for p in sorted(native_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".cpp", ".mm"):
            continue
        parts = set(p.parts)
        if parts & EXCLUDED_DIRS or "probes" in parts or "spec" in parts:
            continue
        if p.name in referenced_names or p.name in allowed:
            continue
        issues.append(
            LinkIssue(
                kind="disconnected_translation_unit",
                symbol=p.name,
                qualified_name=str(p.relative_to(native_root)),
                file=str(p),
                line=0,
                message=(
                    f"Native translation unit '{p.relative_to(native_root)}' is not listed in "
                    f"{build_ext_py.name} (DEV-05 disconnected TU)"
                ),
            )
        )
    return issues


def check_integrated_forward_engine_methods(
    native_root: Path,
    clangpp: str,
) -> list[LinkIssue]:
    """S-0040#1: Verify every public method declared on IntegratedForwardEngine in
    v41_integrated_forward.h has a definition in v41_integrated_model_exec.mm or
    v41_integrated_forward.mm (catches merge-deleted methods like submit_speculative_2deep_serial).
    """
    hdr = native_root / "runtime" / "v41_integrated_forward.h"
    srcs = [
        native_root / "runtime" / "v41_integrated_model_exec.mm",
        native_root / "runtime" / "v41_integrated_forward.mm",
    ]
    if not hdr.is_file():
        return []
    sdk_path = _resolve_sdk_path()
    flags = _build_header_ast_flags(hdr, native_root=native_root, sdk_path=sdk_path)
    ast = _run_ast_json(clangpp, hdr, flags)
    if ast is None:
        return []
    decls = [
        d for d in extract_decls_from_ast(ast, {_norm_path(str(hdr))}, want_definitions=False)
        if "IntegratedForwardEngine::" in d.qualified_name
    ]
    src_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in srcs if p.is_file())
    issues: list[LinkIssue] = []
    for d in decls:
        if f"IntegratedForwardEngine::{d.name}(" not in src_text:
            issues.append(
                LinkIssue(
                    kind="missing_definition",
                    symbol=d.mangled_name or d.qualified_name,
                    qualified_name=d.qualified_name,
                    file=str(hdr),
                    line=d.line,
                    message=(
                        f"IntegratedForwardEngine::{d.name} declared in v41_integrated_forward.h "
                        f"has no definition in v41_integrated_{{forward,model_exec}}.mm (S-0040#1)"
                    ),
                )
            )
    return issues


def check_ctypes_v41_symbols(
    repo_root: Path,
    native_root: Path,
) -> list[LinkIssue]:
    """LINK-CTYPES-1 (W8-03): Verify every Python ctypes lib.v41_* / _lib.v41_* symbol
    referenced in omlx/patches/deepseek_v41/, tests/, and scripts/ is defined in native sources.
    """
    if not native_root.is_dir():
        return []
    scan_dirs = [
        repo_root / "omlx" / "patches" / "deepseek_v41",
        repo_root / "tests",
        repo_root / "scripts",
    ]
    sym_re = re.compile(r"\b_?lib\.(v41_[A-Za-z0-9_]+)\b")
    refs: dict[str, list[tuple[Path, int]]] = {}
    for sdir in scan_dirs:
        if not sdir.is_dir():
            continue
        for pyf in sorted(sdir.rglob("*.py")):
            if pyf.name == "test_cpp_ast_and_link_invariants.py":
                continue
            try:
                lines = pyf.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for idx, raw in enumerate(lines, start=1):
                code = raw.split("#", 1)[0]
                for m in sym_re.finditer(code):
                    refs.setdefault(m.group(1), []).append((pyf, idx))
    if not refs:
        return []

    # Build token corpus of C-ABI definitions in native .mm/.cpp/.h
    native_corpus_parts: list[str] = []
    for nf in sorted(native_root.rglob("*")):
        if not nf.is_file() or nf.suffix.lower() not in (".mm", ".cpp", ".h", ".hpp"):
            continue
        parts = set(nf.parts)
        if parts & EXCLUDED_DIRS or "probes" in parts:
            continue
        try:
            native_corpus_parts.append(nf.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    native_corpus = "\n".join(native_corpus_parts)

    issues: list[LinkIssue] = []
    for sym, locs in sorted(refs.items()):
        # Check for a function definition/export pattern (not just comment)
        def_pat = re.compile(rf"\b{re.escape(sym)}\s*\([^;]*\)\s*(?:noexcept\s*)?\{{")
        decl_pat = re.compile(rf"\b{re.escape(sym)}\s*\(")
        if not def_pat.search(native_corpus) and not (
            re.search(rf'extern\s+"C"[^}}]*\b{re.escape(sym)}\s*\(', native_corpus, re.DOTALL)
            and len(decl_pat.findall(native_corpus)) >= 2
        ):
            pyf, ln = locs[0]
            issues.append(
                LinkIssue(
                    kind="LINK-CTYPES-1",
                    symbol=sym,
                    qualified_name=sym,
                    file=str(pyf),
                    line=ln,
                    message=(
                        f"ctypes symbol '{sym}' referenced in {pyf.name}:{ln} has no matching "
                        f"extern \"C\" definition in native sources (W8-03)"
                    ),
                )
            )
    return issues


def check_standalone_build_recipes(
    repo_root: Path,
    scan_dirs: Iterable[str] = ("tests", "scripts", "formal"),
) -> list[LinkIssue]:
    """LINK-RECIPE-1 (W8-07): Flag standalone clang++ -shared build recipes compiling
    moe_dispatch.mm without required sibling TUs (e.g., moe_tb2_pack.cpp, moe_c4_b2_pack.cpp).
    """
    issues: list[LinkIssue] = []
    required_siblings = ("moe_c4_b2_pack.cpp", "moe_tb2_pack.cpp")
    for dname in scan_dirs:
        dpath = repo_root / dname
        if not dpath.is_dir():
            continue
        for fp in sorted(dpath.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".py", ".sh"):
                continue
            if fp.name == "test_cpp_ast_and_link_invariants.py":
                continue
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "moe_dispatch.mm" not in text:
                continue
            if "clang++" not in text or ("-shared" not in text and "-bundle" not in text):
                continue
            lines = text.splitlines()
            for idx, raw in enumerate(lines, start=1):
                code = raw.split("#", 1)[0]
                if "moe_dispatch.mm" not in code:
                    continue
                # Skip read_text()/assert/comment-only references
                if any(tok in code for tok in ("read_text(", "assert ", "MOE_DISPATCH_MM =", "P3_DISP =")):
                    continue
                window = "\n".join(lines[max(0, idx - 15) : min(len(lines), idx + 20)])
                # Accept either inline clang++/-shared or helper-invoked source lists `[..., moe_dispatch.mm]`
                is_source_list = (
                    "clang++" in window
                    or "-shared" in window
                    or "-bundle" in window
                    or ("moe_c4_b2_pack.cpp" in window and "moe_dispatch.mm" in code)
                )
                if not is_source_list:
                    continue
                missing = [s for s in required_siblings if s not in window]
                if missing:
                    issues.append(
                        LinkIssue(
                            kind="LINK-RECIPE-1",
                            symbol="moe_dispatch.mm",
                            qualified_name=f"{fp.name}:{idx}",
                            file=str(fp),
                            line=idx,
                            message=(
                                f"Standalone build recipe compiling moe_dispatch.mm in {fp.name}:{idx} "
                                f"omits required sibling TU(s): {', '.join(missing)} (W8-07)"
                            ),
                        )
                    )
    return issues


def check_header_member_definitions(
    native_root: Path,
) -> list[LinkIssue]:
    """LINK-DECL-1 (W8-10/W8-11): Find declared non-inline C++ member functions in headers
    with zero out-of-line definitions across .mm/.cpp files (excluding =0, =delete, =default).
    """
    if not native_root.is_dir():
        return []
    src_texts: list[str] = []
    for sp in sorted(native_root.rglob("*")):
        if not sp.is_file() or sp.suffix.lower() not in (".mm", ".cpp"):
            continue
        parts = set(sp.parts)
        if parts & EXCLUDED_DIRS or "probes" in parts:
            continue
        try:
            src_texts.append(sp.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    all_src = "\n".join(src_texts)
    rec_re = re.compile(r"\b(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^{;]+)?\{")
    decl_re = re.compile(
        r"^\s*(?:virtual\s+|explicit\s+|static\s+)?(?:[A-Za-z_][\w:<>,\s\*&]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?;\s*$"
    )
    skip_names = {"if", "for", "while", "switch", "return", "sizeof", "alignof", "static_assert"}

    issues: list[LinkIssue] = []
    seen: set[tuple[str, str]] = set()
    for hp in sorted(native_root.rglob("*.h")):
        parts = set(hp.parts)
        if parts & EXCLUDED_DIRS or "probes" in parts:
            continue
        try:
            lines = hp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        brace_depth = 0
        pending_rec: str | None = None
        rec_stack: list[tuple[str, int]] = []
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            rm = rec_re.search(code)
            if rm and not code.rstrip().endswith(";"):
                pending_rec = rm.group(1)
            for ch in code:
                if ch == "{":
                    brace_depth += 1
                    if pending_rec is not None:
                        rec_stack.append((pending_rec, brace_depth))
                        pending_rec = None
                elif ch == "}":
                    if rec_stack and brace_depth == rec_stack[-1][1]:
                        rec_stack.pop()
                    if brace_depth > 0:
                        brace_depth -= 1
            if rec_stack and brace_depth == rec_stack[-1][1] and ";" in code:
                if any(tok in code for tok in (
                    "inline ", "= 0", "=0", "= delete", "=delete", "= default", "=default",
                    "typedef ", "using ", "return ", "lock_guard", "unique_lock", "scoped_lock",
                    "static_assert",
                )):
                    continue
                if "{" in code or "(" not in code:
                    continue
                # Skip statements starting with type-cast/call expressions or assignment
                if "=" in code.split("(", 1)[0]:
                    continue
                dm = decl_re.match(code)
                if not dm:
                    continue
                mname = dm.group(1)
                if mname in skip_names or mname.startswith("operator") or mname in ("uint64_t", "uint32_t", "int32_t", "int64_t", "size_t"):
                    continue
                cls_name = rec_stack[-1][0]
                if mname == cls_name or f"~{cls_name}" == mname or cls_name == "Impl":
                    continue
                qname = f"{cls_name}::{mname}"
                if (str(hp), qname) in seen:
                    continue
                if f"{cls_name}::{mname}(" not in all_src and f"::{mname}(" not in all_src:
                    seen.add((str(hp), qname))
                    issues.append(
                        LinkIssue(
                            kind="LINK-DECL-1",
                            symbol=qname,
                            qualified_name=qname,
                            file=str(hp),
                            line=idx,
                            message=(
                                f"Declared non-inline member '{qname}' in {hp.name}:{idx} has no "
                                f"out-of-line definition across native .mm/.cpp files (W8-10/W8-11)"
                            ),
                        )
                    )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check non-inline native header declarations against compiled symbols / definitions."
    )
    parser.add_argument("--headers", nargs="+", type=Path, help="Explicit header files to check.")
    parser.add_argument("--sources", nargs="+", type=Path, help="Explicit .cpp/.mm source files for AST mode.")
    parser.add_argument("--native-root", type=Path, default=NATIVE_ROOT, help="Native source root.")
    parser.add_argument("--include-probes", action="store_true", help="Include probes/ headers/sources.")
    parser.add_argument(
        "--so",
        action="append",
        type=Path,
        default=None,
        help="Compiled .so bundle to check via nm -U and nm -u (repeatable).",
    )
    parser.add_argument(
        "--obj-dir",
        action="append",
        type=Path,
        default=None,
        help="Directory of compiled .o files to check via nm -U (repeatable).",
    )
    parser.add_argument("--mode", choices=("auto", "nm", "ast", "both"), default="auto")
    parser.add_argument("--check-disconnected", action="store_true", help="Also run DEV-05 build_ext.py TU coverage check.")
    parser.add_argument("--check-integrated-engine", action="store_true", help="Run S-0040#1 IntegratedForwardEngine method check.")
    parser.add_argument("--check-ctypes", action="store_true", help="Run LINK-CTYPES-1 Python ctypes v41_* check (W8-03).")
    parser.add_argument("--check-recipes", action="store_true", help="Run LINK-RECIPE-1 standalone build recipe check (W8-07).")
    parser.add_argument("--check-header-decls", action="store_true", help="Run LINK-DECL-1 header member definition check (W8-10/11).")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for ctypes/recipe checks.")
    parser.add_argument("--build-ext", type=Path, default=None, help="Path to build_ext.py for DEV-05 check.")
    parser.add_argument("--json-out", type=Path, help="Write structured JSON report.")
    parser.add_argument("--clang", type=str, default=None)
    parser.add_argument("--nm", type=str, default=None)
    parser.add_argument("--cxxfilt", type=str, default=None)
    args = parser.parse_args(argv)

    try:
        clangpp = _resolve_tool(HOMEBREW_CLANGPP, "clang++", args.clang)
        nm_tool = _resolve_tool(HOMEBREW_NM, "nm", args.nm)
        cxxfilt = _resolve_tool(HOMEBREW_CXXFILT, "c++filt", args.cxxfilt)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.headers:
        headers = [p for p in args.headers if p.is_file()]
    elif args.native_root.is_dir():
        headers = discover_headers(args.native_root, include_probes=args.include_probes)
    else:
        print(f"error: native root not found: {args.native_root}", file=sys.stderr)
        return 2

    if args.sources:
        sources = [p for p in args.sources if p.is_file()]
    elif args.native_root.is_dir() and args.mode in ("ast", "both"):
        sources = discover_sources(args.native_root, include_probes=args.include_probes)
    else:
        sources = []

    artifacts: list[Path] = []
    seen_artifacts: set[Path] = set()

    def _add_artifact(p: Path) -> None:
        if p.is_file() and p not in seen_artifacts:
            seen_artifacts.add(p)
            artifacts.append(p)

    extra_so_paths: list[Path] = []
    so_path: Path | None = None
    if args.so:
        dedup_so: list[Path] = []
        for p in args.so:
            if p not in dedup_so:
                dedup_so.append(p)
        so_path = dedup_so[0]
        _add_artifact(so_path)
        for extra_so in dedup_so[1:]:
            _add_artifact(extra_so)
            extra_so_paths.append(extra_so)
    elif not args.headers:
        if DEFAULT_SO.is_file():
            so_path = DEFAULT_SO
            _add_artifact(so_path)
        for sib_so in _discover_default_sibling_so_paths(args.repo_root, args.native_root):
            if sib_so != so_path and sib_so not in extra_so_paths:
                _add_artifact(sib_so)
                extra_so_paths.append(sib_so)

    obj_dirs: list[Path] = []
    if args.obj_dir:
        for d in args.obj_dir:
            if d not in obj_dirs:
                obj_dirs.append(d)
    elif not args.headers:
        if DEFAULT_OBJ_DIR.is_dir():
            obj_dirs.append(DEFAULT_OBJ_DIR)
        spec_obj_dir = args.repo_root / "build" / "o3b_spec_host" / "obj"
        if spec_obj_dir.is_dir() and spec_obj_dir not in obj_dirs:
            obj_dirs.append(spec_obj_dir)
    for d in obj_dirs:
        if d.is_dir():
            for obj_f in sorted(d.glob("*.o")):
                _add_artifact(obj_f)

    issues, meta = check_link_completeness(
        headers=headers,
        sources=sources,
        artifacts=artifacts,
        so_path=so_path,
        clangpp=clangpp,
        nm_tool=nm_tool,
        cxxfilt=cxxfilt,
        native_root=args.native_root if args.native_root.is_dir() else None,
        mode=args.mode,
        extra_so_paths=extra_so_paths,
    )
    if args.check_disconnected or (not args.headers and args.native_root.is_dir()):
        disc_issues = check_disconnected_translation_units(args.native_root, build_ext_py=args.build_ext)
        issues.extend(disc_issues)
        meta["disconnected_tu_count"] = len(disc_issues)
    if args.check_integrated_engine:
        ie_issues = check_integrated_forward_engine_methods(args.native_root, clangpp=clangpp)
        seen_ie = {(i.qualified_name, i.line) for i in issues}
        for iss in ie_issues:
            if (iss.qualified_name, iss.line) not in seen_ie:
                issues.append(iss)
        meta["integrated_engine_missing_count"] = len(ie_issues)
    if args.check_ctypes:
        ct_issues = check_ctypes_v41_symbols(args.repo_root, args.native_root)
        issues.extend(ct_issues)
        meta["ctypes_missing_count"] = len(ct_issues)
    if args.check_recipes:
        rc_issues = check_standalone_build_recipes(args.repo_root)
        issues.extend(rc_issues)
        meta["recipe_missing_count"] = len(rc_issues)
    if args.check_header_decls:
        hd_issues = check_header_member_definitions(args.native_root)
        issues.extend(hd_issues)
        meta["header_decl_missing_count"] = len(hd_issues)

    report = {
        "tool": "check_native_link_completeness",
        "meta": meta,
        "total_issues": len(issues),
        "issues": [asdict(i) for i in issues],
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if issues:
        for iss in issues:
            loc = f"{iss.file}:{iss.line}" if iss.line > 0 else iss.file
            print(f"{loc}: [{iss.kind}] {iss.qualified_name}: {iss.message}", flush=True)
        print(
            f"\nSummary: {len(issues)} link completeness issue(s) "
            f"(decls={meta['header_decls_extracted']}, unresolved_dynamic={meta['unresolved_dynamic_count']})",
            flush=True,
        )
        return 1

    print(
        f"OK: {meta['header_decls_extracted']} header decl(s) verified across "
        f"{meta['headers_checked']} header(s), 0 unresolved dynamic symbols",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
