#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KNighter/ProveNFix Clang-AST Invariant Checker for oMLX C++20 / ObjC++20 Metal 4.1 code.

Uses Homebrew LLVM clang++ (`-fsyntax-only -Xclang -ast-dump=json`) to enforce
six structural bug-class invariants on real Clang ASTs:

  AST-1: Positional integer-to-bool implicit conversion at call sites
         (IntegralToBoolean ImplicitCastExpr on non-bool CallExpr argument).
  AST-2: Set 24 (kScratchSetId) single-owner canonical builder (ProveNFix) —
         flags scattered register_slab_buffers(kScratchSetId, ...) calls outside
         build_set24_scratch_buffers or manual buffer lists omitting known
         ForwardScratchArena id<MTLBuffer> fields.
  AST-3: close() / destructor resource & callback cleanup completeness (ProveNFix) —
         checks IntegratedForwardEngine::Impl, ResidencyArena::Impl, and
         StatePoolManager::Impl owning fields (id<MTLBuffer>, id<MTLHeap>,
         std::unique_ptr, std::function / callbacks) and set_*_callback setters.
  AST-4: Capacity-vs-memcpy element-type byte-width consistency — flags memcpy /
         memmove size expressions using a different element width than the
         capacity check or allocation on the same buffer in the same function/TU.
  AST-5: Hardcoded kMaxBatch / kCompRowBytes / kIdxRowBytes inside dynamic-batch
         (max_slots / max_batch) or multi-codec (kv_codec_mode / idx_codec_mode)
         functions.
  AST-6: Exhaustive enum switch / no silent concrete fallback on MoeScaleMode,
         KvCodecMode, RopeMode, and DenseOpKind enums.
  AST-7: Silent 64->32 positional narrowing at encode_*_mtl4 call sites
         (S-0365 #1/#2 — catches GPU address slot shifts).
  AST-8: PSO initialization, unallocated ForwardScratchArena buffers, dead
         encode_*_mtl4 encoders, and vacuous `if (b == nil)` loops over
         non-nil-filtered containers (S-0166 #1/#2, S-0002 #3, S-0003 #7,
         S-0004 #2, S-0008 #5).
  AST-9: Raw `.moe_scale_mode` access outside v41_resolve_layer_moe_scale_mode_*
         and `[[maybe_unused]]` on PSO variables (S-0166 #2/#5).
  AST-10: `active_slots[...]` inside `is_prefill` branch without null guard
          (S-0019#2) and `>= kMaxBatch` checks adjacent to `p2_pool.*_data()`
          instead of `abi().max_batch` (S-0012#1).
  AST-11: `(void)<feature_flag>;` dead-variable suppression of feature/opt flags
          (S-0015#4, S-0016#5 — detects merge-dropped pillars).
  AST-12: `alloc_shared_untracked` buffer whose `.gpuAddress` is used without
          matching residency registration in the same function (S-0012#4).
  AST-13: `emit_idx_k_pack_68()` under `overlap_tx_verify_p5_comp` missing
          `emit_idx_k_write()` before `pso_verify_merge_staged_idx` (S-0019#1,
          W4-01), and unchecked `memcpy` from snapshot/blob vectors without
          `.size()` vs `comp_row_bytes`/`idx_row_bytes`/`kWinRowBytes` (S-0236#4).
  AST-14: Compute -> Blit barrier kind (`copy_buffer_chunked_mtl4` /
          `copyFromBuffer:` / `fillBuffer:` preceded only by
          `emit_device_barrier` instead of `emit_blit_dispatch_barrier`, W4-10).
  AST-15: Non-returning fall-through duplicate compute dispatch after an
          `if`/`else` block dispatching the same encoder/PSO (W4-15).
  AST-16: Verify commit Engram token-map wiring (`V41VerifyCommitArgs` must
          populate `token_map_ptr`, `token_map_len`, and `comp_pad_id`;
          `V41VerifyStageSlotHeader` populating `token_ids` must also set
          `image_mask_u64`, S-0252#3).
  AST-17: Dense GEMV dispatch geometry & B-cap check (S-0109#1/#2 — flags
          `p_gemv_n32_8sg_b1` using `(N + 31u) / 32u` with `tg_threads = 256u`,
          and `p_gemv_n4_4sg_bn` / `p_gemv_wqb_rope_bn` dispatched for `B > 3`
          or without an explicit `B <= 3` guard).
  AST-18: Unchecked `commit_and_signal_q4(...)` return value (S-0192#1 —
          must check `== 0ULL` / `!= 0ULL` before storing or waiting on the
          returned signal value, which is `0ULL` when closing/not ready).
  AST-19: `MTL4ArgumentTableDescriptor.maxBufferBindCount` vs
          `kV41MaxBufferBindCount` (31) and max reachable `atIndex:N` (S-0125#1).
  AST-20: `safe_addr()` / `dummy_buf` writable-output buffer bound at
          `atIndex:N` without an unconditional non-null guard at top level of
          function outside `if (needs_kernel1b == 0u)` (S-0125#3).
  AST-21: UP3-P9 Engram scale-invariant check (`es < 116u || es > 123u`) must
          appear in BOTH `upload_from_host_chunked` AND
          `upload_streaming_slab_from_disk` (count >= 2, S-0085#2).
  AST-22: `layer_uses_e2m3` initializer must exclude
          `DenseOpKind::kGenericDense` (S-0033#2).
  ODR-1:  Dual-language C++20 vs ObjC++ struct layout/ODR check (D-0027#2 —
          flags `#ifdef __OBJC__` inside non-ObjC structs/classes and compiles
          paired C++20 vs ObjC++ layout probes verifying identical `sizeof`,
          `alignof`, and `std::is_trivially_destructible_v`).
  AST-23: Dead / unreferenced `*Config` struct fields (D-0027#3 — catches
          fields like `StatePoolConfig::max_batch` ignored by implementation).
  AST-24: Broken double-`find_last_of('/')` parent-directory stripping in
          shader/header path resolution (D-0001#1).
  AST-25: Uninitialized `id<MTLComputePipelineState> pso_*` members in
          dispatcher `.h`/`.mm` pairs AND missing `.metal` kernel cross-check
          against `shaders/*.metal` (D-0023#1/#2/#3/#7).
  AST-26: Discarded `(void)<param>;` parameters inside public `encode_*`
          methods (D-0023#1/#5/#7).
  AST-27: External residency set reserve/release pairing
          (`reserve_external_set_slot` without matching
          `release_external_set_slot` teardown path for that owner, D-0021#1).
  AST-28: Bidirectional orphan `.metal` kernel detector (every
          `kernel void <name>` / `[[host_name("<name>")]]` in
          `shaders/*.metal` must be referenced by at least one non-probe
          `.mm`/`.cpp`/`.h` file, D-0021#2).
  AST-29: Non-immortal function-local value statics in `*quarantine*`
          functions (must heap-allocate `new T()` so `__cxa_atexit` cannot
          destroy GPU-referenced state during exit, D-0060#3).
  AST-30: Sub-namespace redefinition of canonical `include/v41_metal41_abi.h`
          structs in any other header/TU (must use `using ::<Name>;`, D-0050#2).
  AST-31: `ced_exact` propagation check inside `ced_exact`-branched blocks
          (flags `encode_gate_*` / `encode_mhc_*` / `encode_*` calls dropping
          `ced_exact` when sibling branches pass it, D-0056#2).
  BUILD-1: `-Werror=shorten-64-to-32` enforcement in `runtime/build_ext.py`
           and `encode_*` signatures with `>= 6` positional `uint64_t` args
           followed by a defaulted `uint32_t` that is `(void)`-discarded
           (D-0056#1).
  AST-32: `V41VerifyCommitArgs` population paired with
          `encode_commit_verify_accepted` missing `.token_map_ptr` (W7-02).
  AST-33: Discarded `bool encode_*(` return value (silently swallows dispatch
          failure and leaves stale scratch, W7-03).
  AST-34: Direct `.grow_lazy_kv_slab(` outside `state_pool.mm` (must use
          atomic `grow_lazy_kv_slab_with_external_residency`, W7-06).
  AST-35: Missing Rule-of-Five destructor / deleted copy on structs owning
          `int *_fd` (D-0003#2).
  AST-36: 32-bit unsigned `~(...u)` alignment mask applied to 64-bit
          `size_t`/`uint64_t` (D-0003#3).
  AST-37: Unchecked `base_cpu() + offset` / `cpu_staging_cpu() + offset`
          null-pointer-arithmetic UB (D-0095#3).
  AST-38: Plain non-atomic `bool ready` member in a native `Impl` struct
          written inside `::close()` and read inside `::is_ready()` without
          locking (D-0087#1).
  AST-39: Unprotected ANE `compileWithQoS:`/`loadWithQoS:`/`unloadWithQoS:` or
          `remove_ane_staging_directory(` without `aned_compile_mutex()` guard
          in `ane_hybrid.mm` (D-0109#1).
  AST-40: `B > kMaxBatch` / `batch_size > kMaxBatch` in
          `decode_attn_dispatch.mm` functions indexing `pool` without checking
          `max_slots` (D-0098#3 / W8-19).
  AST-41: `V41*Args` `.max_batch = kMaxBatch` instead of runtime `ms_rt` /
          `pool->max_slots()` (W8-16).
  AST-42: `(void)use_*;` dead-variable silencers in
          `v41_integrated_model_exec.mm` (W8-27).
  AST-43: MRC `@[ <ident> ]` ObjC array literal without a preceding null check
          on `<ident>` in `ane_hybrid.mm` (D-0109#2).
  AST-44: `ForwardScratch` / `ForwardScratchArena` field liveness (W10-01 —
          every `id<MTLBuffer>` field accessed in `exec.mm` /
          `v41_integrated_forward.mm` must have both a live allocation in
          `ensure_forward_scratch_impl` AND an entry in `step_dispatcher.mm`).
  AST-45: External residency set leak (W10-13 — `reserve_external_set_slot`
          without a matching `release_external_set_slot` or `ExternalSetLease`
          RAII wrapper in the same function/class lifecycle).
  AST-46: Residency set count bound (W10-18 — `addResidencySets:` attaching
          sets without a `kMaxResidencySets` bound check).
  AST-47: Unchecked `.front()` / `.back()` / `[...size() - 1]` on vectors in
          `benchmark_*` functions without an `iters == 0` or `.empty()` guard
          (W10-19).
  AST-48: Chunk/cap silencer `(void)<param>;` on `chunk`/`cap`/`max_b`/`b_pad`
          parameters in dispatchers (W10-03).
  AST-49: Per-binding nanobind `gil_scoped_release` check (D-0148 — flags
          `m.def`/`.def` bindings across `bindings.cpp` / `*_nb.cpp` /
          `v41_metal41_ext.mm` whose C++ callee invokes blocking host sync
          without `nb::call_guard<nb::gil_scoped_release>()` or
          `nb::gil_scoped_release`).
  AST-50: Dead `ForwardStepRequest` field check (D-0150#2 — every field
          assigned onto `ForwardStepRequest` in `v41_metal41_ext.mm` must have
          at least 1 live read in `v41_integrated_model_exec.mm`).
  AST-51: Bare `[<q> commit:<cbs> count:...]` without `options:`
          (`MTL4CommitOptions`) feedback error check (W11-11).
  AST-52: Single-queue ownership of `impl_->shared_event` (W11-15 — flags
          `[<q> signalEvent:impl_->shared_event ...]` where `<q>` is not
          `impl_->queue4`).
  AST-53: Direct `std::thread::hardware_concurrency()` outside
          `v41_pack_threads.h` (W11-18).
  AST-54: Dead `encode_*_mtl4` encoder wrapper check (W11-04 — functions
          defined in `omlx/native/deepseek_v41_metal41/` with 0 callers in
          `runtime/` / `tests/` / sibling native TUs).
  AST-55: `TB3-ENGRAM-PREDICATE-DRIFT` (`W12-02`, `W12-03`, `D-0009 #1..3` —
          flags `use_in_cb_ram_ecf4` branches without `use_in_cb_tb3_engram`
          in `v41_integrated_model_exec.mm`, allowlisting genuinely ECF4-only
          sites such as `q_eng_overlap`, `kDeferredL14Only`, and mode defs).
  AST-56: `RUNTIME-MAX-SLOTS-VS-KMAXBATCH` (`D-0009 #4`, `W12-13` — flags
          `slot_id >= kMaxBatch`, `kv_slot_id >= kMaxBatch`, or `B > kMaxBatch`
          near `p2_pool.{engram_hist_data,slot_pos_data,slot_flags_data,win_ring_*}()`
          or `sp_pos[...]` without runtime `max_slots()` / `abi().max_batch`).
  AST-57: `NON-TRANSACTIONAL-KV-GROW` (`W12-06` — flags direct
          `grow_lazy_kv_slab(` calls inside `v41_integrated_model_exec.mm` or
          `v41_integrated_forward.mm`, requiring
          `grow_lazy_kv_slab_with_external_residency`).
  AST-58: `DEAD-VOID-PILLAR-DISCARD` (`W12-01`, `W12-05` — flags `(void)dv_want;`
          and zero-caller `build_layer_dualview_slab` /
          `encode_p7_engram_gather_designb_mtl4`).
  AST-59: `PENDING-ZERO-COMMIT-LEAK` (`W12-04` — flags `commit_and_signal_q4`,
          `rollback_guard.committed = true`, or `gpu_submitted = true` in
          `forward_step_inner` after `take_pending_zero_pages_batch` lacking
          `mark_zero_batch_in_flight`).
  AST-60: `PSO-COUNT-DRIFT-AND-RESOLVE-MODE` (`W11-10`, `W11-19` — flags
          `compile_pso(...)` sites missing `++count` in
          `indexer_w0p1v2_dispatch.mm` and `resolve_mode_single` aliasing
          distinct modes onto the same PSO index in `moe_dispatch.mm`).
  AST-61: `INLINE-METAL-TG-SRAM-BOUNDS` (`D-0112 #3` — scans inline Metal
          kernel strings in `omlx/patches/deepseek_v41/` for `threadgroup`
          allocations exceeding `32768 B` hard limit or `16384 B` occupancy
          limit).
  AST-62: `ORPHAN-NATIVE-HELPER-HEADER` (`D-0048 #2` — flags `.hpp`/`.h`
          helpers under `omlx/native/deepseek_v41_metal41/` with zero `#include`
          references in production `.mm`/`.cpp` TUs under `omlx/native/`).
  AST-63: `DEAD-STATEPOOL-RECOVERY-METHOD` (`D-0048 #5` — flags public
          `reset_*` / `recover_*` methods on `StatePoolManager` with zero
          callers in `omlx/native/deepseek_v41_metal41/runtime/`).
  AST-64: `FREE-KV-PAGES-FSM-INCOMPLETE` (`D-0048 #1` — verifies
          `StatePoolManager::free_kv_pages_count()` sums all 4 free/pending
          pools: `kv_free_list`, `dirty_free_list`, `pending_zero_pages`,
          `zero_in_flight_pages_count`).
  AST-65: `NARROWING-LRINTF-OVERFLOW` (`D-0133 #3` — flags `int(std::lrintf(`,
          `(int)std::lrintf(`, or `static_cast<int>(std::lrintf(` in
          `omlx/native/`, where ARM64 `int(LONG_MAX) == -1` silently collapses
          positive overflows to `0` under clamp).
  AST-66: `UNCHECKED-DSPARK-ENCODE-RETURN` (`D-0133 #4` — flags discarded
          `bool` return values on `encode_draft_head_*(` calls in `runtime/`).
  AST-67: `MXFP8-EXACT-PACK-NAN-GUARD` (`D-0133 #2` — verifies
          `pack_bf16_woa_to_2d_mxfp8_exact` and
          `try_pack_bf16_woa_to_2d_mxfp8_exact` guard `std::isnan(` without
          emitting `0x7F` and check `(code & 0x7Fu) == 0x7Fu`).
  AST-68: `MLX-CONTIGUITY-BEFORE-EVAL-AND-0D-STRIDE` (`D-0121 #1/#2` — scans
          all C++/ObjC++ files under `omlx/` for (a) `row_contiguous(v)` /
          `v.flags().row_contiguous` / `v.strides(` called before `v.eval()`
          outside `eval_gpu`/`eval_cpu`, and (b) `row_contiguous(v)` or
          `v.strides(-1)` lacking a preceding `v.ndim()` > 0 guard).
  AST-69: `DIRECT-NODE-Q-BYPASS-LAZY-GPU-Q` (`D-0079 #2` — flags direct
          `.node_q` reads in `omlx/patches/mlx_lm_mtp/` outside `pctree.py`
          that bypass `ensure_plan_node_q(...)`).

Exit status:
  0 — clean (zero findings matching selected rules)
  1 — one or more findings detected (fail-closed)
  2 — CLI / tool configuration error
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
from typing import Any, Iterable

HOMEBREW_CLANGPP = Path("/opt/homebrew/opt/llvm/bin/clang++")
DEFAULT_SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

ALL_RULES = (
    "AST-1", "AST-2", "AST-3", "AST-4", "AST-5", "AST-6",
    "AST-7", "AST-8", "AST-9", "AST-10", "AST-11", "AST-12", "AST-13",
    "AST-14", "AST-15", "AST-16", "AST-17", "AST-18",
    "AST-19", "AST-20", "AST-21", "AST-22",
    "ODR-1", "AST-23", "AST-24", "AST-25", "AST-26", "AST-27", "AST-28",
    "AST-29", "AST-30", "AST-31", "BUILD-1",
    "AST-32", "AST-33", "AST-34", "AST-35", "AST-36",
    "AST-37", "AST-38",
    "AST-39", "AST-40", "AST-41", "AST-42", "AST-43",
    "AST-44", "AST-45", "AST-46", "AST-47", "AST-48", "AST-49",
    "AST-50", "AST-51", "AST-52", "AST-53", "AST-54",
    "AST-55", "AST-56", "AST-57", "AST-58", "AST-59", "AST-60", "AST-61",
    "AST-62", "AST-63", "AST-64",
    "AST-65", "AST-66", "AST-67",
    "AST-68", "AST-69",
)

FEATURE_FLAG_VOID_RE = re.compile(
    r"^(?:use_|enable_|want_|opt_in_|dv_|allow_|force_|has_).*|.*(?:_want|_overlap|_enabled|_opt_in|_fused)$"
)

INT64_TYPE_RE = re.compile(
    r"^(?:const\s+)?(?:volatile\s+)?(?:u?int64_t|size_t|ssize_t|uintptr_t|intptr_t|NSUInteger|NSInteger|(?:unsigned\s+|signed\s+)?long(?:\s+long)?)$"
)
INT32_OR_SMALLER_TYPE_RE = re.compile(
    r"^(?:const\s+)?(?:volatile\s+)?(?:u?int(?:8|16|32)_t|(?:unsigned\s+|signed\s+)?(?:char|short|int)|unsigned)$"
)
ENCODER_SUBDIRS = ("codecs", "moe", "dense", "mhc", "indexer", "csa2", "dspark")
MOE_SCALE_RESOLVER_FUNCS = {
    "v41_resolve_layer_moe_scale_mode_w13",
    "v41_resolve_layer_moe_scale_mode_w2",
}
DEAD_ENCODER_ALLOWLIST: set[str] = set()

AST3_TARGET_CLASSES = (
    "IntegratedForwardEngine",
    "ResidencyArena",
    "StatePoolManager",
)

AST6_TARGET_ENUM_SUFFIXES = (
    "MoeScaleMode",
    "KvCodecMode",
    "RopeMode",
    "DenseOpKind",
)

CANONICAL_SET24_BUILDERS = {
    "build_set24_scratch_buffers",
}

OWNING_OBJC_TYPES = (
    "id<MTLBuffer>",
    "id<MTLHeap>",
    "id<MTLResidencySet>",
    "id<MTLLibrary>",
    "id<MTLComputePipelineState>",
)

KNOWN_TYPE_WIDTHS: dict[str, int] = {
    "float": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "int": 4,
    "unsigned int": 4,
    "unsigned": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "long long": 8,
    "unsigned long long": 8,
    "uint16_t": 2,
    "int16_t": 2,
    "short": 2,
    "unsigned short": 2,
    "half": 2,
    "_Float16": 2,
    "__fp16": 2,
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "unsigned char": 1,
    "signed char": 1,
    "bool": 1,
}

# Wrapper AST nodes that do not alter value identity when inspecting call args or exprs.
TRANSPARENT_WRAPPERS = {
    "ExprWithCleanups",
    "MaterializeTemporaryExpr",
    "CXXBindTemporaryExpr",
    "ParenExpr",
    "ConstantExpr",
    "FullExpr",
    "SubstNonTypeTemplateParmExpr",
}

NON_BOOL_INT_TYPE_RE = re.compile(
    r"^(?:const\s+)?(?:volatile\s+)?(?:"
    r"signed\s+|unsigned\s+|"
    r"u?int(?:8|16|32|64)_t|"
    r"size_t|ssize_t|ptrdiff_t|intptr_t|uintptr_t|"
    r"NSUInteger|NSInteger|"
    r"(?:signed\s+|unsigned\s+)?(?:char|short|int|long(?:\s+long)?)"
    r")$"
)

FAIL_CLOSED_ENUMERATOR_RE = re.compile(
    r"(?:^|::|_)(?:Unknown|Invalid|None|Count|Max|Num|Sentinel|Error|Unset|Unsupported)(?:$|_)",
    re.IGNORECASE,
)

EXCLUDED_DIRS = {"build", "__pycache__", ".git"}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    file: str
    line: int
    col: int
    symbol: str
    message: str
    snippet: str = ""


@dataclass
class ParseDiagnostic:
    file: str
    ok: bool
    returncode: int
    stderr_excerpt: str = ""


def resolve_clangpp(override: str | None = None) -> str:
    if override:
        if not Path(override).is_file() and not shutil.which(override):
            raise FileNotFoundError(f"clang++ override not found: {override}")
        return override
    if HOMEBREW_CLANGPP.is_file():
        return str(HOMEBREW_CLANGPP)
    found = shutil.which("clang++")
    if found:
        return found
    raise FileNotFoundError("Could not find clang++ (checked Homebrew LLVM 23 and PATH).")


def resolve_sdk_path() -> Path | None:
    if DEFAULT_SDK_PATH.is_dir():
        return DEFAULT_SDK_PATH
    try:
        proc = subprocess.run(
            ["xcrun", "--show-sdk-path"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            p = Path(proc.stdout.strip())
            if p.is_dir():
                return p
    except (OSError, subprocess.SubprocessError):
        pass
    return None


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


def build_compile_flags(
    file_path: Path,
    native_root: Path | None = None,
    sdk_path: Path | None = None,
    extra_flags: Iterable[str] = (),
) -> list[str]:
    flags: list[str] = ["-std=c++20", "-fsyntax-only", "-Xclang", "-ast-dump=json", "-Wno-everything"]
    suffix = file_path.suffix.lower()
    if suffix == ".mm":
        flags.extend(["-x", "objective-c++", "-fobjc-arc", "-fobjc-arc-exceptions"])
    elif suffix in (".cpp", ".cc", ".cxx"):
        flags.extend(["-x", "c++"])
    elif suffix in (".h", ".hpp"):
        # Parse headers as ObjC++ if they mention Metal/Foundation/id<MTL...>
        try:
            head_text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            head_text = ""
        if any(tok in head_text for tok in ("id<MTL", "@import", "#import", "NSString", "NSObject", "Metal/Metal.h")):
            flags.extend(["-x", "objective-c++", "-fobjc-arc"])
        else:
            flags.extend(["-x", "c++"])

    if sdk_path is not None:
        flags.extend(["-isysroot", str(sdk_path)])

    if native_root is not None and native_root.is_dir():
        flags.append(f"-I{native_root / 'include'}")
        flags.append(f"-I{native_root / 'runtime'}")
        flags.append(f"-I{native_root}")
        flags.append(f"-I{file_path.parent}")

    flags.extend(_detect_nanobind_includes())
    flags.extend(extra_flags)
    return flags


def _loc_info(node: dict[str, Any], inherited_file: str) -> tuple[str, int, int]:
    loc = node.get("loc") or {}
    # Prefer expansionLoc when present so macro calls attribute to call site
    exp = loc.get("expansionLoc")
    if isinstance(exp, dict):
        f = exp.get("file") or inherited_file
        ln = int(exp.get("line") or 0)
        col = int(exp.get("col") or 0)
        if ln > 0:
            return (f, ln, col)
    f = loc.get("file") or inherited_file
    ln = int(loc.get("line") or 0)
    col = int(loc.get("col") or 0)
    if ln == 0:
        sp = loc.get("spellingLoc")
        if isinstance(sp, dict):
            f = sp.get("file") or f
            ln = int(sp.get("line") or 0)
            col = int(sp.get("col") or 0)
    if ln == 0:
        rb = (node.get("range") or {}).get("begin") or {}
        if isinstance(rb, dict):
            rexp = rb.get("expansionLoc")
            if isinstance(rexp, dict):
                f = rexp.get("file") or f
                ln = int(rexp.get("line") or 0)
                col = int(rexp.get("col") or 0)
            else:
                f = rb.get("file") or f
                ln = int(rb.get("line") or 0)
                col = int(rb.get("col") or 0)
    return (f, ln, col)


def _node_line_snippet(file_cache: dict[str, list[str]], path: str, line: int) -> str:
    if not path or line <= 0:
        return ""
    if path not in file_cache:
        try:
            file_cache[path] = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            file_cache[path] = []
    lines = file_cache[path]
    if 1 <= line <= len(lines):
        return lines[line - 1].strip()[:200]
    return ""


def _unwrap_expr(node: dict[str, Any]) -> dict[str, Any]:
    cur = node
    while isinstance(cur, dict) and cur.get("kind") in TRANSPARENT_WRAPPERS:
        inner = cur.get("inner") or []
        if len(inner) == 1 and isinstance(inner[0], dict):
            cur = inner[0]
        else:
            break
    return cur


def _unwrap_all_casts(node: dict[str, Any]) -> dict[str, Any]:
    cur = node
    while isinstance(cur, dict) and (
        cur.get("kind") in TRANSPARENT_WRAPPERS
        or cur.get("kind") in ("ImplicitCastExpr", "CStyleCastExpr", "CXXStaticCastExpr", "CXXFunctionalCastExpr")
    ):
        inner = cur.get("inner") or []
        if inner and isinstance(inner[0], dict):
            cur = inner[0]
        else:
            break
    return cur


def _qual_type(node: dict[str, Any]) -> str:
    t = node.get("type")
    if isinstance(t, dict):
        return str(t.get("desugaredQualType") or t.get("qualType") or "")
    return ""


def _raw_qual_type(node: dict[str, Any]) -> str:
    t = node.get("type")
    if isinstance(t, dict):
        return str(t.get("qualType") or "")
    return ""


def _norm_path(p: str) -> str:
    if not p:
        return ""
    try:
        return str(Path(p).resolve())
    except OSError:
        return p


def _iter_ast(
    node: dict[str, Any],
    inherited_file: str = "",
    parent_chain: tuple[dict[str, Any], ...] = (),
    file_state: list[str] | None = None,
    line_state: list[int] | None = None,
):
    if file_state is None:
        file_state = [inherited_file]
    if line_state is None:
        line_state = [0]
    f, ln, col = _loc_info(node, file_state[0])
    if f:
        file_state[0] = f
    if ln > 0:
        line_state[0] = ln
    else:
        ln = line_state[0]
    yield node, file_state[0], ln, col, parent_chain
    inner = node.get("inner")
    if isinstance(inner, list) and inner:
        new_chain = parent_chain + (node,)
        for child in inner:
            if isinstance(child, dict):
                yield from _iter_ast(child, file_state[0], new_chain, file_state, line_state)


def _iter_ast_in_file_set(
    node: dict[str, Any],
    target_files: set[str],
    inherited_file: str = "",
    parent_chain: tuple[dict[str, Any], ...] = (),
    file_state: list[str] | None = None,
    line_state: list[int] | None = None,
):
    """Iterate AST nodes with Clang pre-order sibling/child file and line inheritance."""
    if file_state is None:
        file_state = [inherited_file]
    if line_state is None:
        line_state = [0]
    f, ln, col = _loc_info(node, file_state[0])
    if f:
        file_state[0] = f
    if ln > 0:
        line_state[0] = ln
    else:
        ln = line_state[0]
    cur_file = file_state[0]
    nf = _norm_path(cur_file) if cur_file else ""
    if nf in target_files:
        yield node, cur_file, ln, col, parent_chain
    inner = node.get("inner")
    if isinstance(inner, list) and inner:
        new_chain = parent_chain + (node,)
        for child in inner:
            if isinstance(child, dict):
                yield from _iter_ast_in_file_set(child, target_files, cur_file, new_chain, file_state, line_state)


def _collect_decl_names(node: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for n, _, _, _, _ in _iter_ast(node):
        if n.get("kind") == "DeclRefExpr":
            ref = n.get("referencedDecl") or {}
            nm = ref.get("name")
            if nm:
                names.add(str(nm))
        elif n.get("kind") == "MemberExpr":
            nm = n.get("name")
            if nm:
                names.add(str(nm))
    return names


def _extract_buffer_key(node: dict[str, Any]) -> str:
    """Normalize a buffer expression like sc.dspark_base_logits.contents -> sc.dspark_base_logits."""
    cur = _unwrap_all_casts(node)
    parts: list[str] = []
    while isinstance(cur, dict):
        k = cur.get("kind")
        if k == "MemberExpr":
            nm = str(cur.get("name") or "")
            if nm and nm not in ("contents", "data", "get", "gpuAddress", "length", "size"):
                parts.append(nm)
            inner = cur.get("inner") or []
            cur = _unwrap_all_casts(inner[0]) if inner else {}
        elif k == "ObjCPropertyRefExpr":
            nm = str(cur.get("name") or "")
            if nm and nm not in ("contents", "length"):
                parts.append(nm)
            inner = cur.get("inner") or []
            cur = _unwrap_all_casts(inner[0]) if inner else {}
        elif k == "OpaqueValueExpr":
            src = cur.get("sourceExpr")
            cur = _unwrap_all_casts(src) if isinstance(src, dict) else {}
        elif k == "DeclRefExpr":
            ref = cur.get("referencedDecl") or {}
            nm = str(ref.get("name") or "")
            if nm:
                parts.append(nm)
            break
        elif k == "CXXThisExpr":
            parts.append("this")
            break
        elif k == "PseudoObjectExpr":
            # ObjC property access (e.g., sc.dspark_base_logits.contents or .length)
            inner = cur.get("inner") or []
            if inner:
                cur = _unwrap_all_casts(inner[0])
            else:
                break
        elif k == "ObjCMessageExpr":
            sel = str(cur.get("selector") or "")
            if sel in ("contents", "length", "bytes", "mutableBytes"):
                inner = cur.get("inner") or []
                if inner:
                    cur = _unwrap_all_casts(inner[0])
                    continue
            break
        elif k == "BinaryOperator" and cur.get("opcode") == "+":
            inner = cur.get("inner") or []
            if inner:
                cur = _unwrap_all_casts(inner[0])
                continue
            break
        else:
            break
    if not parts:
        return ""
    parts.reverse()
    return ".".join(parts)


def _extract_buffer_leaf_name(buf_key: str) -> str:
    return buf_key.rsplit(".", 1)[-1] if buf_key else ""


def _width_from_type_str(ts: str) -> int | None:
    cleaned = ts.strip()
    cleaned = re.sub(r"\b(?:const|volatile|struct|class)\b", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in KNOWN_TYPE_WIDTHS:
        return KNOWN_TYPE_WIDTHS[cleaned]
    for k, v in KNOWN_TYPE_WIDTHS.items():
        if cleaned == k:
            return v
    return None


def _extract_element_widths_from_expr(node: dict[str, Any]) -> set[int]:
    """Extract implied element byte widths from sizeof(...) or trailing * 2u / * 4u multipliers."""
    widths: set[int] = set()
    for n, _, _, _, parents in _iter_ast(node):
        kind = n.get("kind")
        if kind == "UnaryExprOrTypeTraitExpr" and n.get("name") == "sizeof":
            arg_type = n.get("argType") or {}
            qts = [
                str(arg_type.get("qualType") or ""),
                str(arg_type.get("desugaredQualType") or ""),
            ]
            # sizeof(expr)
            if not any(qts):
                inner = n.get("inner") or []
                if inner:
                    qts.append(_raw_qual_type(inner[0]))
                    qts.append(_qual_type(inner[0]))
            for qt in qts:
                w = _width_from_type_str(qt)
                if w is not None:
                    widths.add(w)
                    break
        elif kind == "BinaryOperator" and n.get("opcode") == "*":
            # Look for explicit byte-width literal factor 2 or 4 or 8 at the outermost element scaling position
            # (avoid conflating e.g. `dim * 4` inside `sizeof(float)` — only trigger if no sizeof in subtree).
            pass
    if not widths:
        # Fallback: inspect direct multiplicative IntegerLiteral factors strictly equal to 2 or 4 or 8
        # when multiplied by a size expression containing count/vocab/rows/B/M/V/K_max/len/n
        def _has_elem_factor(expr: dict[str, Any]) -> int | None:
            e = _unwrap_all_casts(expr)
            if e.get("kind") == "BinaryOperator" and e.get("opcode") == "*":
                inner = e.get("inner") or []
                if len(inner) == 2:
                    rhs = _unwrap_all_casts(inner[1])
                    if rhs.get("kind") == "IntegerLiteral":
                        val_s = str(rhs.get("value") or "")
                        if val_s in ("2", "4"):
                            return int(val_s)
                    lhs_w = _has_elem_factor(inner[0])
                    if lhs_w is not None:
                        return lhs_w
                    rhs_w = _has_elem_factor(inner[1])
                    if rhs_w is not None:
                        return rhs_w
            return None

        w = _has_elem_factor(node)
        if w is not None:
            widths.add(w)
    return widths


def _extract_callee_name_and_id(call_node: dict[str, Any]) -> tuple[str, str]:
    inner = call_node.get("inner") or []
    if not inner:
        return ("", "")
    callee = _unwrap_all_casts(inner[0])
    k = callee.get("kind")
    if k == "DeclRefExpr":
        ref = callee.get("referencedDecl") or {}
        return (str(ref.get("name") or ""), str(ref.get("id") or ""))
    if k == "MemberExpr":
        return (str(callee.get("name") or ""), str(callee.get("referencedMemberDecl") or ""))
    if k == "CXXConstructExpr":
        return (str(call_node.get("type", {}).get("qualType") or ""), "")
    return ("", "")


def _is_bool_type_str(ts: str) -> bool:
    c = ts.strip()
    c = re.sub(r"\b(?:const|volatile)\b", "", c).strip()
    return c in ("bool", "_Bool", "BOOL")


def _is_non_bool_int_type_str(raw_ts: str, desugared_ts: str) -> bool:
    if _is_bool_type_str(raw_ts) or _is_bool_type_str(desugared_ts):
        return False
    for ts in (raw_ts.strip(), desugared_ts.strip()):
        if NON_BOOL_INT_TYPE_RE.match(ts):
            return True
    return False


def _collect_function_param_names(ast_root: dict[str, Any]) -> dict[str, tuple[str, list[str]]]:
    """Map FunctionDecl/CXXMethodDecl id -> (name, [param_names])."""
    out: dict[str, tuple[str, list[str]]] = {}
    for n, _, _, _, _ in _iter_ast(ast_root):
        k = n.get("kind")
        if k in ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl"):
            fid = str(n.get("id") or "")
            fname = str(n.get("name") or "")
            params: list[str] = []
            for ch in n.get("inner") or []:
                if isinstance(ch, dict) and ch.get("kind") == "ParmVarDecl":
                    params.append(str(ch.get("name") or ""))
            if fid:
                out[fid] = (fname, params)
    return out


def _collect_record_fields(ast_root: dict[str, Any], target_name_fn) -> dict[str, list[dict[str, Any]]]:
    """Collect CXXRecordDecl fields indexed by qualified or simple record name."""
    records: dict[str, list[dict[str, Any]]] = {}

    file_state = [""]

    def walk(node: dict[str, Any], ns_stack: list[str]) -> None:
        f, ln, col = _loc_info(node, file_state[0])
        if f:
            file_state[0] = f
        cur_file = file_state[0]
        k = node.get("kind")
        if k == "NamespaceDecl":
            nm = str(node.get("name") or "")
            nxt = ns_stack + ([nm] if nm else [])
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, nxt)
            return
        if k in ("CXXRecordDecl", "RecordDecl") and node.get("completeDefinition"):
            rname = str(node.get("name") or "")
            qname = "::".join(ns_stack + ([rname] if rname else []))
            if target_name_fn(rname, qname):
                fields: list[dict[str, Any]] = []
                for ch in node.get("inner") or []:
                    if isinstance(ch, dict) and ch.get("kind") == "FieldDecl":
                        cf, cln, ccol = _loc_info(ch, file_state[0])
                        if cf:
                            file_state[0] = cf
                        fields.append({
                            "name": str(ch.get("name") or ""),
                            "qualType": _raw_qual_type(ch),
                            "desugaredQualType": _qual_type(ch),
                            "file": file_state[0],
                            "line": cln or ln,
                            "col": ccol or col,
                        })
                records[qname or rname] = fields
            nxt = ns_stack + ([rname] if rname else [])
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, nxt)
            return
        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                walk(ch, ns_stack)

    walk(ast_root, [])
    return records


def _is_owning_field_type(raw_t: str, desugared_t: str) -> str | None:
    """Return owning category label if field holds a GPU resource, unique_ptr, or callback."""
    combined = f"{raw_t} {desugared_t}"
    for ot in OWNING_OBJC_TYPES:
        if ot in raw_t or ot in desugared_t:
            if "std::vector" in combined or "vector<" in combined:
                return f"vector<{ot}>"
            if "std::array" in combined or "array<" in combined:
                return f"array<{ot}>"
            return ot
    if "unique_ptr<" in combined:
        return "std::unique_ptr"
    if "function<" in combined or "std::function" in combined:
        return "std::function"
    if "Callback" in raw_t and "Callback" in combined:
        # Exclude plain bool/flags/structs with Callback in name unless function-like
        if "bool" not in raw_t.split() and "Result" not in raw_t and "Count" not in raw_t:
            return raw_t.strip()
    return None


def _is_mtl_buffer_field(raw_t: str, desugared_t: str) -> bool:
    if "id<MTLBuffer>" not in raw_t and "id<MTLBuffer>" not in desugared_t:
        return False
    # Skip vector/array container fields; we check individual named buffer slots
    if "vector<" in raw_t or "array<" in raw_t:
        return False
    return True


def _check_ast1(
    ast_root: dict[str, Any],
    target_files: set[str],
    param_map: dict[str, tuple[str, list[str]]],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-1: Positional integer-to-bool implicit conversion in call arguments."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()

    for node, f, ln, col, parents in _iter_ast_in_file_set(ast_root, target_files):
        kind = node.get("kind")
        if kind not in ("CallExpr", "CXXMemberCallExpr", "CXXConstructExpr"):
            continue
        inner = node.get("inner") or []
        if kind == "CXXConstructExpr":
            arg_nodes = inner
            callee_name = _raw_qual_type(node)
            callee_id = ""
            # Skip compiler-generated implicit copy/move/conversion constructors
            if node.get("isImplicit"):
                continue
        else:
            if len(inner) < 2:
                continue
            arg_nodes = inner[1:]
            callee_name, callee_id = _extract_callee_name_and_id(node)

        # Skip STL/compiler implicit operator calls
        if callee_name.startswith("__"):
            continue

        param_names: list[str] = []
        if callee_id and callee_id in param_map:
            _, param_names = param_map[callee_id]

        for idx, arg in enumerate(arg_nodes):
            if not isinstance(arg, dict):
                continue
            unw = _unwrap_expr(arg)
            if unw.get("kind") != "ImplicitCastExpr":
                continue
            if unw.get("castKind") != "IntegralToBoolean":
                continue
            sub_inner = unw.get("inner") or []
            if not sub_inner:
                continue
            src_expr = _unwrap_expr(sub_inner[0])
            while src_expr.get("kind") == "ImplicitCastExpr" and src_expr.get("castKind") in (
                "LValueToRValue",
                "IntegralCast",
            ):
                si = src_expr.get("inner") or []
                if si and isinstance(si[0], dict):
                    src_expr = _unwrap_expr(si[0])
                else:
                    break
            # Exclude genuine bool literals / ObjC BOOL literals (never real int->bool bugs)
            if src_expr.get("kind") in ("CXXBoolLiteralExpr", "ObjCBoolLiteralExpr"):
                continue
            raw_t = _raw_qual_type(src_expr)
            desug_t = _qual_type(src_expr)
            if not _is_non_bool_int_type_str(raw_t, desug_t):
                continue
            # Also ignore implicit IntegralToBoolean inside macros expanding to bool checks like assert()
            af, aln, acol = _loc_info(src_expr, f)
            if aln <= 0:
                aln = ln
            if acol <= 0:
                acol = col
            if _norm_path(af) not in target_files:
                continue
            pname = param_names[idx] if idx < len(param_names) and param_names[idx] else f"arg#{idx}"
            val_hint = ""
            if src_expr.get("kind") == "IntegerLiteral":
                val_hint = f" (literal {src_expr.get('value')})"
            elif src_expr.get("kind") == "DeclRefExpr":
                val_hint = f" ('{(src_expr.get('referencedDecl') or {}).get('name', '')}')"
            key = (_norm_path(af), aln, acol, callee_name)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                Finding(
                    rule="AST-1",
                    severity="error",
                    file=af,
                    line=aln,
                    col=acol,
                    symbol=f"{callee_name}({pname})",
                    message=(
                        f"Implicit integer-to-bool conversion ({raw_t} -> bool){val_hint} "
                        f"at positional argument {idx} ('{pname}') of '{callee_name or '<call>'}'"
                    ),
                    snippet=_node_line_snippet(file_cache, af, aln),
                )
            )
    return findings


def _check_ast2(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-2: Set 24 (kScratchSetId) single-owner canonical builder (ProveNFix)."""
    findings: list[Finding] = []
    # 1. Discover ForwardScratchArena id<MTLBuffer> fields (if visible in this TU).
    fsa_records = _collect_record_fields(ast_root, lambda r, q: r == "ForwardScratchArena")
    fsa_buf_fields: list[str] = []
    for fields in fsa_records.values():
        for fld in fields:
            if _is_mtl_buffer_field(fld["qualType"], fld["desugaredQualType"]):
                fsa_buf_fields.append(fld["name"])

    # 2. Find all register_slab_buffers / register_slab_buffers_under_transition calls referencing Set 24.
    set24_calls: list[dict[str, Any]] = []
    canonical_builder_nodes: list[tuple[dict[str, Any], str, int, int]] = []

    file_state = [""]

    def walk(node: dict[str, Any], cur_func: str, cur_func_node: dict[str, Any] | None) -> None:
        f, ln, col = _loc_info(node, file_state[0])
        if f:
            file_state[0] = f
        cur_file = file_state[0]
        k = node.get("kind")
        nf = _norm_path(cur_file) if cur_file else ""
        if k in ("FunctionDecl", "CXXMethodDecl", "FunctionTemplateDecl"):
            fname = str(node.get("name") or cur_func)
            fnode = node if k in ("FunctionDecl", "CXXMethodDecl") else cur_func_node
            if fname in CANONICAL_SET24_BUILDERS and nf in target_files and k in ("FunctionDecl", "CXXMethodDecl"):
                canonical_builder_nodes.append((node, cur_file, ln, col))
            for ch in node.get("inner") or []:
                if isinstance(ch, dict):
                    walk(ch, fname, fnode)
            return

        if k in ("CXXMemberCallExpr", "CallExpr") and nf in target_files:
            cname, _ = _extract_callee_name_and_id(node)
            if cname in ("register_slab_buffers", "register_slab_buffers_under_transition"):
                args = (node.get("inner") or [])[1:]
                if args:
                    first_arg = args[0]
                    first_names = _collect_decl_names(first_arg)
                    is_set24 = bool(first_names & {"kScratchSetId", "kRuntimeScratchSetId"})
                    if not is_set24:
                        lit = _unwrap_all_casts(first_arg)
                        if lit.get("kind") == "IntegerLiteral" and str(lit.get("value")) == "24":
                            is_set24 = True
                    if is_set24:
                        fn_names = _collect_decl_names(cur_func_node) if cur_func_node else set()
                        uses_canonical = bool(fn_names & CANONICAL_SET24_BUILDERS) or (
                            cur_func in CANONICAL_SET24_BUILDERS
                        )
                        set24_calls.append({
                            "node": node,
                            "func": cur_func,
                            "func_node": cur_func_node,
                            "uses_canonical": uses_canonical,
                            "file": cur_file,
                            "line": ln,
                            "col": col,
                            "arg_names": _collect_decl_names(node),
                        })
        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                walk(ch, cur_func, cur_func_node)

    walk(ast_root, "", None)

    # Flag non-canonical Set 24 registration calls (never routed through build_set24_scratch_buffers).
    non_canonical = [c for c in set24_calls if not c["uses_canonical"]]
    # Even a single call that bypasses build_set24_scratch_buffers when multiple calls exist
    # or when ForwardScratchArena fields are missing from the inline buffer list is a defect.
    for call in non_canonical:
        fn_node = call["func_node"]
        fn_names = _collect_decl_names(fn_node) if fn_node else set()
        missing_fsa = []
        if fsa_buf_fields and "all_buffers" not in fn_names and "extra_scratch" not in fn_names:
            missing_fsa = [fld for fld in fsa_buf_fields if fld not in fn_names]
        # Skip single-call helper only if it forwards extra_scratch/all_buffers cleanly AND no scattered sites.
        if len(set24_calls) >= 2 or missing_fsa or len(non_canonical) >= 1:
            detail = (
                f"Scattered Set 24 registration in '{call['func'] or '<scope>'}' bypasses "
                f"canonical builder build_set24_scratch_buffers()"
            )
            if missing_fsa:
                sample = ", ".join(missing_fsa[:6])
                more = f" (+{len(missing_fsa) - 6} more)" if len(missing_fsa) > 6 else ""
                detail += f" and omits ForwardScratchArena buffer fields: {sample}{more}"
            findings.append(
                Finding(
                    rule="AST-2",
                    severity="error",
                    file=call["file"],
                    line=call["line"],
                    col=call["col"],
                    symbol=call["func"] or "register_slab_buffers(kScratchSetId)",
                    message=detail,
                    snippet=_node_line_snippet(file_cache, call["file"], call["line"]),
                )
            )

    # Also verify canonical builder itself doesn't omit known core Set 24 buffers when body is present.
    for bnode, bf, bln, bcol in canonical_builder_nodes:
        bnames = _collect_decl_names(bnode)
        has_body = any(isinstance(ch, dict) and ch.get("kind") == "CompoundStmt" for ch in (bnode.get("inner") or []))
        if not has_body:
            continue
        # Only check if the builder references at least one canonical Set 24 member (avoid stubs).
        expected_core = ("buf_inline_rope_params", "buf_freed_pages_hdrs", "buf_zero_page_ids", "flowprefill_ckpt")
        if any(e in bnames for e in expected_core):
            missing_core = [e for e in expected_core if e not in bnames]
            if missing_core:
                findings.append(
                    Finding(
                        rule="AST-2",
                        severity="error",
                        file=bf,
                        line=bln,
                        col=bcol,
                        symbol="build_set24_scratch_buffers",
                        message=f"Canonical Set 24 builder omits core buffers: {', '.join(missing_core)}",
                        snippet=_node_line_snippet(file_cache, bf, bln),
                    )
                )
    return findings


def _extract_cleanup_references(body_node: dict[str, Any]) -> set[str]:
    """Return member field names that are explicitly cleared/reset/closed inside a cleanup body."""
    cleaned: set[str] = set()

    def _lhs_field_names(expr: dict[str, Any]) -> set[str]:
        out: set[str] = set()
        e = _unwrap_all_casts(expr)
        k = e.get("kind")
        if k == "MemberExpr":
            nm = str(e.get("name") or "")
            if nm:
                out.add(nm)
        elif k == "ArraySubscriptExpr":
            inner = e.get("inner") or []
            if inner:
                out |= _lhs_field_names(inner[0])
        elif k == "CXXOperatorCallExpr":
            # e.g., arr[i] = nil or vec[i] = nullptr
            args = (e.get("inner") or [])[1:]
            if args:
                out |= _lhs_field_names(args[0])
        elif k == "DeclRefExpr":
            # Loop variable referencing field or local alias (rare; ignore plain locals unless matched below)
            pass
        return out

    def _is_clearing_rhs(expr: dict[str, Any]) -> bool:
        e = _unwrap_all_casts(expr)
        k = e.get("kind")
        if k in ("CXXNullPtrLiteralExpr", "InitListExpr", "CXXConstructExpr"):
            # `{}` / `nullptr` / default-constructed empty `std::function{}` / `std::unique_ptr{}`
            return True
        if k == "GNUNullExpr":
            return True
        if k == "IntegerLiteral" and str(e.get("value")) == "0":
            return True
        if k == "OpaqueValueExpr":
            return True
        if k == "CXXDefaultInitExpr":
            return True
        # Objective-C `nil` lowers to `((void*)0)`
        if k == "IntegerLiteral":
            return False
        # Function/temporary `nullptr`/`nil` cast already unwrapped; check explicit nullptr/nil in type
        if "nullptr_t" in _qual_type(e):
            return True
        if "void *" in _qual_type(e) and k in ("IntegerLiteral", "GNUNullExpr"):
            return True
        return False

    # Also track loop aliases `for (auto& s : impl_->slots)` or `auto& b = impl_->buf`
    alias_to_field: dict[str, str] = {}
    for n, _, _, _, _ in _iter_ast(body_node):
        k = n.get("kind")
        if k == "VarDecl":
            vname = str(n.get("name") or "")
            if vname:
                # Check initializer for direct field reference
                inner = n.get("inner") or []
                if inner:
                    fnames = _lhs_field_names(inner[0])
                    if len(fnames) == 1:
                        alias_to_field[vname] = next(iter(fnames))
        elif k == "CXXForRangeStmt":
            # Pull the range expression field name and bind to loop var
            inner = n.get("inner") or []
            range_fields: set[str] = set()
            loop_var = ""
            for ch in inner:
                if not isinstance(ch, dict):
                    continue
                if ch.get("kind") == "DeclStmt":
                    for d in ch.get("inner") or []:
                        if isinstance(d, dict) and d.get("kind") == "VarDecl" and d.get("name"):
                            loop_var = str(d["name"])
                elif ch.get("kind") in ("MemberExpr", "ImplicitCastExpr", "DeclRefExpr"):
                    range_fields |= _lhs_field_names(ch)
            if loop_var and len(range_fields) == 1:
                alias_to_field[loop_var] = next(iter(range_fields))

    for n, _, _, _, _ in _iter_ast(body_node):
        k = n.get("kind")
        if k == "BinaryOperator" and n.get("opcode") == "=":
            inner = n.get("inner") or []
            if len(inner) == 2 and _is_clearing_rhs(inner[1]):
                for nm in _lhs_field_names(inner[0]):
                    cleaned.add(nm)
        elif k == "CXXOperatorCallExpr":
            # std::function / std::unique_ptr / std::vector / std::array assignment `cb = nullptr;` or `cb = {};`
            inner = n.get("inner") or []
            if len(inner) == 3:
                op_ref = _unwrap_all_casts(inner[0])
                op_name = str((op_ref.get("referencedDecl") or {}).get("name") or "")
                if op_name == "operator=" and _is_clearing_rhs(inner[2]):
                    for nm in _lhs_field_names(inner[1]):
                        cleaned.add(nm)
                    # Also direct `local_alias = nullptr`
                    lhs = _unwrap_all_casts(inner[1])
                    if lhs.get("kind") == "DeclRefExpr":
                        vnm = str((lhs.get("referencedDecl") or {}).get("name") or "")
                        if vnm in alias_to_field:
                            cleaned.add(alias_to_field[vnm])
        elif k == "CXXMemberCallExpr":
            inner = n.get("inner") or []
            if inner:
                mexpr = _unwrap_all_casts(inner[0])
                mname = str(mexpr.get("name") or "")
                if mname in ("reset", "clear", "close", "release", "swap", "teardown"):
                    obj_inner = mexpr.get("inner") or []
                    if obj_inner:
                        for nm in _lhs_field_names(obj_inner[0]):
                            cleaned.add(nm)
                        obj = _unwrap_all_casts(obj_inner[0])
                        if obj.get("kind") == "DeclRefExpr":
                            vnm = str((obj.get("referencedDecl") or {}).get("name") or "")
                            if vnm in alias_to_field:
                                cleaned.add(alias_to_field[vnm])
        elif k == "CallExpr":
            # Helper calls like `teardown_residency_set_full(field)` or `field.clear()` or `release_all(field)`
            cname, _ = _extract_callee_name_and_id(n)
            if any(tok in cname.lower() for tok in ("clear", "reset", "close", "teardown", "destroy", "release", "quarantine", "free", "cleanup")):
                for arg in (n.get("inner") or [])[1:]:
                    for nm in _lhs_field_names(arg):
                        cleaned.add(nm)
        elif k == "UnaryOperator" and n.get("opcode") == "delete":
            inner = n.get("inner") or []
            if inner:
                for nm in _lhs_field_names(inner[0]):
                    cleaned.add(nm)

    # Also treat `std::swap(field, empty)` or `field = nullptr` via `ObjC` `nil` inside `CStyleCastExpr` -> `IntegerLiteral(0)`
    return cleaned


def _check_ast3(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-3: close() / destructor resource & callback cleanup completeness (ProveNFix)."""
    findings: list[Finding] = []

    def is_target_impl(rname: str, qname: str) -> bool:
        if rname != "Impl":
            return False
        return any(cls in qname for cls in AST3_TARGET_CLASSES)

    impl_records = _collect_record_fields(ast_root, is_target_impl)
    if not impl_records:
        return findings

    # Collect close(), destructors, and helper methods for each target class, plus set_*_callback setters.
    cleanup_bodies: dict[str, list[dict[str, Any]]] = {cls: [] for cls in AST3_TARGET_CLASSES}
    callback_setters: dict[str, list[tuple[str, str, str, int, int]]] = {cls: [] for cls in AST3_TARGET_CLASSES}
    helper_methods: dict[str, dict[str, dict[str, Any]]] = {cls: {} for cls in AST3_TARGET_CLASSES}

    def match_target_class(qual_ctx: str) -> str | None:
        for cls in AST3_TARGET_CLASSES:
            if cls in qual_ctx:
                return cls
        return None

    for node, f, ln, col, parents in _iter_ast(ast_root):
        k = node.get("kind")
        if k not in ("CXXMethodDecl", "CXXDestructorDecl"):
            continue
        has_body = any(isinstance(ch, dict) and ch.get("kind") == "CompoundStmt" for ch in (node.get("inner") or []))
        if not has_body:
            continue
        mname = str(node.get("name") or "")
        # Determine owning class via parent decls or qualifier in name
        parent_names = [str(p.get("name") or "") for p in parents if isinstance(p, dict)]
        parent_ctx = "::".join([pn for pn in parent_names if pn])
        # Out-of-line methods carry parent CXXRecordDecl? In Clang JSON AST they have `parentDeclContextId`
        # and sit at namespace scope; inspect `mangledName` or `inner` member access / fallback to file-matching.
        owner_cls = match_target_class(parent_ctx)
        if owner_cls is None:
            # Heuristic from `node["inner"]` or `loc.file` using `mangledName` / filename
            mangled = str(node.get("mangledName") or "")
            owner_cls = match_target_class(mangled)
        if owner_cls is None:
            base_f = Path(f).name
            if base_f.startswith("residency_arena"):
                owner_cls = "ResidencyArena"
            elif base_f.startswith("state_pool"):
                owner_cls = "StatePoolManager"
            elif base_f.startswith("v41_integrated_forward"):
                owner_cls = "IntegratedForwardEngine"
        if owner_cls is None:
            continue

        body = next(ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt")
        if mname in ("close", f"~{owner_cls}", "~Impl"):
            cleanup_bodies[owner_cls].append(body)
        elif mname.startswith("set_") and "callback" in mname:
            # Find which Impl fields are written inside this setter
            written: set[str] = set()
            for sn, _, _, _, _ in _iter_ast(body):
                if sn.get("kind") == "MemberExpr":
                    nm = str(sn.get("name") or "")
                    if nm and nm not in ("impl_",):
                        written.add(nm)
                elif sn.get("kind") == "CXXOperatorCallExpr":
                    sinner = sn.get("inner") or []
                    if len(sinner) >= 2:
                        lhs = _unwrap_all_casts(sinner[1])
                        if lhs.get("kind") == "MemberExpr" and lhs.get("name"):
                            written.add(str(lhs["name"]))
            for w in sorted(written):
                callback_setters[owner_cls].append((mname, w, f, ln, col))
        else:
            helper_methods[owner_cls][mname] = body

    # For each Impl record present in target_files (or whose owning class close() is in target_files):
    for qname, fields in impl_records.items():
        owner_cls = match_target_class(qname)
        if owner_cls is None:
            continue
        bodies = list(cleanup_bodies.get(owner_cls, []))
        # Skip if neither the Impl definition nor its close() lives in our target_files
        impl_in_target = any(_norm_path(fld["file"]) in target_files for fld in fields)
        if not impl_in_target and not bodies:
            continue
        if not bodies:
            # If the target class defines owning fields in target_files but has NO close()/dtor body at all in this TU,
            # flag only if it isn't just a forward declaration header (i.e. `.mm`/`.cpp` TU defines Impl).
            tu_has_non_header = any(Path(tf).suffix.lower() in (".mm", ".cpp", ".cc", ".cxx") for tf in target_files)
            if not tu_has_non_header:
                continue

        # Follow 1-hop helper calls inside close()/dtor (e.g., reset_locked(), teardown_...())
        expanded_bodies = list(bodies)
        for b in bodies:
            for bn, _, _, _, _ in _iter_ast(b):
                if bn.get("kind") in ("CXXMemberCallExpr", "CallExpr"):
                    cname, _ = _extract_callee_name_and_id(bn)
                    if cname in helper_methods.get(owner_cls, {}):
                        expanded_bodies.append(helper_methods[owner_cls][cname])

        cleaned_fields: set[str] = set()
        for b in expanded_bodies:
            cleaned_fields |= _extract_cleanup_references(b)

        # Also catch `impl_.reset()` clearing an entire `unique_ptr<Impl>` if Impl has trivial destructor
        # (Wait: for `id<MTLBuffer>` / `std::function` callbacks, `impl_.reset()` alone STILL leaks callbacks
        #  if any caller holds a live copy or if close() promises explicit detach before reset unless dtor runs;
        #  for strict ProveNFix safety, require explicit field clear/reset when close() exists!)
        callback_fields = {fld for _, fld, _, _, _ in callback_setters.get(owner_cls, [])}

        for fld in fields:
            fname = fld["name"]
            if not fname:
                continue
            own_cat = _is_owning_field_type(fld["qualType"], fld["desugaredQualType"])
            is_cb = (fname in callback_fields) or ("callback" in fname.lower() and not fld["qualType"].startswith("bool"))
            if own_cat is None and not is_cb:
                continue
            if fname in cleaned_fields:
                continue
            # Report finding attributed to the field declaration in target_files (or first target file)
            ff = fld["file"] if _norm_path(fld["file"]) in target_files else next(iter(target_files))
            kind_lbl = "callback" if is_cb else f"owning resource ({own_cat})"
            setter_note = ""
            matching_setters = sorted({sm for sm, sf, _, _, _ in callback_setters.get(owner_cls, []) if sf == fname})
            if matching_setters:
                setter_note = f" (registered by {', '.join(matching_setters)})"
            findings.append(
                Finding(
                    rule="AST-3",
                    severity="error",
                    file=ff,
                    line=fld["line"],
                    col=fld["col"],
                    symbol=f"{qname}::{fname}",
                    message=(
                        f"{qname}::close()/dtor does not reset/clear {kind_lbl} field "
                        f"'{fname}'{setter_note}"
                    ),
                    snippet=_node_line_snippet(file_cache, fld["file"], fld["line"]),
                )
            )
    return findings


def _check_ast4(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-4: Capacity-vs-memcpy element-type byte-width consistency."""
    findings: list[Finding] = []
    # Also track TU-level allocations `ns.<field> = mk(... * sizeof(T))` so cross-function mismatches are caught.
    tu_alloc_widths: dict[str, list[tuple[int, str, int]]] = {}

    # Walk each function definition independently for intra-function checks.
    for node, f, ln, col, _ in _iter_ast(ast_root):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")

        # Collect allocations in this function (even outside target_files? only record leaf name).
        for n, nf_raw, nln, _, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if n.get("kind") == "BinaryOperator" and n.get("opcode") == "=":
                inner = n.get("inner") or []
                if len(inner) == 2:
                    lhs_key = _extract_buffer_key(inner[0])
                    leaf = _extract_buffer_leaf_name(lhs_key)
                    if leaf:
                        rhs = _unwrap_all_casts(inner[1])
                        if rhs.get("kind") in ("CallExpr", "ObjCMessageExpr"):
                            cname, _ = _extract_callee_name_and_id(rhs)
                            sel = str(rhs.get("selector") or "")
                            if cname in ("mk", "alloc_shared_untracked", "malloc", "calloc") or "newBufferWithLength" in sel:
                                ws = _extract_element_widths_from_expr(rhs)
                                for w in ws:
                                    tu_alloc_widths.setdefault(leaf, []).append((w, nf_raw, nln))

        # Build a child-safe `target_files` lookup using `f` for `_iter_ast` in AST-4 helper calls
        # (ensuring `memcpy` size checks with `sizeof(...)` unwrap nested casts too)
        if _norm_path(f) not in target_files:
            continue

        cap_checks: dict[str, list[tuple[int, int, str]]] = {}  # buf_leaf -> [(width, line, raw_key)]
        memcpys: list[tuple[str, str, set[int], str, int, int]] = []

        for n, nf_raw, nln, ncol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if _norm_path(nf_raw) not in target_files:
                continue
            k = n.get("kind")
            if k == "BinaryOperator" and n.get("opcode") in ("<", "<=", ">", ">="):
                inner = n.get("inner") or []
                if len(inner) == 2:
                    # Identify which side holds a capacity expression (.length, .size(), cap, bytes)
                    lhs_names = _collect_decl_names(inner[0])
                    rhs_names = _collect_decl_names(inner[1])
                    lhs_text_hint = any(t in ("length", "size", "cap", "capacity") for t in lhs_names)
                    rhs_text_hint = any(t in ("length", "size", "cap", "capacity") for t in rhs_names)
                    lhs_key = _extract_buffer_key(inner[0])
                    rhs_key = _extract_buffer_key(inner[1])
                    if lhs_key and (lhs_text_hint or "length" in str(inner[0])):
                        ws = _extract_element_widths_from_expr(inner[1])
                        leaf = _extract_buffer_leaf_name(lhs_key)
                        for w in ws:
                            cap_checks.setdefault(leaf, []).append((w, nln, lhs_key))
                    elif rhs_key and (rhs_text_hint or "length" in str(inner[1])):
                        ws = _extract_element_widths_from_expr(inner[0])
                        leaf = _extract_buffer_leaf_name(rhs_key)
                        for w in ws:
                            cap_checks.setdefault(leaf, []).append((w, nln, rhs_key))
            elif k == "CallExpr":
                cname, _ = _extract_callee_name_and_id(n)
                if cname in ("memcpy", "memmove", "__builtin_memcpy", "__builtin_memmove"):
                    args = (n.get("inner") or [])[1:]
                    if len(args) >= 3:
                        dst_key = _extract_buffer_key(args[0])
                        src_key = _extract_buffer_key(args[1])
                        ws = _extract_element_widths_from_expr(args[2])
                        if ws and (dst_key or src_key):
                            memcpys.append((dst_key, src_key, ws, nf_raw, nln, ncol))

        for dst_key, src_key, copy_ws, mf, mln, mcol in memcpys:
            for bkey in (dst_key, src_key):
                leaf = _extract_buffer_leaf_name(bkey)
                if not leaf or leaf not in cap_checks:
                    continue
                cap_ws = {w for w, _, _ in cap_checks[leaf]}
                # Only flag clear element-width disagreements (e.g., 2 vs 4, 2 vs 8, 1 vs 4)
                if cap_ws and copy_ws.isdisjoint(cap_ws):
                    cap_line = cap_checks[leaf][0][1]
                    findings.append(
                        Finding(
                            rule="AST-4",
                            severity="error",
                            file=mf,
                            line=mln,
                            col=mcol,
                            symbol=f"{fname}:{bkey}",
                            message=(
                                f"memcpy/memmove element width {sorted(copy_ws)} B conflicts with "
                                f"capacity check width {sorted(cap_ws)} B on '{bkey}' (guard at line {cap_line})"
                            ),
                            snippet=_node_line_snippet(file_cache, mf, mln),
                        )
                    )
                    break

    # Cross-check alloc width vs capacity check / memcpy width for same struct field in target files
    # (catches FP16 allocation vs FP32 guard/copy on dspark_base_logits!)
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") == "CallExpr":
            cname, _ = _extract_callee_name_and_id(node)
            if cname in ("memcpy", "memmove", "__builtin_memcpy", "__builtin_memmove"):
                args = (node.get("inner") or [])[1:]
                if len(args) >= 3:
                    copy_ws = _extract_element_widths_from_expr(args[2])
                    for arg in (args[0], args[1]):
                        bkey = _extract_buffer_key(arg)
                        leaf = _extract_buffer_leaf_name(bkey)
                        if leaf and leaf in tu_alloc_widths and copy_ws:
                            alloc_ws = {w for w, _, _ in tu_alloc_widths[leaf]}
                            if alloc_ws and copy_ws.isdisjoint(alloc_ws):
                                aw, af, aln = tu_alloc_widths[leaf][0]
                                findings.append(
                                    Finding(
                                        rule="AST-4",
                                        severity="error",
                                        file=f,
                                        line=ln,
                                        col=col,
                                        symbol=bkey,
                                        message=(
                                            f"memcpy/memmove element width {sorted(copy_ws)} B conflicts with "
                                            f"allocation width [{aw}] B for '{leaf}' ({Path(af).name}:{aln})"
                                        ),
                                        snippet=_node_line_snippet(file_cache, f, ln),
                                    )
                                )
                                break
    # Deduplicate identical findings
    deduped: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for fi in findings:
        key = (_norm_path(fi.file), fi.line, fi.col, fi.symbol)
        if key not in seen:
            seen.add(key)
            deduped.append(fi)
    return deduped


def _is_dynamic_batch_func(fn_node: dict[str, Any]) -> bool:
    for n, _, _, _, _ in _iter_ast(fn_node):
        k = n.get("kind")
        if k == "ParmVarDecl" and n.get("name") in ("max_slots", "max_batch"):
            return True
        if k == "DeclRefExpr":
            nm = str((n.get("referencedDecl") or {}).get("name") or "")
            if nm in ("max_slots", "max_batch"):
                return True
        if k == "MemberExpr":
            nm = str(n.get("name") or "")
            if nm in ("max_slots", "max_batch"):
                return True
    return False


def _is_multi_codec_func(fn_node: dict[str, Any]) -> bool:
    for n, _, _, _, _ in _iter_ast(fn_node):
        k = n.get("kind")
        if k == "ParmVarDecl":
            nm = str(n.get("name") or "")
            qt = _raw_qual_type(n)
            if nm in ("kv_codec_mode", "idx_codec_mode", "codec_mode") or "KvCodecMode" in qt or "IdxCodecMode" in qt:
                return True
        if k == "DeclRefExpr":
            nm = str((n.get("referencedDecl") or {}).get("name") or "")
            if nm in ("kv_codec_mode", "idx_codec_mode"):
                return True
        if k == "MemberExpr":
            nm = str(n.get("name") or "")
            if nm in ("kv_codec_mode", "idx_codec_mode"):
                return True
    return False


def _check_ast5(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-5: Hardcoded kMaxBatch / kCompRowBytes / kIdxRowBytes in dynamic-batch / multi-codec functions."""
    findings: list[Finding] = []
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        dyn_batch = _is_dynamic_batch_func(node)
        multi_codec = _is_multi_codec_func(node)
        if not dyn_batch and not multi_codec:
            continue
        for bn, bf, bln, bcol, parents in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if _norm_path(bf) not in target_files:
                continue
            if bn.get("kind") != "DeclRefExpr":
                continue
            ref_name = str((bn.get("referencedDecl") or {}).get("name") or "")
            if not ref_name:
                continue
            if any(p.get("kind") == "StaticAssertDecl" for p in parents):
                continue
            if dyn_batch and ref_name == "kMaxBatch":
                findings.append(
                    Finding(
                        rule="AST-5",
                        severity="warning",
                        file=bf,
                        line=bln,
                        col=bcol,
                        symbol=f"{fname}::kMaxBatch",
                        message=(
                            f"Hardcoded 'kMaxBatch' inside dynamic-batch function '{fname}' "
                            f"(uses max_slots/max_batch)"
                        ),
                        snippet=_node_line_snippet(file_cache, bf, bln),
                    )
                )
            elif multi_codec and ref_name in ("kCompRowBytes", "kIdxRowBytes"):
                findings.append(
                    Finding(
                        rule="AST-5",
                        severity="error",
                        file=bf,
                        line=bln,
                        col=bcol,
                        symbol=f"{fname}::{ref_name}",
                        message=(
                            f"Hardcoded '{ref_name}' inside multi-codec function '{fname}' "
                            f"(uses kv_codec_mode/idx_codec_mode)"
                        ),
                        snippet=_node_line_snippet(file_cache, bf, bln),
                    )
                )
    return findings


def _matches_target_enum(type_str: str) -> str | None:
    clean = re.sub(r"\b(?:const|volatile|enum|class)\b", "", type_str).strip()
    base = clean.rsplit("::", 1)[-1]
    for suf in AST6_TARGET_ENUM_SUFFIXES:
        if base == suf or base.endswith(suf):
            return clean
    return None


def _is_fail_closed_stmt(stmt: dict[str, Any]) -> bool:
    """Return True if a default: branch clearly fails closed rather than falling back to a concrete value."""
    has_return = False
    for n, _, _, _, _ in _iter_ast(stmt):
        k = n.get("kind")
        if k == "CallExpr":
            cname, _ = _extract_callee_name_and_id(n)
            if cname in ("abort", "terminate", "__builtin_trap", "_exit", "exit", "unreachable"):
                return True
        elif k == "CXXThrowExpr":
            return True
        elif k == "ReturnStmt":
            has_return = True
            inner = n.get("inner") or []
            if not inner:
                return True
            ret_expr = _unwrap_all_casts(inner[0])
            rk = ret_expr.get("kind")
            if rk in ("CXXNullPtrLiteralExpr", "GNUNullExpr", "InitListExpr"):
                return True
            if rk == "CXXBoolLiteralExpr" and ret_expr.get("value") is False:
                return True
            if rk == "IntegerLiteral" and str(ret_expr.get("value")) in ("0", "-1"):
                # Note: `return 0;` could be a concrete enum/byte mode (e.g. Mode::Default == 0)!
                # Only treat `return -1` or `return false`/`nullptr` as fail-closed.
                if str(ret_expr.get("value")) == "-1":
                    return True
                return False
            if rk == "UnaryOperator" and ret_expr.get("opcode") == "-":
                uinner = ret_expr.get("inner") or []
                if uinner and _unwrap_all_casts(uinner[0]).get("kind") == "IntegerLiteral":
                    return True
            if rk == "StringLiteral":
                val = str(ret_expr.get("value") or "").strip('"')
                if val == "" or "unknown" in val.lower() or "invalid" in val.lower():
                    return True
                return False
            if rk == "DeclRefExpr":
                rname = str((ret_expr.get("referencedDecl") or {}).get("name") or "")
                if FAIL_CLOSED_ENUMERATOR_RE.search(rname) or rname == "nullopt":
                    return True
                return False
            if rk == "CXXConstructExpr":
                tstr = _raw_qual_type(ret_expr)
                if "nullopt" in tstr or "basic_string" in tstr:
                    cinner = ret_expr.get("inner") or []
                    if not cinner:
                        return True
                    # Empty string literal `return "";`
                    first = _unwrap_all_casts(cinner[0])
                    if first.get("kind") == "StringLiteral" and str(first.get("value") or "") == "":
                        return True
                return False
            return False
    return has_return and False


def _collect_enum_enumerators(ast_root: dict[str, Any]) -> dict[str, set[str]]:
    enums: dict[str, set[str]] = {}
    for n, _, _, _, _ in _iter_ast(ast_root):
        if n.get("kind") == "EnumDecl" and n.get("name"):
            ename = str(n["name"])
            if _matches_target_enum(ename):
                vals = {
                    str(ch.get("name") or "")
                    for ch in (n.get("inner") or [])
                    if isinstance(ch, dict) and ch.get("kind") == "EnumConstantDecl" and ch.get("name")
                }
                if vals:
                    enums[ename] = vals
    return enums


def _check_ast6(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-6: Exhaustive enum switch / no silent concrete fallback."""
    findings: list[Finding] = []
    enum_map = _collect_enum_enumerators(ast_root)

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "SwitchStmt":
            continue
        inner = node.get("inner") or []
        if len(inner) < 2:
            continue
        cond = _unwrap_all_casts(inner[0])
        # Walk through IntegralCast to reach enum type if Clang inserted one
        raw_cond_type = _raw_qual_type(cond)
        desug_cond_type = _qual_type(cond)
        enum_name = _matches_target_enum(raw_cond_type) or _matches_target_enum(desug_cond_type)
        if not enum_name:
            continue
        body = inner[1]
        default_stmt = None
        covered_cases: set[str] = set()
        for sn, _, _, _, _ in _iter_ast(body):
            sk = sn.get("kind")
            if sk == "DefaultStmt":
                default_stmt = sn
            elif sk == "CaseStmt":
                cinner = sn.get("inner") or []
                if cinner:
                    ce = _unwrap_all_casts(cinner[0])
                    if ce.get("kind") == "ConstantExpr":
                        ci2 = ce.get("inner") or []
                        if ci2:
                            ce = _unwrap_all_casts(ci2[0])
                    if ce.get("kind") == "DeclRefExpr":
                        covered_cases.add(str((ce.get("referencedDecl") or {}).get("name") or ""))

        if default_stmt is not None:
            # Build slice of statements belonging to default:
            # In Clang AST, DefaultStmt wraps the first statement only; sibling CompoundStmt
            # items after DefaultStmt also execute in the default branch until break/return/case.
            default_nodes: list[dict[str, Any]] = [default_stmt]
            if body.get("kind") == "CompoundStmt":
                stmts = body.get("inner") or []
                for idx, st in enumerate(stmts):
                    if st is default_stmt:
                        for nxt in stmts[idx + 1:]:
                            if isinstance(nxt, dict) and nxt.get("kind") in ("CaseStmt", "DefaultStmt"):
                                break
                            if isinstance(nxt, dict):
                                default_nodes.append(nxt)
                        break
            fake_block = {"kind": "CompoundStmt", "inner": default_nodes}
            if not _is_fail_closed_stmt(fake_block):
                df, dln, dcol = _loc_info(default_stmt, f)
                findings.append(
                    Finding(
                        rule="AST-6",
                        severity="error",
                        file=df,
                        line=dln,
                        col=dcol,
                        symbol=f"switch({enum_name})::default",
                        message=(
                            f"Non-fail-closed 'default:' branch in switch over '{enum_name}' "
                            f"(must return false/nullptr/empty/abort rather than silently falling back)"
                        ),
                        snippet=_node_line_snippet(file_cache, df, dln),
                    )
                )
        else:
            simple = enum_name.rsplit("::", 1)[-1]
            known_vals = enum_map.get(simple)
            if known_vals and not known_vals.issubset(covered_cases):
                missing = sorted(known_vals - covered_cases)
                findings.append(
                    Finding(
                        rule="AST-6",
                        severity="error",
                        file=f,
                        line=ln,
                        col=col,
                        symbol=f"switch({enum_name})",
                        message=(
                            f"Switch over '{enum_name}' lacks 'default:' and misses enumerators: "
                            f"{', '.join(missing[:8])}"
                        ),
                        snippet=_node_line_snippet(file_cache, f, ln),
                    )
                )
    return findings


def _is_int64_type(raw_ts: str, desug_ts: str) -> bool:
    return any(INT64_TYPE_RE.match(t.strip()) for t in (raw_ts, desug_ts) if t)


def _is_int32_or_smaller_type(raw_ts: str, desug_ts: str) -> bool:
    return any(INT32_OR_SMALLER_TYPE_RE.match(t.strip()) for t in (raw_ts, desug_ts) if t)


def _check_ast7(
    ast_root: dict[str, Any],
    target_files: set[str],
    param_map: dict[str, tuple[str, list[str]]],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-7: Silent 64->32 positional narrowing at encode_*_mtl4 call sites (S-0365 #1/#2)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("CallExpr", "CXXMemberCallExpr"):
            continue
        inner = node.get("inner") or []
        if len(inner) < 2:
            continue
        callee_name, callee_id = _extract_callee_name_and_id(node)
        if not (callee_name.startswith("encode_") and callee_name.endswith("_mtl4")):
            continue
        param_names = param_map.get(callee_id, ("", []))[1]
        for idx, arg in enumerate(inner[1:]):
            if not isinstance(arg, dict):
                continue
            unw = _unwrap_expr(arg)
            if unw.get("kind") != "ImplicitCastExpr" or unw.get("castKind") != "IntegralCast":
                continue
            dst_raw, dst_desug = _raw_qual_type(unw), _qual_type(unw)
            if not _is_int32_or_smaller_type(dst_raw, dst_desug):
                continue
            sub = unw.get("inner") or []
            if not sub or not isinstance(sub[0], dict):
                continue
            src = _unwrap_expr(sub[0])
            while src.get("kind") == "ImplicitCastExpr" and src.get("castKind") in ("LValueToRValue",):
                si = src.get("inner") or []
                if si and isinstance(si[0], dict):
                    src = _unwrap_expr(si[0])
                else:
                    break
            src_raw, src_desug = _raw_qual_type(src), _qual_type(src)
            if not _is_int64_type(src_raw, src_desug):
                continue
            # Ignore compile-time integer literals that fit cleanly in 32 bits (e.g. `0ULL`, `1UL`).
            if src.get("kind") == "IntegerLiteral":
                try:
                    if 0 <= int(str(src.get("value") or "0")) <= 0xFFFFFFFF:
                        continue
                except ValueError:
                    pass
            af, aln, acol = _loc_info(src, f)
            if aln <= 0:
                aln = ln
            if acol <= 0:
                acol = col
            if _norm_path(af) not in target_files:
                continue
            pname = param_names[idx] if idx < len(param_names) and param_names[idx] else f"arg#{idx}"
            key = (_norm_path(af), aln, acol, callee_name)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                Finding(
                    rule="AST-7",
                    severity="error",
                    file=af,
                    line=aln,
                    col=acol,
                    symbol=f"{callee_name}({pname})",
                    message=(
                        f"Implicit 64->32 narrowing ({src_raw} -> {dst_raw}) at positional arg {idx} "
                        f"('{pname}') of '{callee_name}' (potential GPU-address slot shift)"
                    ),
                    snippet=_node_line_snippet(file_cache, af, aln),
                )
            )
    return findings


def _is_non_nil_rhs(expr: dict[str, Any]) -> bool:
    e = _unwrap_all_casts(expr)
    k = e.get("kind")
    if k in ("CXXNullPtrLiteralExpr", "GNUNullExpr"):
        return False
    if k == "IntegerLiteral" and str(e.get("value")) == "0":
        return False
    if k == "InitListExpr":
        inner = e.get("inner") or []
        return any(_is_non_nil_rhs(ch) for ch in inner if isinstance(ch, dict))
    return True


def _collect_ast8_tu_facts(
    ast_root: dict[str, Any],
    target_files: set[str],
    tu_file: Path,
    file_cache: dict[str, list[str]],
) -> dict[str, Any]:
    """Collect per-TU facts for AST-8 (PSO init, scratch alloc, dead encoders, vacuous nil loops)."""
    # 1. ForwardScratchArena id<MTLBuffer> fields + non-nil assignments anywhere in TU
    fsa_records = _collect_record_fields(ast_root, lambda r, q: r == "ForwardScratchArena")
    fsa_fields: dict[str, tuple[str, int, int]] = {}
    for fields in fsa_records.values():
        for fld in fields:
            if _is_mtl_buffer_field(fld["qualType"], fld["desugaredQualType"]):
                fsa_fields[fld["name"]] = (fld["file"], fld["line"], fld["col"])

    assigned_fields: set[str] = set()
    pso_assigned_fields: set[str] = set()
    pso_used_sites: list[tuple[str, str, int, int]] = []
    encoder_defs: list[tuple[str, str, int, int]] = []
    encoder_calls: set[str] = set()
    non_nil_filtered_vecs: set[str] = set()
    local_findings: list[Finding] = []

    tu_parts = set(tu_file.parts)
    in_encoder_subdir = bool(tu_parts & set(ENCODER_SUBDIRS))
    in_runtime_dir = "runtime" in tu_parts

    # Track functions and assignments
    for node, f, ln, col, parents in _iter_ast(ast_root):
        k = node.get("kind")
        nf = _norm_path(f) if f else ""

        # Track encoder definitions (in codecs/moe/dense/mhc/indexer/csa2/dspark)
        if k in ("FunctionDecl", "CXXMethodDecl") and nf in target_files:
            fn_name = str(node.get("name") or "")
            has_body = any(isinstance(ch, dict) and ch.get("kind") == "CompoundStmt" for ch in (node.get("inner") or []))
            if has_body and fn_name.startswith("encode_") and fn_name.endswith("_mtl4") and in_encoder_subdir:
                if node.get("storageClass") != "static":
                    encoder_defs.append((fn_name, f, ln, col))

        # Track encoder call sites (especially from runtime/)
        if k in ("CallExpr", "CXXMemberCallExpr"):
            cname, _ = _extract_callee_name_and_id(node)
            if cname.startswith("encode_") and cname.endswith("_mtl4") and (in_runtime_dir or "runtime" in f):
                encoder_calls.add(cname)

        # Track assignments `x = non_nil` (for ForwardScratchArena buffers & PSOs)
        if k == "BinaryOperator" and node.get("opcode") == "=":
            inner = node.get("inner") or []
            if len(inner) == 2 and _is_non_nil_rhs(inner[1]):
                lhs = _unwrap_all_casts(inner[0])
                leaf = ""
                if lhs.get("kind") == "MemberExpr":
                    leaf = str(lhs.get("name") or "")
                elif lhs.get("kind") == "ArraySubscriptExpr":
                    ai = lhs.get("inner") or []
                    if ai:
                        base = _unwrap_all_casts(ai[0])
                        if base.get("kind") == "MemberExpr":
                            leaf = str(base.get("name") or "")
                if leaf:
                    assigned_fields.add(leaf)
                    # Check if RHS is non-nil (assigning a pipeline state) inside any init/compile/load/ensure/build method
                    if leaf.startswith("pso_") or "MTLComputePipelineState" in _raw_qual_type(lhs):
                        pso_assigned_fields.add(leaf)

        # Track `setComputePipelineState:` calls in target files
        if k == "ObjCMessageExpr" and nf in target_files and node.get("selector") == "setComputePipelineState:":
            args = node.get("inner") or []
            for a in args:
                if not isinstance(a, dict):
                    continue
                for an, _, _, _, _ in _iter_ast(a, inherited_file=f, line_state=[ln]):
                    if an.get("kind") == "MemberExpr":
                        mn = str(an.get("name") or "")
                        if mn.startswith("pso_") or "MTLComputePipelineState" in _raw_qual_type(an):
                            pso_used_sites.append((mn, f, ln, col))
                            break

        # Track `if (x != nil) vec.push_back(x)` patterns (S-0003 #7)
        if k == "IfStmt" and nf in target_files:
            inner = node.get("inner") or []
            if len(inner) >= 2:
                cond_names = _collect_decl_names(inner[0])
                then_branch = inner[1]
                has_nil_guard = False
                for cn, _, _, _, _ in _iter_ast(inner[0], inherited_file=f, line_state=[ln]):
                    if cn.get("kind") == "BinaryOperator" and cn.get("opcode") == "!=":
                        has_nil_guard = True
                        break
                    if cn.get("kind") == "ImplicitCastExpr" and cn.get("castKind") in (
                        "PointerToBoolean",
                        "IntegralToBoolean",
                    ):
                        has_nil_guard = True
                        break
                # Reject `if (x == nil)` as a non-nil guard
                for cn, _, _, _, _ in _iter_ast(inner[0], inherited_file=f, line_state=[ln]):
                    if cn.get("kind") == "BinaryOperator" and cn.get("opcode") == "==":
                        has_nil_guard = False
                        break
                if has_nil_guard:
                    for tn, _, _, _, _ in _iter_ast(then_branch, inherited_file=f, line_state=[ln]):
                        if tn.get("kind") == "CXXMemberCallExpr":
                            mname, _ = _extract_callee_name_and_id(tn)
                            if mname in ("push_back", "emplace_back"):
                                minner = tn.get("inner") or []
                                if minner:
                                    mexpr = _unwrap_all_casts(minner[0])
                                    obj_inner = mexpr.get("inner") or []
                                    if obj_inner:
                                        vec_key = _extract_buffer_leaf_name(_extract_buffer_key(obj_inner[0]))
                                        arg_names = set()
                                        for a in minner[1:]:
                                            if isinstance(a, dict):
                                                arg_names |= _collect_decl_names(a)
                                        if vec_key and (arg_names & cond_names):
                                            non_nil_filtered_vecs.add(vec_key)

    # Check AST-8a (PSO used in setComputePipelineState: but never assigned in this TU)
    seen_pso: set[str] = set()
    for pso_name, pf, pln, pcol in pso_used_sites:
        if pso_name in pso_assigned_fields or pso_name in seen_pso:
            continue
        seen_pso.add(pso_name)
        local_findings.append(
            Finding(
                rule="AST-8",
                severity="error",
                file=pf,
                line=pln,
                col=pcol,
                symbol=f"PSO::{pso_name}",
                message=(
                    f"MTLComputePipelineState member '{pso_name}' is bound via setComputePipelineState: "
                    f"but has no non-nil assignment in init()/TU"
                ),
                snippet=_node_line_snippet(file_cache, pf, pln),
            )
        )

    # Check AST-8d (vacuous `if (b == nil)` loop over non-nil-filtered container)
    if non_nil_filtered_vecs:
        for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
            if node.get("kind") != "CXXForRangeStmt":
                continue
            inner = node.get("inner") or []
            loop_var = ""
            vec_leaf = ""
            body_node = None
            for ch in inner:
                if not isinstance(ch, dict):
                    continue
                if ch.get("kind") == "DeclStmt":
                    for d in ch.get("inner") or []:
                        if isinstance(d, dict) and d.get("kind") == "VarDecl" and d.get("name"):
                            vnm = str(d["name"])
                            if vnm.startswith("__range"):
                                di = d.get("inner") or []
                                if di and isinstance(di[0], dict):
                                    cand = _extract_buffer_leaf_name(_extract_buffer_key(di[0]))
                                    if cand:
                                        vec_leaf = cand
                            elif not vnm.startswith("__"):
                                loop_var = vnm
                elif ch.get("kind") == "CompoundStmt":
                    body_node = ch
                elif ch.get("kind") in ("MemberExpr", "ImplicitCastExpr", "DeclRefExpr"):
                    cand = _extract_buffer_leaf_name(_extract_buffer_key(ch))
                    if cand:
                        vec_leaf = cand
            if not loop_var or vec_leaf not in non_nil_filtered_vecs or body_node is None:
                continue
            for bn, bf, bln, bcol, _ in _iter_ast(body_node, inherited_file=f, line_state=[ln]):
                if bn.get("kind") == "IfStmt":
                    bi = bn.get("inner") or []
                    if not bi:
                        continue
                    cond = bi[0]
                    is_eq_nil = False
                    for cn, _, _, _, _ in _iter_ast(cond, inherited_file=bf, line_state=[bln]):
                        if cn.get("kind") == "BinaryOperator" and cn.get("opcode") == "==":
                            ci = cn.get("inner") or []
                            if len(ci) == 2 and (not _is_non_nil_rhs(ci[0]) or not _is_non_nil_rhs(ci[1])):
                                if loop_var in _collect_decl_names(cn):
                                    is_eq_nil = True
                                    break
                        elif cn.get("kind") == "UnaryOperator" and cn.get("opcode") == "!":
                            if loop_var in _collect_decl_names(cn):
                                is_eq_nil = True
                                break
                    if is_eq_nil:
                        local_findings.append(
                            Finding(
                                rule="AST-8",
                                severity="warning",
                                file=bf,
                                line=bln,
                                col=bcol,
                                symbol=f"{vec_leaf}::{loop_var}==nil",
                                message=(
                                    f"Vacuous nil check on '{loop_var}' iterating '{vec_leaf}', which is only "
                                    f"populated via non-nil push_back guards (S-0003 #7)"
                                ),
                                snippet=_node_line_snippet(file_cache, bf, bln),
                            )
                        )
                        break

    return {
        "fsa_fields": fsa_fields,
        "assigned_fields": assigned_fields,
        "encoder_defs": encoder_defs,
        "encoder_calls": encoder_calls,
        "local_findings": local_findings,
    }


def _check_ast9(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-9: Raw `.moe_scale_mode` comparisons & `[[maybe_unused]]` on PSO variables (S-0166 #2/#5)."""
    findings: list[Finding] = []
    cur_func_stack: list[str] = [""]
    file_state = [""]
    line_state = [0]

    def walk(node: dict[str, Any], parent_kind: str = "") -> None:
        f, ln, col = _loc_info(node, file_state[0])
        if f:
            file_state[0] = f
        if ln > 0:
            line_state[0] = ln
        else:
            ln = line_state[0]
        cur_file = file_state[0]
        nf = _norm_path(cur_file) if cur_file else ""
        k = node.get("kind")

        pushed_func = False
        if k in ("FunctionDecl", "CXXMethodDecl"):
            cur_func_stack.append(str(node.get("name") or ""))
            pushed_func = True

        if nf in target_files:
            # AST-9a: Direct `.moe_scale_mode` comparison or unpack outside canonical resolvers
            if k == "BinaryOperator" and node.get("opcode") in ("==", "!="):
                fn = cur_func_stack[-1]
                if fn not in MOE_SCALE_RESOLVER_FUNCS:
                    for ch in node.get("inner") or []:
                        if isinstance(ch, dict):
                            for sn, _, _, _, _ in _iter_ast(ch, inherited_file=cur_file, line_state=[ln]):
                                if sn.get("kind") == "MemberExpr" and sn.get("name") == "moe_scale_mode":
                                    findings.append(
                                        Finding(
                                            rule="AST-9",
                                            severity="error",
                                            file=cur_file,
                                            line=ln,
                                            col=col,
                                            symbol=f"{fn or '<scope>'}::moe_scale_mode",
                                            message=(
                                                f"Direct '.moe_scale_mode' comparison in '{fn or '<scope>'}'; "
                                                f"use v41_resolve_layer_moe_scale_mode_{{w13,w2}}() (S-0166 #5)"
                                            ),
                                            snippet=_node_line_snippet(file_cache, cur_file, ln),
                                        )
                                    )
                                    break
            elif k == "SwitchStmt":
                fn = cur_func_stack[-1]
                if fn not in MOE_SCALE_RESOLVER_FUNCS:
                    inner = node.get("inner") or []
                    if inner and isinstance(inner[0], dict):
                        for sn, _, _, _, _ in _iter_ast(inner[0], inherited_file=cur_file, line_state=[ln]):
                            if sn.get("kind") == "MemberExpr" and sn.get("name") == "moe_scale_mode":
                                findings.append(
                                    Finding(
                                        rule="AST-9",
                                        severity="error",
                                        file=cur_file,
                                        line=ln,
                                        col=col,
                                        symbol=f"{fn or '<scope>'}::moe_scale_mode",
                                        message=(
                                            f"Direct switch on '.moe_scale_mode' in '{fn or '<scope>'}'; "
                                            f"use v41_resolve_layer_moe_scale_mode_{{w13,w2}}() (S-0166 #5)"
                                        ),
                                        snippet=_node_line_snippet(file_cache, cur_file, ln),
                                    )
                                )
                                break

            # AST-9b: `[[maybe_unused]]` on PSO variable or field
            if k in ("VarDecl", "FieldDecl"):
                vname = str(node.get("name") or "")
                vtype = f"{_raw_qual_type(node)} {_qual_type(node)}"
                is_pso = vname.startswith("pso_") or vname.endswith("_pso") or ("MTLComputePipelineState" in vtype)
                if is_pso:
                    for ch in node.get("inner") or []:
                        if isinstance(ch, dict) and ch.get("kind") == "UnusedAttr":
                            findings.append(
                                Finding(
                                    rule="AST-9",
                                    severity="error",
                                    file=cur_file,
                                    line=ln,
                                    col=col,
                                    symbol=f"maybe_unused::{vname}",
                                    message=(
                                        f"[[maybe_unused]] on PSO declaration '{vname}' masks uninitialized "
                                        f"or dead compute pipeline state (S-0166 #2)"
                                    ),
                                    snippet=_node_line_snippet(file_cache, cur_file, ln),
                                )
                            )
                            break

        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                walk(ch, k or "")
        if pushed_func:
            cur_func_stack.pop()

    walk(ast_root)
    return findings


def _check_ast10(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-10: active_slots[] in is_prefill (S-0019#2) & >= kMaxBatch with p2_pool.*_data() (S-0012#1)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()

    def add_f(f: str, ln: int, col: int, sym: str, msg: str, sev: str = "error") -> None:
        key = (_norm_path(f), ln, col, sym)
        if key not in seen:
            seen.add(key)
            findings.append(
                Finding(
                    rule="AST-10",
                    severity=sev,
                    file=f,
                    line=ln,
                    col=col,
                    symbol=sym,
                    message=msg,
                    snippet=_node_line_snippet(file_cache, f, ln),
                )
            )

    def scan_branch(node: dict[str, Any], in_prefill: bool, prefill_has_null_guard: bool, cur_file: str, cur_line: int) -> None:
        f, ln, col = _loc_info(node, cur_file)
        if ln <= 0:
            ln = cur_line
        k = node.get("kind")
        nf = _norm_path(f) if f else ""

        if k == "IfStmt":
            inner = node.get("inner") or []
            if len(inner) >= 2:
                cond = inner[0]
                cond_names = _collect_decl_names(cond)
                mentions_empty_slots_mode = bool(cond_names & {"is_prefill", "use_o3b_fast_verify"})
                negated_empty_mode = False
                if mentions_empty_slots_mode:
                    for cn, _, _, _, _ in _iter_ast(cond, inherited_file=f, line_state=[ln]):
                        if cn.get("kind") == "UnaryOperator" and cn.get("opcode") == "!":
                            if _collect_decl_names(cn) & {"is_prefill", "use_o3b_fast_verify"}:
                                negated_empty_mode = True
                                break
                has_as_guard = False
                if "active_slots" in cond_names:
                    for cn, _, _, _, _ in _iter_ast(cond, inherited_file=f, line_state=[ln]):
                        if cn.get("kind") in ("BinaryOperator", "ImplicitCastExpr"):
                            if cn.get("kind") == "BinaryOperator" and cn.get("opcode") == "!=":
                                if "active_slots" in _collect_decl_names(cn):
                                    has_as_guard = True
                                    break
                            if cn.get("kind") == "ImplicitCastExpr" and cn.get("castKind") == "PointerToBoolean":
                                if "active_slots" in _collect_decl_names(cn):
                                    has_as_guard = True
                                    break
                then_prefill = (in_prefill or (mentions_empty_slots_mode and not negated_empty_mode)) and not (
                    mentions_empty_slots_mode and negated_empty_mode
                )
                then_guard = prefill_has_null_guard or has_as_guard
                scan_branch(inner[1], then_prefill, then_guard, f, ln)
                if len(inner) >= 3 and isinstance(inner[2], dict):
                    else_prefill = (in_prefill or (mentions_empty_slots_mode and negated_empty_mode)) and not (
                        mentions_empty_slots_mode and not negated_empty_mode
                    )
                    scan_branch(inner[2], else_prefill, prefill_has_null_guard, f, ln)
                return

        if in_prefill and not prefill_has_null_guard and nf in target_files and k == "ArraySubscriptExpr":
            inner = node.get("inner") or []
            if inner:
                base_names = _collect_decl_names(inner[0])
                if "active_slots" in base_names:
                    add_f(
                        f,
                        ln,
                        col,
                        "active_slots[]@is_prefill_or_o3b",
                        "active_slots[...] subscripted inside is_prefill / use_o3b_fast_verify scope without active_slots null guard (S-0019#2 / W4-03)",
                    )

        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                scan_branch(ch, in_prefill, prefill_has_null_guard, f, ln)

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        # AST-10a
        scan_branch(body, False, False, f, ln)

        # AST-10b: `>= kMaxBatch` / `> kMaxBatch` adjacent to `p2_pool.*_data()` without `max_batch`
        fn_names = _collect_decl_names(body)
        has_p2_data = "p2_pool" in fn_names and any(nm.endswith("_data") for nm in fn_names)
        if has_p2_data and "kMaxBatch" in fn_names:
            for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
                if _norm_path(bf) not in target_files:
                    continue
                if bn.get("kind") == "BinaryOperator" and bn.get("opcode") in (">=", ">"):
                    rhs_names = _collect_decl_names((bn.get("inner") or [None, {}])[1]) if len(bn.get("inner") or []) == 2 else set()
                    if "kMaxBatch" in rhs_names and "max_batch" not in _collect_decl_names(bn):
                        add_f(
                            bf,
                            bln,
                            bcol,
                            f"{fname}::>=kMaxBatch",
                            (
                                f"Bounds check '>= kMaxBatch' in '{fname}' alongside p2_pool.*_data() indexing; "
                                f"use abi().max_batch instead (S-0012#1)"
                            ),
                        )
    return findings


def _check_ast11(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-11: `(void)<feature_flag>;` dead-variable suppression (S-0015#4, S-0016#5)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "CStyleCastExpr":
            continue
        if _raw_qual_type(node).strip() != "void":
            continue
        inner = node.get("inner") or []
        if not inner or not isinstance(inner[0], dict):
            continue
        expr = _unwrap_expr(inner[0])
        while expr.get("kind") == "ImplicitCastExpr" and expr.get("castKind") == "LValueToRValue":
            ei = expr.get("inner") or []
            if ei and isinstance(ei[0], dict):
                expr = _unwrap_expr(ei[0])
            else:
                break
        if expr.get("kind") != "DeclRefExpr":
            continue
        ref = expr.get("referencedDecl") or {}
        if ref.get("kind") not in ("VarDecl", "ParmVarDecl"):
            continue
        vname = str(ref.get("name") or "")
        vtype = _raw_qual_type(expr)
        if not vname:
            continue
        is_flag = bool(FEATURE_FLAG_VOID_RE.match(vname)) or (_is_bool_type_str(vtype) and ("_" in vname))
        if not is_flag:
            continue
        key = (_norm_path(f), ln, col, vname)
        if key in seen:
            continue
        seen.add(key)
        findings.append(
            Finding(
                rule="AST-11",
                severity="warning",
                file=f,
                line=ln,
                col=col,
                symbol=f"(void){vname}",
                message=(
                    f"'(void){vname};' suppresses a feature/optimization flag variable "
                    f"(check for silently merge-dropped pillar — S-0015#4 / S-0016#5)"
                ),
                snippet=_node_line_snippet(file_cache, f, ln),
            )
        )
    return findings


def _check_ast12(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-12: alloc_shared_untracked buffer whose .gpuAddress is used without residency registration (S-0012#4)."""
    findings: list[Finding] = []
    reg_tokens = {
        "register_slab_buffers",
        "register_slab_buffers_under_transition",
        "collect_set12_dense_buffers",
        "register_state_pool_in_set22",
        "register_design_b_kv_slabs",
        "build_set24_scratch_buffers",
        "register_unified_set24_residency",
        "all_buffers",
    }

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        untracked_vars: dict[str, tuple[str, int, int]] = {}
        gpu_addr_vars: set[str] = set()
        registered_vars: set[str] = set()
        pushed_to_vecs: dict[str, set[str]] = {}  # var -> {vec_name}
        vec_passed_to_reg: set[str] = set()

        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            k = bn.get("kind")
            if k == "VarDecl" and bn.get("name"):
                vname = str(bn["name"])
                vnames = _collect_decl_names(bn)
                if "alloc_shared_untracked" in vnames:
                    untracked_vars[vname] = (bf, bln, bcol)
            elif k == "BinaryOperator" and bn.get("opcode") == "=":
                bi = bn.get("inner") or []
                if len(bi) == 2 and "alloc_shared_untracked" in _collect_decl_names(bi[1]):
                    vname = _extract_buffer_leaf_name(_extract_buffer_key(bi[0]))
                    if vname:
                        untracked_vars[vname] = (bf, bln, bcol)
            elif k in ("ObjCPropertyRefExpr", "MemberExpr") and bn.get("name") == "gpuAddress":
                key = _extract_buffer_leaf_name(_extract_buffer_key(bn))
                if key:
                    gpu_addr_vars.add(key)
            elif k == "ObjCMessageExpr" and bn.get("selector") == "gpuAddress":
                key = _extract_buffer_leaf_name(_extract_buffer_key(bn))
                if key:
                    gpu_addr_vars.add(key)
            elif k in ("CallExpr", "CXXMemberCallExpr"):
                cname, _ = _extract_callee_name_and_id(bn)
                if cname in reg_tokens or cname.startswith("register_"):
                    for a in (bn.get("inner") or [])[1:]:
                        if isinstance(a, dict):
                            an = _collect_decl_names(a)
                            registered_vars |= an
                            vec_passed_to_reg |= an
                elif cname in ("push_back", "emplace_back"):
                    minner = bn.get("inner") or []
                    if minner:
                        mexpr = _unwrap_all_casts(minner[0])
                        obj_in = mexpr.get("inner") or []
                        vec_nm = _extract_buffer_leaf_name(_extract_buffer_key(obj_in[0])) if obj_in else ""
                        if vec_nm:
                            for a in minner[1:]:
                                if isinstance(a, dict):
                                    for v in _collect_decl_names(a):
                                        pushed_to_vecs.setdefault(v, set()).add(vec_nm)
            elif k == "InitListExpr":
                # Could be returned or passed to a register call — handled via vec tracking or return check
                pass

        # Any var pushed into a vector that is itself registered or returned counts as registered.
        if not untracked_vars or not gpu_addr_vars:
            continue
        has_return_of_vec = False
        for bn, _, _, _, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if bn.get("kind") == "ReturnStmt":
                vec_passed_to_reg |= _collect_decl_names(bn)
                has_return_of_vec = True

        for vname, (vf, vln, vcol) in sorted(untracked_vars.items()):
            if vname not in gpu_addr_vars:
                continue
            if vname in registered_vars:
                continue
            vecs = pushed_to_vecs.get(vname, set())
            if vecs & vec_passed_to_reg or (vecs & {"all_buffers", "out", "unified_scratch", "sc_all"}):
                continue
            if has_return_of_vec and (vecs & vec_passed_to_reg):
                continue
            findings.append(
                Finding(
                    rule="AST-12",
                    severity="error",
                    file=vf,
                    line=vln,
                    col=vcol,
                    symbol=f"{fname}::{vname}",
                    message=(
                        f"alloc_shared_untracked buffer '{vname}' uses .gpuAddress in '{fname}' "
                        f"without a matching residency registration call (S-0012#4)"
                    ),
                    snippet=_node_line_snippet(file_cache, vf, vln),
                )
            )
    return findings


def _check_ast13(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-13: overlap_tx_verify_p5_comp emit_idx_k_write (S-0019#1) & unchecked snapshot memcpy (S-0236#4)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        fn_names = _collect_decl_names(body)

        # AST-13a: overlap_tx_verify_p5_comp + emit_idx_k_pack_68 + pso_verify_merge_staged_idx => requires emit_idx_k_write
        if "overlap_tx_verify_p5_comp" in fn_names and "emit_idx_k_pack_68" in fn_names and "pso_verify_merge_staged_idx" in fn_names:
            if "emit_idx_k_write" not in fn_names:
                key = (_norm_path(f), ln, col, f"{fname}::emit_idx_k_write")
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        Finding(
                            rule="AST-13",
                            severity="error",
                            file=f,
                            line=ln,
                            col=col,
                            symbol=f"{fname}::emit_idx_k_write",
                            message=(
                                f"'{fname}' uses overlap_tx_verify_p5_comp with emit_idx_k_pack_68() and "
                                f"pso_verify_merge_staged_idx without calling emit_idx_k_write() (S-0019#1)"
                            ),
                            snippet=_node_line_snippet(file_cache, f, ln),
                        )
                    )

        # AST-13b: memcpy from snapshot/blob vector into slab pointer without .size() vs row_bytes check
        has_row_size_check = False
        if "size" in fn_names and (fn_names & {"comp_row_bytes", "idx_row_bytes", "kWinRowBytes", "kCompRowBytes", "kIdxRowBytes"}):
            for bn, _, _, _, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
                if bn.get("kind") == "BinaryOperator" and bn.get("opcode") in ("==", "!=", "<", "<=", ">", ">="):
                    bnames = _collect_decl_names(bn)
                    if "size" in bnames and (bnames & {"comp_row_bytes", "idx_row_bytes", "kWinRowBytes", "kCompRowBytes", "kIdxRowBytes"}):
                        has_row_size_check = True
                        break
        if not has_row_size_check:
            for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
                if _norm_path(bf) not in target_files:
                    continue
                if bn.get("kind") == "CallExpr":
                    cname, _ = _extract_callee_name_and_id(bn)
                    if cname in ("memcpy", "memmove", "__builtin_memcpy", "__builtin_memmove"):
                        args = (bn.get("inner") or [])[1:]
                        if len(args) >= 3:
                            src_names = _collect_decl_names(args[1])
                            if src_names & {"kv_bytes", "idx_bytes", "win_bytes"}:
                                key = (_norm_path(bf), bln, bcol, f"{fname}::snapshot_memcpy")
                                if key not in seen:
                                    seen.add(key)
                                    findings.append(
                                        Finding(
                                            rule="AST-13",
                                            severity="error",
                                            file=bf,
                                            line=bln,
                                            col=bcol,
                                            symbol=f"{fname}::snapshot_memcpy",
                                            message=(
                                                f"memcpy from snapshot/blob vector ({sorted(src_names & {'kv_bytes', 'idx_bytes', 'win_bytes'})}) "
                                                f"in '{fname}' lacks .size() check against comp_row_bytes/idx_row_bytes/kWinRowBytes (S-0236#4)"
                                            ),
                                            snippet=_node_line_snippet(file_cache, bf, bln),
                                        )
                                    )
    return findings


def _check_ast14(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-14: Compute -> Blit barrier kind mismatch (W4-10)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    blit_selectors = ("copyFromBuffer:", "fillBuffer:")
    compute_selectors = ("dispatchThreadgroups:", "dispatchThreads:", "dispatchThreadgroupsWithIndirectBuffer:")

    def _stmt_events(stmt: dict[str, Any], cur_file: str, cur_line: int) -> list[tuple[str, str, str, int, int]]:
        events: list[tuple[str, str, str, int, int]] = []
        for sn, sf, sln, scol, _ in _iter_ast(stmt, inherited_file=cur_file, line_state=[cur_line]):
            k = sn.get("kind")
            if k in ("CallExpr", "CXXMemberCallExpr"):
                cn, _ = _extract_callee_name_and_id(sn)
                if cn == "emit_blit_dispatch_barrier":
                    events.append(("blit_barrier", cn, sf, sln, scol))
                elif cn == "emit_device_barrier":
                    events.append(("device_barrier", cn, sf, sln, scol))
                elif cn == "copy_buffer_chunked_mtl4":
                    events.append(("blit", cn, sf, sln, scol))
                elif cn.startswith("encode_") and cn.endswith("_mtl4"):
                    events.append(("compute", cn, sf, sln, scol))
            elif k == "ObjCMessageExpr":
                sel = str(sn.get("selector") or "")
                if any(sel.startswith(p) for p in blit_selectors):
                    events.append(("blit", sel, sf, sln, scol))
                elif any(sel.startswith(p) for p in compute_selectors):
                    events.append(("compute", sel, sf, sln, scol))
        return events

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        # S-0085#1: Also flag any non-returning if-block before `select_sz12_dram_pso(...)` inside encode_p7_lm_head*
        if node.get("kind") in ("FunctionDecl", "CXXMethodDecl"):
            fn_name = str(node.get("name") or "")
            if fn_name in ("encode_p7_lm_head", "encode_p7_lm_head_mtl4"):
                body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
                if body is not None:
                    bstmts = [s for s in (body.get("inner") or []) if isinstance(s, dict)]
                    sel_idx = -1
                    for idx, st in enumerate(bstmts):
                        if "select_sz12_dram_pso" in _collect_decl_names(st):
                            sel_idx = idx
                            break
                    if sel_idx > 0:
                        for st in bstmts[:sel_idx]:
                            if st.get("kind") == "IfStmt":
                                dt = _collect_dispatch_targets(st)
                                if dt and not _stmt_always_exits(st):
                                    sf, sln, scol = _loc_info(st, f)
                                    if sln <= 0:
                                        sln = ln
                                    sym = f"lm_head_fallthrough::{fn_name}"
                                    key = (_norm_path(sf), sln, scol, sym)
                                    if key not in seen:
                                        seen.add(key)
                                        findings.append(
                                            Finding(
                                                rule="AST-15",
                                                severity="error",
                                                file=sf,
                                                line=sln,
                                                col=scol,
                                                symbol=sym,
                                                message=(
                                                    f"Non-returning dispatch branch in '{fn_name}' falls through "
                                                    f"into select_sz12_dram_pso() / legacy dispatch (S-0085#1)"
                                                ),
                                                snippet=_node_line_snippet(file_cache, sf, sln),
                                            )
                                        )
        if node.get("kind") != "CompoundStmt":
            continue
        saw_compute = False
        last_barrier = ""
        for stmt in node.get("inner") or []:
            if not isinstance(stmt, dict):
                continue
            for kind, name, ef, eln, ecol in _stmt_events(stmt, f, ln):
                if kind == "compute":
                    saw_compute = True
                    last_barrier = ""
                elif kind == "device_barrier":
                    last_barrier = "device_barrier"
                elif kind == "blit_barrier":
                    last_barrier = "blit_barrier"
                elif kind == "blit":
                    if saw_compute and last_barrier == "device_barrier" and _norm_path(ef) in target_files:
                        key = (_norm_path(ef), eln, ecol, name)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                Finding(
                                    rule="AST-14",
                                    severity="error",
                                    file=ef,
                                    line=eln,
                                    col=ecol,
                                    symbol=f"blit_after_device_barrier::{name}",
                                    message=(
                                        f"'{name}' after compute dispatch is preceded only by emit_device_barrier; "
                                        f"use emit_blit_dispatch_barrier (W4-10)"
                                    ),
                                    snippet=_node_line_snippet(file_cache, ef, eln),
                                )
                            )
                    saw_compute = False
                    last_barrier = ""
    return findings


def _stmt_always_exits(stmt: dict[str, Any]) -> bool:
    """Return True if stmt ends unconditionally in return/continue/break/goto/throw."""
    k = stmt.get("kind")
    if k in ("ReturnStmt", "ContinueStmt", "BreakStmt", "GotoStmt", "CXXThrowExpr"):
        return True
    if k == "CompoundStmt":
        stmts = [s for s in (stmt.get("inner") or []) if isinstance(s, dict)]
        return bool(stmts) and _stmt_always_exits(stmts[-1])
    if k == "IfStmt":
        inner = stmt.get("inner") or []
        if len(inner) >= 3 and isinstance(inner[1], dict) and isinstance(inner[2], dict):
            return _stmt_always_exits(inner[1]) and _stmt_always_exits(inner[2])
    return False


def _collect_dispatch_targets(stmt: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    for sn, _, _, _, _ in _iter_ast(stmt):
        k = sn.get("kind")
        if k in ("CallExpr", "CXXMemberCallExpr"):
            cn, _ = _extract_callee_name_and_id(sn)
            if (cn.startswith("encode_") and cn.endswith("_mtl4")) or cn == "select_sz12_dram_pso":
                targets.add(cn)
        elif k == "ObjCMessageExpr" and sn.get("selector") == "setComputePipelineState:":
            for a in sn.get("inner") or []:
                if isinstance(a, dict):
                    for an in _collect_decl_names(a):
                        if an.startswith("pso_") or an.endswith("_pso"):
                            targets.add(an)
    return targets


def _check_ast15(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-15: Non-returning fall-through duplicate compute dispatch (W4-15)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        # S-0085#1: Also flag any non-returning if-block before `select_sz12_dram_pso(...)` inside encode_p7_lm_head*
        if node.get("kind") in ("FunctionDecl", "CXXMethodDecl"):
            fn_name = str(node.get("name") or "")
            if fn_name in ("encode_p7_lm_head", "encode_p7_lm_head_mtl4"):
                body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
                if body is not None:
                    bstmts = [s for s in (body.get("inner") or []) if isinstance(s, dict)]
                    sel_idx = -1
                    for idx, st in enumerate(bstmts):
                        if "select_sz12_dram_pso" in _collect_decl_names(st):
                            sel_idx = idx
                            break
                    if sel_idx > 0:
                        for st in bstmts[:sel_idx]:
                            if st.get("kind") == "IfStmt":
                                dt = _collect_dispatch_targets(st)
                                if dt and not _stmt_always_exits(st):
                                    sf, sln, scol = _loc_info(st, f)
                                    if sln <= 0:
                                        sln = ln
                                    sym = f"lm_head_fallthrough::{fn_name}"
                                    key = (_norm_path(sf), sln, scol, sym)
                                    if key not in seen:
                                        seen.add(key)
                                        findings.append(
                                            Finding(
                                                rule="AST-15",
                                                severity="error",
                                                file=sf,
                                                line=sln,
                                                col=scol,
                                                symbol=sym,
                                                message=(
                                                    f"Non-returning dispatch branch in '{fn_name}' falls through "
                                                    f"into select_sz12_dram_pso() / legacy dispatch (S-0085#1)"
                                                ),
                                                snippet=_node_line_snippet(file_cache, sf, sln),
                                            )
                                        )
        if node.get("kind") != "CompoundStmt":
            continue
        stmts = [s for s in (node.get("inner") or []) if isinstance(s, dict)]
        for i, st in enumerate(stmts):
            if st.get("kind") != "IfStmt":
                continue
            inner = st.get("inner") or []
            if len(inner) < 2 or not isinstance(inner[1], dict):
                continue
            branches = [inner[1]]
            if len(inner) >= 3 and isinstance(inner[2], dict):
                branches.append(inner[2])
            non_ret_targets: set[str] = set()
            for br in branches:
                if not _stmt_always_exits(br):
                    non_ret_targets |= _collect_dispatch_targets(br)
            if not non_ret_targets:
                continue
            # Check following sibling statements in same block for duplicate dispatch target
            for nxt in stmts[i + 1:]:
                nxt_targets = _collect_dispatch_targets(nxt)
                dup = sorted(non_ret_targets & nxt_targets)
                if dup:
                    nf, nln, ncol = _loc_info(nxt, f)
                    if nln <= 0:
                        nln = ln
                    if _norm_path(nf) in target_files:
                        sym = f"dup_dispatch::{dup[0]}"
                        key = (_norm_path(nf), nln, ncol, sym)
                        if key not in seen:
                            seen.add(key)
                            findings.append(
                                Finding(
                                    rule="AST-15",
                                    severity="error",
                                    file=nf,
                                    line=nln,
                                    col=ncol,
                                    symbol=sym,
                                    message=(
                                        f"Fall-through duplicate dispatch of '{dup[0]}' after non-returning "
                                        f"if/else branch (W4-15)"
                                    ),
                                    snippet=_node_line_snippet(file_cache, nf, nln),
                                )
                            )
                    break
                # Stop scanning past an unconditional return
                if _stmt_always_exits(nxt):
                    break
    return findings


def _check_ast16(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-16: Verify commit Engram token-map & image_mask_u64 wiring (S-0252#3)."""
    findings: list[Finding] = []
    required_commit_fields = ("token_map_ptr", "token_map_len", "comp_pad_id")

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")

        commit_vars: dict[str, tuple[str, int, int]] = {}
        stage_hdr_vars: dict[str, tuple[str, int, int]] = {}
        assigned_members: dict[str, set[str]] = {}

        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            k = bn.get("kind")
            if k == "VarDecl" and bn.get("name"):
                vt = _raw_qual_type(bn)
                vnm = str(bn["name"])
                if "V41VerifyCommitArgs" in vt:
                    commit_vars[vnm] = (bf, bln, bcol)
                elif "V41VerifyStageSlotHeader" in vt:
                    stage_hdr_vars[vnm] = (bf, bln, bcol)
            elif k == "BinaryOperator" and bn.get("opcode") == "=":
                bi = bn.get("inner") or []
                if len(bi) == 2:
                    lhs = _unwrap_all_casts(bi[0])
                    if lhs.get("kind") == "ArraySubscriptExpr":
                        ai = lhs.get("inner") or []
                        if ai:
                            lhs = _unwrap_all_casts(ai[0])
                    if lhs.get("kind") == "MemberExpr":
                        mname = str(lhs.get("name") or "")
                        li = lhs.get("inner") or []
                        base_key = _extract_buffer_leaf_name(_extract_buffer_key(li[0])) if li else ""
                        if base_key and mname:
                            assigned_members.setdefault(base_key, set()).add(mname)

        for vnm, (vf, vln, vcol) in sorted(commit_vars.items()):
            seen_m = assigned_members.get(vnm, set())
            missing = [mf for mf in required_commit_fields if mf not in seen_m]
            if missing and _norm_path(vf) in target_files:
                findings.append(
                    Finding(
                        rule="AST-16",
                        severity="error",
                        file=vf,
                        line=vln,
                        col=vcol,
                        symbol=f"{fname}::{vnm}",
                        message=(
                            f"V41VerifyCommitArgs '{vnm}' in '{fname}' omits required Engram "
                            f"token-map field(s): {', '.join(missing)} (S-0252#3)"
                        ),
                        snippet=_node_line_snippet(file_cache, vf, vln),
                    )
                )

        for vnm, (vf, vln, vcol) in sorted(stage_hdr_vars.items()):
            seen_m = assigned_members.get(vnm, set())
            if "token_ids" in seen_m and "image_mask_u64" not in seen_m and _norm_path(vf) in target_files:
                findings.append(
                    Finding(
                        rule="AST-16",
                        severity="error",
                        file=vf,
                        line=vln,
                        col=vcol,
                        symbol=f"{fname}::{vnm}.image_mask_u64",
                        message=(
                            f"V41VerifyStageSlotHeader '{vnm}' in '{fname}' populates token_ids "
                            f"without setting image_mask_u64 (S-0252#3)"
                        ),
                        snippet=_node_line_snippet(file_cache, vf, vln),
                    )
                )
    return findings


def _check_ast17(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-17: Dense GEMV dispatch geometry & B-cap check (S-0109#1/#2)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    b3_capped_psos = {"p_gemv_n4_4sg_bn", "p_gemv_wqb_rope_bn"}

    def _has_lit(node: dict[str, Any], val: str) -> bool:
        for sn, _, _, _, _ in _iter_ast(node):
            if sn.get("kind") == "IntegerLiteral" and str(sn.get("value")) == val:
                return True
        return False

    def _cond_allows_b_gt_3(cond: dict[str, Any]) -> bool:
        """Return True if condition explicitly checks B <= 4/5/6.. or B > 3, or lacks B <= 3 cap."""
        for sn, _, _, _, _ in _iter_ast(cond):
            if sn.get("kind") == "BinaryOperator" and sn.get("opcode") in ("<=", "<"):
                bi = sn.get("inner") or []
                if len(bi) == 2 and "B" in _collect_decl_names(bi[0]):
                    rhs = _unwrap_all_casts(bi[1])
                    if rhs.get("kind") == "IntegerLiteral":
                        try:
                            v = int(str(rhs.get("value") or "0"))
                            op = sn.get("opcode")
                            if (op == "<=" and v <= 3) or (op == "<" and v <= 4):
                                return False
                            if (op == "<=" and v > 3) or (op == "<" and v > 4):
                                return True
                        except ValueError:
                            pass
        return True

    def walk_stmt(node: dict[str, Any], active_cond: dict[str, Any] | None, cur_file: str, cur_line: int) -> None:
        f, ln, col = _loc_info(node, cur_file)
        if ln <= 0:
            ln = cur_line
        k = node.get("kind")
        nf = _norm_path(f) if f else ""

        if k == "IfStmt":
            inner = node.get("inner") or []
            if len(inner) >= 2 and isinstance(inner[0], dict):
                walk_stmt(inner[1], inner[0], f, ln)
                if len(inner) >= 3 and isinstance(inner[2], dict):
                    walk_stmt(inner[2], active_cond, f, ln)
                return

        if k == "CompoundStmt" and nf in target_files:
            stmts = [s for s in (node.get("inner") or []) if isinstance(s, dict)]
            # Track p_gemv_n32_8sg_b1 geometry in this block
            saw_n32_b1 = False
            n32_loc = (f, ln, col)
            saw_grid_32 = False
            saw_tg_256 = False
            for st in stmts:
                sf, sln, scol = _loc_info(st, f)
                if sln <= 0:
                    sln = ln
                st_names = _collect_decl_names(st)
                if "p_gemv_n32_8sg_b1" in st_names:
                    saw_n32_b1 = True
                    n32_loc = (sf, sln, scol)
                if "grid_x" in st_names and "N" in st_names and _has_lit(st, "31") and _has_lit(st, "32"):
                    saw_grid_32 = True
                if "tg_threads" in st_names and _has_lit(st, "256"):
                    saw_tg_256 = True
                # Check B<=3 capped PSOs inside this branch
                hit_b3 = sorted(st_names & b3_capped_psos)
                if hit_b3:
                    # Ignore struct field initializers / PSO loading calls
                    st_kind = st.get("kind")
                    if st_kind == "BinaryOperator" and st.get("opcode") == "=":
                        allows = _cond_allows_b_gt_3(active_cond) if active_cond is not None else True
                        if allows and _norm_path(sf) in target_files:
                            sym = f"gemv_bcap::{hit_b3[0]}"
                            key = (_norm_path(sf), sln, scol, sym)
                            if key not in seen:
                                seen.add(key)
                                findings.append(
                                    Finding(
                                        rule="AST-17",
                                        severity="error",
                                        file=sf,
                                        line=sln,
                                        col=scol,
                                        symbol=sym,
                                        message=(
                                            f"B<=3 shader '{hit_b3[0]}' dispatched without explicit B<=3 guard "
                                            f"or inside B>3 branch (S-0109#2)"
                                        ),
                                        snippet=_node_line_snippet(file_cache, sf, sln),
                                    )
                                )
            if saw_n32_b1 and saw_grid_32 and saw_tg_256:
                nf_f, nf_ln, nf_col = n32_loc
                if _norm_path(nf_f) in target_files:
                    sym = "gemv_geom::p_gemv_n32_8sg_b1"
                    key = (_norm_path(nf_f), nf_ln, nf_col, sym)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                rule="AST-17",
                                severity="error",
                                file=nf_f,
                                line=nf_ln,
                                col=nf_col,
                                symbol=sym,
                                message=(
                                    "p_gemv_n32_8sg_b1 paired with grid_x=(N+31u)/32u and tg_threads=256u; "
                                    "must use plan.rows_per_tg & plan.tg_threads (S-0109#1)"
                                ),
                                snippet=_node_line_snippet(file_cache, nf_f, nf_ln),
                            )
                        )

        for ch in node.get("inner") or []:
            if isinstance(ch, dict):
                walk_stmt(ch, active_cond, f, ln)

    for node, f, ln, _, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") in ("FunctionDecl", "CXXMethodDecl"):
            body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
            if body is not None:
                walk_stmt(body, None, f, ln)
    return findings


def _check_ast18(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-18: Unchecked commit_and_signal_q4(...) return value (S-0192#1)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        # Collect variables initialized/assigned from commit_and_signal_q4(...) and zero-checks on them.
        call_vars: dict[str, tuple[str, int, int]] = {}
        direct_calls: list[tuple[str, int, int]] = []
        checked_vars: set[str] = set()

        for bn, bf, bln, bcol, parents in _iter_ast(body, inherited_file=f, line_state=[ln]):
            k = bn.get("kind")
            if k in ("CallExpr", "CXXMemberCallExpr"):
                cname, _ = _extract_callee_name_and_id(bn)
                if cname == "commit_and_signal_q4":
                    # Check if directly compared against 0 / boolean-tested
                    if any(
                        p.get("kind") in ("IfStmt", "ConditionalOperator")
                        or (p.get("kind") == "BinaryOperator" and p.get("opcode") in ("==", "!=", ">", "<"))
                        for p in parents[-3:]
                    ):
                        continue
                    # Find enclosing VarDecl or assignment target
                    assigned = ""
                    for p in reversed(parents[-3:]):
                        if p.get("kind") == "VarDecl" and p.get("name"):
                            assigned = str(p["name"])
                            break
                        if p.get("kind") == "BinaryOperator" and p.get("opcode") == "=":
                            pi = p.get("inner") or []
                            if pi:
                                assigned = _extract_buffer_leaf_name(_extract_buffer_key(pi[0]))
                                break
                    if assigned:
                        call_vars[assigned] = (bf, bln, bcol)
                    else:
                        direct_calls.append((bf, bln, bcol))
            elif k == "BinaryOperator" and bn.get("opcode") in ("==", "!=", ">", "<"):
                bi = bn.get("inner") or []
                if len(bi) == 2 and (not _is_non_nil_rhs(bi[0]) or not _is_non_nil_rhs(bi[1])):
                    checked_vars |= _collect_decl_names(bn)
            elif k == "IfStmt":
                ii = bn.get("inner") or []
                if ii and isinstance(ii[0], dict):
                    checked_vars |= _collect_decl_names(ii[0])

        for vnm, (vf, vln, vcol) in sorted(call_vars.items()):
            if vnm in checked_vars or _norm_path(vf) not in target_files:
                continue
            sym = f"{fname}::commit_and_signal_q4->{vnm}"
            key = (_norm_path(vf), vln, vcol, sym)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule="AST-18",
                        severity="error",
                        file=vf,
                        line=vln,
                        col=vcol,
                        symbol=sym,
                        message=(
                            f"Return value '{vnm}' of commit_and_signal_q4() in '{fname}' is not checked "
                            f"for 0ULL before use (returns 0ULL when closing/not ready — S-0192#1)"
                        ),
                        snippet=_node_line_snippet(file_cache, vf, vln),
                    )
                )
        for df, dln, dcol in direct_calls:
            if _norm_path(df) not in target_files:
                continue
            sym = f"{fname}::commit_and_signal_q4"
            key = (_norm_path(df), dln, dcol, sym)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule="AST-18",
                        severity="error",
                        file=df,
                        line=dln,
                        col=dcol,
                        symbol=sym,
                        message=(
                            f"Unchecked return value of commit_and_signal_q4() in '{fname}' "
                            f"(returns 0ULL when closing/not ready — S-0192#1)"
                        ),
                        snippet=_node_line_snippet(file_cache, df, dln),
                    )
                )
    return findings


def _check_ast19(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-19: maxBufferBindCount vs kV41MaxBufferBindCount (31) and max atIndex:N (S-0125#1)."""
    findings: list[Finding] = []
    bind_sites: list[tuple[int, str, int, int]] = []
    max_at_index = -1
    max_at_loc = ("", 0, 0)

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        k = node.get("kind")
        if k == "PseudoObjectExpr":
            pchildren = [ch for ch in (node.get("inner") or []) if isinstance(ch, dict)]
            # Detect ObjC property assignment: `atd.maxBufferBindCount = N;`
            # Clang encodes it as PseudoObjectExpr[BinaryOperator(=, ObjCPropertyRefExpr), OpaqueValueExpr(atd), OpaqueValueExpr(N), ObjCMessageExpr(setMaxBufferBindCount:)]
            is_bind_prop = False
            for pch in pchildren:
                if pch.get("kind") == "ObjCMessageExpr" and pch.get("selector") == "setMaxBufferBindCount:":
                    is_bind_prop = True
                    break
            if is_bind_prop:
                for pch in pchildren:
                    if pch.get("kind") == "OpaqueValueExpr":
                        oi = pch.get("inner") or []
                        if oi and isinstance(oi[0], dict):
                            lit = _unwrap_all_casts(oi[0])
                            if lit.get("kind") == "IntegerLiteral":
                                try:
                                    val = int(str(lit.get("value") or "0"))
                                    bind_sites.append((val, f, ln, col))
                                    break
                                except ValueError:
                                    pass
        elif k == "ObjCMessageExpr":
            sel = str(node.get("selector") or "")
            if sel == "setMaxBufferBindCount:":
                # In Clang ObjC AST, `inner[0]` is receiver (`atd`) and `inner[1]` is value (`20`).
                args = [ch for ch in (node.get("inner") or []) if isinstance(ch, dict)]
                for a in args[1:]:
                    lit = _unwrap_all_casts(a)
                    if lit.get("kind") == "IntegerLiteral":
                        try:
                            val = int(str(lit.get("value") or "0"))
                            bind_sites.append((val, f, ln, col))
                        except ValueError:
                            pass
            elif "atIndex:" in sel:
                args = [ch for ch in (node.get("inner") or []) if isinstance(ch, dict)]
                if len(args) >= 2:
                    lit = _unwrap_all_casts(args[-1])
                    if lit.get("kind") == "IntegerLiteral":
                        try:
                            idx_val = int(str(lit.get("value") or "0"))
                            if idx_val > max_at_index:
                                max_at_index = idx_val
                                max_at_loc = (f, ln, col)
                        except ValueError:
                            pass
        elif k == "BinaryOperator" and node.get("opcode") == "=":
            bi = node.get("inner") or []
            if len(bi) == 2 and "maxBufferBindCount" in _collect_decl_names(bi[0]):
                lit = _unwrap_all_casts(bi[1])
                if lit.get("kind") == "IntegerLiteral":
                    try:
                        val = int(str(lit.get("value") or "0"))
                        bind_sites.append((val, f, ln, col))
                    except ValueError:
                        pass
            elif len(bi) == 2 and bi[0].get("kind") == "ObjCPropertyRefExpr" and bi[0].get("name") == "maxBufferBindCount":
                lit = _unwrap_all_casts(bi[1])
                if lit.get("kind") == "IntegerLiteral":
                    try:
                        val = int(str(lit.get("value") or "0"))
                        bind_sites.append((val, f, ln, col))
                    except ValueError:
                        pass

    for val, bf, bln, bcol in bind_sites:
        base_f = Path(bf).name
        is_critical_table = base_f in ("v41_integrated_forward.mm", "dspark_q4_dispatch.mm") or (
            max_at_index >= val
        )
        if val < 31 and is_critical_table:
            if max_at_index >= val:
                msg = (
                    f"maxBufferBindCount={val} is <= max reachable atIndex:{max_at_index} "
                    f"({Path(max_at_loc[0]).name}:{max_at_loc[1]}) — must be >= kV41MaxBufferBindCount (31) (S-0125#1)"
                )
            else:
                msg = (
                    f"maxBufferBindCount={val} < kV41MaxBufferBindCount (31) in {base_f} "
                    f"(risk of out-of-bounds setAddress:atIndex: — S-0125#1)"
                )
            findings.append(
                Finding(
                    rule="AST-19",
                    severity="error",
                    file=bf,
                    line=bln,
                    col=bcol,
                    symbol=f"maxBufferBindCount={val}",
                    message=msg,
                    snippet=_node_line_snippet(file_cache, bf, bln),
                )
            )
    return findings


def _check_ast20(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-20: safe_addr() / dummy_buf writable output binding without unconditional non-null guard (S-0125#3)."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")

        # Collect variables unconditionally guarded at top level of the function body:
        # ONLY walk through `||` (disjunction); NEVER treat `flag && (x == 0ULL)` as unconditional!
        uncond_guarded: set[str] = set()

        def _collect_disjunctive_zero_guards(expr: dict[str, Any]) -> None:
            e = _unwrap_all_casts(expr)
            if e.get("kind") == "BinaryOperator":
                op = e.get("opcode")
                bi = e.get("inner") or []
                if op == "||" and len(bi) == 2:
                    _collect_disjunctive_zero_guards(bi[0])
                    _collect_disjunctive_zero_guards(bi[1])
                elif op == "==" and len(bi) == 2:
                    if not _is_non_nil_rhs(bi[0]) or not _is_non_nil_rhs(bi[1]):
                        uncond_guarded.update(_collect_decl_names(e))

        for st in body.get("inner") or []:
            if not isinstance(st, dict) or st.get("kind") != "IfStmt":
                continue
            ii = st.get("inner") or []
            if len(ii) < 2 or not isinstance(ii[0], dict) or not isinstance(ii[1], dict):
                continue
            if not _stmt_always_exits(ii[1]):
                continue
            _collect_disjunctive_zero_guards(ii[0])

        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if _norm_path(bf) not in target_files:
                continue
            if bn.get("kind") != "ObjCMessageExpr":
                continue
            sel = str(bn.get("selector") or "")
            if not sel.startswith("setAddress:"):
                continue
            bnames = _collect_decl_names(bn)
            if not (bnames & {"safe_addr", "dummy_buf"}):
                continue
            out_vars = sorted(
                nm for nm in bnames
                if ("_out" in nm or nm.endswith("_dst") or nm.endswith("_output")) and nm not in uncond_guarded
            )
            if out_vars:
                sym = f"{fname}::safe_addr({out_vars[0]})"
                key = (_norm_path(bf), bln, bcol, sym)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        Finding(
                            rule="AST-20",
                            severity="error",
                            file=bf,
                            line=bln,
                            col=bcol,
                            symbol=sym,
                            message=(
                                f"Writable output '{out_vars[0]}' bound via safe_addr()/dummy_buf in '{fname}' "
                                f"without an unconditional non-null guard outside needs_kernel1b (S-0125#3)"
                            ),
                            snippet=_node_line_snippet(file_cache, bf, bln),
                        )
                    )
    return findings


def _check_ast21(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-21: UP3-P9 Engram scale-invariant check (es < 116u || es > 123u) in upload functions (S-0085#2)."""
    findings: list[Finding] = []
    target_upload_funcs = {"upload_from_host_chunked", "upload_streaming_slab_from_disk"}
    seen_funcs: list[tuple[str, str, int, int, bool]] = []

    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        fname = str(node.get("name") or "")
        if fname not in target_upload_funcs:
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        saw_116 = False
        saw_123 = False
        for bn, _, _, _, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if bn.get("kind") == "IntegerLiteral":
                v = str(bn.get("value") or "")
                if v == "116":
                    saw_116 = True
                elif v == "123":
                    saw_123 = True
        has_check = saw_116 and saw_123
        seen_funcs.append((fname, f, ln, col, has_check))

    if not seen_funcs:
        return findings
    for fname, ff, fln, fcol, has_check in seen_funcs:
        if not has_check:
            findings.append(
                Finding(
                    rule="AST-21",
                    severity="error",
                    file=ff,
                    line=fln,
                    col=fcol,
                    symbol=f"up3_p9_scale_check::{fname}",
                    message=(
                        f"'{fname}' is missing the UP3-P9 Engram scale-invariant check "
                        f"(es < 116u || es > 123u) (S-0085#2)"
                    ),
                    snippet=_node_line_snippet(file_cache, ff, fln),
                )
            )
    return findings


def _check_ast22(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-22: layer_uses_e2m3 initializer must exclude DenseOpKind::kGenericDense (S-0033#2)."""
    findings: list[Finding] = []
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "VarDecl" or node.get("name") != "layer_uses_e2m3":
            continue
        names = _collect_decl_names(node)
        if "kGenericDense" not in names:
            findings.append(
                Finding(
                    rule="AST-22",
                    severity="error",
                    file=f,
                    line=ln,
                    col=col,
                    symbol="layer_uses_e2m3",
                    message=(
                        "'layer_uses_e2m3' initializer does not exclude DenseOpKind::kGenericDense (S-0033#2)"
                    ),
                    snippet=_node_line_snippet(file_cache, f, ln),
                )
            )
    return findings


def _check_odr1_headers(
    header_files: list[Path],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """ODR-1a (D-0027#2): Flag #ifdef __OBJC__ / #if defined(__OBJC__) inside non-ObjC struct/class bodies."""
    findings: list[Finding] = []
    objc_if_re = re.compile(r"^\s*#\s*(?:ifdef\s+__OBJC__|if\s+defined\s*\(\s*__OBJC__\s*\)|if\s+__OBJC__)\b")
    pp_if_re = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
    pp_endif_re = re.compile(r"^\s*#\s*endif\b")
    record_open_re = re.compile(r"\b(?:struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")

    for hp in header_files:
        try:
            text = hp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(hp)] = lines

        objc_stack: list[bool] = []  # True if this #if/#ifdef frame is an __OBJC__ guard
        brace_depth = 0
        # Stack of (record_name, entry_brace_depth, opened_under_objc)
        record_stack: list[tuple[str, int, bool]] = []
        pending_record: str | None = None
        in_block_comment = False

        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            # Strip comments naively for brace/keyword tracking
            s = raw_line
            if in_block_comment:
                if "*/" in s:
                    s = s.split("*/", 1)[1]
                    in_block_comment = False
                else:
                    continue
            s = re.sub(r"/\*.*?\*/", "", s)
            if "/*" in s:
                s = s.split("/*", 1)[0]
                in_block_comment = True
            s = s.split("//", 1)[0]

            if pp_if_re.match(stripped):
                is_objc = bool(objc_if_re.match(stripped))
                if is_objc and record_stack:
                    rec_name, _, opened_under_objc = record_stack[-1]
                    if not opened_under_objc:
                        findings.append(
                            Finding(
                                rule="ODR-1",
                                severity="error",
                                file=str(hp),
                                line=idx,
                                col=1,
                                symbol=f"ODR::{rec_name}",
                                message=(
                                    f"'{stripped}' inside non-ObjC struct/class '{rec_name}' causes "
                                    f"C++20 vs ObjC++ ABI/layout ODR mismatch (D-0027#2)"
                                ),
                                snippet=stripped[:200],
                            )
                        )
                objc_stack.append(is_objc)
                continue
            if pp_endif_re.match(stripped):
                if objc_stack:
                    objc_stack.pop()
                continue
            if stripped.startswith("#"):
                continue

            # Track struct/class opening (ignore forward declarations ending with `;`)
            m = record_open_re.search(s)
            if m and "enum class" not in s and "typename" not in s and "friend " not in s:
                cand = m.group(1)
                if "{" in s[m.end():]:
                    pending_record = cand
                elif not s.rstrip().endswith(";"):
                    pending_record = cand

            for ch in s:
                if ch == "{":
                    brace_depth += 1
                    if pending_record is not None:
                        record_stack.append((pending_record, brace_depth, any(objc_stack)))
                        pending_record = None
                elif ch == "}":
                    if record_stack and brace_depth == record_stack[-1][1]:
                        record_stack.pop()
                    if brace_depth > 0:
                        brace_depth -= 1
            if ";" in s and pending_record is not None:
                pending_record = None
    return findings


def _run_odr1_layout_probe(
    clangpp: str,
    native_root: Path,
    sdk_path: Path | None,
) -> list[Finding]:
    """ODR-1b (D-0027#2): Compile paired C++20 vs ObjC++ probes checking sizeof/alignof/triviality."""
    import tempfile

    probe_specs = [
        ("statepool/state_pool.h", "omlx::v41::SlabSnapshot"),
        ("statepool/state_pool.h", "omlx::v41::StatePoolConfig"),
        ("statepool/state_pool.h", "omlx::v41::StatePoolMetrics"),
        ("include/v41_metal41_abi.h", "V41CycleReadout"),
        ("include/v41_metal41_abi.h", "UnifiedStepMeta"),
    ]
    present = [(h, t) for h, t in probe_specs if (native_root / h).is_file()]
    if not present:
        return []

    findings: list[Finding] = []
    inc_flags = [
        f"-I{native_root / 'include'}",
        f"-I{native_root / 'runtime'}",
        f"-I{native_root / 'statepool'}",
        f"-I{native_root}",
    ]
    if sdk_path is not None:
        inc_flags.extend(["-isysroot", str(sdk_path)])

    with tempfile.TemporaryDirectory(prefix="odr1_probe_") as td:
        tdir = Path(td)
        for rel_hdr, qtype in present:
            safe_name = qtype.replace("::", "_")
            hdr_path = native_root / rel_hdr
            src_code = (
                f'#include "{hdr_path}"\n'
                "#include <cstdio>\n"
                "#include <type_traits>\n"
                "int main() {\n"
                f"  std::printf(\"%zu %zu %d\\n\", sizeof({qtype}), alignof({qtype}), "
                f"int(std::is_trivially_destructible_v<{qtype}>));\n"
                "  return 0;\n"
                "}\n"
            )
            results: dict[str, tuple[int, int, int]] = {}
            for lang, fname, extra, hdr_prefix in (
                ("c++20", f"{safe_name}.cpp", ["-x", "c++"], ""),
                (
                    "objc++",
                    f"{safe_name}.mm",
                    ["-x", "objective-c++", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal"],
                    "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n",
                ),
            ):
                sp = tdir / fname
                bp = tdir / f"{safe_name}_{lang.replace('+', 'p')}"
                sp.write_text(hdr_prefix + src_code, encoding="utf-8")
                cproc = subprocess.run(
                    [clangpp, "-std=c++20", *extra, *inc_flags, "-Wno-everything", str(sp), "-o", str(bp)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if cproc.returncode != 0:
                    continue
                rproc = subprocess.run([str(bp)], capture_output=True, text=True, check=False, timeout=10)
                if rproc.returncode == 0:
                    parts = rproc.stdout.strip().split()
                    if len(parts) == 3:
                        results[lang] = (int(parts[0]), int(parts[1]), int(parts[2]))

            if "c++20" in results and "objc++" in results and results["c++20"] != results["objc++"]:
                c_sz, c_al, c_td = results["c++20"]
                o_sz, o_al, o_td = results["objc++"]
                findings.append(
                    Finding(
                        rule="ODR-1",
                        severity="error",
                        file=str(hdr_path),
                        line=0,
                        col=0,
                        symbol=f"ODR_LAYOUT::{qtype}",
                        message=(
                            f"Dual-language ABI mismatch for '{qtype}': "
                            f"C++20(sizeof={c_sz}, alignof={c_al}, trivially_destructible={c_td}) != "
                            f"ObjC++(sizeof={o_sz}, alignof={o_al}, trivially_destructible={o_td}) (D-0027#2)"
                        ),
                    )
                )
    return findings


def _is_padding_field(name: str) -> bool:
    low = name.lower()
    return low.startswith(("_pad", "pad", "_reserved", "reserved"))


def _collect_ast23_facts(
    ast_root: dict[str, Any],
    target_files: set[str],
) -> tuple[dict[str, dict[str, tuple[str, int, int]]], set[str]]:
    """AST-23 (D-0027#3): Collect *Config struct non-padding fields and referenced MemberExpr names."""
    config_fields: dict[str, dict[str, tuple[str, int, int]]] = {}
    records = _collect_record_fields(ast_root, lambda r, q: r.endswith("Config") and len(r) > 6)
    for qname, fields in records.items():
        if not fields:
            continue
        # Only track *Config structs defined in our target_files (or project headers)
        fmap: dict[str, tuple[str, int, int]] = {}
        for fld in fields:
            fn = fld["name"]
            if not fn or _is_padding_field(fn):
                continue
            ff = fld["file"]
            if ff and any(ff.startswith(pref) for pref in SYSTEM_HEADER_PREFIXES):
                continue
            if target_files and _norm_path(ff) not in target_files and not str(ff).endswith(".h"):
                continue
            fmap[fn] = (ff, fld["line"], fld["col"])
        if fmap:
            config_fields[qname] = fmap

    referenced_members: set[str] = set()
    for node, _, _, _, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") == "MemberExpr" and node.get("name"):
            referenced_members.add(str(node["name"]))
    return config_fields, referenced_members


def _check_ast24(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-24 (D-0001#1): Flag chained double-find_last_of('/') parent-directory stripping."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "CompoundStmt":
            continue
        hits: list[tuple[str, int, int]] = []
        for stmt in node.get("inner") or []:
            if not isinstance(stmt, dict):
                continue
            for bn, bf, bln, bcol, _ in _iter_ast(stmt, inherited_file=f, line_state=[ln]):
                if bn.get("kind") == "CXXMemberCallExpr":
                    cname, _ = _extract_callee_name_and_id(bn)
                    if cname == "find_last_of":
                        # Check if arg is char literal `'/'` (value 47) or string literal `"/"`
                        args = (bn.get("inner") or [])[1:]
                        is_slash = False
                        for a in args:
                            if not isinstance(a, dict):
                                continue
                            lit = _unwrap_all_casts(a)
                            if lit.get("kind") == "CharacterLiteral" and str(lit.get("value")) == "47":
                                is_slash = True
                                break
                            if lit.get("kind") == "StringLiteral" and str(lit.get("value") or "").strip('"') == "/":
                                is_slash = True
                                break
                        if is_slash and _norm_path(bf) in target_files:
                            hits.append((bf, bln, bcol))
        if len(hits) >= 2:
            # Flag the second chained find_last_of('/')
            hf, hln, hcol = hits[1]
            sym = "double_find_last_of_slash"
            key = (_norm_path(hf), hln, hcol, sym)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule="AST-24",
                        severity="warning",
                        file=hf,
                        line=hln,
                        col=hcol,
                        symbol=sym,
                        message=(
                            f"Chained double find_last_of('/') in same block (first at line {hits[0][1]}); "
                            f"breaks 1-component relative and double-slash paths — use std::filesystem::path (D-0001#1)"
                        ),
                        snippet=_node_line_snippet(file_cache, hf, hln),
                    )
                )
    return findings


def _collect_metal_kernel_names(native_root: Path) -> set[str]:
    """Collect all `kernel void <name>` and `[[host_name("<name>")]]` names in shaders/*.metal."""
    names: set[str] = set()
    shaders_dir = native_root / "shaders"
    if not shaders_dir.is_dir():
        return names
    kv_re = re.compile(r"\bkernel\s+(?:void|[\w:<>]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    hn_re = re.compile(r'\[\[\s*host_name\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\)\s*\]\]')
    for mp in sorted(shaders_dir.glob("*.metal")):
        try:
            text = mp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        names.update(kv_re.findall(text))
        names.update(hn_re.findall(text))
    return names


def _check_ast25_dispatchers(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_pairs: list[tuple[Path, Path]] | None = None,
) -> list[Finding]:
    """AST-25 (D-0023#1/#2/#3/#7): Uninitialized pso_* members & missing .metal kernel cross-check."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, str]] = set()
    metal_kernels = _collect_metal_kernel_names(native_root)

    # Collect (header_path, mm_path) dispatcher pairs
    pairs: list[tuple[Path, Path]] = []
    if explicit_pairs is not None:
        pairs = explicit_pairs
    else:
        for mm_path in sorted(native_root.rglob("*.mm")):
            parts = set(mm_path.parts)
            if parts & EXCLUDED_DIRS or "probes" in parts:
                continue
            hdr = mm_path.with_suffix(".h")
            pairs.append((hdr if hdr.is_file() else Path(), mm_path))

    pso_decl_re = re.compile(r"id\s*<\s*MTLComputePipelineState\s*>\s+(pso_[A-Za-z0-9_]+)\b")
    loader_str_re = re.compile(
        r'\b(?:make_pso|compile_pso)\s*\([^;\n]*?"([A-Za-z_][A-Za-z0-9_]*)"'
        r'|newFunctionWithName\s*:\s*@"([A-Za-z_][A-Za-z0-9_]*)"'
    )

    for hdr_path, mm_path in pairs:
        try:
            mm_text = mm_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        mm_lines = mm_text.splitlines()
        file_cache[str(mm_path)] = mm_lines

        # AST-25a: Check every `pso_*` declared in header is assigned or passed to a loader in .mm
        if hdr_path and hdr_path.is_file():
            try:
                hdr_lines = hdr_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                hdr_lines = []
            file_cache[str(hdr_path)] = hdr_lines
            for idx, raw_line in enumerate(hdr_lines, start=1):
                code = raw_line.split("//", 1)[0]
                m = pso_decl_re.search(code)
                if not m:
                    continue
                pname = m.group(1)
                # Strip any direct assignment to `nil` when counting real initialization
                init_pat = re.compile(
                    rf"\b{re.escape(pname)}\s*(?:\[[^\]]+\])?\s*=(?!=)\s*(?!nil\b|nullptr\b)"
                    rf"|\bload\s*\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*(?:->|\.))?{re.escape(pname)}\b"
                    rf"|\bcompile_pso\s*\([^;\n]*\b{re.escape(pname)}\b"
                    rf"|\bmake_pso\s*\([^;\n]*\b{re.escape(pname)}\b"
                    rf"|\bregister_pso\s*\([^;\n]*\b{re.escape(pname)}\b"
                )
                if not init_pat.search(mm_text):
                    key = (_norm_path(str(hdr_path)), idx, f"uninit_pso::{pname}")
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                rule="AST-25",
                                severity="error",
                                file=str(hdr_path),
                                line=idx,
                                col=m.start(1) + 1,
                                symbol=f"uninit_pso::{pname}",
                                message=(
                                    f"PSO member '{pname}' declared in {hdr_path.name} is never "
                                    f"initialized/loaded in {mm_path.name} (D-0023#1/#2/#3/#7)"
                                ),
                                snippet=raw_line.strip()[:200],
                            )
                        )

        # AST-25b: Cross-check literal kernel names against shaders/*.metal
        if metal_kernels:
            for idx, raw_line in enumerate(mm_lines, start=1):
                code = raw_line.split("//", 1)[0]
                for km in loader_str_re.finditer(code):
                    kname = km.group(1) or km.group(2) or ""
                    if not kname or kname in metal_kernels:
                        continue
                    key = (_norm_path(str(mm_path)), idx, f"missing_kernel::{kname}")
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                rule="AST-25",
                                severity="error",
                                file=str(mm_path),
                                line=idx,
                                col=km.start() + 1,
                                symbol=f"missing_kernel::{kname}",
                                message=(
                                    f"Kernel name '{kname}' loaded in {mm_path.name} is not defined "
                                    f"in shaders/*.metal (D-0023#1/#2/#3/#7)"
                                ),
                                snippet=raw_line.strip()[:200],
                            )
                        )
    return findings


def _check_ast26(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-26 (D-0023#1/#5/#7): Flag (void)<param>; discarded parameters inside encode_* methods."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        fname = str(node.get("name") or "")
        if not fname.startswith("encode_"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if _norm_path(bf) not in target_files:
                continue
            if bn.get("kind") != "CStyleCastExpr" or _raw_qual_type(bn).strip() != "void":
                continue
            inner = bn.get("inner") or []
            if not inner or not isinstance(inner[0], dict):
                continue
            expr = _unwrap_expr(inner[0])
            while expr.get("kind") == "ImplicitCastExpr" and expr.get("castKind") == "LValueToRValue":
                ei = expr.get("inner") or []
                if ei and isinstance(ei[0], dict):
                    expr = _unwrap_expr(ei[0])
                else:
                    break
            if expr.get("kind") != "DeclRefExpr":
                continue
            ref = expr.get("referencedDecl") or {}
            if ref.get("kind") != "ParmVarDecl":
                continue
            pname = str(ref.get("name") or "")
            if not pname:
                continue
            sym = f"{fname}::(void){pname}"
            key = (_norm_path(bf), bln, bcol, sym)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule="AST-26",
                        severity="error",
                        file=bf,
                        line=bln,
                        col=bcol,
                        symbol=sym,
                        message=(
                            f"'(void){pname};' discards parameter '{pname}' inside '{fname}' "
                            f"(potential silent merge-drop bug — D-0023#1/#5/#7)"
                        ),
                        snippet=_node_line_snippet(file_cache, bf, bln),
                    )
                )
    return findings


def _check_ast27_external_set_pairing(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-27 (D-0021#1): Verify every reserve_external_set_slot has a matching release_external_set_slot."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".mm", ".cpp", ".h", ".hpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]

    reserve_re = re.compile(r"\breserve_external_set_slot\s*\(")
    release_re = re.compile(r"\brelease_external_set_slot\s*\(")
    # Match optional string tag argument like `"dspark"` or member handle in same call/file
    tag_re = re.compile(r'"([A-Za-z0-9_]+)"')

    reserves: list[tuple[Path, int, int, str, str]] = []
    release_files: set[str] = set()
    release_tags: set[str] = set()
    release_texts: dict[str, str] = {}

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines
        has_release = False
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            if release_re.search(code):
                has_release = True
                snippet = " ".join(lines[idx - 1 : min(len(lines), idx + 3)])
                for tm in tag_re.findall(snippet):
                    release_tags.add(tm)
            m = reserve_re.search(code)
            if m and fp.name != "residency_arena.h" and fp.name != "residency_arena.mm":
                # Ignore declaration lines (signature definitions with return type)
                if "bool reserve_external_set_slot" in code or "ExternalSetLease reserve_external_set_slot" in code:
                    continue
                snippet = " ".join(lines[idx - 1 : min(len(lines), idx + 4)])
                tags = tag_re.findall(snippet)
                tag = tags[0] if tags else ""
                reserves.append((fp, idx, m.start() + 1, tag, raw.strip()[:200]))
        if has_release:
            release_files.add(_norm_path(str(fp)))
            release_texts[_norm_path(str(fp))] = text

    for fp, ln, col, tag, snip in reserves:
        nf = _norm_path(str(fp))
        matched = False
        if nf in release_files:
            # If the reserve call specifies a literal owner tag, verify release references that tag or file releases
            if not tag or tag in release_texts.get(nf, ""):
                matched = True
        elif tag and tag in release_tags:
            matched = True
        if not matched:
            owner_lbl = tag or fp.stem
            findings.append(
                Finding(
                    rule="AST-27",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=col,
                    symbol=f"external_set_unreleased::{owner_lbl}",
                    message=(
                        f"reserve_external_set_slot({repr(tag) if tag else ''}) in {fp.name}:{ln} "
                        f"has no matching release_external_set_slot teardown path (D-0021#1)"
                    ),
                    snippet=snip,
                )
            )
    return findings


def _check_ast28_orphan_metal_kernels(
    native_root: Path,
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-28 (D-0021#2): List every kernel void / [[host_name]] in shaders/*.metal unreferenced by dispatchers."""
    findings: list[Finding] = []
    shaders_dir = native_root / "shaders"
    if not shaders_dir.is_dir():
        return findings

    kv_re = re.compile(r"\bkernel\s+(?:void|[\w:<>]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    hn_re = re.compile(r'\[\[\s*host_name\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\)\s*\]\]')

    # Collect all shader kernel definitions with exact file/line
    defs: dict[str, tuple[Path, int, str]] = {}
    for mp in sorted(shaders_dir.glob("*.metal")):
        try:
            lines = mp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(mp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            for m in kv_re.finditer(code):
                defs.setdefault(m.group(1), (mp, idx, raw.strip()[:200]))
            for m in hn_re.finditer(code):
                defs.setdefault(m.group(1), (mp, idx, raw.strip()[:200]))

    if not defs:
        return findings

    # Build combined identifier corpus across all non-probe host .mm/.cpp/.h files (excluding shaders/)
    host_tokens: set[str] = set()
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    for hp in sorted(native_root.rglob("*")):
        if not hp.is_file() or hp.suffix.lower() not in (".mm", ".cpp", ".h", ".hpp"):
            continue
        parts = set(hp.parts)
        if parts & EXCLUDED_DIRS or "probes" in parts or "shaders" in parts:
            continue
        try:
            txt = hp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        host_tokens.update(tok_re.findall(txt))

    for kname, (mp, ln, snip) in sorted(defs.items(), key=lambda kv: (str(kv[1][0]), kv[1][1])):
        if kname in host_tokens:
            continue
        findings.append(
            Finding(
                rule="AST-28",
                severity="warning",
                file=str(mp),
                line=ln,
                col=1,
                symbol=f"orphan_kernel::{kname}",
                message=(
                    f"Metal kernel '{kname}' defined in {mp.name}:{ln} is never referenced "
                    f"in any non-probe .mm/.cpp/.h dispatcher file (D-0021#2)"
                ),
                snippet=snip,
            )
        )
    return findings


def _check_ast29_quarantine_statics(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-29 (D-0060#3): Non-immortal function-local value statics in *quarantine* functions."""
    findings: list[Finding] = []
    non_trivial_re = re.compile(
        r"\b(?:std::)?(?:mutex|recursive_mutex|shared_mutex|condition_variable|"
        r"vector|unordered_map|map|unordered_set|set|deque|list|string|unique_ptr|shared_ptr)\b"
    )
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        fname = str(node.get("name") or "")
        if "quarantine" not in fname.lower():
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            if _norm_path(bf) not in target_files:
                continue
            if bn.get("kind") != "VarDecl" or bn.get("storageClass") != "static":
                continue
            vname = str(bn.get("name") or "")
            raw_t = _raw_qual_type(bn)
            desug_t = _qual_type(bn)
            # Immortal pointer/reference initialized via `new` is OK
            if "*" in raw_t or "&" in raw_t:
                continue
            if non_trivial_re.search(raw_t) or non_trivial_re.search(desug_t):
                findings.append(
                    Finding(
                        rule="AST-29",
                        severity="error",
                        file=bf,
                        line=bln,
                        col=bcol,
                        symbol=f"{fname}::static {vname}",
                        message=(
                            f"Non-immortal function-local static '{raw_t} {vname}' inside '{fname}'; "
                            f"use heap-allocated `static auto* p = new T()` so __cxa_atexit cannot destroy "
                            f"GPU-referenced objects during process exit (D-0060#3)"
                        ),
                        snippet=_node_line_snippet(file_cache, bf, bln),
                    )
                )
    return findings


def _check_ast30_abi_struct_redefs(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-30 (D-0050#2): Flag redefinition of canonical v41_metal41_abi.h structs in other files."""
    findings: list[Finding] = []
    abi_hdr = native_root / "include" / "v41_metal41_abi.h"
    if not abi_hdr.is_file():
        return findings

    try:
        abi_text = abi_hdr.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return findings

    # Collect top-level / canonical `struct <Name> { ... }` definitions in v41_metal41_abi.h
    struct_def_re = re.compile(
        r"\bstruct\s+(?:(?:alignas|V41_ALIGNAS)\s*\([^)]+\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^{;]+)?\{"
    )
    canonical_structs: set[str] = set()
    for raw in abi_text.splitlines():
        code = raw.split("//", 1)[0]
        for m in struct_def_re.finditer(code):
            nm = m.group(1)
            if len(nm) >= 5 and nm not in ("Impl", "Header", "Entry", "Params"):
                canonical_structs.add(nm)

    if not canonical_structs:
        return findings

    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".h", ".hpp", ".cpp", ".mm")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    abi_norm = _norm_path(str(abi_hdr))
    for fp in scan_files:
        if _norm_path(str(fp)) == abi_norm:
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            if "using " in code:
                continue
            for m in struct_def_re.finditer(code):
                nm = m.group(1)
                if nm in canonical_structs:
                    findings.append(
                        Finding(
                            rule="AST-30",
                            severity="error",
                            file=str(fp),
                            line=idx,
                            col=m.start(1) + 1,
                            symbol=f"abi_redef::{nm}",
                            message=(
                                f"Redefinition of canonical v41_metal41_abi.h struct '{nm}' in "
                                f"{fp.name}:{idx}; use `using ::{nm};` instead (D-0050#2)"
                            ),
                            snippet=raw.strip()[:200],
                        )
                    )
    return findings


def _check_ast31_ced_exact_propagation(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-31 (D-0056#2): Flag encode_gate_*/encode_mhc_*/encode_* calls dropping ced_exact inside ced_exact blocks."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "IfStmt":
            continue
        inner = node.get("inner") or []
        if len(inner) < 2 or not isinstance(inner[0], dict):
            continue
        branches = [b for b in inner[1:3] if isinstance(b, dict)]
        if len(branches) < 2:
            continue
        # Only inspect if/else blocks where at least one branch passes `ced_exact` to an encode_* call
        branch_calls: list[list[tuple[str, bool, str, int, int]]] = []
        any_passes_ced = False
        for br in branches:
            calls_in_br: list[tuple[str, bool, str, int, int]] = []
            for bn, bf, bln, bcol, _ in _iter_ast(br, inherited_file=f, line_state=[ln]):
                if bn.get("kind") in ("CallExpr", "CXXMemberCallExpr"):
                    cname, _ = _extract_callee_name_and_id(bn)
                    if cname.startswith(("encode_gate_", "encode_mhc_")) or cname == "select_mhc_regime":
                        cnames = _collect_decl_names(bn)
                        passes = bool(cnames & {"ced_exact", "ced_exact_invariance"})
                        if passes:
                            any_passes_ced = True
                        calls_in_br.append((cname, passes, bf, bln, bcol))
            branch_calls.append(calls_in_br)
        if not any_passes_ced:
            continue
        for calls_in_br in branch_calls:
            for cname, passes, cf, cln, ccol in calls_in_br:
                if not passes and _norm_path(cf) in target_files:
                    sym = f"ced_exact_dropped::{cname}"
                    key = (_norm_path(cf), cln, ccol, sym)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                rule="AST-31",
                                severity="error",
                                file=cf,
                                line=cln,
                                col=ccol,
                                symbol=sym,
                                message=(
                                    f"'{cname}' in if/else branch drops 'ced_exact' while sibling branch "
                                    f"propagates it (D-0056#2)"
                                ),
                                snippet=_node_line_snippet(file_cache, cf, cln),
                            )
                        )
    return findings


def _check_build1_shorten_and_u64_sig(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """BUILD-1 (D-0056#1): Check build_ext.py enforces -Werror=shorten-64-to-32 and flag
    encode_* signatures with >=6 positional uint64_t args followed by a defaulted uint32_t that is (void)-discarded.
    """
    findings: list[Finding] = []
    build_ext = native_root / "runtime" / "build_ext.py"
    if build_ext.is_file():
        btxt = build_ext.read_text(encoding="utf-8", errors="ignore")
        if "-Werror=shorten-64-to-32" not in btxt:
            findings.append(
                Finding(
                    rule="BUILD-1",
                    severity="error",
                    file=str(build_ext),
                    line=1,
                    col=1,
                    symbol="build_ext::missing_werror_shorten_64_to_32",
                    message=(
                        "runtime/build_ext.py does not enforce '-Werror=shorten-64-to-32' "
                        "(allows silent 64->32 positional GPU-address truncation — D-0056#1)"
                    ),
                )
            )

    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*.mm"))
        if p.is_file() and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    sig_re = re.compile(r"\b(encode_[A-Za-z0-9_]+)\s*\(([^;{}]{20,2500})\)\s*(?:const)?\s*\{", re.DOTALL)
    for fp in scan_files:
        if fp.suffix.lower() not in (".mm", ".cpp"):
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        for m in sig_re.finditer(text):
            fname = m.group(1)
            params_raw = m.group(2)
            params = [p.strip() for p in params_raw.split(",") if p.strip()]
            u64_count = sum(1 for p in params if re.search(r"\b(?:uint64_t|MTLGPUAddress)\b", p))
            if u64_count < 6:
                continue
            # Check trailing uint32_t params that are (void)-discarded in the function body
            body_start = m.end()
            body_slice = text[body_start : min(len(text), body_start + 2500)]
            for p in params:
                pm = re.search(r"\buint32_t\s+([A-Za-z_][A-Za-z0-9_]*)\b", p)
                if not pm:
                    continue
                pname = pm.group(1)
                if re.search(rf"\(\s*void\s*\)\s*{re.escape(pname)}\s*;", body_slice):
                    ln = text[: m.start(1)].count("\n") + 1
                    findings.append(
                        Finding(
                            rule="BUILD-1",
                            severity="error",
                            file=str(fp),
                            line=ln,
                            col=1,
                            symbol=f"u64_shift_risk::{fname}({pname})",
                            message=(
                                f"'{fname}' has {u64_count} uint64_t args and discards uint32_t '{pname}' "
                                f"via (void){pname}; (high-risk positional GPU-address shift — D-0056#1)"
                            ),
                            snippet=_node_line_snippet(file_cache, str(fp), ln),
                        )
                    )
    return findings


def _check_ast32_commit_verify_token_map(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-32 (W7-02): V41VerifyCommitArgs paired with encode_commit_verify_accepted must set .token_map_ptr."""
    findings: list[Finding] = []
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") not in ("FunctionDecl", "CXXMethodDecl"):
            continue
        body = next((ch for ch in (node.get("inner") or []) if isinstance(ch, dict) and ch.get("kind") == "CompoundStmt"), None)
        if body is None:
            continue
        fname = str(node.get("name") or "")
        fn_names = _collect_decl_names(body)
        if not (fn_names & {"encode_commit_verify_accepted", "encode_verify_commit_accepted", "encode_verify_commit"}):
            continue
        commit_vars: dict[str, tuple[str, int, int]] = {}
        assigned_tmap: set[str] = set()
        for bn, bf, bln, bcol, _ in _iter_ast(body, inherited_file=f, line_state=[ln]):
            k = bn.get("kind")
            if k == "VarDecl" and bn.get("name") and "V41VerifyCommitArgs" in _raw_qual_type(bn):
                commit_vars[str(bn["name"])] = (bf, bln, bcol)
            elif k == "BinaryOperator" and bn.get("opcode") == "=":
                bi = bn.get("inner") or []
                if len(bi) == 2:
                    lhs = _unwrap_all_casts(bi[0])
                    if lhs.get("kind") == "MemberExpr" and lhs.get("name") == "token_map_ptr":
                        li = lhs.get("inner") or []
                        base = _extract_buffer_leaf_name(_extract_buffer_key(li[0])) if li else ""
                        if base:
                            assigned_tmap.add(base)
        for vnm, (vf, vln, vcol) in sorted(commit_vars.items()):
            if vnm not in assigned_tmap and _norm_path(vf) in target_files:
                findings.append(
                    Finding(
                        rule="AST-32",
                        severity="error",
                        file=vf,
                        line=vln,
                        col=vcol,
                        symbol=f"{fname}::{vnm}.token_map_ptr",
                        message=(
                            f"V41VerifyCommitArgs '{vnm}' passed to encode_commit_verify_accepted in "
                            f"'{fname}' omits '.token_map_ptr' (W7-02)"
                        ),
                        snippet=_node_line_snippet(file_cache, vf, vln),
                    )
                )
    return findings


def _check_ast33_discarded_bool_encode(
    ast_root: dict[str, Any],
    target_files: set[str],
    file_cache: dict[str, list[str]],
) -> list[Finding]:
    """AST-33 (W7-03): Flag discarded return value of `bool encode_*(` calls."""
    findings: list[Finding] = []
    seen: set[tuple[str, int, int, str]] = set()
    for node, f, ln, col, _ in _iter_ast_in_file_set(ast_root, target_files):
        if node.get("kind") != "CompoundStmt":
            continue
        for stmt in node.get("inner") or []:
            if not isinstance(stmt, dict):
                continue
            unw = _unwrap_expr(stmt)
            # Standalone CallExpr / CXXMemberCallExpr statement discarding a `bool` return value
            if unw.get("kind") not in ("CallExpr", "CXXMemberCallExpr"):
                continue
            cname, _ = _extract_callee_name_and_id(unw)
            if not cname.startswith("encode_"):
                continue
            rt = _raw_qual_type(unw)
            if not _is_bool_type_str(rt):
                continue
            sf, sln, scol = _loc_info(unw, f)
            if sln <= 0:
                sln = ln
            if _norm_path(sf) not in target_files:
                continue
            sym = f"discarded_bool::{cname}"
            key = (_norm_path(sf), sln, scol, sym)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule="AST-33",
                        severity="error",
                        file=sf,
                        line=sln,
                        col=scol,
                        symbol=sym,
                        message=(
                            f"Return value of bool '{cname}()' is discarded (silently swallows "
                            f"dispatch failure and leaves stale scratch — W7-03)"
                        ),
                        snippet=_node_line_snippet(file_cache, sf, sln),
                    )
                )
    return findings


def _check_ast34_non_atomic_grow_lazy_kv_slab(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-34 (W7-06): Flag direct `.grow_lazy_kv_slab(` calls outside state_pool.mm."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    pat = re.compile(r"(?:\.|->)\s*grow_lazy_kv_slab\s*\(")
    for fp in scan_files:
        if fp.name in ("state_pool.mm", "state_pool.h"):
            continue
        if fp.name.startswith("test_"):
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-34",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="non_atomic::grow_lazy_kv_slab",
                        message=(
                            f"Direct '.grow_lazy_kv_slab()' call in {fp.name}:{idx}; use atomic "
                            f"grow_lazy_kv_slab_with_external_residency() (W7-06)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast35_fd_rule_of_five(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-35 (D-0003#2): Structs/classes owning `int *_fd` must declare ~ClassName() and delete copy."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".h", ".hpp", ".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    rec_open_re = re.compile(r"\b(?:struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
    fd_field_re = re.compile(r"\bint\s+([A-Za-z0-9_]*_fd)\b\s*(?:=\s*-?\d+\s*)?;")

    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        brace_depth = 0
        pending_rec: tuple[str, int] | None = None
        # Stack of (name, start_line, open_depth, fd_fields)
        rec_stack: list[tuple[str, int, int, list[tuple[str, int]]]] = []
        rec_lines: dict[tuple[str, int], list[str]] = {}

        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = rec_open_re.search(code)
            if m and "enum class" not in code and "friend " not in code and "typename" not in code:
                if "{" in code[m.end():] or not code.rstrip().endswith(";"):
                    pending_rec = (m.group(1), idx)

            for ch in code:
                if ch == "{":
                    brace_depth += 1
                    if pending_rec is not None:
                        rec_stack.append((pending_rec[0], pending_rec[1], brace_depth, []))
                        rec_lines[(pending_rec[0], pending_rec[1])] = []
                        pending_rec = None
                        # Check fields declared inline on the same line as `{`
                        fm = fd_field_re.search(code)
                        if fm and "(" not in code.split(";")[0]:
                            rec_stack[-1][3].append((fm.group(1), idx))
                elif ch == "}":
                    if rec_stack and brace_depth == rec_stack[-1][2]:
                        rname, rline, _, fds = rec_stack.pop()
                        body_txt = "\n".join(rec_lines.pop((rname, rline), [])) + "\n" + code
                        if fds:
                            has_dtor = bool(re.search(rf"~\s*{re.escape(rname)}\s*\(", body_txt))
                            has_del_copy = bool(
                                re.search(rf"{re.escape(rname)}\s*\(\s*const\s+{re.escape(rname)}\s*&\s*\)\s*=\s*delete", body_txt)
                            )
                            if not has_dtor or not has_del_copy:
                                missing = []
                                if not has_dtor:
                                    missing.append(f"~{rname}()")
                                if not has_del_copy:
                                    missing.append(f"{rname}(const {rname}&) = delete")
                                first_fd, fd_ln = fds[0]
                                findings.append(
                                    Finding(
                                        rule="AST-35",
                                        severity="error",
                                        file=str(fp),
                                        line=fd_ln,
                                        col=1,
                                        symbol=f"fd_rule_of_five::{rname}::{first_fd}",
                                        message=(
                                            f"'{rname}' owns fd field '{first_fd}' without Rule-of-Five "
                                            f"guard(s): {', '.join(missing)} (D-0003#2)"
                                        ),
                                        snippet=lines[fd_ln - 1].strip()[:200],
                                    )
                                )
                    if brace_depth > 0:
                        brace_depth -= 1

            for rname, rline, _, fds in rec_stack:
                rec_lines[(rname, rline)].append(code)
            if rec_stack:
                fm = fd_field_re.search(code)
                if fm and "(" not in code.split(";")[0]:
                    if (fm.group(1), idx) not in rec_stack[-1][3]:
                        rec_stack[-1][3].append((fm.group(1), idx))
            if ";" in code and pending_rec is not None:
                pending_rec = None
    return findings


def _check_ast36_u32_align_mask_on_u64(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-36 (D-0003#3): Flag 32-bit unsigned `~(...u)` masks applied to size_t / uint64_t values."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".h", ".hpp", ".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    pat = re.compile(r"\b(?:size_t|uint64_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=[^;]*&\s*~\(([^)]*\b[0-9A-Fa-f_xX]+u\b[^)]*)\)")
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if not m:
                continue
            inner = m.group(2)
            if any(w in inner for w in ("size_t", "uint64_t", "ULL", "UL", "ull")):
                continue
            findings.append(
                Finding(
                    rule="AST-36",
                    severity="warning",
                    file=str(fp),
                    line=idx,
                    col=m.start() + 1,
                    symbol=f"u32_mask_on_u64::{m.group(1)}",
                    message=(
                        f"32-bit unsigned mask '~({inner.strip()})' applied to 64-bit '{m.group(1)}' "
                        f"truncates upper 32 bits; cast to size_t/uint64_t or use ULL (D-0003#3)"
                    ),
                    snippet=raw.strip()[:200],
                )
            )
    return findings


def _check_ast37_unchecked_base_ptr_arith(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-37 (D-0095#3): Flag unchecked `base_cpu() + offset` / `cpu_staging_cpu() + offset`."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".h", ".hpp", ".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    pat = re.compile(r"\b(base_cpu|cpu_staging_cpu)\s*\(\s*\)\s*\+")
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if not m:
                continue
            fn = m.group(1)
            # Check same line or previous 4 lines for an explicit null guard (`?` or `if (!...base_cpu())` / `== nullptr`)
            ctx = "\n".join(lines[max(0, idx - 5) : idx])
            if re.search(rf"{re.escape(fn)}\s*\(\s*\)\s*(?:!=|==|\?)", ctx):
                continue
            if re.search(rf"!\s*(?:[A-Za-z0-9_.\->]+\s*)?{re.escape(fn)}\s*\(\s*\)", ctx):
                continue
            if re.search(rf"\b(?:base|p|ptr)\s*(?:!=|==|\?)", ctx) and f"auto* " in ctx:
                continue
            findings.append(
                Finding(
                    rule="AST-37",
                    severity="error",
                    file=str(fp),
                    line=idx,
                    col=m.start() + 1,
                    symbol=f"null_ptr_arith::{fn}",
                    message=(
                        f"Unchecked '{fn}() + ...' pointer arithmetic in {fp.name}:{idx}; "
                        f"guard against nullptr before adding offset (D-0095#3)"
                    ),
                    snippet=raw.strip()[:200],
                )
            )
    return findings


def _check_ast38_nonatomic_bool_ready(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-38 (D-0087#1): Flag plain non-atomic `bool ready` in Impl written in ::close() and read in ::is_ready()."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    plain_ready_re = re.compile(r"^\s*bool\s+ready\s*(?:=\s*(?:true|false)\s*)?;")
    struct_impl_re = re.compile(r"\bstruct\s+([A-Za-z0-9_:]+::Impl|Impl)\s*\{")
    close_write_re = re.compile(r"\bready\s*=\s*(?:false|true)\b")
    is_ready_read_re = re.compile(r"\bready\b")
    lock_re = re.compile(r"\b(?:lock_guard|unique_lock|scoped_lock|lock\s*\()")

    def _extract_method_body(text: str, pattern: str) -> str:
        m = re.search(pattern, text)
        if not m:
            return ""
        start = text.find("{", m.end())
        if start == -1:
            return ""
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return ""

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines

        # Find plain `bool ready` inside an `Impl` struct body
        found_ready: list[tuple[str, int]] = []
        brace_depth = 0
        pending_impl: str | None = None
        impl_stack: list[tuple[str, int]] = []
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            sm = struct_impl_re.search(code)
            if sm and not code.rstrip().endswith(";"):
                pending_impl = sm.group(1)
            for ch in code:
                if ch == "{":
                    brace_depth += 1
                    if pending_impl is not None:
                        impl_stack.append((pending_impl, brace_depth))
                        pending_impl = None
                elif ch == "}":
                    if impl_stack and brace_depth == impl_stack[-1][1]:
                        impl_stack.pop()
                    if brace_depth > 0:
                        brace_depth -= 1
            if impl_stack and plain_ready_re.match(code):
                found_ready.append((impl_stack[-1][0], idx))
            if ";" in code and pending_impl is not None:
                pending_impl = None

        if not found_ready:
            continue

        close_body = _extract_method_body(text, r"\bclose\s*\(\s*\)\s*(?:noexcept)?")
        ready_body = _extract_method_body(text, r"\bis_ready\s*\(\s*\)\s*const\s*(?:noexcept)?")
        if close_body and close_write_re.search(close_body) and ready_body and is_ready_read_re.search(ready_body):
            if not lock_re.search(ready_body):
                for impl_name, ln in found_ready:
                    findings.append(
                        Finding(
                            rule="AST-38",
                            severity="error",
                            file=str(fp),
                            line=ln,
                            col=1,
                            symbol=f"nonatomic_ready::{impl_name}::ready",
                            message=(
                                f"Plain non-atomic 'bool ready' in {impl_name} ({fp.name}:{ln}) is mutated "
                                f"in close() and read lock-free in is_ready() (use std::atomic<bool> — D-0087#1)"
                            ),
                            snippet=lines[ln - 1].strip()[:200],
                        )
                    )
    return findings


def _check_ast39_ane_compile_mutex(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-39 (D-0109#1): Flag ANE QoS / staging-removal calls not guarded by aned_compile_mutex()."""
    findings: list[Finding] = []
    default_ane = repo_root / "omlx" / "custom_kernels" / "quant_matmul" / "csrc" / "ane" / "ane_hybrid.mm"
    scan_files = explicit_files if explicit_files is not None else ([default_ane] if default_ane.is_file() else [])
    target_re = re.compile(r"\b(compileWithQoS:|loadWithQoS:|unloadWithQoS:|remove_ane_staging_directory\s*\()")

    for fp in scan_files:
        if not fp.is_file() or fp.name != "ane_hybrid.mm":
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        brace_depth = 0
        lock_depths: list[int] = []
        pending_lock = False
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            if "aned_compile_mutex()" in code and "lock_guard" in code or (
                "aned_compile_mutex()" in code and ("unique_lock" in code or "scoped_lock" in code)
            ):
                lock_depths.append(brace_depth)
                pending_lock = False
            m = target_re.search(code)
            if m and not code.lstrip().startswith("void remove_ane_staging_directory"):
                if not any(ld <= brace_depth for ld in lock_depths):
                    op_name = m.group(1).rstrip("( \t")
                    findings.append(
                        Finding(
                            rule="AST-39",
                            severity="error",
                            file=str(fp),
                            line=idx,
                            col=m.start(1) + 1,
                            symbol=f"ane_unlocked::{op_name}",
                            message=(
                                f"'{op_name}' in {fp.name}:{idx} is not lexically guarded by "
                                f"aned_compile_mutex() (D-0109#1)"
                            ),
                            snippet=raw.strip()[:200],
                        )
                    )
            for ch in code:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    while lock_depths and lock_depths[-1] >= brace_depth:
                        lock_depths.pop()
                    if brace_depth > 0:
                        brace_depth -= 1
    return findings


def _check_ast40_decode_attn_max_slots_guard(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-40 (D-0098#3 / W8-19): Flag B > kMaxBatch / batch_size > kMaxBatch near pool indexing without max_slots."""
    findings: list[Finding] = []
    default_f = native_root / "statepool" / "decode_attn_dispatch.mm"
    scan_files = explicit_files if explicit_files is not None else ([default_f] if default_f.is_file() else [])
    pat = re.compile(r"\b(?:B|batch_size)\s*>\s*kMaxBatch\b")
    for fp in scan_files:
        if not fp.is_file() or fp.name != "decode_attn_dispatch.mm":
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if not m:
                continue
            win = "\n".join(lines[max(0, idx - 8) : min(len(lines), idx + 40)])
            if "pool" in win and "max_slots" not in win:
                findings.append(
                    Finding(
                        rule="AST-40",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="decode_attn::missing_max_slots_guard",
                        message=(
                            f"'{m.group(0)}' in {fp.name}:{idx} indexes pool buffers without "
                            f"checking pool->max_slots() (D-0098#3 / W8-19)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast41_args_max_batch_kmaxbatch(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-41 (W8-16): Flag V41*Args `.max_batch = kMaxBatch` instead of runtime max_slots()."""
    findings: list[Finding] = []
    scan_files = explicit_files if explicit_files is not None else [
        p for p in sorted(native_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".mm", ".cpp")
        and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
    ]
    pat = re.compile(r"\.max_batch\s*=\s*kMaxBatch\b")
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-41",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="args_max_batch::kMaxBatch",
                        message=(
                            f"Hardcoded '.max_batch = kMaxBatch' in {fp.name}:{idx}; "
                            f"use runtime ms_rt / pool->max_slots() (W8-16)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast42_void_use_silencers(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-42 (W8-27): Flag `(void)use_*;` dead-variable silencers in v41_integrated_model_exec.mm."""
    findings: list[Finding] = []
    default_f = native_root / "runtime" / "v41_integrated_model_exec.mm"
    scan_files = explicit_files if explicit_files is not None else ([default_f] if default_f.is_file() else [])
    pat = re.compile(r"\(\s*void\s*\)\s*(use_[A-Za-z0-9_]+)\s*;")
    for fp in scan_files:
        if not fp.is_file():
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-42",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol=f"void_use::{m.group(1)}",
                        message=(
                            f"'(void){m.group(1)};' silences a wired optimization path flag "
                            f"(W8-27 — breaks static regex audits vacuously)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast43_mrc_objc_array_literal_null_check(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-43 (D-0109#2): In MRC .mm files (ane_hybrid.mm), flag `@[ <ident> ]` without preceding null check."""
    findings: list[Finding] = []
    default_ane = repo_root / "omlx" / "custom_kernels" / "quant_matmul" / "csrc" / "ane" / "ane_hybrid.mm"
    scan_files = explicit_files if explicit_files is not None else ([default_ane] if default_ane.is_file() else [])
    arr_re = re.compile(r"@\[\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\]")

    for fp in scan_files:
        if not fp.is_file() or fp.name != "ane_hybrid.mm":
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            for m in arr_re.finditer(code):
                ident = m.group(1)
                if ident.isdigit():
                    continue
                ctx = "\n".join(lines[max(0, idx - 16) : idx - 1])
                base_id = ident.split(".", 1)[0]
                has_guard = bool(
                    re.search(rf"!\s*{re.escape(ident)}\b|!\s*{re.escape(base_id)}\b", ctx)
                    or re.search(rf"\b{re.escape(ident)}\s*(?:==|!=)\s*nil\b", ctx)
                    or re.search(rf"\b{re.escape(base_id)}\s*(?:==|!=)\s*nil\b", ctx)
                    or re.search(rf"\bif\s*\(\s*{re.escape(ident)}\b", ctx)
                )
                if not has_guard:
                    findings.append(
                        Finding(
                            rule="AST-43",
                            severity="error",
                            file=str(fp),
                            line=idx,
                            col=m.start() + 1,
                            symbol=f"mrc_array_nil::{ident}",
                            message=(
                                f"MRC ObjC array literal '@[ {ident} ]' at {fp.name}:{idx} lacks a "
                                f"preceding null check on '{ident}' (NSInvalidArgumentException crash — D-0109#2)"
                            ),
                            snippet=raw.strip()[:200],
                        )
                    )
    return findings


def _strip_line_comments_keep_lines(text: str) -> str:
    """Replace // comments and /* ... */ comments with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    in_chr = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            in_chr = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Find matching close delimiter starting from open_idx (assumes comments stripped)."""
    depth = 0
    i = open_idx
    n = len(text)
    in_str = False
    in_chr = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _extract_named_function_body(text: str, func_name_re: str) -> list[tuple[int, str, str]]:
    """Return list of (start_line, matched_name, body_text) for matching function definitions."""
    stripped = _strip_line_comments_keep_lines(text)
    sig_re = re.compile(rf"\b({func_name_re})\s*\(")
    results: list[tuple[int, str, str]] = []
    pos = 0
    while True:
        m = sig_re.search(stripped, pos)
        if not m:
            break
        paren_open = m.end() - 1
        paren_close = _find_matching_delim(stripped, paren_open, "(", ")")
        if paren_close < 0:
            pos = m.end()
            continue
        tail_idx = paren_close + 1
        n = len(stripped)
        while tail_idx < n and stripped[tail_idx] in " \t\r\n":
            tail_idx += 1
        brace_open = -1
        scan = tail_idx
        while scan < n and scan < tail_idx + 120:
            ch = stripped[scan]
            if ch == "{":
                brace_open = scan
                break
            if ch in ";=":
                break
            scan += 1
        if brace_open < 0:
            pos = m.end()
            continue
        brace_close = _find_matching_delim(stripped, brace_open, "{", "}")
        if brace_close < 0:
            pos = m.end()
            continue
        start_line = text.count("\n", 0, m.start()) + 1
        results.append((start_line, m.group(1), stripped[brace_open : brace_close + 1]))
        pos = brace_close + 1
    return results


def _check_ast44_forward_scratch_liveness(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-44 (W10-01): Every ForwardScratch(Arena) id<MTLBuffer> field accessed in exec/forward
    must have both a live allocation in ensure_forward_scratch_impl AND an entry in step_dispatcher.mm.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        hdr_files = [p for p in explicit_files if p.is_file() and p.suffix in (".h", ".hpp")]
        src_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp")]
        sd_files = [p for p in src_files if "step_dispatcher" in p.name] or src_files
    else:
        hdr_p = native_root / "runtime" / "v41_integrated_forward_impl.h"
        hdr_files = [hdr_p] if hdr_p.is_file() else []
        src_files = [
            p
            for p in (
                native_root / "runtime" / "v41_integrated_model_exec.mm",
                native_root / "runtime" / "v41_integrated_forward.mm",
            )
            if p.is_file()
        ]
        sd_p = native_root / "runtime" / "step_dispatcher.mm"
        sd_files = [sd_p] if sd_p.is_file() else []

    if not hdr_files or not src_files:
        return findings

    struct_re = re.compile(r"\bstruct\s+(ForwardScratch(?:Arena)?)\s*\{")
    field_re = re.compile(r"\bid\s*<\s*MTLBuffer\s*>\s*([A-Za-z_][A-Za-z0-9_]*)\b")
    declared_fields: list[tuple[Path, int, str]] = []

    for hp in hdr_files:
        try:
            text = hp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(hp)] = text.splitlines()
        stripped = _strip_line_comments_keep_lines(text)
        for sm in struct_re.finditer(stripped):
            bopen = sm.end() - 1
            bclose = _find_matching_delim(stripped, bopen, "{", "}")
            if bclose < 0:
                continue
            body = stripped[bopen : bclose + 1]
            base_line = text.count("\n", 0, bopen) + 1
            for fm in field_re.finditer(body):
                fline = base_line + body.count("\n", 0, fm.start())
                declared_fields.append((hp, fline, fm.group(1)))

    if not declared_fields:
        return findings

    ensure_bodies: list[str] = []
    access_texts: list[tuple[Path, str]] = []
    for sp in src_files:
        try:
            text = sp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(sp)] = text.splitlines()
        stripped = _strip_line_comments_keep_lines(text)
        for _ln, _nm, body in _extract_named_function_body(text, r"ensure_forward_scratch_impl"):
            ensure_bodies.append(body)
        access_texts.append((sp, stripped))

    ensure_joined = "\n".join(ensure_bodies)
    sd_joined = "\n".join(
        _strip_line_comments_keep_lines(p.read_text(encoding="utf-8", errors="replace"))
        for p in sd_files
        if p.is_file()
    )

    for hp, fline, fname in declared_fields:
        access_pat = re.compile(rf"(?:\.|->){re.escape(fname)}\b")
        access_hit: tuple[Path, int, str] | None = None
        for sp, stext in access_texts:
            for am in access_pat.finditer(stext):
                line_start = stext.rfind("\n", 0, am.start()) + 1
                line_end = stext.find("\n", am.end())
                line_txt = stext[line_start : (line_end if line_end >= 0 else len(stext))]
                if re.search(rf"(?:\.|->){re.escape(fname)}(?:\s*\[[^\]]+\])*\s*=\s*(?:nil|nullptr)\s*;", line_txt):
                    continue
                if re.search(rf"\bns\.{re.escape(fname)}(?:\s*\[[^\]]+\])*\s*=", line_txt):
                    continue
                if re.search(
                    rf"\b(?:if\s*\(\s*!?\s*\S*(?:\.|->){re.escape(fname)}\s*\)|"
                    rf"(?:\.|->){re.escape(fname)}\s*(?:==|!=)\s*nil)",
                    line_txt,
                ):
                    continue
                ln = stext.count("\n", 0, am.start()) + 1
                access_hit = (sp, ln, line_txt.strip()[:200])
                break
            if access_hit is not None:
                break

        if access_hit is None:
            continue

        alloc_pat = re.compile(
            rf"(?:\.|->){re.escape(fname)}(?:\s*\[[^\]]+\])*\s*=\s*(?!\s*(?:nil|nullptr)\s*;)[^;]+;"
        )
        has_alloc = bool(alloc_pat.search(ensure_joined))
        has_sd = bool(
            re.search(rf'"{re.escape(fname)}"', sd_joined)
            or re.search(rf"\b{re.escape(fname)}\b", sd_joined)
        )

        if not has_alloc or not has_sd:
            missing_parts = []
            if not has_alloc:
                missing_parts.append("allocation in ensure_forward_scratch_impl")
            if not has_sd:
                missing_parts.append("entry in step_dispatcher.mm")
            sp, ln, snip = access_hit
            findings.append(
                Finding(
                    rule="AST-44",
                    severity="error",
                    file=str(sp),
                    line=ln,
                    col=1,
                    symbol=f"scratch_field_unallocated::{fname}",
                    message=(
                        f"ForwardScratchArena field '{fname}' (declared {hp.name}:{fline}) is accessed "
                        f"at {sp.name}:{ln} but is missing: {', '.join(missing_parts)} (W10-01)"
                    ),
                    snippet=snip,
                )
            )
    return findings


def _check_ast45_external_residency_leak(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-45 (W10-13): Flag reserve_external_set_slot without matching release_external_set_slot
    or ExternalSetLease RAII wrapper in the same function/class lifecycle.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".h", ".hpp")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp", ".h", ".hpp") and "probes" not in p.parts
        )

    reserve_re = re.compile(r"\breserve_external_set_slot\s*\(")
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "reserve_external_set_slot" not in text or fp.name in ("residency_arena.h", "residency_arena.mm"):
            continue
        stripped = _strip_line_comments_keep_lines(text)
        # Also blank string literals so error messages mentioning reserve_external_set_slot aren't counted.
        stripped_nostr = re.sub(r'"(?:\\.|[^"\\])*"', lambda m: '"' + ' ' * (len(m.group(0)) - 2) + '"', stripped)
        has_file_release = bool(
            re.search(r"\brelease_external_set_slot\s*\(", stripped_nostr)
            or re.search(r"\bExternalSetLease\b", stripped_nostr)
        )
        for m in reserve_re.finditer(stripped_nostr):
            ln = stripped.count("\n", 0, m.start()) + 1
            line_start = stripped.rfind("\n", 0, m.start()) + 1
            line_end = stripped.find("\n", m.end())
            line_txt = stripped[line_start : (line_end if line_end >= 0 else len(stripped))]
            if re.search(r"\bbool\s+reserve_external_set_slot\s*\(", line_txt):
                continue
            depth = 0
            encl_start = 0
            for idx in range(m.start() - 1, -1, -1):
                c = stripped[idx]
                if c == "}":
                    depth += 1
                elif c == "{":
                    if depth == 0:
                        encl_start = idx
                        break
                    depth -= 1
            encl_end = _find_matching_delim(stripped, encl_start, "{", "}") if encl_start > 0 else len(stripped)
            if encl_end < 0:
                encl_end = len(stripped)
            encl_body = stripped[encl_start : encl_end + 1]
            has_local_release = bool(
                re.search(r"\brelease_external_set_slot\s*\(", encl_body)
                or re.search(r"\bExternalSetLease\b", encl_body)
            )
            if not has_local_release and not has_file_release:
                findings.append(
                    Finding(
                        rule="AST-45",
                        severity="error",
                        file=str(fp),
                        line=ln,
                        col=m.start() - line_start + 1,
                        symbol="external_residency_leak::reserve_external_set_slot",
                        message=(
                            f"reserve_external_set_slot() at {fp.name}:{ln} has no matching "
                            f"release_external_set_slot() or ExternalSetLease RAII wrapper in "
                            f"{fp.name} (W10-13)"
                        ),
                        snippet=line_txt.strip()[:200],
                    )
                )
    return findings


def _check_ast46_residency_set_count_bound(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-46 (W10-18): Flag addResidencySets: calls lacking a kMaxResidencySets bound check."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".m", ".cpp", ".h")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".m") and "probes" not in p.parts
        )

    add_re = re.compile(r"\baddResidencySets\s*:\s*[^\]\n]+")
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "addResidencySets:" not in text:
            continue
        stripped = _strip_line_comments_keep_lines(text)
        lines = text.splitlines()
        for m in add_re.finditer(stripped):
            ln = stripped.count("\n", 0, m.start()) + 1
            depth = 0
            encl_start = 0
            for idx in range(m.start() - 1, -1, -1):
                c = stripped[idx]
                if c == "}":
                    depth += 1
                elif c == "{":
                    if depth == 0:
                        encl_start = idx
                        break
                    depth -= 1
            func_ctx = stripped[max(0, encl_start - 100) : m.end()]
            if re.search(r"\bkMaxResidencySets\b", func_ctx):
                continue
            raw_line = lines[ln - 1] if ln - 1 < len(lines) else m.group(0)
            findings.append(
                Finding(
                    rule="AST-46",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=1,
                    symbol="residency_set_unbounded::addResidencySets",
                    message=(
                        f"addResidencySets: at {fp.name}:{ln} has no kMaxResidencySets bound check "
                        f"in the enclosing function (SIGABRT at >32 sets — W10-18)"
                    ),
                    snippet=raw_line.strip()[:200],
                )
            )
    return findings


def _check_ast47_benchmark_unchecked_vector_access(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-47 (W10-19): Flag .front()/.back()/[...size() - 1] in benchmark_* functions
    without an `iters == 0` or `.empty()` early guard.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp") and "probes" not in p.parts
        )

    acc_re = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.(front|back)\s*\(\s*\)|"
        r"\b([A-Za-z_][A-Za-z0-9_]*)\.size\s*\(\s*\)\s*-\s*1\b"
    )
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "benchmark_" not in text:
            continue
        for start_line, func_name, body in _extract_named_function_body(text, r"benchmark_[A-Za-z0-9_]+"):
            has_iters_guard = bool(re.search(r"\biters\s*(?:==|<=)\s*0u?\b", body))
            for am in acc_re.finditer(body):
                vec_name = am.group(1) or am.group(3)
                op_name = am.group(2) or "size()-1"
                prefix = body[: am.start()]
                has_empty_guard = bool(
                    re.search(rf"\b{re.escape(vec_name)}\.empty\s*\(\s*\)", prefix)
                    or re.search(rf"\b{re.escape(vec_name)}\.size\s*\(\s*\)\s*(?:>|>=|!=)\s*0", prefix)
                )
                if has_iters_guard or has_empty_guard:
                    continue
                ln = start_line + body.count("\n", 0, am.start())
                line_start = body.rfind("\n", 0, am.start()) + 1
                line_end = body.find("\n", am.end())
                snip = body[line_start : (line_end if line_end >= 0 else len(body))].strip()[:200]
                findings.append(
                    Finding(
                        rule="AST-47",
                        severity="error",
                        file=str(fp),
                        line=ln,
                        col=1,
                        symbol=f"benchmark_empty_vec::{func_name}::{vec_name}.{op_name}",
                        message=(
                            f"{func_name}() accesses {vec_name}.{op_name} at {fp.name}:{ln} without "
                            f"an `iters == 0` or `{vec_name}.empty()` guard (UB on empty sample vector — W10-19)"
                        ),
                        snippet=snip,
                    )
                )
    return findings


def _check_ast48_void_chunk_cap_silencers(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-48 (W10-03): Flag `(void)<param>;` silencers on chunk/cap/max_b/b_pad params."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".h", ".hpp")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp") and "probes" not in p.parts
        )

    pat = re.compile(
        r"\(\s*void\s*\)\s*([A-Za-z_][A-Za-z0-9_]*(?:chunk|cap|max_b|b_pad)[A-Za-z0-9_]*)\s*;",
        re.IGNORECASE,
    )
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            for m in pat.finditer(code):
                name = m.group(1)
                findings.append(
                    Finding(
                        rule="AST-48",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol=f"void_chunk_cap::{name}",
                        message=(
                            f"'(void){name};' discards a chunk/cap/max_b/b_pad parameter in "
                            f"{fp.name}:{idx} (W10-03)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast49_nanobind_gil_release(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-49 (D-0148): Flag nanobind m.def/.def bindings whose C++ implementation invokes
    blocking host sync without nb::call_guard<nb::gil_scoped_release>() or gil_scoped_release.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        binding_files = [
            p
            for p in explicit_files
            if p.is_file()
            and (p.name == "bindings.cpp" or p.name.endswith("_nb.cpp") or p.name == "v41_metal41_ext.mm")
        ]
    else:
        omlx_dir = repo_root / "omlx"
        if not omlx_dir.is_dir():
            return findings
        binding_files = sorted(
            p
            for p in omlx_dir.rglob("*")
            if p.is_file()
            and (p.name == "bindings.cpp" or p.name.endswith("_nb.cpp") or p.name == "v41_metal41_ext.mm")
        )

    blocking_re = re.compile(
        r"\.eval\s*\(|mlx::core::eval\s*\(|waitUntilCompleted\b|"
        r"condition_variable::wait\b|\bdispatch_sync\s*\(|load_or_compile_ane_model\s*\("
    )
    def_re = re.compile(r"(?:\bm)?\.def\s*\(")
    fn_ref_re = re.compile(r"&(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)")

    for bf in binding_files:
        try:
            text = bf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(bf)] = text.splitlines()
        if "NB_MODULE" not in text:
            continue
        stripped = _strip_line_comments_keep_lines(text)

        sibling_texts: dict[Path, str] = {bf: text}
        if bf.parent.is_dir():
            for sib in sorted(bf.parent.rglob("*")):
                if sib.is_file() and sib != bf and sib.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp"):
                    try:
                        sibling_texts[sib] = sib.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue

        for _mod_ln, _mod_nm, mod_body in _extract_named_function_body(text, r"NB_MODULE"):
            mod_start_offset = stripped.find(mod_body)
            mod_base_line = _mod_ln if mod_start_offset < 0 else (text.count("\n", 0, mod_start_offset) + 1)

            pos = 0
            while True:
                dm = def_re.search(mod_body, pos)
                if not dm:
                    break
                popen = dm.end() - 1
                pclose = _find_matching_delim(mod_body, popen, "(", ")")
                if pclose < 0:
                    pos = dm.end()
                    continue
                call_txt = mod_body[dm.start() : pclose + 1]
                pos = pclose + 1

                if "gil_scoped_release" in call_txt:
                    continue

                nm_match = re.search(r'"([^"]+)"', call_txt)
                py_name = nm_match.group(1) if nm_match else "<unknown>"
                call_line = mod_base_line + mod_body.count("\n", 0, dm.start())

                hit_reason: str | None = None
                bm = blocking_re.search(call_txt)
                if bm:
                    hit_reason = f"inline lambda calls '{bm.group(0).strip()}'"
                else:
                    after_name = call_txt[nm_match.end() :] if nm_match else call_txt
                    fm = fn_ref_re.search(after_name)
                    if fm:
                        target_fn = fm.group(1)
                        found_bodies: list[tuple[Path, str]] = []
                        for sf, stext in sibling_texts.items():
                            if target_fn not in stext:
                                continue
                            for _fln, _fnm, fbody in _extract_named_function_body(stext, re.escape(target_fn)):
                                found_bodies.append((sf, fbody))
                        for sf, fbody in found_bodies:
                            bm2 = blocking_re.search(fbody)
                            if bm2:
                                hit_reason = f"'{target_fn}' ({sf.name}) calls '{bm2.group(0).strip()}'"
                                break

                if hit_reason:
                    findings.append(
                        Finding(
                            rule="AST-49",
                            severity="error",
                            file=str(bf),
                            line=call_line,
                            col=1,
                            symbol=f"nanobind_missing_gil_release::{py_name}",
                            message=(
                                f"nanobind binding '{py_name}' at {bf.name}:{call_line} omits "
                                f"nb::call_guard<nb::gil_scoped_release>() while {hit_reason} (D-0148)"
                            ),
                            snippet=re.sub(r"\s+", " ", call_txt).strip()[:200],
                        )
                    )
    return findings


def _check_ast50_dead_forward_step_request_field(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-50 (D-0150#2): Every field assigned onto ForwardStepRequest in v41_metal41_ext.mm
    must have >= 1 live read in v41_integrated_model_exec.mm.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        ext_files = [p for p in explicit_files if p.is_file() and p.name == "v41_metal41_ext.mm"]
        exec_files = [p for p in explicit_files if p.is_file() and p.name == "v41_integrated_model_exec.mm"]
    else:
        ext_p = native_root / "runtime" / "v41_metal41_ext.mm"
        exec_p = native_root / "runtime" / "v41_integrated_model_exec.mm"
        ext_files = [ext_p] if ext_p.is_file() else []
        exec_files = [exec_p] if exec_p.is_file() else []

    if not ext_files or not exec_files:
        return findings

    exec_text = "\n".join(
        _strip_line_comments_keep_lines(p.read_text(encoding="utf-8", errors="replace"))
        for p in exec_files
    )
    decl_re = re.compile(r"\bForwardStepRequest\s+([A-Za-z_][A-Za-z0-9_]*)\b")

    for ef in ext_files:
        try:
            text = ef.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(ef)] = text.splitlines()
        stripped = _strip_line_comments_keep_lines(text)
        lines = text.splitlines()

        # Find all local variable names typed ForwardStepRequest and record their field assignments.
        seen_fields: set[str] = set()
        for dm in decl_re.finditer(stripped):
            var_name = dm.group(1)
            # Search inside the enclosing brace scope.
            depth = 0
            encl_start = 0
            for idx in range(dm.start() - 1, -1, -1):
                c = stripped[idx]
                if c == "}":
                    depth += 1
                elif c == "{":
                    if depth == 0:
                        encl_start = idx
                        break
                    depth -= 1
            encl_end = _find_matching_delim(stripped, encl_start, "{", "}") if encl_start > 0 else len(stripped)
            if encl_end < 0:
                encl_end = len(stripped)
            scope = stripped[dm.start() : encl_end + 1]
            assign_re = re.compile(rf"\b{re.escape(var_name)}\.([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")
            for am in assign_re.finditer(scope):
                field = am.group(1)
                if field in seen_fields:
                    continue
                if re.search(rf"(?:\.|->){re.escape(field)}\b", exec_text):
                    continue
                seen_fields.add(field)
                ln = text.count("\n", 0, dm.start() + am.start()) + 1
                raw_line = lines[ln - 1] if ln - 1 < len(lines) else am.group(0)
                findings.append(
                    Finding(
                        rule="AST-50",
                        severity="error",
                        file=str(ef),
                        line=ln,
                        col=1,
                        symbol=f"dead_request_field::ForwardStepRequest.{field}",
                        message=(
                            f"ForwardStepRequest.{field} is assigned at {ef.name}:{ln} but has "
                            f"0 live reads in v41_integrated_model_exec.mm (D-0150#2)"
                        ),
                        snippet=raw_line.strip()[:200],
                    )
                )
    return findings


def _check_ast51_bare_mtl4_commit_no_options(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-51 (W11-11): Flag bare [<q> commit:<cbs> count:...] without options: MTL4CommitOptions."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".m")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".m") and "probes" not in p.parts
        )

    commit_re = re.compile(r"\[[^\]]*\bcommit\s*:\s*[^\]\n]+\bcount\s*:\s*[^\]\n]+\]")
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "commit:" not in text:
            continue
        stripped = _strip_line_comments_keep_lines(text)
        lines = text.splitlines()
        for m in commit_re.finditer(stripped):
            stmt = m.group(0)
            if "options:" in stmt:
                continue
            ln = stripped.count("\n", 0, m.start()) + 1
            raw_line = lines[ln - 1] if ln - 1 < len(lines) else stmt
            findings.append(
                Finding(
                    rule="AST-51",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=1,
                    symbol="bare_mtl4_commit_no_options",
                    message=(
                        f"Bare MTL4 commit without 'options:' (MTL4CommitOptions feedback error check) "
                        f"at {fp.name}:{ln} (W11-11)"
                    ),
                    snippet=raw_line.strip()[:200],
                )
            )
    return findings


def _check_ast52_shared_event_single_queue(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-52 (W11-15): Flag [<q> signalEvent:impl_->shared_event ...] where <q> is not impl_->queue4."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".m")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".m") and "probes" not in p.parts
        )

    sig_re = re.compile(r"\[\s*([^\s\]]+)\s+signalEvent\s*:\s*impl_->shared_event\b")
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "shared_event" not in text:
            continue
        stripped = _strip_line_comments_keep_lines(text)
        lines = text.splitlines()
        for m in sig_re.finditer(stripped):
            queue_expr = m.group(1)
            if queue_expr == "impl_->queue4":
                continue
            ln = stripped.count("\n", 0, m.start()) + 1
            raw_line = lines[ln - 1] if ln - 1 < len(lines) else m.group(0)
            findings.append(
                Finding(
                    rule="AST-52",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=1,
                    symbol=f"shared_event_foreign_queue::{queue_expr}",
                    message=(
                        f"Queue '{queue_expr}' signals impl_->shared_event at {fp.name}:{ln} "
                        f"(must be owned exclusively by impl_->queue4 — W11-15)"
                    ),
                    snippet=raw_line.strip()[:200],
                )
            )
    return findings


def _check_ast53_raw_hardware_concurrency(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-53 (W11-18): Flag direct std::thread::hardware_concurrency() outside v41_pack_threads.h."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp") and "probes" not in p.parts
        )

    pat = re.compile(r"\bhardware_concurrency\s*\(\s*\)")
    for fp in scan_files:
        if fp.name == "v41_pack_threads.h":
            continue
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-53",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="raw_hardware_concurrency",
                        message=(
                            f"Direct hardware_concurrency() at {fp.name}:{idx} — use "
                            f"resolve_v41_pack_threads() from v41_pack_threads.h (W11-18)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast54_dead_encode_mtl4_wrappers(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-54 (W11-04): Flag encode_*_mtl4 functions defined in native tree with 0 callers."""
    findings: list[Finding] = []
    if explicit_files is not None:
        def_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".cc")]
        ref_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp")]
    else:
        def_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp", ".cc") and "probes" not in p.parts
        )
        ref_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp") and "probes" not in p.parts
        )
        tests_dir = REPO_ROOT / "tests"
        if tests_dir.is_dir():
            ref_files.extend(
                p for p in sorted(tests_dir.rglob("*.py")) if p.is_file()
            )

    def_re = re.compile(
        r"\b(?:[A-Za-z_][A-Za-z0-9_:]*::)?(encode_[A-Za-z0-9_]*_mtl4)\s*\("
    )
    defs: list[tuple[Path, int, str]] = []
    seen_defs: set[str] = set()
    for fp in def_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "_mtl4" not in text:
            continue
        for start_line, full_name, _body in _extract_named_function_body(text, r"(?:[A-Za-z_][A-Za-z0-9_:]*::)?encode_[A-Za-z0-9_]*_mtl4"):
            short_name = full_name.split("::")[-1]
            if short_name not in seen_defs:
                seen_defs.add(short_name)
                defs.append((fp, start_line, short_name))

    if not defs:
        return findings

    # Pre-strip all ref files once and count occurrences across files.
    stripped_refs: list[tuple[Path, str]] = []
    for rp in ref_files:
        try:
            txt = rp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "_mtl4" not in txt:
            continue
        stripped_refs.append((rp, _strip_line_comments_keep_lines(txt) if rp.suffix != ".py" else txt))

    for fp, ln, name in defs:
        call_re = re.compile(rf"\b{re.escape(name)}\s*\(")
        total_refs = 0
        non_header_refs = 0
        for rp, rtext in stripped_refs:
            hits = list(call_re.finditer(rtext))
            if not hits:
                continue
            if rp.suffix in (".h", ".hpp"):
                # Header declarations do not count as callers; only inline body calls would.
                total_refs += 0
                continue
            # Subtract 1 for the definition site itself in the defining file.
            cnt = len(hits) - (1 if rp == fp else 0)
            if cnt > 0:
                non_header_refs += cnt
                total_refs += cnt
        if non_header_refs == 0 and total_refs == 0:
            findings.append(
                Finding(
                    rule="AST-54",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=1,
                    symbol=f"dead_encode_mtl4::{name}",
                    message=(
                        f"{name}() defined at {fp.name}:{ln} has 0 callers in runtime/native/tests "
                        f"(orphaned encoder wrapper — W11-04)"
                    ),
                    snippet=f"{name}(...)",
                )
            )
    return findings


def _check_ast55_tb3_engram_predicate_drift(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-55 (W12-02, W12-03, D-0009 #1..3): Flag use_in_cb_ram_ecf4 branches lacking
    paired use_in_cb_tb3_engram in v41_integrated_model_exec.mm (allowlisting ECF4-only sites).
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.name == "v41_integrated_model_exec.mm"]
    else:
        default_f = native_root / "runtime" / "v41_integrated_model_exec.mm"
        scan_files = [default_f] if default_f.is_file() else []

    allow_re = re.compile(
        r"\bconst\s+bool\s+use_in_cb_ram_ecf4\b|use_q_eng_overlap|q_eng_overlap|"
        r"kDeferredL14Only|tb3_hyb|encode_p7_engram_gather_aq"
    )
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            if "use_in_cb_ram_ecf4" not in code:
                continue
            # Check small local condition window (multi-line if conditions).
            win_start = max(0, idx - 2)
            win_end = min(len(lines), idx + 5)
            ctx = "\n".join(l.split("//", 1)[0] for l in lines[win_start:win_end])
            # Skip definitions and genuinely ECF4-only allowlisted sites.
            if allow_re.search(ctx):
                continue
            if "use_in_cb_tb3_engram" not in ctx:
                findings.append(
                    Finding(
                        rule="AST-55",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=code.find("use_in_cb_ram_ecf4") + 1,
                        symbol="tb3_engram_predicate_drift",
                        message=(
                            f"Branch tests 'use_in_cb_ram_ecf4' without pairing "
                            f"'use_in_cb_tb3_engram' at {fp.name}:{idx} (W12-02/W12-03, D-0009)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast56_runtime_max_slots_vs_kmaxbatch(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-56 (D-0009 #4, W12-13): Flag slot_id/kv_slot_id >= kMaxBatch or B > kMaxBatch
    before indexing p2_pool.*_data()/win_ring_*/sp_pos[...] without max_slots()/abi().max_batch.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".h")]
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp") and "probes" not in p.parts
        )

    cmp_re = re.compile(r"\b(?:kv_)?slot_id\s*>=\s*kMaxBatch\b|\bB\s*>\s*kMaxBatch\b")
    pool_idx_re = re.compile(
        r"p2_pool\.(?:engram_hist_data|slot_pos_data|slot_flags_data|win_ring_[A-Za-z0-9_]*)\s*\(|\bsp_pos\s*\["
    )
    rt_guard_re = re.compile(r"max_slots\s*\(|abi\s*\(\s*\)\.max_batch\b")

    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = cmp_re.search(code)
            if not m:
                continue
            win = "\n".join(l.split("//", 1)[0] for l in lines[max(0, idx - 6) : min(len(lines), idx + 18)])
            if pool_idx_re.search(win) and not rt_guard_re.search(win):
                findings.append(
                    Finding(
                        rule="AST-56",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="kmaxbatch_vs_max_slots",
                        message=(
                            f"Bounds check '{m.group(0)}' adjacent to p2_pool/sp_pos indexing at "
                            f"{fp.name}:{idx} omits runtime max_slots() / abi().max_batch (D-0009#4, W12-13)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast57_non_transactional_kv_grow(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-57 (W12-06): Flag direct grow_lazy_kv_slab( inside IntegratedForwardEngine runtime paths."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [
            p
            for p in explicit_files
            if p.is_file() and p.name in ("v41_integrated_model_exec.mm", "v41_integrated_forward.mm")
        ]
    else:
        scan_files = [
            p
            for p in (
                native_root / "runtime" / "v41_integrated_model_exec.mm",
                native_root / "runtime" / "v41_integrated_forward.mm",
            )
            if p.is_file()
        ]

    pat = re.compile(r"\bgrow_lazy_kv_slab\s*\(")
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-57",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="non_transactional_kv_grow::grow_lazy_kv_slab",
                        message=(
                            f"Direct non-transactional grow_lazy_kv_slab() in {fp.name}:{idx} — "
                            f"must use grow_lazy_kv_slab_with_external_residency() (W12-06)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast58_dead_void_pillar_discard(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-58 (W12-01, W12-05): Flag (void)dv_want; and zero-caller production symbols
    build_layer_dualview_slab / encode_p7_engram_gather_designb_mtl4.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp")]
        ref_files = scan_files
    else:
        scan_files = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file() and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp") and "probes" not in p.parts
        )
        ref_files = list(scan_files)

    void_re = re.compile(r"\(\s*void\s*\)\s*dv_want\s*;")
    target_syms = ("build_layer_dualview_slab", "encode_p7_engram_gather_designb_mtl4")
    def_hits: dict[str, tuple[Path, int, str]] = {}
    ref_counts: dict[str, int] = {s: 0 for s in target_syms}

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = void_re.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-58",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="dead_void_pillar::dv_want",
                        message=f"'(void)dv_want;' discards dual-view pillar decision at {fp.name}:{idx} (W12-01)",
                        snippet=raw.strip()[:200],
                    )
                )
        if fp.suffix in (".mm", ".cpp", ".cc"):
            for sym in target_syms:
                if sym in text:
                    for ln, _nm, _body in _extract_named_function_body(text, re.escape(sym)):
                        def_hits.setdefault(sym, (fp, ln, f"{sym}(...)"))

    for rp in ref_files:
        try:
            txt = rp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        stripped = _strip_line_comments_keep_lines(txt) if rp.suffix != ".py" else txt
        for sym in target_syms:
            if sym not in stripped:
                continue
            if rp.suffix in (".h", ".hpp"):
                continue
            cnt = len(re.findall(rf"\b{re.escape(sym)}\s*\(", stripped))
            if sym in def_hits and rp == def_hits[sym][0]:
                cnt = max(0, cnt - 1)
            ref_counts[sym] += cnt

    for sym, (fp, ln, snip) in def_hits.items():
        if ref_counts[sym] == 0:
            findings.append(
                Finding(
                    rule="AST-58",
                    severity="error",
                    file=str(fp),
                    line=ln,
                    col=1,
                    symbol=f"zero_caller_pillar::{sym}",
                    message=f"Production symbol '{sym}' at {fp.name}:{ln} has 0 callers (W12-01/W12-05)",
                    snippet=snip,
                )
            )
    return findings


def _check_ast59_pending_zero_commit_leak(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-59 (W12-04): In forward_step_inner after take_pending_zero_pages_batch, flag
    commit_and_signal_q4 / rollback_guard.committed = true / gpu_submitted = true paths
    lacking mark_zero_batch_in_flight.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.name == "v41_integrated_model_exec.mm"]
    else:
        default_f = native_root / "runtime" / "v41_integrated_model_exec.mm"
        scan_files = [default_f] if default_f.is_file() else []

    commit_re = re.compile(
        r"\bcommit_and_signal_q4\s*\(|\brollback_guard\.committed\s*=\s*true\b|\bgpu_submitted\s*=\s*true\b"
    )
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        for start_line, _fn, body in _extract_named_function_body(text, r"forward_step_inner"):
            take_m = re.search(r"\btake_pending_zero_pages_batch\s*\(", body)
            if not take_m:
                continue
            after_take = body[take_m.start() :]
            after_base = start_line + body.count("\n", 0, take_m.start())
            for cm in commit_re.finditer(after_take):
                # Look within a local window around the commit/mark site for mark_zero_batch_in_flight.
                lo = max(0, cm.start() - 600)
                hi = min(len(after_take), cm.end() + 600)
                ctx = after_take[lo:hi]
                if "mark_zero_batch_in_flight" in ctx:
                    continue
                ln = after_base + after_take.count("\n", 0, cm.start())
                line_start = after_take.rfind("\n", 0, cm.start()) + 1
                line_end = after_take.find("\n", cm.end())
                snip = after_take[line_start : (line_end if line_end >= 0 else len(after_take))].strip()[:200]
                findings.append(
                    Finding(
                        rule="AST-59",
                        severity="error",
                        file=str(fp),
                        line=ln,
                        col=1,
                        symbol=f"pending_zero_commit_leak::{cm.group(0).strip()}",
                        message=(
                            f"Commit site '{cm.group(0).strip()}' in forward_step_inner at {fp.name}:{ln} "
                            f"(after take_pending_zero_pages_batch) lacks nearby mark_zero_batch_in_flight() (W12-04)"
                        ),
                        snippet=snip,
                    )
                )
    return findings


def _check_ast60_pso_count_drift_and_resolve_mode(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-60 (W11-10, W11-19):
      - 1:1 pairing of compile_pso(...) and ++count in indexer_w0p1v2_dispatch.mm
      - resolve_mode_single in moe_dispatch.mm must not alias distinct modes onto the same PSO index
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        idx_files = [p for p in explicit_files if p.is_file() and p.name == "indexer_w0p1v2_dispatch.mm"]
        moe_files = [p for p in explicit_files if p.is_file() and p.name == "moe_dispatch.mm"]
    else:
        p_idx = native_root / "indexer" / "indexer_w0p1v2_dispatch.mm"
        p_moe = native_root / "moe" / "moe_dispatch.mm"
        idx_files = [p_idx] if p_idx.is_file() else []
        moe_files = [p_moe] if p_moe.is_file() else []

    comp_re = re.compile(r"([A-Za-z_][A-Za-z0-9_\[\]]*)\s*=\s*compile_pso\s*\(")
    for fp in idx_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = comp_re.search(code)
            if not m:
                continue
            target = m.group(1)
            # Check next 5 lines for ++count (allowing `if (!pso) return false;` in between).
            nxt = "\n".join(l.split("//", 1)[0] for l in lines[idx : min(len(lines), idx + 5)])
            if "++count" not in nxt and "count++" not in nxt:
                findings.append(
                    Finding(
                        rule="AST-60",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol=f"pso_count_drift::{target}",
                        message=(
                            f"compile_pso() assignment to '{target}' at {fp.name}:{idx} is missing "
                            f"matching '++count;' (W11-10)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )

    for fp in moe_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        for start_line, _fn, body in _extract_named_function_body(text, r"resolve_mode_single"):
            # Flag `if (mode_val == A || mode_val == B ...) return N;` where >= 2 distinct mode constants map to same N.
            branch_re = re.compile(r"if\s*\(([^)]+)\)\s*return\s+(\d+)\s*;")
            for bm in branch_re.finditer(body):
                cond, ret_val = bm.group(1), bm.group(2)
                modes = re.findall(r"mode_val\s*==\s*([A-Za-z_][A-Za-z0-9_]*)", cond)
                if len(set(modes)) >= 2:
                    ln = start_line + body.count("\n", 0, bm.start())
                    findings.append(
                        Finding(
                            rule="AST-60",
                            severity="error",
                            file=str(fp),
                            line=ln,
                            col=1,
                            symbol=f"resolve_mode_alias::ret_{ret_val}",
                            message=(
                                f"resolve_mode_single() aliases {len(set(modes))} distinct modes "
                                f"({', '.join(modes)}) onto PSO index {ret_val} at {fp.name}:{ln} (W11-19)"
                            ),
                            snippet=re.sub(r"\s+", " ", bm.group(0)).strip()[:200],
                        )
                    )
    return findings


def _eval_tg_dim(expr: str) -> int | None:
    expr = expr.strip()
    if re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        try:
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            if isinstance(val, (int, float)) and val >= 0:
                return int(val)
        except Exception:
            return None
    return None


def _check_ast61_inline_metal_tg_sram_bounds(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-61 (D-0112 #3): Scan inline Metal kernel strings in omlx/patches/deepseek_v41/
    for threadgroup array allocations exceeding 32768 B (error) or 16384 B (warning).
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix == ".py"]
    else:
        pdir = repo_root / "omlx" / "patches" / "deepseek_v41"
        scan_files = sorted(p for p in pdir.rglob("*.py") if p.is_file()) if pdir.is_dir() else []

    type_bytes = {
        "char": 1, "uchar": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
        "half": 2, "bfloat": 2, "bfloat16_t": 2, "short": 2, "ushort": 2, "int16_t": 2, "uint16_t": 2,
        "float": 4, "int": 4, "uint": 4, "int32_t": 4, "uint32_t": 4, "atomic_int": 4, "atomic_uint": 4,
        "half2": 4, "bfloat2": 4, "packed_bfloat4": 8, "half4": 8, "bfloat4": 8, "float2": 8, "int2": 8, "uint2": 8,
        "float4": 16, "int4": 16, "uint4": 16, "long": 8, "ulong": 8, "int64_t": 8, "uint64_t": 8,
    }
    tg_line_re = re.compile(r"\bthreadgroup\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^;]+);")
    arr_decl_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[[^\]]+\])+)")
    dim_re = re.compile(r"\[([^\]]+)\]")

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        file_cache[str(fp)] = lines
        if "threadgroup" not in text:
            continue
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            if "threadgroup" not in code:
                continue
            tm = tg_line_re.search(code)
            if not tm:
                continue
            ty = tm.group(1)
            elem_sz = type_bytes.get(ty)
            if elem_sz is None:
                continue
            decls_str = tm.group(2)
            for am in arr_decl_re.finditer(decls_str):
                name = am.group(1)
                dims_raw = dim_re.findall(am.group(2))
                total_elems = 1
                resolved_all = True
                for d in dims_raw:
                    v = _eval_tg_dim(d)
                    if v is None:
                        resolved_all = False
                        break
                    total_elems *= v
                if not resolved_all:
                    continue
                total_bytes = total_elems * elem_sz
                if total_bytes > 32768:
                    sev = "error"
                    msg = (
                        f"Inline Metal threadgroup array '{name}' ({ty}) uses {total_bytes} B "
                        f"(> 32768 B hard Apple Silicon TG SRAM limit — D-0112#3)"
                    )
                elif total_bytes > 16384:
                    sev = "warning"
                    msg = (
                        f"Inline Metal threadgroup array '{name}' ({ty}) uses {total_bytes} B "
                        f"(> 16384 B 2-TG/core occupancy limit — D-0112#3)"
                    )
                else:
                    continue
                findings.append(
                    Finding(
                        rule="AST-61",
                        severity=sev,
                        file=str(fp),
                        line=idx,
                        col=tm.start() + 1,
                        symbol=f"tg_sram_bound::{name}::{total_bytes}B",
                        message=msg,
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast62_orphan_native_helper_header(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-62 (D-0048 #2): Flag .hpp/.h helpers under omlx/native/deepseek_v41_metal41/
    with zero #include references in production .mm/.cpp TUs under omlx/native/.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        hdrs = [p for p in explicit_files if p.is_file() and p.suffix in (".h", ".hpp")]
        prod_srcs = [
            p
            for p in explicit_files
            if p.is_file() and p.suffix in (".mm", ".cpp", ".cc") and "test" not in p.name.lower()
        ]
    else:
        hdrs = sorted(
            p
            for p in native_root.rglob("*")
            if p.is_file()
            and p.suffix in (".h", ".hpp")
            and "probes" not in p.parts
            and "build" not in p.parts
        )
        omlx_native = native_root.parent
        search_root = omlx_native if omlx_native.is_dir() else native_root
        prod_srcs = sorted(
            p
            for p in search_root.rglob("*")
            if p.is_file()
            and p.suffix in (".mm", ".cpp", ".cc", ".h", ".hpp")
            and "probes" not in p.parts
            and "build" not in p.parts
            and not p.name.lower().startswith("test_")
            and "_test." not in p.name.lower()
        )

    # Collect all included header basenames from production files.
    inc_re = re.compile(r'^\s*#\s*(?:include|import)\s*[<"]([^>"]+)[>"]', re.MULTILINE)
    included_basenames: dict[str, set[Path]] = {}
    for sp in prod_srcs:
        try:
            text = sp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(sp)] = text.splitlines()
        for m in inc_re.finditer(text):
            base = Path(m.group(1)).name
            included_basenames.setdefault(base, set()).add(sp)

    for hp in hdrs:
        includers = included_basenames.get(hp.name, set()) - {hp}
        if not includers:
            findings.append(
                Finding(
                    rule="AST-62",
                    severity="warning",
                    file=str(hp),
                    line=1,
                    col=1,
                    symbol=f"orphan_helper_header::{hp.name}",
                    message=(
                        f"Native header '{hp.name}' has 0 #include references in production "
                        f"omlx/native/ TUs (tests excluded — D-0048#2)"
                    ),
                    snippet=hp.name,
                )
            )
    return findings


def _check_ast63_dead_statepool_recovery_method(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-63 (D-0048 #5): Flag public reset_*/recover_* methods on StatePoolManager
    with zero callers in omlx/native/deepseek_v41_metal41/runtime/.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        hdr_files = [p for p in explicit_files if p.is_file() and p.name == "state_pool.h"]
        rt_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp") and p.name != "state_pool.mm"]
    else:
        hp = native_root / "statepool" / "state_pool.h"
        hdr_files = [hp] if hp.is_file() else []
        rt_dir = native_root / "runtime"
        rt_files = (
            sorted(p for p in rt_dir.rglob("*") if p.is_file() and p.suffix in (".mm", ".cpp"))
            if rt_dir.is_dir()
            else []
        )

    if not hdr_files:
        return findings

    rt_text = "\n".join(
        _strip_line_comments_keep_lines(p.read_text(encoding="utf-8", errors="replace"))
        for p in rt_files
        if p.is_file()
    )
    cls_re = re.compile(r"\bclass\s+StatePoolManager\b[^{]*\{")
    meth_re = re.compile(r"\b((?:reset|recover)_[A-Za-z0-9_]+)\s*\(")

    for hp in hdr_files:
        try:
            text = hp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(hp)] = text.splitlines()
        stripped = _strip_line_comments_keep_lines(text)
        for cm in cls_re.finditer(stripped):
            bopen = cm.end() - 1
            bclose = _find_matching_delim(stripped, bopen, "{", "}")
            if bclose < 0:
                continue
            body = stripped[bopen : bclose + 1]
            base_line = text.count("\n", 0, bopen) + 1
            # Track public/private sections inside class body.
            section = "private"
            seen: set[str] = set()
            for offset_ln, raw_ln in enumerate(body.splitlines()):
                sm = re.match(r"^\s*(public|private|protected)\s*:", raw_ln)
                if sm:
                    section = sm.group(1)
                    continue
                if section != "public":
                    continue
                mm = meth_re.search(raw_ln)
                if not mm:
                    continue
                mname = mm.group(1)
                if mname in seen:
                    continue
                seen.add(mname)
                if not re.search(rf"(?:\.|->){re.escape(mname)}\s*\(", rt_text):
                    findings.append(
                        Finding(
                            rule="AST-63",
                            severity="error",
                            file=str(hp),
                            line=base_line + offset_ln,
                            col=mm.start() + 1,
                            symbol=f"dead_statepool_recovery::{mname}",
                            message=(
                                f"StatePoolManager::{mname}() declared at {hp.name}:{base_line + offset_ln} "
                                f"has 0 callers in runtime/ (D-0048#5)"
                            ),
                            snippet=raw_ln.strip()[:200],
                        )
                    )
    return findings


def _check_ast64_free_kv_pages_fsm_incomplete(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-64 (D-0048 #1): Verify StatePoolManager::free_kv_pages_count() sums all 4
    free/pending pools (kv_free_list, dirty_free_list, pending_zero_pages,
    zero_in_flight_pages_count).
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.name == "state_pool.mm"]
    else:
        sp = native_root / "statepool" / "state_pool.mm"
        scan_files = [sp] if sp.is_file() else []

    required = (
        "kv_free_list",
        "dirty_free_list",
        "pending_zero_pages",
        "zero_in_flight_pages_count",
    )
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        for start_line, _fn, body in _extract_named_function_body(text, r"(?:StatePoolManager::)?free_kv_pages_count"):
            missing = [tok for tok in required if tok not in body]
            if missing:
                findings.append(
                    Finding(
                        rule="AST-64",
                        severity="error",
                        file=str(fp),
                        line=start_line,
                        col=1,
                        symbol="free_kv_pages_fsm_incomplete",
                        message=(
                            f"StatePoolManager::free_kv_pages_count() at {fp.name}:{start_line} "
                            f"omits free/pending FSM pool(s): {', '.join(missing)} (D-0048#1)"
                        ),
                        snippet=re.sub(r"\s+", " ", body).strip()[:200],
                    )
                )
    return findings


def _check_ast65_narrowing_lrintf_overflow(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-65 (D-0133 #3): Flag int(std::lrintf( / (int)std::lrintf( / static_cast<int>(std::lrintf(."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp")]
    else:
        search_root = native_root.parent if native_root.parent.is_dir() else native_root
        scan_files = sorted(
            p
            for p in search_root.rglob("*")
            if p.is_file()
            and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp")
            and "probes" not in p.parts
            and "build" not in p.parts
        )

    pat = re.compile(
        r"(?:\bstatic_cast\s*<\s*(?:int|int32_t)\s*>\s*\(\s*|\(\s*(?:int|int32_t)\s*\)\s*|\b(?:int|int32_t)\s*\(\s*)"
        r"(?:std::)?lrintf\s*\("
    )
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("//", 1)[0]
            m = pat.search(code)
            if m:
                findings.append(
                    Finding(
                        rule="AST-65",
                        severity="error",
                        file=str(fp),
                        line=idx,
                        col=m.start() + 1,
                        symbol="narrowing_lrintf_overflow",
                        message=(
                            f"Narrowing cast around lrintf() at {fp.name}:{idx} — on ARM64 "
                            f"int(lrintf(+Inf)) == int(LONG_MAX) == -1 (clamps positive overflow to 0 — D-0133#3)"
                        ),
                        snippet=raw.strip()[:200],
                    )
                )
    return findings


def _check_ast66_unchecked_dspark_encode_return(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-66 (D-0133 #4): Flag discarded bool return values on encode_draft_head_*() calls in runtime/."""
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".mm", ".cpp")]
    else:
        rt_dir = native_root / "runtime"
        scan_files = (
            sorted(p for p in rt_dir.rglob("*") if p.is_file() and p.suffix in (".mm", ".cpp"))
            if rt_dir.is_dir()
            else []
        )

    call_re = re.compile(r"\b(encode_draft_head_[A-Za-z0-9_]+)\s*\(")
    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        if "encode_draft_head_" not in text:
            continue
        stripped = _strip_line_comments_keep_lines(text)
        lines = text.splitlines()
        for m in call_re.finditer(stripped):
            line_start = stripped.rfind("\n", 0, m.start()) + 1
            prefix = stripped[line_start : m.start()].rstrip()
            # Checked if preceded by `!`, `if (`, `return`, `=`, `&&`, `||`, `bool`, `(void)` is NOT checked!
            is_checked = bool(
                re.search(r"(?:!\s*|\breturn\b|\bif\s*\(|&&|\|\||[=?:,]|->|\.)$", prefix)
                and not re.search(r"\(\s*void\s*\)$", prefix)
            )
            # Member calls `disp.encode_draft_head_foo(...)` still need to inspect before `disp.`
            if prefix.endswith(".") or prefix.endswith("->"):
                obj_start = re.search(r"([A-Za-z0-9_.\->\s()=!&|?:,]+?)(?:[A-Za-z_][A-Za-z0-9_]*|\))\s*(?:\.|->)$", prefix)
                before_obj = obj_start.group(1).rstrip() if obj_start else ""
                is_checked = bool(
                    before_obj
                    and re.search(r"(?:!|\breturn\b|\bif\s*\(|&&|\|\||[=?:,])$", before_obj)
                    and not re.search(r"\(\s*void\s*\)$", before_obj)
                )
            if not is_checked:
                ln = stripped.count("\n", 0, m.start()) + 1
                raw_line = lines[ln - 1] if ln - 1 < len(lines) else m.group(0)
                findings.append(
                    Finding(
                        rule="AST-66",
                        severity="error",
                        file=str(fp),
                        line=ln,
                        col=m.start() - line_start + 1,
                        symbol=f"unchecked_dspark_encode::{m.group(1)}",
                        message=(
                            f"Return value of {m.group(1)}() at {fp.name}:{ln} is discarded "
                            f"(silently swallows draft-head dispatch failure — D-0133#4)"
                        ),
                        snippet=raw_line.strip()[:200],
                    )
                )
    return findings


def _check_ast67_mxfp8_exact_pack_nan_guard(
    native_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-67 (D-0133 #2): Verify pack_bf16_woa_to_2d_mxfp8_exact and
    try_pack_bf16_woa_to_2d_mxfp8_exact check std::isnan( and (code & 0x7Fu) == 0x7Fu.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix in (".cpp", ".mm")]
    else:
        scan_files = [
            p
            for p in (
                native_root / "dspark" / "dspark_pack.cpp",
                native_root / "runtime" / "v41_integrated_model_exec.mm",
            )
            if p.is_file()
        ]

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        file_cache[str(fp)] = text.splitlines()
        for start_line, fname, body in _extract_named_function_body(
            text, r"(?:try_)?pack_bf16_woa_to_2d_mxfp8_exact"
        ):
            missing = []
            if "std::isnan(" not in body and "isnan(" not in body:
                missing.append("std::isnan() rejection")
            if not re.search(r"\(\s*[A-Za-z_][A-Za-z0-9_]*\s*&\s*0x7[fF][uU]?\s*\)\s*==\s*0x7[fF][uU]?", body):
                missing.append("(code & 0x7Fu) == 0x7Fu check")
            if missing:
                findings.append(
                    Finding(
                        rule="AST-67",
                        severity="error",
                        file=str(fp),
                        line=start_line,
                        col=1,
                        symbol=f"mxfp8_exact_nan_guard::{fname}",
                        message=(
                            f"{fname}() at {fp.name}:{start_line} is missing: {', '.join(missing)} "
                            f"(risk of silently emitting MXFP8 NaN code 0x7F — D-0133#2)"
                        ),
                        snippet=f"{fname}(...)",
                    )
                )
    return findings


def _check_ast68_mlx_contiguity_before_eval_and_0d_stride(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-68 (D-0121 #1/#2): Repo-wide MLX row_contiguous/strides pre-eval() TOCTOU
    and 0-D scalar strides(-1) detector across omlx/custom_kernels/ and omlx/native/.
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [
            p for p in explicit_files if p.is_file() and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp")
        ]
    else:
        scan_files = []
        for sub in ("custom_kernels", "native"):
            sdir = repo_root / "omlx" / sub
            if not sdir.is_dir():
                continue
            scan_files.extend(
                sorted(
                    p
                    for p in sdir.rglob("*")
                    if p.is_file()
                    and p.suffix in (".cpp", ".mm", ".cc", ".h", ".hpp")
                    and "build" not in p.parts
                    and "probes" not in p.parts
                )
            )

    check_re = re.compile(
        r"\brow_contiguous\s*\(\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|"
        r"(?:\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\b([A-Za-z_][A-Za-z0-9_]*))\s*\.\s*flags\s*\(\s*\)\s*\.\s*row_contiguous\b|"
        r"(?:\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\b([A-Za-z_][A-Za-z0-9_]*))\s*\.\s*strides\s*\("
    )
    stride_neg1_re = re.compile(
        r"(?:\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\b([A-Za-z_][A-Za-z0-9_]*))\s*\.\s*strides\s*\(\s*-\s*1\s*\)"
    )
    rc_call_re = re.compile(r"\brow_contiguous\s*\(\s*\*?\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")

    for fp in scan_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "row_contiguous" not in text and ".strides(" not in text:
            continue
        file_cache[str(fp)] = text.splitlines()
        funcs = _extract_named_function_body(text, r"(?:[A-Za-z_][A-Za-z0-9_:]*::)?[A-Za-z_][A-Za-z0-9_]*")
        seen_in_file: set[tuple[int, str]] = set()
        for start_line, fname, body in funcs:
            short = fname.split("::")[-1]
            if short in ("if", "for", "while", "switch", "catch"):
                continue
            is_primitive_eval = short in ("eval_gpu", "eval_cpu")
            # Build simple alias map: `array input = x;` -> alias['x'] = {'x', 'input'}
            aliases: dict[str, set[str]] = {}
            for am in re.finditer(r"\b(?:mlx::core::)?array\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", body):
                lhs, rhs = am.group(1), am.group(2)
                aliases.setdefault(rhs, {rhs}).add(lhs)
                aliases.setdefault(lhs, {lhs}).add(rhs)

            # (a) Pre-eval() TOCTOU
            if not is_primitive_eval and (".eval(" in body or "core::eval(" in body):
                for cm in check_re.finditer(body):
                    v = next((g for g in cm.groups() if g), None)
                    if not v:
                        continue
                    v_names = aliases.get(v, {v})
                    prefix = body[: cm.start()]
                    suffix = body[cm.end() :]
                    eval_pat = re.compile(
                        r"\b(?:" + "|".join(re.escape(nm) for nm in sorted(v_names)) + r")\s*\.\s*eval\s*\("
                    )
                    core_eval_pat = re.compile(
                        r"\beval\s*\(\s*\{[^}]*\b(?:" + "|".join(re.escape(nm) for nm in sorted(v_names)) + r")\b"
                    )
                    eval_before = bool(eval_pat.search(prefix) or core_eval_pat.search(prefix))
                    eval_after = bool(eval_pat.search(suffix) or core_eval_pat.search(suffix))
                    if eval_after and not eval_before:
                        ln = start_line + body.count("\n", 0, cm.start())
                        key = (ln, f"pre_eval::{v}")
                        if key not in seen_in_file:
                            seen_in_file.add(key)
                            findings.append(
                                Finding(
                                    rule="AST-68",
                                    severity="error",
                                    file=str(fp),
                                    line=ln,
                                    col=1,
                                    symbol=f"mlx_contig_before_eval::{v}",
                                    message=(
                                        f"In {short}() ({fp.name}:{ln}), contiguity/stride of '{v}' is checked "
                                        f"BEFORE eval() — unscheduled MLX arrays report row_contiguous=true and "
                                        f"strides[-1]=1 until evaluated (heap over-read SIGSEGV — D-0121#1)"
                                    ),
                                    snippet=cm.group(0).strip()[:200],
                                )
                            )

            # (b) 0-D scalar strides(-1) / row_contiguous(v) without ndim() > 0 guard
            for pat_kind, pat in (("strides(-1)", stride_neg1_re), ("row_contiguous", rc_call_re)):
                for sm in pat.finditer(body):
                    v = next((g for g in sm.groups() if g), None)
                    if not v:
                        continue
                    prefix = body[: sm.start()]
                    ndim_guarded = bool(
                        re.search(rf"\b{re.escape(v)}\s*(?:\.|->)\s*ndim\s*\(\s*\)\s*(?:>\s*0|>=\s*1|==\s*[1-9]|!=\s*[1-9]|<\s*[1-9]|<=\s*0)", prefix)
                        or re.search(rf"\(\s*\*\s*{re.escape(v)}\s*\)\s*\.\s*ndim\s*\(\s*\)\s*(?:>\s*0|>=\s*1|==\s*[1-9]|!=\s*[1-9]|<\s*[1-9])", prefix)
                        or re.search(rf"\b{re.escape(v)}\s*\.\s*ndim\s*\(\s*\)", prefix)
                    )
                    if ndim_guarded:
                        continue
                    # For row_contiguous(v) in non-helper callers, avoid duplicate noise if strides(-1) already fired on same line.
                    ln = start_line + body.count("\n", 0, sm.start())
                    key = (ln, f"0d::{pat_kind}::{v}")
                    if key in seen_in_file:
                        continue
                    seen_in_file.add(key)
                    findings.append(
                        Finding(
                            rule="AST-68",
                            severity="error" if pat_kind == "strides(-1)" else "warning",
                            file=str(fp),
                            line=ln,
                            col=1,
                            symbol=f"mlx_0d_unguarded::{pat_kind}::{v}",
                            message=(
                                f"In {short}() ({fp.name}:{ln}), {pat_kind} on '{v}' has no preceding "
                                f"'{v}.ndim()' guard (throws std::out_of_range on 0-D scalars — D-0121#2)"
                            ),
                            snippet=sm.group(0).strip()[:200],
                        )
                    )
    return findings


def _check_ast69_direct_node_q_bypass(
    repo_root: Path,
    file_cache: dict[str, list[str]],
    explicit_files: list[Path] | None = None,
) -> list[Finding]:
    """AST-69 (D-0079 #2): Flag direct .node_q reads in omlx/patches/mlx_lm_mtp/
    outside pctree.py that bypass ensure_plan_node_q(...).
    """
    findings: list[Finding] = []
    if explicit_files is not None:
        scan_files = [p for p in explicit_files if p.is_file() and p.suffix == ".py" and p.name != "pctree.py"]
    else:
        mdir = repo_root / "omlx" / "patches" / "mlx_lm_mtp"
        scan_files = (
            sorted(p for p in mdir.rglob("*.py") if p.is_file() and p.name != "pctree.py")
            if mdir.is_dir()
            else []
        )

    pat = re.compile(r"\.node_q\b")
    for fp in scan_files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        file_cache[str(fp)] = lines
        for idx, raw in enumerate(lines, start=1):
            code = raw.split("#", 1)[0]
            m = pat.search(code)
            if not m:
                continue
            ctx = "\n".join(l.split("#", 1)[0] for l in lines[max(0, idx - 4) : idx])
            if "ensure_plan_node_q(" in ctx:
                continue
            findings.append(
                Finding(
                    rule="AST-69",
                    severity="error",
                    file=str(fp),
                    line=idx,
                    col=m.start() + 1,
                    symbol="direct_node_q_bypass",
                    message=(
                        f"Direct '.node_q' read at {fp.name}:{idx} bypasses "
                        f"ensure_plan_node_q(...) (breaks lazy GPU-q materialization — D-0079#2)"
                    ),
                    snippet=raw.strip()[:200],
                )
            )
    return findings


SYSTEM_HEADER_PREFIXES = (
    "/Library/Developer/",
    "/opt/homebrew/",
    "/Applications/Xcode.app/",
    "/usr/include/",
    "/usr/local/include/",
)

EXTERNAL_AST_PATH_SUBSTRINGS = (
    "/site-packages/",
    "/nanobind/",
    "/robin_map/",
    "/tsl/",
    "/include/c++/v1/",
    "/.local/share/uv/python/",
    "/Frameworks/Python.framework/",
)

EXTERNAL_AST_NAMESPACES = frozenset({
    "std",
    "__clang_cuda_runtime",
    "__cxxabiv1",
    "nanobind",
    "tsl",
})

_STREAM_FILE_RE = re.compile(rb'"file":\s*"((?:\\.|[^"\\])*)"')


def _build_external_header_prefixes(sdk_path: Path | None) -> tuple[str, ...]:
    prefixes: list[str] = list(SYSTEM_HEADER_PREFIXES)
    if sdk_path is not None:
        s = str(sdk_path)
        if s and s not in prefixes:
            prefixes.append(s)
    for flag in _detect_nanobind_includes():
        if flag.startswith("-I"):
            inc = flag[2:]
            if inc and inc not in prefixes:
                prefixes.append(inc)
    return tuple(prefixes)


def _is_external_ast_file(
    path: str,
    keep_norm_files: set[str],
    external_prefixes: tuple[str, ...],
) -> bool:
    if not path:
        return False
    if path in ("<built-in>", "<command line>"):
        return True
    if keep_norm_files and _norm_path(path) in keep_norm_files:
        return False
    if any(path.startswith(pref) for pref in external_prefixes):
        return True
    if any(sub in path for sub in EXTERNAL_AST_PATH_SUBSTRINGS):
        return True
    return False


def _extract_top_entry_file(node: dict[str, Any], inherited_file: str) -> str:
    loc = node.get("loc") or {}
    exp = loc.get("expansionLoc")
    if isinstance(exp, dict) and exp.get("file"):
        return str(exp["file"])
    if loc.get("file"):
        return str(loc["file"])
    rb = (node.get("range") or {}).get("begin") or {}
    if isinstance(rb, dict):
        rexp = rb.get("expansionLoc")
        if isinstance(rexp, dict) and rexp.get("file"):
            return str(rexp["file"])
        if rb.get("file"):
            return str(rb["file"])
    return inherited_file


def _should_drop_top_entry(
    node: dict[str, Any],
    entry_file: str,
    keep_norm_files: set[str],
    external_prefixes: tuple[str, ...],
) -> bool:
    if node.get("kind") == "NamespaceDecl" and node.get("name") in EXTERNAL_AST_NAMESPACES:
        return True
    return _is_external_ast_file(entry_file, keep_norm_files, external_prefixes)


def _inject_inherited_file_if_missing(node: dict[str, Any], entry_file: str) -> None:
    if not entry_file:
        return
    loc = node.get("loc")
    if not isinstance(loc, dict):
        node["loc"] = {"file": entry_file}
        return
    exp = loc.get("expansionLoc")
    if isinstance(exp, dict) and exp.get("file"):
        return
    if not loc.get("file"):
        loc["file"] = entry_file


def _stream_filter_clang_ast_json(
    stdout_stream: Any,
    keep_norm_files: set[str],
    external_prefixes: tuple[str, ...],
) -> tuple[dict[str, Any] | None, str | None]:
    """Stream Clang's 2-space-indented `-ast-dump=json` output with bounded memory.

    Drops top-level `TranslationUnitDecl.inner` entries originating in system/SDK,
    STL, nanobind, robin_map, or Python headers on the fly BEFORE `json.loads()`,
    eliminating multi-GiB RSS blowups (e.g. 14.75 GiB raw / 26.3 GiB RSS on
    `v41_metal41_ext.mm`) while preserving 100% of project/target TU nodes and
    Clang's pre-order `LastLocFilename` inheritance.
    """
    first_line = stdout_stream.readline()
    if not first_line:
        return None, None
    stripped_first = first_line.lstrip()
    if not stripped_first.startswith(b"{"):
        # Drain remaining output without buffering so child exits cleanly.
        for _ in stdout_stream:
            pass
        return None, None

    # Fallback for compact/non-standard JSON (e.g. single-line output in mocks).
    if first_line != b"{\n":
        chunks = [first_line]
        for line in stdout_stream:
            chunks.append(line)
        try:
            return json.loads(b"".join(chunks)), None
        except json.JSONDecodeError as exc:
            return None, f"JSON decode error: {exc}"

    root_prefix = bytearray(first_line)
    in_inner = False
    empty_inner = False
    last_file = ""

    # Read root object fields until `"inner": [` (or `"inner": []`).
    for line in stdout_stream:
        if b'"file":' in line:
            m = _STREAM_FILE_RE.search(line)
            if m:
                last_file = m.group(1).decode("utf-8", "replace")
        if line == b'  "inner": [\n':
            in_inner = True
            break
        if line == b'  "inner": []\n' or line == b'  "inner": [],\n':
            empty_inner = True
            break
        root_prefix.extend(line)
        if line == b"}\n":
            try:
                return json.loads(root_prefix), None
            except json.JSONDecodeError as exc:
                return None, f"JSON decode error: {exc}"

    # Assemble TranslationUnitDecl skeleton from root_prefix.
    raw_root = bytes(root_prefix).rstrip()
    if raw_root.endswith(b","):
        raw_root = raw_root[:-1]
    raw_root += b"\n}"
    try:
        ast_root = json.loads(raw_root)
    except json.JSONDecodeError as exc:
        for _ in stdout_stream:
            pass
        return None, f"JSON decode error (TU header): {exc}"

    if empty_inner or not in_inner:
        for _ in stdout_stream:
            pass
        ast_root["inner"] = []
        return ast_root, None

    kept: list[dict[str, Any]] = []
    # state: 0=idle between top-level entries, 1=buffering entry header before "inner",
    #        2=buffering kept entry body, 3=skipping dropped entry body (O(1) memory)
    state = 0
    buf = bytearray()
    entry_inherited_file = ""
    entry_eff_file = ""

    for line in stdout_stream:
        if b'"file":' in line:
            m = _STREAM_FILE_RE.search(line)
            if m:
                last_file = m.group(1).decode("utf-8", "replace")

        if state == 0:
            if line == b"    {\n":
                buf.clear()
                buf.extend(line)
                entry_inherited_file = last_file
                entry_eff_file = last_file
                state = 1
            elif line == b"  ]\n" or line == b"  ],\n":
                break
        elif state == 1:
            if line == b'      "inner": [\n':
                raw_hdr = bytes(buf).rstrip()
                if raw_hdr.endswith(b","):
                    raw_hdr = raw_hdr[:-1]
                raw_hdr += b"\n    }"
                try:
                    hdr_obj = json.loads(raw_hdr)
                except json.JSONDecodeError:
                    hdr_obj = {}
                entry_eff_file = _extract_top_entry_file(hdr_obj, entry_inherited_file)
                if _should_drop_top_entry(hdr_obj, entry_eff_file, keep_norm_files, external_prefixes):
                    buf.clear()
                    state = 3
                else:
                    buf.extend(line)
                    state = 2
            elif line == b"    },\n" or line == b"    }\n":
                buf.extend(b"    }\n")
                try:
                    obj = json.loads(buf)
                except json.JSONDecodeError as exc:
                    for _ in stdout_stream:
                        pass
                    return None, f"JSON decode error (top-level entry): {exc}"
                buf.clear()
                ef = _extract_top_entry_file(obj, entry_inherited_file)
                if not _should_drop_top_entry(obj, ef, keep_norm_files, external_prefixes):
                    _inject_inherited_file_if_missing(obj, ef)
                    kept.append(obj)
                state = 0
            else:
                buf.extend(line)
        elif state == 2:
            if line == b"    },\n" or line == b"    }\n":
                buf.extend(b"    }\n")
                try:
                    obj = json.loads(buf)
                except json.JSONDecodeError as exc:
                    for _ in stdout_stream:
                        pass
                    return None, f"JSON decode error (kept entry): {exc}"
                buf.clear()
                _inject_inherited_file_if_missing(obj, entry_eff_file)
                kept.append(obj)
                state = 0
            else:
                buf.extend(line)
        else:  # state == 3 (skipping dropped entry in O(1) memory)
            if line == b"    },\n" or line == b"    }\n":
                state = 0

    # Drain trailing closing `}` line cleanly.
    for _ in stdout_stream:
        pass

    ast_root["inner"] = kept
    return ast_root, None


def run_clang_ast_dump(
    clangpp: str,
    file_path: Path,
    native_root: Path | None,
    sdk_path: Path | None,
    extra_flags: Iterable[str] = (),
    timeout_s: int = 120,
    target_files: set[str] | None = None,
) -> tuple[dict[str, Any] | None, ParseDiagnostic]:
    flags = build_compile_flags(file_path, native_root=native_root, sdk_path=sdk_path, extra_flags=extra_flags)
    cmd = [clangpp, *flags, str(file_path)]
    keep_norm = {_norm_path(str(file_path))}
    if target_files:
        keep_norm |= target_files
    external_prefixes = _build_external_header_prefixes(sdk_path)

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1024 * 1024,
        )
    except OSError as exc:
        return None, ParseDiagnostic(file=str(file_path), ok=False, returncode=127, stderr_excerpt=str(exc))

    timed_out = threading.Event()
    stderr_buf = bytearray()

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                chunk = proc.stderr.read(8192)
                if not chunk:
                    break
                if len(stderr_buf) < 65536:
                    stderr_buf.extend(chunk[: 65536 - len(stderr_buf)])
        except OSError:
            pass

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()
    timer = threading.Timer(timeout_s, _on_timeout)
    timer.daemon = True
    timer.start()

    ast: dict[str, Any] | None = None
    parse_err: str | None = None
    try:
        assert proc.stdout is not None
        ast, parse_err = _stream_filter_clang_ast_json(proc.stdout, keep_norm, external_prefixes)
        proc.wait()
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        stderr_thread.join(timeout=2.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except OSError:
                pass

    stderr_text = stderr_buf.decode("utf-8", "replace").strip()
    if timed_out.is_set():
        return None, ParseDiagnostic(file=str(file_path), ok=False, returncode=124, stderr_excerpt="clang++ timed out")

    if ast is None:
        excerpt = (
            f"{parse_err}; stderr={stderr_text[:300]}"
            if parse_err
            else stderr_text[:500]
        )
        return None, ParseDiagnostic(
            file=str(file_path),
            ok=False,
            returncode=proc.returncode,
            stderr_excerpt=excerpt,
        )

    diag = ParseDiagnostic(
        file=str(file_path),
        ok=(proc.returncode == 0),
        returncode=proc.returncode,
        stderr_excerpt=stderr_text[:500] if proc.returncode != 0 else "",
    )
    return ast, diag


def _prune_system_tu_nodes(ast_root: dict[str, Any], target_files: set[str]) -> dict[str, Any]:
    """Drop top-level TU declarations originating strictly in system/SDK/external headers.

    Preserves 100% of user/project declarations (including inline/included project
    headers) while shrinking Metal/Foundation/libc++/nanobind ASTs for speed.
    """
    inner = ast_root.get("inner")
    if not isinstance(inner, list) or not inner:
        return ast_root
    external_prefixes = _build_external_header_prefixes(resolve_sdk_path())
    kept: list[dict[str, Any]] = []
    cur_file = ""
    for ch in inner:
        if not isinstance(ch, dict):
            continue
        cur_file = _extract_top_entry_file(ch, cur_file)
        if _should_drop_top_entry(ch, cur_file, target_files, external_prefixes):
            continue
        kept.append(ch)
    pruned = dict(ast_root)
    pruned["inner"] = kept
    return pruned


def analyze_files(
    files: list[Path],
    rules: set[str],
    clangpp: str,
    native_root: Path | None = None,
    extra_flags: Iterable[str] = (),
    check_included_headers: bool = False,
) -> tuple[list[Finding], list[ParseDiagnostic]]:
    sdk_path = resolve_sdk_path()
    file_cache: dict[str, list[str]] = {}
    all_findings: list[Finding] = []
    diags: list[ParseDiagnostic] = []
    seen_keys: set[tuple[str, str, int, int, str]] = set()

    # Build normalized set of all target files when scanning headers included by TUs.
    repo_header_set: set[str] = set()
    if check_included_headers and native_root is not None and native_root.is_dir():
        for p in native_root.rglob("*"):
            if p.suffix.lower() in (".h", ".hpp") and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts:
                repo_header_set.add(_norm_path(str(p)))

    # Cross-TU aggregators for AST-8 (ForwardScratchArena alloc completeness & dead encode_*_mtl4)
    ast8_fsa_fields: dict[str, tuple[str, int, int]] = {}
    ast8_assigned_fields: set[str] = set()
    ast8_encoder_defs: list[tuple[str, str, int, int]] = []
    ast8_encoder_calls: set[str] = set()
    # Cross-TU aggregators for AST-23 (dead *Config struct fields)
    ast23_config_fields: dict[str, dict[str, tuple[str, int, int]]] = {}
    ast23_referenced_members: set[str] = set()

    # ODR-1 (D-0027#2): Static header scan + dual-language compiled layout probe
    if "ODR-1" in rules:
        hdrs_for_odr: list[Path] = []
        if native_root is not None and native_root.is_dir() and check_included_headers:
            hdrs_for_odr = [
                p for p in sorted(native_root.rglob("*"))
                if p.is_file() and p.suffix.lower() in (".h", ".hpp")
                and not (set(p.parts) & EXCLUDED_DIRS) and "probes" not in p.parts
            ]
        else:
            hdrs_for_odr = [p for p in files if p.suffix.lower() in (".h", ".hpp")]
        for fi in _check_odr1_headers(hdrs_for_odr, file_cache):
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)
        if check_included_headers and native_root is not None and native_root.is_dir():
            for fi in _run_odr1_layout_probe(clangpp, native_root, sdk_path):
                key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_findings.append(fi)

    # AST-25 (D-0023#1/#2/#3/#7): Uninitialized pso_* members & missing .metal kernel cross-check
    if "AST-25" in rules:
        if check_included_headers and native_root is not None and native_root.is_dir():
            ast25_hits = _check_ast25_dispatchers(native_root, file_cache)
        else:
            exp_pairs: list[tuple[Path, Path]] = []
            for fp in files:
                if fp.suffix.lower() == ".mm":
                    hp = fp.with_suffix(".h")
                    exp_pairs.append((hp if hp.is_file() else Path(), fp))
            ast25_root = native_root if (native_root is not None and native_root.is_dir()) else (
                files[0].parent if files else Path(".")
            )
            ast25_hits = _check_ast25_dispatchers(ast25_root, file_cache, explicit_pairs=exp_pairs)
        for fi in ast25_hits:
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # AST-27 (D-0021#1): External residency set reserve/release pairing
    if "AST-27" in rules:
        ast27_root = native_root if (native_root is not None and native_root.is_dir()) else (
            files[0].parent if files else Path(".")
        )
        exp_files = None if (check_included_headers and native_root is not None and native_root.is_dir()) else files
        for fi in _check_ast27_external_set_pairing(ast27_root, file_cache, explicit_files=exp_files):
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # AST-28 (D-0021#2): Bidirectional orphan .metal kernel detector
    if "AST-28" in rules:
        ast28_root = native_root if (native_root is not None and native_root.is_dir()) else (
            files[0].parent if files else Path(".")
        )
        for fi in _check_ast28_orphan_metal_kernels(ast28_root, file_cache):
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # AST-30 (D-0050#2): Canonical v41_metal41_abi.h struct redefinitions
    if "AST-30" in rules:
        ast30_root = native_root if (native_root is not None and native_root.is_dir()) else (
            files[0].parent if files else Path(".")
        )
        exp_f30 = None if (check_included_headers and native_root is not None and native_root.is_dir()) else files
        for fi in _check_ast30_abi_struct_redefs(ast30_root, file_cache, explicit_files=exp_f30):
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # BUILD-1 (D-0056#1): -Werror=shorten-64-to-32 & >=6 uint64_t + discarded uint32_t signature check
    if "BUILD-1" in rules:
        b1_root = native_root if (native_root is not None and native_root.is_dir()) else (
            files[0].parent if files else Path(".")
        )
        exp_b1 = None if (check_included_headers and native_root is not None and native_root.is_dir()) else files
        for fi in _check_build1_shorten_and_u64_sig(b1_root, file_cache, explicit_files=exp_b1):
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # AST-34 / AST-35 / AST-36 (W7-06, D-0003#2/#3)
    text_root = native_root if (native_root is not None and native_root.is_dir()) else (
        files[0].parent if files else Path(".")
    )
    exp_text_files = None if (check_included_headers and native_root is not None and native_root.is_dir()) else files
    for rule_id, fn in (
        ("AST-34", _check_ast34_non_atomic_grow_lazy_kv_slab),
        ("AST-35", _check_ast35_fd_rule_of_five),
        ("AST-36", _check_ast36_u32_align_mask_on_u64),
        ("AST-37", _check_ast37_unchecked_base_ptr_arith),
        ("AST-38", _check_ast38_nonatomic_bool_ready),
        ("AST-40", _check_ast40_decode_attn_max_slots_guard),
        ("AST-41", _check_ast41_args_max_batch_kmaxbatch),
        ("AST-42", _check_ast42_void_use_silencers),
        ("AST-44", _check_ast44_forward_scratch_liveness),
        ("AST-45", _check_ast45_external_residency_leak),
        ("AST-46", _check_ast46_residency_set_count_bound),
        ("AST-47", _check_ast47_benchmark_unchecked_vector_access),
        ("AST-48", _check_ast48_void_chunk_cap_silencers),
        ("AST-50", _check_ast50_dead_forward_step_request_field),
        ("AST-51", _check_ast51_bare_mtl4_commit_no_options),
        ("AST-52", _check_ast52_shared_event_single_queue),
        ("AST-53", _check_ast53_raw_hardware_concurrency),
        ("AST-54", _check_ast54_dead_encode_mtl4_wrappers),
        ("AST-55", _check_ast55_tb3_engram_predicate_drift),
        ("AST-56", _check_ast56_runtime_max_slots_vs_kmaxbatch),
        ("AST-57", _check_ast57_non_transactional_kv_grow),
        ("AST-58", _check_ast58_dead_void_pillar_discard),
        ("AST-59", _check_ast59_pending_zero_commit_leak),
        ("AST-60", _check_ast60_pso_count_drift_and_resolve_mode),
        ("AST-62", _check_ast62_orphan_native_helper_header),
        ("AST-63", _check_ast63_dead_statepool_recovery_method),
        ("AST-64", _check_ast64_free_kv_pages_fsm_incomplete),
        ("AST-65", _check_ast65_narrowing_lrintf_overflow),
        ("AST-66", _check_ast66_unchecked_dspark_encode_return),
        ("AST-67", _check_ast67_mxfp8_exact_pack_nan_guard),
    ):
        if rule_id in rules:
            for fi in fn(text_root, file_cache, explicit_files=exp_text_files):
                key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_findings.append(fi)

    for rule_id, fn in (
        ("AST-39", _check_ast39_ane_compile_mutex),
        ("AST-43", _check_ast43_mrc_objc_array_literal_null_check),
        ("AST-49", _check_ast49_nanobind_gil_release),
        ("AST-61", _check_ast61_inline_metal_tg_sram_bounds),
        ("AST-68", _check_ast68_mlx_contiguity_before_eval_and_0d_stride),
        ("AST-69", _check_ast69_direct_node_q_bypass),
    ):
        if rule_id in rules:
            for fi in fn(REPO_ROOT, file_cache, explicit_files=exp_text_files):
                key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_findings.append(fi)

    for fp in files:
        resolved = fp.resolve()
        target_set = {_norm_path(str(resolved))}
        if check_included_headers:
            target_set |= repo_header_set

        ast, diag = run_clang_ast_dump(
            clangpp=clangpp,
            file_path=resolved,
            native_root=native_root,
            sdk_path=sdk_path,
            extra_flags=extra_flags,
            target_files=target_set,
        )
        diags.append(diag)
        if ast is None:
            continue

        ast = _prune_system_tu_nodes(ast, target_set)
        param_map = _collect_function_param_names(ast) if ("AST-1" in rules or "AST-7" in rules) else {}
        tu_findings: list[Finding] = []
        if "AST-1" in rules:
            tu_findings.extend(_check_ast1(ast, target_set, param_map, file_cache))
        if "AST-2" in rules:
            tu_findings.extend(_check_ast2(ast, target_set, file_cache))
        if "AST-3" in rules:
            tu_findings.extend(_check_ast3(ast, target_set, file_cache))
        if "AST-4" in rules:
            tu_findings.extend(_check_ast4(ast, target_set, file_cache))
        if "AST-5" in rules:
            tu_findings.extend(_check_ast5(ast, target_set, file_cache))
        if "AST-6" in rules:
            tu_findings.extend(_check_ast6(ast, target_set, file_cache))
        if "AST-7" in rules:
            tu_findings.extend(_check_ast7(ast, target_set, param_map, file_cache))
        if "AST-8" in rules:
            facts = _collect_ast8_tu_facts(ast, target_set, resolved, file_cache)
            tu_findings.extend(facts["local_findings"])
            for fn, loc_t in facts["fsa_fields"].items():
                ast8_fsa_fields.setdefault(fn, loc_t)
            ast8_assigned_fields |= facts["assigned_fields"]
            ast8_encoder_defs.extend(facts["encoder_defs"])
            ast8_encoder_calls |= facts["encoder_calls"]
        if "AST-9" in rules:
            tu_findings.extend(_check_ast9(ast, target_set, file_cache))
        if "AST-10" in rules:
            tu_findings.extend(_check_ast10(ast, target_set, file_cache))
        if "AST-11" in rules:
            tu_findings.extend(_check_ast11(ast, target_set, file_cache))
        if "AST-12" in rules:
            tu_findings.extend(_check_ast12(ast, target_set, file_cache))
        if "AST-13" in rules:
            tu_findings.extend(_check_ast13(ast, target_set, file_cache))
        if "AST-14" in rules:
            tu_findings.extend(_check_ast14(ast, target_set, file_cache))
        if "AST-15" in rules:
            tu_findings.extend(_check_ast15(ast, target_set, file_cache))
        if "AST-16" in rules:
            tu_findings.extend(_check_ast16(ast, target_set, file_cache))
        if "AST-17" in rules:
            tu_findings.extend(_check_ast17(ast, target_set, file_cache))
        if "AST-18" in rules:
            tu_findings.extend(_check_ast18(ast, target_set, file_cache))
        if "AST-19" in rules:
            tu_findings.extend(_check_ast19(ast, target_set, file_cache))
        if "AST-20" in rules:
            tu_findings.extend(_check_ast20(ast, target_set, file_cache))
        if "AST-21" in rules:
            tu_findings.extend(_check_ast21(ast, target_set, file_cache))
        if "AST-22" in rules:
            tu_findings.extend(_check_ast22(ast, target_set, file_cache))
        if "AST-23" in rules:
            cf, rm = _collect_ast23_facts(ast, target_set)
            for qn, fmap in cf.items():
                ast23_config_fields.setdefault(qn, {}).update(fmap)
            ast23_referenced_members |= rm
        if "AST-24" in rules:
            tu_findings.extend(_check_ast24(ast, target_set, file_cache))
        if "AST-26" in rules:
            tu_findings.extend(_check_ast26(ast, target_set, file_cache))
        if "AST-29" in rules:
            tu_findings.extend(_check_ast29_quarantine_statics(ast, target_set, file_cache))
        if "AST-31" in rules:
            tu_findings.extend(_check_ast31_ced_exact_propagation(ast, target_set, file_cache))
        if "AST-32" in rules:
            tu_findings.extend(_check_ast32_commit_verify_token_map(ast, target_set, file_cache))
        if "AST-33" in rules:
            tu_findings.extend(_check_ast33_discarded_bool_encode(ast, target_set, file_cache))

        for fi in tu_findings:
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # Finalize cross-TU AST-8b (unallocated ForwardScratchArena id<MTLBuffer> fields)
    if "AST-8" in rules and ast8_fsa_fields:
        for fname, (ff, fln, fcol) in sorted(ast8_fsa_fields.items()):
            if fname in ast8_assigned_fields:
                continue
            fi = Finding(
                rule="AST-8",
                severity="error",
                file=ff,
                line=fln,
                col=fcol,
                symbol=f"ForwardScratchArena::{fname}",
                message=(
                    f"ForwardScratchArena buffer field '{fname}' has no non-nil assignment "
                    f"in scanned TU(s) (dead/unallocated scratch — S-0002 #3 / S-0004 #2)"
                ),
                snippet=_node_line_snippet(file_cache, ff, fln),
            )
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # Finalize cross-TU AST-8c (dead encode_*_mtl4 encoders with no caller in runtime/)
    if "AST-8" in rules and ast8_encoder_defs:
        for ename, ef, eln, ecol in ast8_encoder_defs:
            if ename in ast8_encoder_calls or ename in DEAD_ENCODER_ALLOWLIST:
                continue
            fi = Finding(
                rule="AST-8",
                severity="warning",
                file=ef,
                line=eln,
                col=ecol,
                symbol=f"dead_encoder::{ename}",
                message=(
                    f"Encoder '{ename}' is defined in kernel subdir with no caller in runtime/ "
                    f"(dead encoder — S-0008 #5)"
                ),
                snippet=_node_line_snippet(file_cache, ef, eln),
            )
            key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
            if key not in seen_keys:
                seen_keys.add(key)
                all_findings.append(fi)

    # Finalize cross-TU AST-23 (dead / unreferenced *Config struct fields — D-0027#3)
    if "AST-23" in rules and ast23_config_fields:
        for qname, fmap in sorted(ast23_config_fields.items()):
            for fname, (ff, fln, fcol) in sorted(fmap.items()):
                if fname in ast23_referenced_members:
                    continue
                fi = Finding(
                    rule="AST-23",
                    severity="warning",
                    file=ff,
                    line=fln,
                    col=fcol,
                    symbol=f"{qname}::{fname}",
                    message=(
                        f"Config field '{qname}::{fname}' is never referenced in scanned "
                        f"implementation TU(s) (dead/ignored config knob — D-0027#3)"
                    ),
                    snippet=_node_line_snippet(file_cache, ff, fln),
                )
                key = (fi.rule, _norm_path(fi.file), fi.line, fi.col, fi.symbol)
                if key not in seen_keys:
                    seen_keys.add(key)
                    all_findings.append(fi)

    all_findings.sort(key=lambda f: (f.rule, f.file, f.line, f.col))
    return all_findings, diags


def discover_native_sources(native_root: Path, include_probes: bool = False) -> list[Path]:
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


def _parse_rules(raw_rules: list[str] | None) -> set[str]:
    if not raw_rules:
        return set(ALL_RULES)
    selected: set[str] = set()
    for item in raw_rules:
        for tok in item.split(","):
            t = tok.strip().upper()
            if not t:
                continue
            if t not in ALL_RULES:
                raise ValueError(f"Unknown rule '{t}'. Expected subset of {', '.join(ALL_RULES)}.")
            selected.add(t)
    return selected or set(ALL_RULES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="KNighter/ProveNFix Clang-AST invariant checker (AST-1..AST-6)."
    )
    parser.add_argument("--files", nargs="+", type=Path, help="Explicit .cpp/.mm/.h/.hpp files to check.")
    parser.add_argument("--scan-native", action="store_true", help="Scan all production native TUs and headers.")
    parser.add_argument("--native-root", type=Path, default=NATIVE_ROOT, help="Native source root directory.")
    parser.add_argument("--include-probes", action="store_true", help="Include probes/ when using --scan-native.")
    parser.add_argument("--rules", nargs="+", help="Subset of rules (e.g. AST-1,AST-3 or AST-1 AST-6).")
    parser.add_argument("--json-out", type=Path, help="Write structured JSON report to this path.")
    parser.add_argument("--clang", type=str, default=None, help="Path to clang++ binary.")
    parser.add_argument(
        "--extra-flag",
        action="append",
        default=[],
        help="Extra flag forwarded to clang++ (repeatable).",
    )
    args = parser.parse_args(argv)

    if not args.files and not args.scan_native:
        parser.error("Provide --files <paths...> and/or --scan-native.")

    try:
        rules = _parse_rules(args.rules)
        clangpp = resolve_clangpp(args.clang)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    target_files: list[Path] = []
    if args.files:
        for fp in args.files:
            if not fp.is_file():
                print(f"error: file not found: {fp}", file=sys.stderr)
                return 2
            target_files.append(fp)
    if args.scan_native:
        if not args.native_root.is_dir():
            print(f"error: native root not found: {args.native_root}", file=sys.stderr)
            return 2
        target_files.extend(discover_native_sources(args.native_root, include_probes=args.include_probes))

    findings, diags = analyze_files(
        files=target_files,
        rules=rules,
        clangpp=clangpp,
        native_root=args.native_root if args.native_root.is_dir() else None,
        extra_flags=args.extra_flag,
        check_included_headers=args.scan_native,
    )

    counts_by_rule = {r: 0 for r in sorted(rules)}
    for fi in findings:
        counts_by_rule[fi.rule] = counts_by_rule.get(fi.rule, 0) + 1

    report = {
        "tool": "check_cpp_ast_invariants",
        "clang": clangpp,
        "rules": sorted(rules),
        "files_scanned": [str(p) for p in target_files],
        "parse_failures": [asdict(d) for d in diags if not d.ok],
        "total_findings": len(findings),
        "counts_by_rule": counts_by_rule,
        "findings": [asdict(f) for f in findings],
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if findings:
        for fi in findings:
            print(
                f"{fi.file}:{fi.line}:{fi.col}: [{fi.rule}/{fi.severity}] {fi.symbol}: {fi.message}",
                flush=True,
            )
        print(
            f"\nSummary: {len(findings)} finding(s) across {len(target_files)} TU(s) "
            f"({', '.join(f'{k}={v}' for k, v in counts_by_rule.items())})",
            flush=True,
        )
        return 1

    failed_parses = sum(1 for d in diags if not d.ok)
    print(
        f"OK: 0 findings across {len(target_files)} TU(s) "
        f"(rules={','.join(sorted(rules))}, parse_errors={failed_parses})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
