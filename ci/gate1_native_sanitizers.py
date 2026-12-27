#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate 1 pure-CPU native C++20/ObjC++ sanitizer harness runner.

Compiles and runs all pure-CPU sanitizer harnesses under tests/cpp/ with zero GPU access:
  - test_up4_p02_feedback_ring_tsan.cpp (TSan)
  - test_up7_p02_serving_fsm_native.cpp (ASan+UBSan and TSan)
  - test_residency_lifecycle_asan.mm    (ASan+UBSan, pure-CPU Metal mocks)
  - test_dispatch_routing_matrix.cpp    (ASan+UBSan)
  - fuzz_codecs_roundtrip.cpp --smoke   (ASan+UBSan)

Exits non-zero if any harness fails to compile or fails at runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_V41 = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
TESTS_CPP = REPO_ROOT / "tests" / "cpp"


@dataclass
class HarnessSpec:
    name: str
    compiler: str  # "llvm_or_apple" or "apple" (ObjC++ / Metal SDK headers)
    flags: List[str]
    includes: List[Path]
    sources: List[Path]
    link_flags: List[str]
    run_args: List[str]
    env_extra: dict


@dataclass
class HarnessResult:
    name: str
    status: str  # "PASS" | "COMPILE_FAIL" | "RUN_FAIL"
    returncode: int
    duration_s: float
    compiler_used: str
    stdout_tail: str
    stderr_tail: str


def _pick_compiler(kind: str) -> str:
    apple = "/usr/bin/clang++"
    llvm = "/opt/homebrew/opt/llvm/bin/clang++"
    if kind == "apple":
        if Path(apple).exists():
            return apple
        return shutil.which("clang++") or apple
    if Path(llvm).exists():
        return llvm
    if Path(apple).exists():
        return apple
    return shutil.which("clang++") or apple


def build_specs() -> List[HarnessSpec]:
    asan_flags = [
        "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
    ]
    tsan_flags = [
        "-std=c++20", "-O2", "-g", "-pthread", "-Wall", "-Wextra", "-Werror",
        "-fsanitize=thread", "-fno-omit-frame-pointer",
    ]
    common_asan_env = {
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }
    common_tsan_env = {
        "TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1",
    }

    return [
        HarnessSpec(
            name="up4_p02_feedback_ring_tsan",
            compiler="apple",
            flags=tsan_flags,
            includes=[NATIVE_V41 / "include", NATIVE_V41 / "runtime"],
            sources=[TESTS_CPP / "test_up4_p02_feedback_ring_tsan.cpp"],
            link_flags=[],
            run_args=[],
            env_extra=common_tsan_env,
        ),
        HarnessSpec(
            name="up7_p02_serving_fsm_asan_ubsan",
            compiler="llvm_or_apple",
            flags=asan_flags,
            includes=[REPO_ROOT / "omlx" / "native" / "serving_fsm"],
            sources=[TESTS_CPP / "test_up7_p02_serving_fsm_native.cpp"],
            link_flags=[],
            run_args=[],
            env_extra=common_asan_env,
        ),
        HarnessSpec(
            name="up7_p02_serving_fsm_tsan",
            compiler="apple",
            flags=tsan_flags,
            includes=[REPO_ROOT / "omlx" / "native" / "serving_fsm"],
            sources=[TESTS_CPP / "test_up7_p02_serving_fsm_native.cpp"],
            link_flags=[],
            run_args=[],
            env_extra=common_tsan_env,
        ),
        HarnessSpec(
            name="residency_lifecycle_asan",
            compiler="apple",
            flags=["-fobjc-arc"] + asan_flags,
            includes=[NATIVE_V41 / "include", NATIVE_V41 / "runtime"],
            sources=[
                NATIVE_V41 / "runtime" / "residency_arena.mm",
                TESTS_CPP / "test_residency_lifecycle_asan.mm",
            ],
            link_flags=["-framework", "Foundation", "-framework", "Metal"],
            run_args=[],
            env_extra=common_asan_env,
        ),
        HarnessSpec(
            name="state_pool_invariants_asan",
            compiler="apple",
            flags=["-fobjc-arc"] + asan_flags,
            includes=[NATIVE_V41 / "include", NATIVE_V41 / "statepool"],
            sources=[
                NATIVE_V41 / "statepool" / "state_pool.mm",
                TESTS_CPP / "test_state_pool_invariants_asan.mm",
            ],
            link_flags=["-framework", "Foundation", "-framework", "Metal"],
            run_args=[],
            env_extra=common_asan_env,
        ),
        HarnessSpec(
            name="set24_plan_invariants_asan",
            compiler="apple",
            flags=["-fobjc-arc"] + asan_flags,
            includes=[NATIVE_V41 / "include", NATIVE_V41 / "runtime"],
            sources=[
                NATIVE_V41 / "runtime" / "mmap_arena_loader.mm",
                NATIVE_V41 / "runtime" / "residency_arena.mm",
                NATIVE_V41 / "runtime" / "metal41_runtime.mm",
                NATIVE_V41 / "runtime" / "step_dispatcher.mm",
                TESTS_CPP / "test_set24_plan_invariants_asan.mm",
            ],
            link_flags=["-framework", "Foundation", "-framework", "Metal"],
            run_args=[],
            env_extra=common_asan_env,
        ),
        HarnessSpec(
            name="dispatch_routing_matrix_asan",
            compiler="llvm_or_apple",
            flags=asan_flags,
            includes=[
                NATIVE_V41 / "include",
                NATIVE_V41 / "moe",
                NATIVE_V41 / "statepool",
            ],
            sources=[
                NATIVE_V41 / "moe" / "moe_c4_b2_pack.cpp",
                TESTS_CPP / "test_dispatch_routing_matrix.cpp",
            ],
            link_flags=[],
            run_args=[],
            env_extra=common_asan_env,
        ),
        HarnessSpec(
            name="fuzz_codecs_roundtrip_smoke_asan",
            compiler="apple",
            flags=[
                "-std=c++20", "-O2", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            ],
            includes=[
                NATIVE_V41 / "include",
                NATIVE_V41 / "codecs",
                NATIVE_V41 / "moe",
                NATIVE_V41 / "dspark",
            ],
            sources=[
                NATIVE_V41 / "codecs" / "splitzip12_pack.cpp",
                NATIVE_V41 / "codecs" / "ecf4_engram_pack.cpp",
                NATIVE_V41 / "codecs" / "engram_designb_pack.cpp",
                NATIVE_V41 / "moe" / "moe_c4_b2_pack.cpp",
                NATIVE_V41 / "dspark" / "dspark_pack.cpp",
                TESTS_CPP / "fuzz_codecs_roundtrip.cpp",
            ],
            link_flags=[],
            run_args=["--smoke"],
            env_extra=common_asan_env,
        ),
    ]


def _tail(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text.strip()
    return text[-limit:].strip()


def run_harness(spec: HarnessSpec, build_dir: Path, timeout_s: int) -> HarnessResult:
    compiler = _pick_compiler(spec.compiler)
    bin_path = build_dir / spec.name
    cmd = [compiler] + list(spec.flags)
    for inc in spec.includes:
        cmd.append(f"-I{inc}")
    for src in spec.sources:
        cmd.append(str(src))
    cmd.extend(spec.link_flags)
    cmd.extend(["-o", str(bin_path)])

    t0 = time.monotonic()
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if cp.returncode != 0:
        return HarnessResult(
            name=spec.name,
            status="COMPILE_FAIL",
            returncode=cp.returncode,
            duration_s=time.monotonic() - t0,
            compiler_used=compiler,
            stdout_tail=_tail(cp.stdout),
            stderr_tail=_tail(cp.stderr),
        )

    env = os.environ.copy()
    env.update(spec.env_extra)
    rp = subprocess.run(
        [str(bin_path)] + list(spec.run_args),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )
    dt = time.monotonic() - t0
    return HarnessResult(
        name=spec.name,
        status="PASS" if rp.returncode == 0 else "RUN_FAIL",
        returncode=rp.returncode,
        duration_s=dt,
        compiler_used=compiler,
        stdout_tail=_tail(rp.stdout),
        stderr_tail=_tail(rp.stderr),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 1 pure-CPU native sanitizer runner")
    parser.add_argument(
        "--harness",
        action="append",
        default=None,
        help="Run only named harness(es) (repeatable).",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Per-harness timeout (s).")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = parser.parse_args(argv)

    specs = build_specs()
    if args.harness:
        wanted = set(args.harness)
        specs = [s for s in specs if s.name in wanted]
        if not specs:
            print(f"ERROR: no harnesses matched {sorted(wanted)}", file=sys.stderr)
            return 2

    results: List[HarnessResult] = []
    with tempfile.TemporaryDirectory(prefix="gate1_sanitizers_") as tmp:
        build_dir = Path(tmp)
        for spec in specs:
            res = run_harness(spec, build_dir, args.timeout)
            results.append(res)
            if not args.json:
                print(f"[{res.status}] {res.name} ({res.duration_s:.2f}s, {Path(res.compiler_used).name})")
                if res.status != "PASS":
                    if res.stdout_tail:
                        print(f"  stdout: {res.stdout_tail}")
                    if res.stderr_tail:
                        print(f"  stderr: {res.stderr_tail}")
                elif "FINDING" in res.stdout_tail:
                    for line in res.stdout_tail.splitlines():
                        if "[FINDING]" in line:
                            print(f"  {line}")

    failed = [r for r in results if r.status != "PASS"]
    if args.json:
        print(json.dumps({
            "total": len(results),
            "passed": len(results) - len(failed),
            "failed": len(failed),
            "results": [asdict(r) for r in results],
        }, indent=2))
    else:
        print(f"Summary: {len(results) - len(failed)}/{len(results)} passed")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
