#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build script for Pillar 1 native C++20/ObjC++ Metal 4.1 nanobind==3.1.0 extension.

Builds directly against the active Python environment (`/Users/omlx/dsp41-dspine/omlx-venv-085`
where `nanobind==3.1.0` is installed — zero separate `nb_venv`!) using:
    clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Werror
against MacOSX27.2.sdk (Metal 4.1), producing:
    <repo_root>/build/_v41_metal41_ext<EXT_SUFFIX>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent
NATIVE_ROOT = RUNTIME_DIR.parent
REPO_ROOT = NATIVE_ROOT.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
try:
    _xcrun_sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    SDK_PATH = Path(_xcrun_sdk) if _xcrun_sdk else Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
except Exception:
    SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def _locate_nanobind() -> tuple[Path, Path, str]:
    """Locate nanobind==3.1.0 directly from the active Python environment."""
    try:
        import nanobind  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "nanobind==3.1.0 is required in the active Python environment "
            f"({sys.executable})."
        ) from exc

    ver = getattr(nanobind, "__version__", "unknown")
    if ver != "3.1.0":
        raise RuntimeError(
            f"HARD GUARD (v3 Pillar 1): expected nanobind==3.1.0 to match MLX 0.32.5 ABI, "
            f"found {ver!r} in {sys.executable}"
        )
    inc = Path(nanobind.include_dir()).resolve()
    nb_root = inc.parent
    src = nb_root / "src"
    robin_inc = nb_root / "ext" / "robin_map" / "include"
    if not (src / "nb_combined.cpp").is_file():
        raise RuntimeError(f"nanobind source file missing: {src / 'nb_combined.cpp'}")
    return inc, robin_inc if robin_inc.is_dir() else src, ver


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def build_extension(build_dir: Path = DEFAULT_BUILD_DIR, inplace: bool = False) -> Path:
    build_dir = build_dir.resolve()
    obj_dir = build_dir / "p1_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"

    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"_v41_metal41_ext{ext_suffix}"

    sdk_flags: list[str] = []
    if SDK_PATH.is_dir():
        sdk_flags = ["-isysroot", str(SDK_PATH)]

    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        f"-I{NATIVE_ROOT / 'include'}",
        f"-I{RUNTIME_DIR}",
        f"-I{nb_inc}",
        f"-I{robin_inc}",
        f"-I{py_inc}",
    ]

    # 1. Compile nanobind==3.1.0 runtime object directly from omlx-venv-085
    nb_obj = obj_dir / "nb_combined.o"
    if not nb_obj.is_file() or nb_obj.stat().st_mtime < nb_src.stat().st_mtime:
        _run([
            *common_flags,
            "-DNB_COMPACT_ASSERTIONS",
            "-c",
            str(nb_src),
            "-o",
            str(nb_obj),
        ])

    # 2. Compile EVERY unified Pillar 1..9 C++20 & ObjC++20 source with strict -DNDEBUG -Wall -Wextra -Werror!
    cpp_sources = [
        NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp",
        NATIVE_ROOT / "moe" / "tb3_moe_q3_g64.cpp",
        NATIVE_ROOT / "moe" / "moe_sme2_splite.cpp",
        NATIVE_ROOT / "moe" / "moe_tb2_pack.cpp",
        NATIVE_ROOT / "codecs" / "dense_e3m3_pack.cpp",
        NATIVE_ROOT / "codecs" / "dense_geo4t_pack.cpp",
        NATIVE_ROOT / "codecs" / "splitzip12_pack.cpp",
        NATIVE_ROOT / "codecs" / "ecf4_engram_pack.cpp",
        NATIVE_ROOT / "codecs" / "tb3_engram_codecs.cpp",
        NATIVE_ROOT / "codecs" / "np10_engram_codecs.cpp",
        NATIVE_ROOT / "codecs" / "engram_designb_pack.cpp",
        NATIVE_ROOT / "codecs" / "dense_e2m3_pack.cpp",
        NATIVE_ROOT / "dspark" / "dspark_pack.cpp",
        NATIVE_ROOT / "dspark" / "up5_dfly2_pack.cpp",
        RUNTIME_DIR / "v41_sme2p1_moe_engine.cpp",
        NATIVE_ROOT / "spec" / "up5_spsc_telemetry.cpp",
    ]
    # UP3-P10a: dedicated SME2p1 TU compiled strictly WITHOUT global -march=armv9.2-a
    # (keeps non-SME TUs free of addvl|cntd|cntw|x18!).
    sme2_cpp_sources = [
        NATIVE_ROOT / "moe" / "moe_sme2p1_flat_strip.cpp",
    ]
    mm_sources = [
        RUNTIME_DIR / "residency_arena.mm",
        RUNTIME_DIR / "ane_metal41_bridge.mm",
        RUNTIME_DIR / "mmap_arena_loader.mm",
        RUNTIME_DIR / "metal41_runtime.mm",
        RUNTIME_DIR / "clpc_ioreport.mm",
        RUNTIME_DIR / "ioreport_telemetry.mm",
        RUNTIME_DIR / "step_dispatcher.mm",
        RUNTIME_DIR / "up5_counter_heap.mm",
        RUNTIME_DIR / "tb4_ane_late_dense.mm",
        RUNTIME_DIR / "v41_up3_p10_ane_bank.mm",
        RUNTIME_DIR / "v41_up3_p10_armb.mm",
        NATIVE_ROOT / "statepool" / "state_pool.mm",
        NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm",
        NATIVE_ROOT / "moe" / "moe_dispatch.mm",
        NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm",
        NATIVE_ROOT / "dense" / "wo_b_lora_dispatch.mm",
        NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm",
        NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm",
        NATIVE_ROOT / "csa2" / "o56_urp_dispatch.mm",
        NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm",
        NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm",
        NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm",
        NATIVE_ROOT / "dspark" / "up5_dfly2_dispatch.mm",
        RUNTIME_DIR / "v41_integrated_forward.mm",
        RUNTIME_DIR / "v41_coop_metal41_scheduler.mm",
        RUNTIME_DIR / "v41_integrated_model_exec.mm",
        RUNTIME_DIR / "v41_metal41_ext.mm",
    ]
    objs: list[Path] = [nb_obj]
    compile_jobs: list[tuple[list[str], Path]] = []
    for src in cpp_sources:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        extra_warn = ["-Wpadded"] if src.name == "up5_spsc_telemetry.cpp" else []
        compile_jobs.append(([*common_flags, "-Wall", "-Wextra", "-Werror", "-Werror=shorten-64-to-32", *extra_warn, "-c", str(src), "-o", str(obj)], obj))
    for src in sme2_cpp_sources:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        compile_jobs.append(([*common_flags, "-pthread", "-Wall", "-Wextra", "-Werror", "-Werror=shorten-64-to-32", "-c", str(src), "-o", str(obj)], obj))
    for src in mm_sources:
        obj = obj_dir / f"{src.parent.name}_{src.stem}.o"
        compile_jobs.append(([*common_flags, "-fobjc-arc", "-fobjc-arc-exceptions", "-Wall", "-Wextra", "-Werror", "-Werror=shorten-64-to-32", "-c", str(src), "-o", str(obj)], obj))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_run, cmd) for cmd, _ in compile_jobs]
        for fut in futs:
            fut.result()
    objs.extend(obj for _, obj in compile_jobs)

    # 3. Link dynamic Python extension module against Foundation, Metal, IOSurface, Accelerate, & libIOReport
    # Always unlink before linking/copying so macOS AMFI gets a fresh vnode signature!
    out_so.unlink(missing_ok=True)
    _run([
        "clang++",
        "-std=c++20",
        "-O3",
        "-bundle",
        "-undefined",
        "dynamic_lookup",
        *sdk_flags,
        *[str(o) for o in objs],
        "-framework",
        "Foundation",
        "-framework",
        "CoreFoundation",
        "-framework",
        "IOSurface",
        "-framework",
        "CoreVideo",
        "-framework",
        "Metal",
        "-framework",
        "IOKit",
        "-framework",
        "Accelerate",
        "-lIOReport",
        "-o",
        str(out_so),
    ])

    # Always atomically sync built .so into runtime/ with SHA-256 verification so
    # runtime imports can never load a stale extension binary (DEV-13).
    dst = RUNTIME_DIR / out_so.name
    if dst.resolve() != out_so.resolve():
        import hashlib
        import os
        tmp_dst = RUNTIME_DIR / f".{out_so.name}.tmp.{os.getpid()}"
        tmp_dst.unlink(missing_ok=True)
        shutil.copy2(out_so, tmp_dst)
        tmp_dst.rename(dst)
        src_sha = hashlib.sha256(out_so.read_bytes()).hexdigest()
        dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        if src_sha != dst_sha:
            raise RuntimeError(f"Atomic sync SHA-256 mismatch: {out_so} ({src_sha}) != {dst} ({dst_sha})")
        print(f"Synced extension atomically to {dst} (sha256={dst_sha[:16]}...)", flush=True)

    print(
        f"Built {out_so} (nanobind=={nb_ver} from {sys.executable}, strict -std=c++20 -Wall -Wextra -Werror)",
        flush=True,
    )
    return out_so


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Pillar 1 Metal 4.1 nanobind extension")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--inplace", action="store_true", help="Also copy .so into runtime/")
    args = parser.parse_args()
    build_extension(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
