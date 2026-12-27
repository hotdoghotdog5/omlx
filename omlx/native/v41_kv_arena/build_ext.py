#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build script for UP7-P8 native C++20 V41KvArena nanobind==3.1.0 extension.

Compiles with:
    clang++ -O3 -std=c++20 [-march=armv8.2-a+crc] -Wall -Wextra -Werror
producing:
    <repo_root>/build/_v41_kv_arena_ext<EXT_SUFFIX>
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ARENA_DIR = Path(__file__).resolve().parent
REPO_ROOT = ARENA_DIR.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
try:
    _xcrun_sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    SDK_PATH = Path(_xcrun_sdk) if _xcrun_sdk else Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
except Exception:
    SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def _locate_nanobind() -> tuple[Path, Path, str]:
    """Locate nanobind==3.1.0 from the active Python environment."""
    import nanobind

    ver = getattr(nanobind, "__version__", "unknown")
    if ver != "3.1.0":
        raise RuntimeError(
            f"Expected nanobind==3.1.0 to match MLX ABI, found {ver!r} in {sys.executable}"
        )
    inc = Path(nanobind.include_dir()).resolve()
    nb_root = inc.parent
    src = nb_root / "src"
    robin_inc = nb_root / "ext" / "robin_map" / "include"
    if not (src / "nb_combined.cpp").is_file():
        raise RuntimeError(f"nanobind source missing: {src / 'nb_combined.cpp'}")
    return inc, robin_inc if robin_inc.is_dir() else src, ver


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_extension(build_dir: Path = DEFAULT_BUILD_DIR, inplace: bool = False) -> Path:
    build_dir = build_dir.resolve()
    obj_dir = build_dir / "v41_kv_arena_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"
    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"_v41_kv_arena_ext{ext_suffix}"

    sdk_flags: list[str] = []
    if sys.platform == "darwin" and SDK_PATH.is_dir():
        sdk_flags = ["-isysroot", str(SDK_PATH)]

    arch_flags: list[str] = []
    if platform.machine().lower() in ("arm64", "aarch64"):
        arch_flags = ["-march=armv8.2-a+crc"]

    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        *arch_flags,
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        f"-I{ARENA_DIR}",
        f"-I{nb_inc}",
        f"-I{robin_inc}",
        f"-I{py_inc}",
    ]

    nb_obj = obj_dir / "nb_combined.o"
    if not nb_obj.is_file() or nb_obj.stat().st_mtime < nb_src.stat().st_mtime:
        _run([*common_flags, "-DNB_COMPACT_ASSERTIONS", "-c", str(nb_src), "-o", str(nb_obj)])

    core_obj = obj_dir / "v41_kv_arena.o"
    ext_obj = obj_dir / "v41_kv_arena_ext.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(ARENA_DIR / "v41_kv_arena.cpp"),
        "-o",
        str(core_obj),
    ])
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(ARENA_DIR / "v41_kv_arena_ext.cpp"),
        "-o",
        str(ext_obj),
    ])

    out_so.unlink(missing_ok=True)
    link_flags = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    _run([
        "clang++",
        "-std=c++20",
        "-O3",
        *link_flags,
        *sdk_flags,
        str(nb_obj),
        str(core_obj),
        str(ext_obj),
        "-o",
        str(out_so),
    ])

    if inplace:
        dst = ARENA_DIR / out_so.name
        dst.unlink(missing_ok=True)
        shutil.copy2(out_so, dst)
        print(f"Copied extension inplace to {dst}", flush=True)

    print(
        f"Built {out_so} (nanobind=={nb_ver}, strict -O3 -std=c++20 {' '.join(arch_flags)} -Wall -Wextra -Werror)",
        flush=True,
    )
    return out_so


def main() -> int:
    parser = argparse.ArgumentParser(description="Build UP7-P8 V41KvArena nanobind extension")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--inplace", action="store_true")
    args = parser.parse_args()
    build_extension(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
