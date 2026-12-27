#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone builder for Campaign UP-7 UP7-P6 _omlx_prefix_index nanobind==3.1.0 extension.

Compiles prefix_index.cpp + prefix_index_nb.cpp strictly with:
    clang++ -std=c++20 -O3 -Wall -Wextra -Werror
and enables ARMv8.2-A+CRC hardware CRC32CX on Apple Silicon arm64.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

EXT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXT_DIR.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build" / "prefix_index"
try:
    _xcrun_sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    SDK_PATH = Path(_xcrun_sdk) if _xcrun_sdk else Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
except Exception:
    SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def _locate_nanobind() -> tuple[Path, Path, str]:
    try:
        import nanobind
    except ImportError as exc:
        raise RuntimeError(
            f"nanobind==3.1.0 is required in active Python ({sys.executable})."
        ) from exc
    ver = getattr(nanobind, "__version__", "unknown")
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
    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"
    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"_omlx_prefix_index{ext_suffix}"

    sdk_flags: list[str] = (
        ["-isysroot", str(SDK_PATH)] if sys.platform == "darwin" and SDK_PATH.is_dir() else []
    )
    arch_flags: list[str] = (
        ["-march=armv8.2-a+crc"] if platform.machine() == "arm64" else []
    )

    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        *arch_flags,
        f"-I{EXT_DIR}",
        f"-I{nb_inc}",
        f"-I{robin_inc}",
        f"-I{py_inc}",
    ]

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

    core_src = EXT_DIR / "prefix_index.cpp"
    core_obj = obj_dir / "prefix_index.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(core_src),
        "-o",
        str(core_obj),
    ])

    nb_bind_src = EXT_DIR / "prefix_index_nb.cpp"
    nb_bind_obj = obj_dir / "prefix_index_nb.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(nb_bind_src),
        "-o",
        str(nb_bind_obj),
    ])

    out_so.unlink(missing_ok=True)
    link_flags = (
        ["-bundle", "-undefined", "dynamic_lookup"]
        if sys.platform == "darwin"
        else ["-shared"]
    )
    _run([
        "clang++",
        "-std=c++20",
        "-O3",
        *link_flags,
        *sdk_flags,
        str(nb_obj),
        str(core_obj),
        str(nb_bind_obj),
        "-o",
        str(out_so),
    ])

    if inplace:
        dst = EXT_DIR / out_so.name
        dst.unlink(missing_ok=True)
        shutil.copy2(out_so, dst)
        print(f"Copied extension inplace to {dst}", flush=True)

    print(
        f"Built {out_so} (nanobind=={nb_ver}, strict -std=c++20 -O3 -Wall -Wextra -Werror)",
        flush=True,
    )
    return out_so


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build _omlx_prefix_index C++20 nanobind extension"
    )
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--inplace", action="store_true", help="Copy .so into prefix_index/ dir")
    args = parser.parse_args()
    build_extension(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
