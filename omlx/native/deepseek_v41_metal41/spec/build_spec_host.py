#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone builder for Option 3B v3 Host Speculative Engine nanobind==3.1.0 extension.

Compiles o3b_spec_host.cpp strictly with:
    clang++ -std=c++20 -O3 -Wall -Wextra -Werror
producing:
    <build_dir>/_o3b_spec_host<EXT_SUFFIX>
(and optionally copying into omlx/native/deepseek_v41_metal41/spec/ with --inplace).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parent
NATIVE_ROOT = SPEC_DIR.parent
REPO_ROOT = NATIVE_ROOT.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build" / "o3b_spec_host"
try:
    _xcrun_sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    SDK_PATH = Path(_xcrun_sdk) if _xcrun_sdk else Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
except Exception:
    SDK_PATH = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def _locate_nanobind() -> tuple[Path, Path, str]:
    try:
        import nanobind  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"nanobind==3.1.0 is required in active Python ({sys.executable})."
        ) from exc

    ver = getattr(nanobind, "__version__", "unknown")
    if ver != "3.1.0":
        raise RuntimeError(
            f"Expected nanobind==3.1.0 to match MLX 0.32.5 ABI, found {ver!r} in {sys.executable}"
        )
    inc = Path(nanobind.include_dir()).resolve()
    nb_root = inc.parent
    src = nb_root / "src"
    robin_inc = nb_root / "ext" / "robin_map" / "include"
    if not (src / "nb_combined.cpp").is_file():
        raise RuntimeError(f"nanobind source missing: {src / 'nb_combined.cpp'}")
    return inc, robin_inc if robin_inc.is_dir() else src, ver


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def build_extension(build_dir: Path = DEFAULT_BUILD_DIR, inplace: bool = False) -> Path:
    build_dir = build_dir.resolve()
    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"
    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"_o3b_spec_host{ext_suffix}"

    sdk_flags: list[str] = ["-isysroot", str(SDK_PATH)] if SDK_PATH.is_dir() else []

    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        f"-I{SPEC_DIR}",
        f"-I{NATIVE_ROOT / 'include'}",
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

    spec_src = SPEC_DIR / "o3b_spec_host.cpp"
    spec_obj = obj_dir / "o3b_spec_host.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(spec_src),
        "-o",
        str(spec_obj),
    ])

    builder_src = SPEC_DIR / "up5_dfly2_tree_builder.cpp"
    builder_obj = obj_dir / "up5_dfly2_tree_builder.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(builder_src),
        "-o",
        str(builder_obj),
    ])

    tel_src = SPEC_DIR / "up5_spsc_telemetry.cpp"
    tel_obj = obj_dir / "up5_spsc_telemetry.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpadded",
        "-c",
        str(tel_src),
        "-o",
        str(tel_obj),
    ])

    out_so.unlink(missing_ok=True)
    _run([
        "clang++",
        "-std=c++20",
        "-O3",
        "-bundle",
        "-undefined",
        "dynamic_lookup",
        *sdk_flags,
        str(nb_obj),
        str(spec_obj),
        str(builder_obj),
        str(tel_obj),
        "-o",
        str(out_so),
    ])

    if inplace:
        dst = SPEC_DIR / out_so.name
        dst.unlink(missing_ok=True)
        shutil.copy2(out_so, dst)
        print(f"Copied extension inplace to {dst}", flush=True)

    # Also build UP5-P4 standalone C++20 controller module (_up5_adaptive_controller)
    up5_src = SPEC_DIR / "up5_adaptive_controller.cpp"
    up5_py_src = SPEC_DIR / "up5_adaptive_controller_py.cpp"
    if up5_src.is_file() and up5_py_src.is_file():
        up5_obj = obj_dir / "up5_adaptive_controller.o"
        up5_py_obj = obj_dir / "up5_adaptive_controller_py.o"
        _run([
            *common_flags,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(up5_src),
            "-o",
            str(up5_obj),
        ])
        _run([
            *common_flags,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(up5_py_src),
            "-o",
            str(up5_py_obj),
        ])
        up5_so = build_dir / f"_up5_adaptive_controller{ext_suffix}"
        up5_so.unlink(missing_ok=True)
        _run([
            "clang++",
            "-std=c++20",
            "-O3",
            "-bundle",
            "-undefined",
            "dynamic_lookup",
            *sdk_flags,
            str(nb_obj),
            str(up5_obj),
            str(up5_py_obj),
            "-o",
            str(up5_so),
        ])
        if inplace:
            dst_up5 = SPEC_DIR / up5_so.name
            dst_up5.unlink(missing_ok=True)
            shutil.copy2(up5_so, dst_up5)
            print(f"Copied extension inplace to {dst_up5}", flush=True)
        print(
            f"Built {up5_so} (nanobind=={nb_ver}, strict -std=c++20 -O3 -Wall -Wextra -Werror)",
            flush=True,
        )

    print(
        f"Built {out_so} (nanobind=={nb_ver}, strict -std=c++20 -O3 -Wall -Wextra -Werror)",
        flush=True,
    )
    return out_so


def main() -> int:
    parser = argparse.ArgumentParser(description="Build _o3b_spec_host C++20 nanobind extension")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--inplace", action="store_true", help="Copy .so into spec/ dir")
    args = parser.parse_args()
    build_extension(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
