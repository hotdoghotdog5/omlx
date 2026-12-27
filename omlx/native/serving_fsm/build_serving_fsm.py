#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone builder for UP7-P2 _omlx_serving_fsm C++20 nanobind==3.1.0 extension.

Compiles bindings.cpp strictly with:
    clang++ -std=c++20 -O3 -Wall -Wextra -Werror
producing:
    <build_dir>/_omlx_serving_fsm<EXT_SUFFIX>
(and optionally copying into omlx/native/serving_fsm/ with --inplace).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

FSM_DIR = Path(__file__).resolve().parent
REPO_ROOT = FSM_DIR.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build" / "serving_fsm"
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


def build_extension(
    build_dir: Path = DEFAULT_BUILD_DIR,
    inplace: bool = False,
) -> Path:
    build_dir = build_dir.resolve()
    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"
    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"_omlx_serving_fsm{ext_suffix}"

    sdk_flags: list[str] = ["-isysroot", str(SDK_PATH)] if SDK_PATH.is_dir() else []

    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        f"-I{FSM_DIR}",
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

    fsm_src = FSM_DIR / "bindings.cpp"
    fsm_obj = obj_dir / "bindings.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(fsm_src),
        "-o",
        str(fsm_obj),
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
        str(fsm_obj),
        "-o",
        str(out_so),
    ])

    if inplace:
        dst = FSM_DIR / out_so.name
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
        description="Build _omlx_serving_fsm C++20 nanobind extension"
    )
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Copy .so into omlx/native/serving_fsm/",
    )
    args = parser.parse_args()
    build_extension(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
