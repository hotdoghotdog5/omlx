#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build script for UP7-P12 native C++20/nanobind 3.1.0 omlx_wall_ring extension."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

WALL_RING_DIR = Path(__file__).resolve().parent
REPO_ROOT = WALL_RING_DIR.parent.parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build"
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
            f"Expected nanobind==3.1.0 to match MLX 0.32.5 ABI, found {ver!r}"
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


def build_wall_ring(build_dir: Path = DEFAULT_BUILD_DIR, inplace: bool = False) -> Path:
    build_dir = build_dir.resolve()
    obj_dir = build_dir / "wall_ring_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    nb_inc, robin_inc, nb_ver = _locate_nanobind()
    nb_src = nb_inc.parent / "src" / "nb_combined.cpp"
    py_inc = Path(sysconfig.get_path("include"))
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = build_dir / f"omlx_wall_ring{ext_suffix}"

    sdk_flags: list[str] = ["-isysroot", str(SDK_PATH)] if SDK_PATH.is_dir() else []
    common_flags = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-fvisibility=hidden",
        *sdk_flags,
        f"-I{WALL_RING_DIR}",
        f"-I{nb_inc}",
        f"-I{robin_inc}",
        f"-I{py_inc}",
    ]

    nb_obj = obj_dir / "nb_combined.o"
    if not nb_obj.is_file() or nb_obj.stat().st_mtime < nb_src.stat().st_mtime:
        _run([*common_flags, "-DNB_COMPACT_ASSERTIONS", "-c", str(nb_src), "-o", str(nb_obj)])

    core_obj = obj_dir / "wall_ring.o"
    bind_obj = obj_dir / "wall_ring_nb.o"
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(WALL_RING_DIR / "wall_ring.cpp"),
        "-o",
        str(core_obj),
    ])
    _run([
        *common_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(WALL_RING_DIR / "wall_ring_nb.cpp"),
        "-o",
        str(bind_obj),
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
        str(bind_obj),
        "-o",
        str(out_so),
    ])

    if inplace:
        dst = WALL_RING_DIR / out_so.name
        dst.unlink(missing_ok=True)
        shutil.copy2(out_so, dst)
        print(f"Copied {out_so.name} to {dst}", flush=True)

    print(
        f"Built {out_so} (nanobind=={nb_ver}, strict -O3 -std=c++20 -Wall -Wextra -Werror)",
        flush=True,
    )
    return out_so


def main() -> int:
    ap = argparse.ArgumentParser(description="Build UP7-P12 omlx_wall_ring extension")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    ap.add_argument("--inplace", action="store_true")
    args = ap.parse_args()
    build_wall_ring(build_dir=args.build_dir, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
