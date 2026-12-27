# SPDX-License-Identifier: Apache-2.0
"""Build helper for the optional native UP7-P1 ``_omlx_ingress_json`` module.

Compiles vendored MIT ``yyjson`` 0.12.0 (C99) and ``ingress_json_nb.cpp``
(C++20 + nanobind 3.1.0) directly into ``omlx/native/ingress_json/``.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import sysconfig


def build_extension(output_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Compile ``_omlx_ingress_json`` and return the output ``.so`` path."""
    import nanobind

    pkg_dir = pathlib.Path(__file__).resolve().parent
    out_dir = output_dir if output_dir is not None else pkg_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = out_dir / f"_omlx_ingress_json{ext_suffix}"

    nb_inc = pathlib.Path(nanobind.include_dir()).resolve()
    nb_src = nb_inc.parent / "src"
    robin_inc = nb_inc.parent / "ext" / "robin_map" / "include"
    py_inc = pathlib.Path(sysconfig.get_path("include")).resolve()

    build_tmp = pkg_dir / "_build_obj"
    build_tmp.mkdir(parents=True, exist_ok=True)

    yyjson_obj = build_tmp / "yyjson.o"
    nb_obj = build_tmp / "nb_combined.o"
    ext_obj = build_tmp / "ingress_json_nb.o"

    clang_c = shutil.which("clang")
    clang_cxx = shutil.which("clang++")
    if not clang_c or not clang_cxx:
        raise RuntimeError("clang and clang++ must be installed on PATH")

    subprocess.run(
        [
            clang_c,
            "-O3",
            "-std=c99",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(pkg_dir / "vendor" / "yyjson.c"),
            "-o",
            str(yyjson_obj),
        ],
        check=True,
    )

    nb_includes = [f"-I{nb_inc}", f"-I{py_inc}"]
    if robin_inc.is_dir():
        nb_includes.append(f"-I{robin_inc}")

    subprocess.run(
        [
            clang_cxx,
            "-O3",
            "-std=c++20",
            "-fPIC",
            "-fvisibility=hidden",
            "-fno-strict-aliasing",
            "-DNB_DOMAIN=omlx_ingress",
            *nb_includes,
            "-c",
            str(nb_src / "nb_combined.cpp"),
            "-o",
            str(nb_obj),
        ],
        check=True,
    )

    subprocess.run(
        [
            clang_cxx,
            "-O3",
            "-std=c++20",
            "-fPIC",
            "-fvisibility=hidden",
            "-Wall",
            "-Wextra",
            "-Werror",
            *nb_includes,
            f"-I{pkg_dir}",
            "-DNB_DOMAIN=omlx_ingress",
            "-c",
            str(pkg_dir / "ingress_json_nb.cpp"),
            "-o",
            str(ext_obj),
        ],
        check=True,
    )

    link_flags = (
        ["-bundle", "-undefined", "dynamic_lookup"]
        if sys.platform == "darwin"
        else ["-shared"]
    )
    subprocess.run(
        [
            clang_cxx,
            *link_flags,
            "-O3",
            str(ext_obj),
            str(yyjson_obj),
            str(nb_obj),
            "-o",
            str(out_so),
        ],
        check=True,
    )

    # Clean intermediate object files so the worktree stays spotless.
    for obj in (yyjson_obj, nb_obj, ext_obj):
        obj.unlink(missing_ok=True)
    if build_tmp.is_dir() and not any(build_tmp.iterdir()):
        build_tmp.rmdir()

    return out_so


if __name__ == "__main__":
    print(build_extension())
