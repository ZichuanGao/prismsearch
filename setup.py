"""Cross-platform C++17 pybind11 extension builder for PrismSearch."""

from __future__ import annotations

import os
import platform
import subprocess
import tempfile
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


def _compiler_supports_flag(compiler_cmd: str, flag: str) -> bool:
    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=False) as tmp:
        tmp.write("int main() { return 0; }\n")
        src_path = tmp.name
    out_path = src_path + ".o"
    try:
        res = subprocess.run(
            [compiler_cmd, "-std=c++17", flag, "-c", src_path, "-o", out_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        for p in (src_path, out_path):
            Path(p).unlink(missing_ok=True)


def _build_extensions() -> list[Pybind11Extension]:
    cxx = os.environ.get("CXX", "c++")
    machine = platform.machine().lower()
    compile_args = ["-O3", "-Wall", "-Wextra"]
    link_args: list[str] = []

    if machine in ("x86_64", "amd64"):
        for flag in ("-mavx2", "-mfma", "-mbmi2", "-msse4.2"):
            if _compiler_supports_flag(cxx, flag):
                compile_args.append(flag)

    if _compiler_supports_flag(cxx, "-fopenmp"):
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")

    return [
        Pybind11Extension(
            "prismsearch.engine._core",
            ["src/prismsearch/engine/bindings.cpp"],
            include_dirs=["src/prismsearch/engine"],
            cxx_std=17,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]


setup(
    ext_modules=_build_extensions(),
    cmdclass={"build_ext": build_ext},
)
