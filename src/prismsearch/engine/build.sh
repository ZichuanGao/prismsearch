#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
PYBIND_INC=$(python3 -c 'import pybind11; print(pybind11.get_include())')
EXT_SUFFIX=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
OUT="_core${EXT_SUFFIX}"

g++ -O3 -std=c++17 -shared -fPIC -fopenmp \
    -Wall -Wextra -Werror \
    -mavx2 -mfma -mbmi2 -msse4.2 \
    -I. \
    -I"${PY_INC}" \
    -I"${PYBIND_INC}" \
    bindings.cpp \
    -o "${OUT}"

ls -lh "${OUT}"
