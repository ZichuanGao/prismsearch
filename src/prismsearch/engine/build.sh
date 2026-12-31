#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CXX_BIN="${CXX:-g++}"
PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
PYBIND_INC=$(python3 -c 'import pybind11; print(pybind11.get_include())')
EXT_SUFFIX=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
OUT="_core${EXT_SUFFIX}"

ARCH=$(uname -m)
SIMD_FLAGS=()
if [[ "${ARCH}" == "x86_64" || "${ARCH}" == "amd64" ]]; then
  SIMD_FLAGS=(-mavx2 -mfma -mbmi2 -msse4.2)
fi

OMP_FLAGS=()
if echo "int main(){return 0;}" | "${CXX_BIN}" -x c++ -fopenmp - -o /tmp/prism_omp_probe 2>/dev/null; then
  OMP_FLAGS=(-fopenmp)
  rm -f /tmp/prism_omp_probe
fi

"${CXX_BIN}" -O3 -std=c++17 -shared -fPIC \
    -Wall -Wextra -Werror \
    "${OMP_FLAGS[@]}" \
    "${SIMD_FLAGS[@]}" \
    -I. \
    -I"${PY_INC}" \
    -I"${PYBIND_INC}" \
    bindings.cpp \
    -o "${OUT}"

ls -lh "${OUT}"
