#!/usr/bin/env bash
# Reproducible CMake + Ninja build of C++20/OpenMP nanobind extension vec_mapf_sim (T11)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PY_BIN="${PYTHON_BIN:-$(which python3)}"
BUILD_DIR="${BUILD_DIR:-/tmp/vec_mapf_sim_build}"

echo "[T11] Building vec_mapf_sim with Python=${PY_BIN} in ${BUILD_DIR} ..."
cmake -S "${ROOT_DIR}/cpp" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="${PY_BIN}"
cmake --build "${BUILD_DIR}"

SO_FILE=$(find "${BUILD_DIR}" -maxdepth 1 -name "vec_mapf_sim*.so" | head -n 1)
if [ -z "${SO_FILE}" ]; then
    echo "[ERROR] vec_mapf_sim*.so not found in ${BUILD_DIR}"
    exit 1
fi
cp -f "${SO_FILE}" "${ROOT_DIR}/src/"
echo "[T11] Installed extension: ${ROOT_DIR}/src/$(basename "${SO_FILE}")"
