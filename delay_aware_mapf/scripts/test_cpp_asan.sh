#!/usr/bin/env bash
# T11.7: AddressSanitizer + UndefinedBehaviorSanitizer stress test of C++20 vec_mapf_sim
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
PY_BIN="${PYTHON_BIN:-$(command -v python3)}"
ASAN_BUILD="/tmp/vec_mapf_sim_asan"

echo "[T11.7] Building ASan+UBSan vec_mapf_sim..."
cmake -S "${ROOT_DIR}/cpp" -B "${ASAN_BUILD}" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
    -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined" \
    -DPython_EXECUTABLE="${PY_BIN}"
cmake --build "${ASAN_BUILD}"

ASAN_SO="$(g++ -print-file-name=libasan.so)"
echo "[T11.7] Running C++ stress rollout under ASan+UBSan (LD_PRELOAD=${ASAN_SO})..."
LD_PRELOAD="${ASAN_SO}" ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
PYTHONPATH="${ASAN_BUILD}" "${PY_BIN}" - << 'EOF'
import numpy as np
import vec_mapf_sim as sim

for fm in ("aware", "blind", "hard_frs", "kinematic", "uniform"):
    env = sim.VecMapfEnv(B=4, H=20, W=20, N=8, p_drop=0.35, tau_max=6, d_min=1, d_max=3,
                         alpha=0.7, eta=0.15, seed=42, filter_mode=fm, check_invariants=True)
    og = np.zeros((4, 8, 6, 11, 11), dtype=np.float32)
    on = np.zeros((4, 8, 12, 10), dtype=np.float32)
    op = np.zeros((4, 8, 5), dtype=np.float32)
    pg = np.zeros((4, 8, 9, 11, 11), dtype=np.float32)
    pn = np.zeros((4, 8, 12, 10), dtype=np.float32)
    gc = np.zeros((4, 8, 5), dtype=np.float32)
    am = np.ones((4, 8, 5), dtype=np.uint8)
    rew = np.zeros((4, 8), dtype=np.float32)
    rdy = np.ones((4, 8), dtype=np.uint8)
    dn = np.zeros((4,), dtype=np.uint8)
    tr = np.zeros((4,), dtype=np.uint8)
    tpg = np.zeros((4, 8, 9, 11, 11), dtype=np.float32)
    tpn = np.zeros((4, 8, 12, 10), dtype=np.float32)
    top = np.zeros((4, 8, 5), dtype=np.float32)
    tgc = np.zeros((4, 8, 5), dtype=np.float32)
    env.reset_all(og, on, op, pg, pn, gc, am)
    rng = np.random.default_rng(7)
    for t in range(50):
        acts = rng.integers(0, 5, size=(4, 8), dtype=np.int64)
        comm = rng.integers(0, 2, size=(4, 8), dtype=np.int64)
        env.step_with_priv(acts, og, on, op, pg, pn, gc, am, rew, rdy, dn, comm, tr, tpg, tpn, top, tgc)
        if t == 10:
            snap = env.clone_env_state(0)
            det = env.get_detailed_snapshot(0)
            assert len(det["pos_y"]) == 8 and len(det["pos_x"]) == 8
            env.restore_env_state(0, snap)
    print(f"  ASan+UBSan PASS: filter_mode={fm}")
print("ASAN_UBSAN_ALL_PASSED")
EOF
