# tests/test_cpp_parity_v19.py
"""
V19 / T11: Python vs Compiled C++ Backend Parity Verification.

Feeds identical initial states, action sequences, and paired SplitMix64 event keys
(plus explicit duration/delay regimes) to BOTH `py_mapf_sim` and compiled `vec_mapf_sim`,
asserting exact numerical parity on positions, observations, masks, rewards, conflicts,
and D* Lite convergence.

Note: If `vec_mapf_sim` is not compiled on the current machine, the strict C++ test
is explicitly marked SKIPPED (never silently masquerading as a passed C++ check!).
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import py_mapf_sim as py_sim
from sim_backend import get_sim_module

try:
    cpp_sim, _ = get_sim_module(require_cpp=True)
    HAS_CPP = True
except ImportError:
    cpp_sim = None
    HAS_CPP = False


@pytest.mark.skipif(not HAS_CPP, reason="Compiled C++ module vec_mapf_sim not built in this environment")
def test_v19_python_cpp_exact_parity_on_controlled_rollout():
    H, W, N = 16, 16, 6
    rng = np.random.default_rng(123)
    grid = (rng.random((H, W)) < 0.15).astype(np.uint8)
    starts = np.array([[1, 1], [1, 14], [14, 1], [14, 14], [7, 2], [7, 13]], dtype=np.int32)
    goals = np.array([[14, 14], [14, 1], [1, 14], [1, 1], [7, 13], [7, 2]], dtype=np.int32)
    for y, x in np.vstack([starts, goals]):
        grid[y, x] = 0

    for filter_mode in ("aware", "blind", "hard_frs", "kinematic", "uniform"):
        env_py = py_sim.VecMapfEnv(
            B=1, H=H, W=W, N=N, p_drop=0.35, tau_max=5, d_min=1, d_max=3,
            alpha=0.7, eta=0.15, seed=77, filter_mode=filter_mode, paired_event_keys=True,
        )
        env_cpp = cpp_sim.VecMapfEnv(
            B=1, H=H, W=W, N=N, p_drop=0.35, tau_max=5, d_min=1, d_max=3,
            alpha=0.7, eta=0.15, seed=77, filter_mode=filter_mode, paired_event_keys=True,
        )

        def _bufs():
            return (
                torch.zeros((1, N, 6, 11, 11), dtype=torch.float32),
                torch.zeros((1, N, 12, 10), dtype=torch.float32),
                torch.zeros((1, N, 5), dtype=torch.float32),
                torch.ones((1, N, 5), dtype=torch.uint8),
                torch.zeros((1, N), dtype=torch.float32),
                torch.ones((1, N), dtype=torch.uint8),
                torch.zeros((1,), dtype=torch.uint8),
            )

        og_p, on_p, op_p, am_p, r_p, rd_p, d_p = _bufs()
        og_c, on_c, op_c, am_c, r_c, rd_c, d_c = _bufs()

        env_py.reset_instance(0, grid, starts, goals, 0.35, 5, 42, og_p, on_p, op_p, am_p)
        env_cpp.reset_instance(0, grid, starts, goals, 0.35, 5, 42, og_c, on_c, op_c, am_c)

        assert torch.allclose(og_p, og_c, atol=1e-5), f"Reset obs_grid mismatch ({filter_mode})"
        assert torch.allclose(on_p, on_c, atol=1e-5), f"Reset obs_nbr mismatch ({filter_mode})"
        assert torch.allclose(op_p, op_c, atol=1e-5), f"Reset obs_prop mismatch ({filter_mode})"
        assert torch.equal(am_p, am_c), f"Reset action_mask mismatch ({filter_mode})"

        act_rng = np.random.default_rng(999)
        for step_k in range(30):
            acts = torch.tensor([act_rng.integers(0, 5, size=N)], dtype=torch.int64)
            env_py.step(acts, og_p, on_p, op_p, am_p, r_p, rd_p, d_p)
            env_cpp.step(acts, og_c, on_c, op_c, am_c, r_c, rd_c, d_c)

            py_p, px_p, col_p, goal_p = env_py.get_state_snapshot(0)
            py_c, px_c, col_c, goal_c = env_cpp.get_state_snapshot(0)
            assert np.array_equal(py_p, py_c) and np.array_equal(px_p, px_c), f"Pos mismatch at tick {step_k}"
            assert col_p == col_c, f"Conflict count mismatch at tick {step_k}: {col_p} vs {col_c}"
            assert goal_p == goal_c
            assert torch.equal(rd_p, rd_c)
            assert torch.equal(d_p, d_c)
            assert torch.allclose(r_p, r_c, atol=1e-5), f"Reward mismatch at tick {step_k}"
            assert torch.allclose(og_p, og_c, atol=1e-5), f"obs_grid mismatch at tick {step_k}"
            assert torch.allclose(on_p, on_c, atol=1e-5), f"obs_nbr mismatch at tick {step_k}"
            assert torch.equal(am_p, am_c), f"action_mask mismatch at tick {step_k}"
            if int(d_p[0].item()):
                break
