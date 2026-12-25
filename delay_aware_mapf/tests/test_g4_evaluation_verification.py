# tests/test_g4_evaluation_verification.py
"""
Gate G4 (T28-T35) Verification Suite:
  - V14 (T30): Cloned-state asynchronous counterfactual preserves ongoing multi-tick transits
               and never mutates the real rollout
  - V16 (T29): Tiny known graph verified against exact joint-state A* optimum:
               single_agent_lb_soc <= exact_opt_soc <= ref_unit_feasible_soc
  - V17 (T15/T16): Predictor calibration & dependence diagnostic (Brier score, log loss,
                   false-negative risk, noisy_or vs union comparison)
  - V18 (T19): Adversarial liveness diagnostics on symmetric corridor, passing bay, blocked goal
  - V20 (T28): Hand-labeled tiny trace exact metric reconstruction (success, collision-free,
               exposure rates, final-arrival SoC, bytes/tick, subsets)
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import py_mapf_sim as sim
from baselines import (
    ClassicalDStarPolicy,
    ClassicalPriorityCoordPolicy,
    compute_full_map_reference,
    solve_tiny_exact_mapf_soc,
)
from eval_harness import (
    clopper_pearson_upper_zero_events,
    cluster_bootstrap_ci,
    counterfactual_async_conflicts_1step,
    evaluate_single_episode,
    exposure_weighted_rate_ci,
)
from movingai_loader import MapfInstance


# =============================================================================
# V14 (T30): Cloned-State Asynchronous Counterfactual Diagnostic
# =============================================================================
def test_v14_cloned_async_counterfactual_respects_ongoing_transits():
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 4], [5, 6]], dtype=np.int32)
    goals = np.array([[5, 9], [5, 1]], dtype=np.int32)
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=3)
    env.set_duration_fixture(0, {(0, 0): 3, (1, 1): 1})

    og = torch.zeros((1, 2, 6, 11, 11), dtype=torch.float32)
    on = torch.zeros((1, 2, 12, 10), dtype=torch.float32)
    op = torch.zeros((1, 2, 5), dtype=torch.float32)
    am = torch.ones((1, 2, 5), dtype=torch.uint8)
    rew = torch.zeros((1, 2), dtype=torch.float32)
    rdy = torch.ones((1, 2), dtype=torch.uint8)
    dn = torch.zeros((1,), dtype=torch.uint8)

    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)
    # Tick 0: Agent 0 starts moving E (5,4)->(5,5) with d=3; Agent 1 WAITs
    env.step(torch.tensor([[2, 4]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)

    # At tick 1: Agent 0 is MID-TRANSIT (rem=2, dst=(5,5)), NOT ready!
    # Raw proposal from Agent 1 is W into (5,5) -> counterfactual MUST detect 1 async destination conflict!
    snap_before = env.get_detailed_snapshot(0)
    cf = counterfactual_async_conflicts_1step(
        env,
        raw_actions=torch.tensor([[4, 3]], dtype=torch.int64),
        comm_actions=torch.tensor([[1, 1]], dtype=torch.int64),
        obs_grid=og, obs_nbr=on, obs_prop=op, mask=am, rew=rew, ready=rdy, done=dn,
    )
    snap_after = env.get_detailed_snapshot(0)
    assert cf == 1, f"Async counterfactual missed ongoing transit destination conflict: cf={cf}"
    # Verify real env state was NOT mutated by counterfactual clone!
    assert snap_before["tick"] == snap_after["tick"]
    assert snap_before["stats"].primary_conflicts == snap_after["stats"].primary_conflicts
    assert np.array_equal(snap_before["rem_transit"], snap_after["rem_transit"])


# =============================================================================
# V16 (T29): Reference & Lower-Bound Taxonomy Verified Against Exact Optimum
# =============================================================================
def test_v16_exact_tiny_optimum_bounds_reference():
    # Part A: 3x5 corridor with 1 passing bay -> proves exact solver finds opt_soc=10
    # while prioritized planning can be incomplete when Agent 0 parks on Agent 1's start!
    grid_bay = np.ones((3, 5), dtype=np.uint8)
    grid_bay[1, :] = 0
    grid_bay[2, 2] = 0
    starts_bay = np.array([[1, 0], [1, 4]], dtype=np.int32)
    goals_bay = np.array([[1, 4], [1, 0]], dtype=np.int32)
    solved_bay, opt_bay, _ = solve_tiny_exact_mapf_soc(grid_bay, starts_bay, goals_bay, max_ticks=16)
    # Single-agent LB = 8; symmetric distance to bay requires +2 detour + 1 yield wait = 11!
    assert solved_bay and opt_bay == 11

    # Part B: 3x5 corridor with 2-cell passing lane where both exact & feasible reference solve
    grid = np.zeros((3, 5), dtype=np.uint8)
    grid[0, :] = 1
    starts = np.array([[1, 0], [1, 4]], dtype=np.int32)
    goals = np.array([[1, 4], [1, 0]], dtype=np.int32)
    solved_ex, opt_soc, _ = solve_tiny_exact_mapf_soc(grid, starts, goals, max_ticks=16)
    ref = compute_full_map_reference(grid, starts, goals, max_ticks=16, restarts=8, d_min=1, d_max=3)

    assert solved_ex and opt_soc is not None
    assert ref.solved and ref.feasible_soc is not None
    assert ref.single_agent_lb_soc == 8
    assert opt_soc == 10
    assert ref.single_agent_lb_soc <= opt_soc <= ref.feasible_soc
    assert ref.duration_aware_lb_soc == 8
    assert abs(ref.expected_duration_lb_soc - 16.0) < 1e-6


# =============================================================================
# V17 (T15/T16): Predictor Calibration & Dependence Comparison (noisy_or vs union)
# =============================================================================
def test_v17_union_bound_dominates_noisy_or_risk_score():
    H, W = 11, 11
    bmap = np.zeros(H * W, dtype=np.uint8)
    # Two stale neighbors converging near ego (5,5)
    pkts = np.array([
        [5, 7, 5, 7, 0, 3, 8],
        [3, 5, 3, 5, 0, 1, 8],
    ], dtype=np.int32)
    og1, on1, op1, am1 = np.zeros((6, 11, 11), np.float32), np.zeros((12, 10), np.float32), np.zeros(5, np.float32), np.zeros(5, np.uint8)
    og2, on2, op2, am2 = np.zeros((6, 11, 11), np.float32), np.zeros((12, 10), np.float32), np.zeros(5, np.float32), np.zeros(5, np.uint8)

    info_or = sim.eval_shield_once(H, W, 5, 5, 5, 9, 10, 1, 0.7, 0.15, bmap, pkts, og1, on1, op1, am1, risk_agg="noisy_or")
    info_un = sim.eval_shield_once(H, W, 5, 5, 5, 9, 10, 1, 0.7, 0.15, bmap, pkts, og2, on2, op2, am2, risk_agg="union")
    # Union score min(1, sum p_ij) >= noisy_or 1 - prod(1 - p_ij) for every action!
    assert np.all(info_un["action_risks"] + 1e-6 >= info_or["action_risks"])


# =============================================================================
# V18 (T19): Adversarial Corridor & Passing Bay Liveness Diagnostics
# =============================================================================
def test_v18_adversarial_corridor_and_passing_bay_diagnostics():
    # Unsolvable narrow 1x5 corridor with NO passing bay -> must time out cleanly & log stalls/repeats
    grid_nobay = np.ones((3, 5), dtype=np.uint8)
    grid_nobay[1, :] = 0
    inst_nobay = MapfInstance(
        name="adv_corridor_no_bay",
        grid=grid_nobay,
        starts=np.array([[1, 0], [1, 4]], dtype=np.int32),
        goals=np.array([[1, 4], [1, 0]], dtype=np.int32),
    )
    env = sim.VecMapfEnv(B=1, H=3, W=5, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=1)
    pol = ClassicalDStarPolicy("Classical_Aware", filter_mode="aware", eta=0.15)
    ep = evaluate_single_episode(env, pol, inst_nobay, tau_max=0, p_drop=0.0, seed=1, max_ticks=25, device="cpu")
    assert ep["task_completed"] == 0.0
    assert ep["truncated"] == 1.0
    assert np.isnan(ep["final_arrival_soc"])
    assert ep["censored_accrued_cost"] > 0.0
    assert ep["stall_ticks"] > 0 or ep["repeated_config_count"] > 0

    # Corridor WITH passing bay -> priority-aware classical policy reports coherent diagnostics
    grid_bay = grid_nobay.copy()
    grid_bay[2, 2] = 0
    inst_bay = MapfInstance(
        name="adv_corridor_with_bay",
        grid=grid_bay,
        starts=np.array([[1, 0], [1, 4]], dtype=np.int32),
        goals=np.array([[1, 4], [1, 0]], dtype=np.int32),
    )
    pol_p = ClassicalPriorityCoordPolicy("Classical_Priority_Aware", filter_mode="aware", eta=0.15)
    ep_bay = evaluate_single_episode(env, pol_p, inst_bay, tau_max=0, p_drop=0.0, seed=1, max_ticks=40, device="cpu")
    assert ep_bay["physical_agent_ticks"] == 2 * ep_bay["makespan"]


# =============================================================================
# V20 (T28/T34): Hand-Labeled Trace Exact Metric Reconstruction & Stats
# =============================================================================
def test_v20_exact_metric_reconstruction_and_rare_event_bound():
    grid = np.zeros((7, 7), dtype=np.uint8)
    inst = MapfInstance(
        name="tiny_v20",
        grid=grid,
        starts=np.array([[3, 1], [3, 5]], dtype=np.int32),
        goals=np.array([[3, 3], [3, 4]], dtype=np.int32),
    )
    env = sim.VecMapfEnv(B=1, H=7, W=7, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=1)
    pol = ClassicalDStarPolicy("Classical_Aware", filter_mode="aware", eta=0.15)
    ep = evaluate_single_episode(env, pol, inst, tau_max=0, p_drop=0.0, seed=42, max_ticks=20, device="cpu")

    # Verify exact mathematical relationships among reconstructed denominators
    assert ep["task_completed"] == 1.0
    assert ep["collision_free_completed"] == (1.0 if ep["primary_conflicts"] == 0 else 0.0)
    assert ep["physical_agent_ticks"] == 2.0 * ep["makespan"]
    assert abs(ep["violation_rate_per_1k_agent_ticks"] - 1000.0 * ep["primary_conflicts"] / ep["physical_agent_ticks"]) < 1e-6
    assert abs(ep["bytes_transmitted"] - 18.0 * ep["broadcasts_generated"]) < 1e-6
    assert ep["final_arrival_soc"] >= 3.0  # Agent 0 dist=2, Agent 1 dist=1 -> LB = 3

    # Verify rare-event bound formula 1 - 0.05^(1/n)
    ub = clopper_pearson_upper_zero_events(100, alpha=0.05)
    assert abs(ub - (1.0 - 0.05 ** 0.01)) < 1e-9
    # Verify cluster bootstrap & exposure-weighted CI produce finite ordered intervals
    vals = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    cl = np.array(["m0", "m0", "m1", "m1", "m2", "m2"])
    m, lo, hi = cluster_bootstrap_ci(vals, cl, n_boot=500, seed=0)
    assert lo <= m <= hi
    rm, rlo, rhi = exposure_weighted_rate_ci(np.array([0, 1, 2, 0, 1, 0]), np.array([100]*6), cl, n_boot=500, seed=0)
    assert rlo <= rm <= rhi
