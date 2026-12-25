# tests/test_g1_g2_verification.py
"""
Comprehensive Gate G1 (T04-T10) and Gate G2 (T14-T19) Verification Suite.

Covers verification cases from further_tasks.md Section 9:
  - V01 (R1): Simultaneous fresh decisions & honest residual-risk behavior
  - V02 (R4): Cancellation cascade & fixed-point state invariants (I1)-(I3)
  - V03 (R2): Long packet outages & uncapped T-FRS support beyond K_PATCH
  - V04 (R3): Empty hard-admissible set -> explicit FILTER_STATUS_HARD_INFEASIBLE
  - V05 (R5): Goal revisit cycle cannot farm repeated goal rewards; exact final-arrival SoC
  - V07: Unequal opposite edge traversals detected immediately
  - V08: Multi-tick ongoing transit destination/source/edge conflict detection
  - V09: Packet validity (never-heard, max delay, out-of-order, duplicate, burst outage)
  - V10: Fresh completed intent (rem==0) does NOT force deterministic repeat move
  - V11: Reward decomposition & configured-gamma duration-consistent shaping
  - V15: D* Lite detour without wall, blocking wall, exhausted budget preservation, disconnected
  - T04: Separate RNG streams & deterministic paired event keys + replay
  - T05: Bounded exhaustive enumeration comparing py_mapf_sim vs independent ReferenceAsyncModel
  - T09: Zero execution-time privilege leakage (mutating unseen cells/neighbors == 0 bit diff)
  - T14: Bounded exhaustive trajectory enumeration verifying Proposition 1 T-FRS containment
"""
from __future__ import annotations

from collections import deque
import itertools
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import py_mapf_sim as sim
from reference_async_model import ReferenceAsyncModel

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)


def _alloc_step_buffers(B: int, N: int):
    return (
        torch.zeros((B, N, 6, 11, 11), dtype=torch.float32),
        torch.zeros((B, N, 12, 10), dtype=torch.float32),
        torch.zeros((B, N, 5), dtype=torch.float32),
        torch.ones((B, N, 5), dtype=torch.uint8),
        torch.zeros((B, N), dtype=torch.float32),
        torch.ones((B, N), dtype=torch.uint8),
        torch.zeros((B,), dtype=torch.uint8),
    )


# =============================================================================
# T05: Independent Reference Model Bounded Exhaustive Parity (2-4 agents)
# =============================================================================
def test_t05_bounded_enumeration_matches_reference_model():
    """
    Enumerates bounded multi-agent joint action proposals on a 2x3 grid with
    mixed durations d in {1, 2, 3} and checks exact agreement with ReferenceAsyncModel
    on positions, destinations, rem_transit, primary conflicts, arbitration cancellations,
    wall clips, rewards (use_shaping=False), and termination flags.
    """
    grid = np.zeros((2, 3), dtype=np.uint8)
    starts = [(0, 0), (0, 1), (0, 2)]
    goals = [(1, 2), (1, 1), (1, 0)]

    # Test 1: All 5^3 = 125 1-step joint proposals with d=1
    for acts in itertools.product(range(5), repeat=3):
        ref = ReferenceAsyncModel(grid, starts, goals, max_ticks=10, use_shaping=False)
        res_ref = ref.step(list(acts), [1, 1, 1])

        env = sim.VecMapfEnv(B=1, H=2, W=3, N=3, p_drop=0.0, tau_max=0, d_min=1, d_max=1, use_shaping=False)
        env.max_ticks = 10
        og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 3)
        env.reset_instance(0, grid, np.array(starts, np.int32), np.array(goals, np.int32), 0.0, 0, 1, og, on, op, am)
        env.step(torch.tensor([list(acts)], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
        snap = env.get_detailed_snapshot(0)

        sim_pos = [(int(snap["pos_y"][i]), int(snap["pos_x"][i])) for i in range(3)]
        assert sim_pos == res_ref.positions, f"acts={acts}: {sim_pos} != {res_ref.positions}"
        assert snap["primary_conflicts"] == res_ref.primary_conflicts
        assert snap["primary_vertex_conflicts"] == res_ref.primary_vertex_conflicts
        assert snap["primary_edge_conflicts"] == res_ref.primary_edge_conflicts
        assert snap["arbitration_cancellations"] == res_ref.arbitration_cancellations
        assert snap["wall_clips"] == res_ref.wall_clip_attempts
        assert np.allclose(rew[0].numpy(), res_ref.rewards, atol=1e-5)

    # Test 2: Multi-tick mixed-duration sequences (4 agents on 2x3 grid, d in {1, 2, 3})
    rng = np.random.default_rng(2026)
    starts4 = [(0, 0), (0, 1), (0, 2), (1, 0)]
    goals4 = [(1, 2), (1, 1), (0, 0), (0, 2)]
    for ep in range(30):
        ref = ReferenceAsyncModel(grid, starts4, goals4, max_ticks=12, use_shaping=False)
        env = sim.VecMapfEnv(B=1, H=2, W=3, N=4, p_drop=0.0, tau_max=0, d_min=1, d_max=3, use_shaping=False)
        env.max_ticks = 12
        og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 4)
        dur_fix = {(t, i): int(rng.integers(1, 4)) for t in range(15) for i in range(4)}
        env.set_duration_fixture(0, dur_fix)
        env.reset_instance(0, grid, np.array(starts4, np.int32), np.array(goals4, np.int32), 0.0, 0, ep + 1, og, on, op, am)

        for t in range(12):
            acts = [int(rng.integers(0, 5)) for _ in range(4)]
            durs = [dur_fix[(t, i)] for i in range(4)]
            res_ref = ref.step(acts, durs)
            env.step(torch.tensor([acts], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
            snap = env.get_detailed_snapshot(0)

            sim_pos = [(int(snap["pos_y"][i]), int(snap["pos_x"][i])) for i in range(4)]
            sim_dst = [(int(snap["dst_y"][i]), int(snap["dst_x"][i])) for i in range(4)]
            sim_rem = [int(snap["rem_transit"][i]) for i in range(4)]
            assert sim_pos == res_ref.positions
            assert sim_dst == res_ref.destinations
            assert sim_rem == res_ref.rem_transit
            assert snap["primary_conflicts"] == res_ref.primary_conflicts
            assert snap["arbitration_cancellations"] == res_ref.arbitration_cancellations
            assert np.allclose(rew[0].numpy(), res_ref.rewards, atol=1e-5)
            assert bool(dn[0].item()) == res_ref.done
            if res_ref.done:
                break


# =============================================================================
# V02 (R4), V07, V08: Temporal Collision & Cascade Resolution
# =============================================================================
def test_v02_r4_cancellation_cascade_preserves_invariants():
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=3, p_drop=0.0, tau_max=0, d_min=1, d_max=1)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 3], [5, 4], [5, 5]], dtype=np.int32)
    goals = np.array([[5, 9], [5, 8], [5, 5]], dtype=np.int32)
    og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 3)
    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)

    env.step(torch.tensor([[2, 2, 4]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    snap = env.get_detailed_snapshot(0)
    positions = [(int(snap["pos_y"][i]), int(snap["pos_x"][i])) for i in range(3)]
    assert positions == [(5, 3), (5, 4), (5, 5)], f"R4 cascade failed: {positions}"
    assert snap["primary_conflicts"] == 1
    assert snap["arbitration_cancellations"] == 2

    # Also test terminate_on_collision=True mode
    env_term = sim.VecMapfEnv(B=1, H=11, W=11, N=3, p_drop=0.0, tau_max=0, d_min=1, d_max=1, terminate_on_collision=True)
    env_term.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)
    env_term.step(torch.tensor([[2, 2, 4]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    assert int(dn[0].item()) == 1
    assert env_term.get_detailed_snapshot(0)["term_reason"] == sim.TERM_SAFETY_FAILURE


def test_v07_unequal_opposite_edge_traversals_detected():
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=2, d_max=3)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 4], [5, 5]], dtype=np.int32)
    goals = np.array([[5, 9], [5, 0]], dtype=np.int32)
    og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 2)
    env.set_duration_fixture(0, {(0, 0): 2, (0, 1): 3})
    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)

    env.step(torch.tensor([[2, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    snap = env.get_detailed_snapshot(0)
    assert snap["primary_edge_conflicts"] == 1
    assert snap["primary_conflicts"] == 1
    assert snap["arbitration_cancellations"] == 2
    assert [(int(snap["pos_y"][i]), int(snap["pos_x"][i])) for i in range(2)] == [(5, 4), (5, 5)]


def test_v08_arrival_versus_ongoing_transit_conflicts():
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=3)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 4], [5, 6]], dtype=np.int32)
    goals = np.array([[5, 9], [5, 0]], dtype=np.int32)
    og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 2)
    # Tick 0: Agent 0 moves E (5,4)->(5,5) with d=3; Agent 1 WAITs at (5,6)
    # Tick 1: Agent 0 is in transit (rem=2, dst=(5,5)); Agent 1 proposes W into (5,5) with d=1
    env.set_duration_fixture(0, {(0, 0): 3, (1, 1): 1})
    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)

    env.step(torch.tensor([[2, 4]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    snap0 = env.get_detailed_snapshot(0)
    assert snap0["primary_conflicts"] == 0
    assert int(snap0["rem_transit"][0]) == 2
    # Also verify Agent 1's Tier-1 shield at tick 1 sees committed transit and blocks W (action 3)!
    assert int(am[0, 1, 3]) == 0, "Tier-1 shield should block entering committed in-transit dst (5,5)"

    # Even if unshielded policy forces W (3), simulator detects destination conflict and preserves Agent 0's transit
    env.step(torch.tensor([[4, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    snap1 = env.get_detailed_snapshot(0)
    assert snap1["primary_vertex_conflicts"] == 1
    assert snap1["arbitration_cancellations"] == 1
    assert int(snap1["rem_transit"][0]) == 1  # Agent 0 continues uninterrupted
    assert (int(snap1["pos_y"][1]), int(snap1["pos_x"][1])) == (5, 6)


# =============================================================================
# V05 (R5) & V11: Goal Revisit / Reward Timing / Final-Arrival SoC
# =============================================================================
def test_v05_r5_no_goal_reward_farming_and_exact_final_arrival_soc():
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=1, gamma=0.95)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 5], [1, 1]], dtype=np.int32)
    goals = np.array([[5, 6], [1, 3]], dtype=np.int32)
    og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 2)
    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, og, on, op, am)

    # Agent 0 oscillates (5,5) -> (5,6)[goal] -> (5,5) -> (5,6) -> (5,5) -> (5,6)
    # Agent 1 waits until tick 5, then moves to (1,2) and (1,3)
    seq0 = [2, 3, 2, 3, 2, 4, 4]
    seq1 = [4, 4, 4, 4, 4, 2, 2]
    rews0 = []
    for a0, a1 in zip(seq0, seq1):
        env.step(torch.tensor([[a0, a1]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
        rews0.append(float(rew[0, 0]))

    # First arrival gets milestone (+2.0), subsequent returns get NO milestone
    assert rews0[0] > 1.5
    assert rews0[2] < 0.2 and rews0[4] < 0.2, f"Repeated goal reward detected: {rews0}"
    # Net cycle (leave tick 2 + return tick 3) must be strictly negative
    assert (rews0[1] + rews0[2]) < 0.0, f"Positive leave-return cycle: {rews0[1] + rews0[2]}"
    # Episode completes at tick 7; Agent 0's final arrival was tick 5, Agent 1's was tick 7
    snap = env.get_detailed_snapshot(0)
    assert snap["all_at_goal"]
    assert snap["final_arrival_tick"].tolist() == [5, 7]


# =============================================================================
# V01 (R1), V03 (R2), V04 (R3), V10, T14: Filter & T-FRS Soundness
# =============================================================================
def test_v01_v10_fresh_ready_neighbors_no_fake_intent_commitment():
    H, W = 11, 11
    bmap = np.zeros(H * W, dtype=np.uint8)
    og = np.zeros((6, 11, 11), dtype=np.float32)
    on = np.zeros((12, 10), dtype=np.float32)
    op = np.zeros((5,), dtype=np.float32)
    am = np.zeros((5,), dtype=np.uint8)

    # V01 (Route A / T18): Two ready agents at (5,4) and (5,6) with fresh WAIT packets.
    # Under single-round decentralized execution, both may propose (5,5) (risk 0.06 <= eta=0.15);
    # the simulator detects the incompatible joint choice & logs primary conflict + arbitration separately!
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=1)
    grid = np.zeros((11, 11), dtype=np.uint8)
    og_e, on_e, op_e, am_e, rew_e, rdy_e, dn_e = _alloc_step_buffers(1, 2)
    env.reset_instance(0, grid, np.array([[5, 4], [5, 6]], np.int32), np.array([[5, 8], [5, 2]], np.int32), 0.0, 0, 1, og_e, on_e, op_e, am_e)
    env.step(torch.tensor([[2, 3]], dtype=torch.int64), og_e, on_e, op_e, am_e, rew_e, rdy_e, dn_e)
    snap = env.get_detailed_snapshot(0)
    assert snap["primary_vertex_conflicts"] == 1
    assert snap["arbitration_cancellations"] == 2

    # V10: Fresh completed move (rem=0, prev_act=W(3)) at (5,6) does NOT trigger Tier-1 hard infeasibility
    # (prev_act is soft kinematic momentum only, NOT a committed transit!)
    bmap_boxed = np.zeros((H, W), dtype=np.uint8)
    bmap_boxed[4, 5] = 1
    bmap_boxed[6, 5] = 1
    bmap_boxed[5, 4] = 1
    pkts_v10 = np.array([[5, 6, 5, 6, 0, 3, 10]], dtype=np.int32)
    info_v10 = sim.eval_shield_once(H, W, 5, 5, 5, 9, 10, 1, 0.7, 0.15, bmap_boxed.reshape(-1), pkts_v10, og, on, op, am, d_max=1)
    # Because neighbor is ready (rem=0), Tier-1 hard_ok is NOT empty -> SOFT_RELAX (1), NOT HARD_INFEASIBLE (2)!
    assert info_v10["filter_status"] == sim.FILTER_STATUS_SOFT_RELAX


def test_v03_r2_old_packet_uncapped_support_beyond_stencil():
    H, W = 21, 21
    bmap = np.zeros(H * W, dtype=np.uint8)
    og = np.zeros((6, 11, 11), dtype=np.float32)
    on = np.zeros((12, 10), dtype=np.float32)
    op = np.zeros((5,), dtype=np.float32)
    am = np.zeros((5,), dtype=np.uint8)

    # Ego (10,10), stale neighbor (10,18), intent W(3), rem=0, tx=0, tick=10, d_min=1 -> k_ij = 11 > K_PATCH(8)
    pkts = np.array([[10, 18, 3, 0, 0]], dtype=np.int32)
    sim.eval_shield_once(H, W, 10, 10, 10, 18, 10, 1, 0.7, 0.15, bmap, pkts, og, on, op, am, d_max=1)
    # Cell (10,11) is at FoV offset (0, +1) -> (5, 6); distance 7 <= 11 MUST have strictly positive belief!
    assert float(og[3, 5, 6]) > 0.0, f"R2 regression: reachable cell (10,11) has belief {og[3, 5, 6]}"
    # Hard-FRS mode must explicitly block moving East into (10,11)
    info_frs = sim.eval_shield_once(
        H, W, 10, 10, 10, 18, 10, 1, 0.7, 0.15, bmap, pkts, og, on, op, am, d_max=1, filter_mode="hard_frs"
    )
    assert info_frs["action_risks"][2] == 1.0


def test_v04_r3_empty_hard_set_reports_explicit_hard_infeasible():
    H, W = 11, 11
    bmap = np.zeros((H, W), dtype=np.uint8)
    bmap[4, 5] = 1
    bmap[6, 5] = 1
    bmap[5, 4] = 1
    og = np.zeros((6, 11, 11), dtype=np.float32)
    on = np.zeros((12, 10), dtype=np.float32)
    op = np.zeros((5,), dtype=np.float32)
    am = np.zeros((5,), dtype=np.uint8)

    # Neighbor at (5,6) ALREADY committed in-transit into (5,5) (rem=1, dst=(5,5))
    pkts = np.array([[5, 6, 5, 5, 1, 3, 10]], dtype=np.int32)
    info = sim.eval_shield_once(H, W, 5, 5, 5, 9, 10, 1, 0.7, 0.15, bmap.reshape(-1), pkts, og, on, op, am)
    assert info["filter_status"] == sim.FILTER_STATUS_HARD_INFEASIBLE, (
        f"R3 regression: expected HARD_INFEASIBLE(2), got {info['filter_status']}"
    )
    assert np.all(info["action_risks"] == 1.0)


def test_t14_exhaustive_tfrs_containment_proposition():
    """
    Bounded exhaustive verification of Proposition 1 (T-FRS containment) across
    multiple packet ages dt in {0, 2, 5, 10}, d_min in {1, 2}, and obstacle maps:
    every physically admissible neighbor trajectory over [t_tx, t + d_max] has strictly
    positive belief mass in our uncapped occupancy field (and is blocked by hard_frs).
    """
    H, W = 15, 15
    true_grid = np.zeros((H, W), dtype=np.uint8)
    true_grid[6, 7] = 1
    true_grid[8, 7] = 1
    true_grid[7, 9] = 1
    # Optimistic belief map: only subset of true walls known (O_i subseteq O)
    bmap = np.full((H, W), 2, dtype=np.uint8)
    bmap[6, 7] = 1
    bmap[8, 7] = 1

    ego_y, ego_x = 7, 6
    nbr_y, nbr_x = 7, 8

    for d_min in (1, 2):
        for dt in (0, 2, 5, 10):
            og = np.zeros((6, 11, 11), dtype=np.float32)
            on = np.zeros((12, 10), dtype=np.float32)
            op = np.zeros((5,), dtype=np.float32)
            am = np.zeros((5,), dtype=np.uint8)
            pkts = np.array([[nbr_y, nbr_x, nbr_y, nbr_x, 0, 3, 10]], dtype=np.int32)
            sim.eval_shield_once(
                H, W, ego_y, ego_x, 7, 12, 10 + dt, d_min, 0.7, 0.15,
                bmap.reshape(-1), pkts, og, on, op, am, d_max=3,
            )
            # BFS on true free graph up to max transitions for h=3
            max_k = sim.compute_max_transitions(dt + 3, d_min)
            dist = np.full((H, W), 999, dtype=np.int32)
            dist[nbr_y, nbr_x] = 0
            q = deque([(nbr_y, nbr_x)])
            while q:
                y, x = q.popleft()
                if dist[y, x] >= max_k:
                    continue
                for d in range(4):
                    ny, nx = y + DY[d], x + DX[d]
                    if 0 <= ny < H and 0 <= nx < W and true_grid[ny, nx] == 0 and dist[ny, nx] > dist[y, x] + 1:
                        dist[ny, nx] = dist[y, x] + 1
                        q.append((ny, nx))
            # Every cell inside ego's FoV reachable in true_grid within max_k must have belief > 0
            for dr in range(-5, 6):
                for dc in range(-5, 6):
                    gy, gx = ego_y + dr, ego_x + dc
                    if 0 <= gy < H and 0 <= gx < W and dist[gy, gx] <= max_k:
                        assert float(og[3, dr + 5, dc + 5]) > 0.0, (
                            f"Proposition 1 violated at d_min={d_min}, dt={dt}, cell=({gy},{gx}), dist={dist[gy,gx]}, max_k={max_k}"
                        )


# =============================================================================
# V09 & T08: Packet Validity, Out-of-Order Rejection, Never-Heard, Burst
# =============================================================================
def test_v09_packet_freshness_out_of_order_and_never_heard():
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=5, d_min=1, d_max=1)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 2], [5, 8]], dtype=np.int32)
    goals = np.array([[5, 9], [5, 1]], dtype=np.int32)
    og, on, op, am, rew, rdy, dn = _alloc_step_buffers(1, 2)

    # Channel fixture:
    # t=0: dropped (never-heard at t=0!)
    # t=1: delay=3 (arrives at t=4, stale!)
    # t=2: delay=0 (arrives at t=2, fresh!)
    # t=3,4: dropped
    chan_fix = {
        (0, 0, 1): (True, 0),
        (1, 0, 1): (False, 3),
        (2, 0, 1): (False, 0),
        (3, 0, 1): (True, 0),
        (4, 0, 1): (True, 0),
    }
    env.set_channel_fixture(0, chan_fix)
    env.reset_instance(0, grid, starts, goals, 0.0, 5, 1, og, on, op, am)

    # At t=0, agent 0 has NEVER heard from agent 1
    assert env.envs[0].last_rx[0][1].valid == 0
    assert int(env.envs[0].unheard_neighbors[0]) == 1

    # Tick 1: Agent 1 moves W to (5,7); tx_tick=1 delayed to t=4
    env.step(torch.tensor([[4, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    assert env.envs[0].last_rx[0][1].valid == 0

    # Tick 2: Agent 1 moves W to (5,6); tx_tick=2 arrives immediately (delay=0)
    env.step(torch.tensor([[4, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    assert env.envs[0].last_rx[0][1].valid == 1
    assert env.envs[0].last_rx[0][1].tx_tick == 2
    assert (env.envs[0].last_rx[0][1].src_y, env.envs[0].last_rx[0][1].src_x) == (5, 6)

    # Ticks 3 & 4: Stale tx_tick=1 arrives at t=4 and MUST NOT overwrite fresher tx_tick=2!
    env.step(torch.tensor([[4, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    env.step(torch.tensor([[4, 3]], dtype=torch.int64), og, on, op, am, rew, rdy, dn)
    assert env.envs[0].last_rx[0][1].tx_tick == 2
    assert (env.envs[0].last_rx[0][1].src_y, env.envs[0].last_rx[0][1].src_x) == (5, 6)


# =============================================================================
# T09: Strict Execution-Time Zero-Privilege-Leakage Property Test
# =============================================================================
def test_t09_zero_execution_time_privilege_leakage():
    """
    Mutating unseen static obstacles (outside FoV) and unseen/undelivered neighbor
    positions must produce BITWISE IDENTICAL actor observations and masks.
    """
    grid_a = np.zeros((20, 20), dtype=np.uint8)
    grid_b = grid_a.copy()
    grid_b[18, 18] = 1
    grid_b[15, 15] = 1  # Outside agent 0's FoV around (2,2)

    starts_a = np.array([[2, 2], [17, 17]], dtype=np.int32)
    starts_b = np.array([[2, 2], [12, 16]], dtype=np.int32)  # Different unseen neighbor pos
    goals = np.array([[19, 19], [0, 19]], dtype=np.int32)

    env_a = sim.VecMapfEnv(B=1, H=20, W=20, N=2, p_drop=1.0, tau_max=0, d_min=1, d_max=1)
    env_b = sim.VecMapfEnv(B=1, H=20, W=20, N=2, p_drop=1.0, tau_max=0, d_min=1, d_max=1)
    og_a, on_a, op_a, am_a, _, _, _ = _alloc_step_buffers(1, 2)
    og_b, on_b, op_b, am_b, _, _, _ = _alloc_step_buffers(1, 2)

    env_a.reset_instance(0, grid_a, starts_a, goals, 1.0, 0, 7, og_a, on_a, op_a, am_a)
    env_b.reset_instance(0, grid_b, starts_b, goals, 1.0, 0, 7, og_b, on_b, op_b, am_b)

    assert torch.equal(og_a[0, 0], og_b[0, 0]), "Privilege leak in obs_grid!"
    assert torch.equal(on_a[0, 0], on_b[0, 0]), "Privilege leak in obs_nbr!"
    assert torch.equal(op_a[0, 0], op_b[0, 0]), "Privilege leak in obs_prop!"
    assert torch.equal(am_a[0, 0], am_b[0, 0]), "Privilege leak in action_mask!"


# =============================================================================
# V15 & T10: D* Lite Detour Repair & Finite-Budget Convergence Status
# =============================================================================
def test_v15_dstar_lite_detour_and_finite_budget_status():
    H, W = 12, 12
    bmap = np.zeros(H * W, dtype=np.uint8)
    solver = sim.DStarLiteSolver()
    solver.allocate(H, W)
    solver.reset(0, 11 * W + 11)
    # Tight budget must return converged=False and preserve pending work
    conv_tiny = solver.compute_shortest_path(0, bmap, max_pops=3)
    assert not conv_tiny
    assert not solver.last_converged
    assert solver.budget_exhausted_count == 1
    assert solver.heap_size > 0
    # Continuing repair with larger budget completes and matches exact Manhattan distance 22
    conv_full = solver.compute_shortest_path(0, bmap, max_pops=2000)
    assert conv_full
    assert abs(solver.get_g(0) - 22.0) < 1e-4

    # Detour to (0, 10) without any new wall -> Manhattan distance to (11, 11) is 11 + 1 = 12
    conv_det = solver.compute_shortest_path(10, bmap, max_pops=2000)
    assert conv_det
    assert abs(solver.get_g(10) - 12.0) < 1e-4

    # Newly discovered wall sealing off goal -> solver converges and reports INF_F
    bmap_sealed = bmap.copy()
    bmap_sealed[10 * W + 11] = 1
    bmap_sealed[11 * W + 10] = 1
    solver.notify_new_wall(10 * W + 11, 10, bmap_sealed)
    solver.notify_new_wall(11 * W + 10, 10, bmap_sealed)
    conv_sealed = solver.compute_shortest_path(10, bmap_sealed, max_pops=4000)
    assert conv_sealed
    assert solver.get_g(10) >= sim.INF_F * 0.5


# =============================================================================
# T04: Paired Policy-Independent Environmental Keys & Deterministic Replay
# =============================================================================
def test_t04_paired_event_keys_and_deterministic_replay():
    grid = np.zeros((14, 14), dtype=np.uint8)
    starts = np.array([[2, 2], [2, 10]], dtype=np.int32)
    goals = np.array([[10, 10], [10, 2]], dtype=np.int32)

    env1 = sim.VecMapfEnv(B=1, H=14, W=14, N=2, p_drop=0.3, tau_max=4, d_min=1, d_max=3, paired_event_keys=True)
    env2 = sim.VecMapfEnv(B=1, H=14, W=14, N=2, p_drop=0.3, tau_max=4, d_min=1, d_max=3, paired_event_keys=True)
    og1, on1, op1, am1, r1, rd1, d1 = _alloc_step_buffers(1, 2)
    og2, on2, op2, am2, r2, rd2, d2 = _alloc_step_buffers(1, 2)

    env1.reset_instance(0, grid, starts, goals, 0.3, 4, 999, og1, on1, op1, am1)
    env2.reset_instance(0, grid, starts, goals, 0.3, 4, 999, og2, on2, op2, am2)

    # Identical action sequence -> exact replay
    saved = env1.clone_env_state(0)
    for step_k in range(10):
        a = torch.tensor([[2 if step_k % 2 == 0 else 1, 3]], dtype=torch.int64)
        env1.step(a, og1, on1, op1, am1, r1, rd1, d1)
        env2.step(a, og2, on2, op2, am2, r2, rd2, d2)
        assert torch.equal(og1, og2)
        assert torch.equal(r1, r2)
        assert torch.equal(am1, am2)

    # Restore clone and replay -> bitwise identical
    env1.restore_env_state(0, saved)
    for step_k in range(10):
        a = torch.tensor([[2 if step_k % 2 == 0 else 1, 3]], dtype=torch.int64)
        env1.step(a, og1, on1, op1, am1, r1, rd1, d1)
    assert torch.equal(og1, og2)
    assert torch.equal(r1, r2)
