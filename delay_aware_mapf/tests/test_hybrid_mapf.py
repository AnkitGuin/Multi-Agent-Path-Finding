# tests/test_hybrid_mapf.py
"""
Verification suite for Delay-Aware Shielded Hybrid MAPF.
Tests:
  1. D* Lite optimality against exact BFS under dynamic walls & O(1) epoch resets
  2. 13x13 Reachable-Set Shield soundness under delay (dt in {0, 1, 2, 4, 5}),
     Tier-1 deterministic edge-swap/vertex blocking, and Tier-2 deadlock fallback
  3. Semi-MDP Rollout Buffer & exact variable-discount GAE (gamma^{d_k})
  4. Actor-Critic PopArt invariance, zero-neighbor & forced-action NaN hygiene,
     GRU mid-chunk done isolation, and full MAPPO update (with & without comm head)
  5. End-to-end VecMapfEnv + Full-Map Oracle + Eval Harness smoke verification

Runs with either `pytest -v tests/test_hybrid_mapf.py` or `python tests/test_hybrid_mapf.py`.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import ClassicalDStarPolicy, RecurrentRLBaseline, compute_full_map_reference
from eval_harness import run_benchmark_sweep
from mappo_trainer import MAPPOTrainer
from models import PopArtHead, PrivilegedCentralizedCritic, ShieldedHybridActor
from movingai_loader import generate_synthetic_instance
from policy_adapter import PolicyConfig
from semimdp_buffer import PrivilegedSemiMDPRolloutBuffer, SemiMDPRolloutBuffer
from sim_backend import get_sim_module

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)

try:
    import pytest  # type: ignore[import-not-found]
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False


# =============================================================================
# Helper: Exact Ground-Truth BFS Distance Map (Freespace Assumption: != 1)
# =============================================================================
def bfs_distances_to_goal(H: int, W: int, bmap: np.ndarray, goal_y: int, goal_x: int) -> np.ndarray:
    dist = np.full((H, W), np.inf, dtype=np.float32)
    grid = bmap.reshape(H, W)
    if grid[goal_y, goal_x] == 1:
        return dist
    dist[goal_y, goal_x] = 0.0
    q = deque([(goal_y, goal_x)])
    while q:
        y, x = q.popleft()
        nd = dist[y, x] + 1.0
        for d in range(4):
            ny, nx = y + DY[d], x + DX[d]
            if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] != 1 and dist[ny, nx] > nd:
                dist[ny, nx] = nd
                q.append((ny, nx))
    return dist


# =============================================================================
# 1. D* Lite Optimality Against Exact BFS Under Dynamic Walls
# =============================================================================
def test_dstar_lite_matches_bfs_on_dynamic_walls():
    sim, _ = get_sim_module()
    rng = np.random.default_rng(12345)
    H, W = 18, 18
    solver = sim.DStarLiteSolver()
    solver.allocate(H, W)

    for episode in range(15):
        true_grid = (rng.random((H, W)) < 0.22).astype(np.uint8)
        sy, sx = int(rng.integers(0, H)), int(rng.integers(0, W))
        gy, gx = int(rng.integers(0, H)), int(rng.integers(0, W))
        true_grid[sy, sx] = 0
        true_grid[gy, gx] = 0

        bmap = np.full(H * W, 2, dtype=np.uint8)
        cur_y, cur_x = sy, sx
        solver.reset(cur_y * W + cur_x, gy * W + gx)
        solver.compute_shortest_path(cur_y * W + cur_x, bmap, H * W * 4)

        for step in range(40):
            dirty = False
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    ny, nx = cur_y + dr, cur_x + dc
                    if 0 <= ny < H and 0 <= nx < W:
                        idx = ny * W + nx
                        if bmap[idx] == 2:
                            bmap[idx] = true_grid[ny, nx]
                            if bmap[idx] == 1:
                                solver.notify_new_wall(idx, cur_y * W + cur_x, bmap)
                                dirty = True
            if dirty:
                solver.compute_shortest_path(cur_y * W + cur_x, bmap, H * W * 8)

            bfs = bfs_distances_to_goal(H, W, bmap, gy, gx)
            g_start = solver.get_g(cur_y * W + cur_x)
            ref_start = float(bfs[cur_y, cur_x])
            if np.isinf(ref_start):
                assert g_start >= 1e8, f"Ep {episode} step {step}: sealed corridor expected INF, got {g_start}"
                break
            else:
                assert np.isclose(g_start, ref_start, atol=1e-4), (
                    f"Ep {episode} step {step}: D* Lite {g_start} != BFS {ref_start}"
                )
            if (cur_y, cur_x) == (gy, gx):
                break

            best_pos = (cur_y, cur_x)
            best_val = g_start
            for d in range(4):
                ny, nx = cur_y + DY[d], cur_x + DX[d]
                if 0 <= ny < H and 0 <= nx < W and bmap[ny * W + nx] != 1:
                    val = solver.get_g(ny * W + nx)
                    if val < best_val:
                        best_val = val
                        best_pos = (ny, nx)
            cur_y, cur_x = best_pos


def test_dstar_lite_epoch_reset_leaves_no_stale_cells():
    sim, _ = get_sim_module()
    H, W = 12, 12
    solver = sim.DStarLiteSolver()
    solver.allocate(H, W)

    # Episode 1: Wall across middle row forces long detour
    bmap1 = np.zeros(H * W, dtype=np.uint8)
    for c in range(W - 1):
        bmap1[6 * W + c] = 1
    solver.reset(0, (H - 1) * W)
    for c in range(W - 1):
        solver.notify_new_wall(6 * W + c, 0, bmap1)
    solver.compute_shortest_path(0, bmap1, H * W * 4)
    assert solver.get_g(0) > H - 1

    # Episode 2: Empty map; O(1) epoch reset must erase every stale wall distance
    bmap2 = np.zeros(H * W, dtype=np.uint8)
    solver.reset(0, (H - 1) * W)
    solver.compute_shortest_path(0, bmap2, H * W * 4)
    assert np.isclose(solver.get_g(0), float(H - 1), atol=1e-4)


# =============================================================================
# 2. Reachable-Set Shield Soundness Under Delay & Edge-Swap / Fallback Tests
# =============================================================================
def _check_reachable_set_for_delay(delay_dt: int):
    sim, _ = get_sim_module()
    rng = np.random.default_rng(77 + delay_dt)
    H, W = 21, 21
    ego_y, ego_x = 10, 10
    nbr_y, nbr_x = 10, 12

    bmap = np.full((H, W), 2, dtype=np.uint8)
    bmap[9:12, 9:14] = 0
    bmap[9, 11] = 1
    bmap[11, 11] = 1  # Narrow 1-cell doorway at (10, 11)
    bmap_flat = bmap.reshape(-1)

    obs_grid = np.zeros((6, 11, 11), dtype=np.float32)
    obs_nbr = np.zeros((12, 10), dtype=np.float32)
    obs_prop = np.zeros((5,), dtype=np.float32)
    action_mask = np.zeros((5,), dtype=np.uint8)

    tx_tick = 10
    cur_tick = tx_tick + delay_dt
    pkts = np.array([[nbr_y, nbr_x, 3, 0, tx_tick]], dtype=np.int32)

    sim.eval_shield_once(
        H, W, ego_y, ego_x, 10, 18, cur_tick, 1, 0.7, 0.15,
        bmap_flat, pkts, obs_grid, obs_nbr, obs_prop, action_mask,
    )
    belief_ch = obs_grid[3]

    steps = delay_dt + 1
    for _ in range(200):
        y, x = nbr_y, nbr_x
        for _ in range(steps):
            valid_moves = []
            for a in range(5):
                ny, nx = y + DY[a], x + DX[a]
                if 0 <= ny < H and 0 <= nx < W and bmap[ny, nx] != 1:
                    valid_moves.append((ny, nx))
            y, x = valid_moves[int(rng.integers(0, len(valid_moves)))]
        fov_r, fov_c = y - ego_y + 5, x - ego_x + 5
        if 0 <= fov_r < 11 and 0 <= fov_c < 11:
            assert belief_ch[fov_r, fov_c] > 0.0, (
                f"Unsound shield at dt={delay_dt}: reachable cell ({y},{x}) has 0 belief mass"
            )


def test_reachable_set_contains_all_valid_delayed_trajectories():
    for delay_dt in (0, 1, 2, 4, 5):
        _check_reachable_set_for_delay(delay_dt)


def test_tier1_hard_shield_blocks_edge_swap_and_tier2_fallback_never_empty():
    sim, _ = get_sim_module()
    H, W = 11, 11
    bmap = np.zeros(H * W, dtype=np.uint8)
    obs_grid = np.zeros((6, 11, 11), dtype=np.float32)
    obs_nbr = np.zeros((12, 10), dtype=np.float32)
    obs_prop = np.zeros((5,), dtype=np.float32)
    action_mask = np.zeros((5,), dtype=np.uint8)

    # Case A: Committed in-transit packet right next to ego moving West into ego's cell (rem=1)
    pkts_swap = np.array([[5, 6, 5, 5, 1, 3, 10]], dtype=np.int32)
    sim.eval_shield_once(
        H, W, 5, 5, 5, 10, 10, 1, 0.7, 0.15,
        bmap, pkts_swap, obs_grid, obs_nbr, obs_prop, action_mask,
    )
    assert action_mask[2] == 0, "Tier-1 shield failed to block direct East edge-swap"
    assert action_mask[4] == 0, "Tier-1 shield failed to block WAIT vertex collision"
    assert action_mask.sum() >= 1, "At least one escape action must remain valid"

    # Case B: Ultra-strict risk threshold eta=0.0 surrounded by stale neighbors -> deadlock fallback
    pkts_crowd = np.array(
        [[4, 5, 4, 0, 8], [6, 5, 4, 0, 8], [5, 4, 4, 0, 8], [5, 6, 4, 0, 8]],
        dtype=np.int32,
    )
    sim.eval_shield_once(
        H, W, 5, 5, 0, 0, 10, 1, 0.7, 0.0,
        bmap, pkts_crowd, obs_grid, obs_nbr, obs_prop, action_mask,
    )
    assert action_mask.sum() >= 1, "Deadlock-safe fallback must never return an all-zero mask"


# =============================================================================
# 3. Semi-MDP Rollout Buffer & Exact Variable-Discount GAE
# =============================================================================
def test_semimdp_variable_discount_gae_exactness():
    gamma = 0.9
    lam = 0.8
    buf = SemiMDPRolloutBuffer(
        num_envs=1, num_agents=1, t_dec=4, chunk_len=2, hidden_dim=8,
        gamma=gamma, device="cpu",
    )

    durations = [2, 1, 3, 1]
    tick_rewards_per_dec = [[1.0, 2.0], [0.5], [-1.0, 0.0, 1.0], [3.0]]
    dones_per_dec = [False, False, True, False]
    vals = [0.5, 1.0, 0.2, 0.8]
    bootstrap_v = 1.2

    dummy_grid = torch.zeros((1, 6, 11, 11))
    dummy_nbr = torch.zeros((1, 12, 10))
    dummy_prop = torch.zeros((1, 5))
    dummy_mask = torch.ones((1, 5), dtype=torch.bool)
    dummy_h = torch.zeros((1, 8))

    v_ext = vals + [bootstrap_v]
    for idx_dec, (d, rews, is_done, v) in enumerate(zip(durations, tick_rewards_per_dec, dones_per_dec, vals)):
        buf.stage_new_decisions(
            ready_mask=torch.tensor([[True]]),
            obs_grid=dummy_grid,
            obs_nbr=dummy_nbr,
            obs_prop=dummy_prop,
            action_mask=dummy_mask,
            actions=torch.tensor([0]),
            logp=torch.tensor([-0.5]),
            values=torch.tensor([v]),
            h_actor_pre=dummy_h,
            h_critic_pre=dummy_h,
            comm_actions=torch.tensor([1]),
        )
        for s in range(d):
            is_last_tick = (s == d - 1)
            buf.record_tick_and_flush(
                tick_rewards=torch.tensor([[rews[s]]]),
                ready_mask=torch.tensor([[is_last_tick]]),
                env_dones=torch.tensor([is_done and is_last_tick]),
                successor_values=torch.tensor([v_ext[idx_dec + 1]]),
            )

    assert buf.is_full
    expected_r = [1.0 + 0.9 * 2.0, 0.5, -1.0 + 0.0 + (0.9 ** 2) * 1.0, 3.0]
    expected_disc = [gamma ** d for d in durations]
    assert torch.allclose(buf.rewards[:, 0], torch.tensor(expected_r), atol=1e-6)
    assert torch.allclose(buf.discounts[:, 0], torch.tensor(expected_disc), atol=1e-6)

    buf.compute_semimdp_gae(gae_lambda=lam)
    ref_adv = [0.0] * 4
    gae = 0.0
    for k in reversed(range(4)):
        nd = 0.0 if dones_per_dec[k] else 1.0
        dk = expected_disc[k] * nd
        delta = expected_r[k] + dk * v_ext[k + 1] - v_ext[k]
        gae = delta + dk * lam * gae
        ref_adv[k] = gae
    ref_ret = torch.tensor([ref_adv[k] + vals[k] for k in range(4)], dtype=torch.float32)
    assert torch.allclose(buf.returns[:, 0], ref_ret, atol=1e-5)


# =============================================================================
# 4. Actor-Critic, PopArt Invariance, GRU Done-Isolation & Zero-NaN MAPPO Update
# =============================================================================
def test_popart_exact_output_invariance():
    torch.manual_seed(0)
    head = PopArtHead(in_dim=32, beta=0.2)
    h = torch.randn(64, 32)
    v_before, _ = head(h)
    big_returns = torch.randn(512) * 25.0 + 100.0
    head.update_stats(big_returns)
    v_after, _ = head(h)
    assert torch.allclose(v_before, v_after, atol=1e-4), "PopArt update altered denormalized V(s)"


def test_actor_zero_neighbors_and_forced_single_action_no_nan():
    torch.manual_seed(1)
    actor = ShieldedHybridActor(use_comm_head=True)
    B = 16
    obs_grid = torch.randn(B, 6, 11, 11)
    obs_nbr = torch.zeros(B, 12, 10)
    obs_prop = torch.randn(B, 5)
    h_prev = torch.zeros(B, 256)

    raw_logits, comm_logits, h_next = actor.forward_step(obs_grid, obs_nbr, obs_prop, h_prev)
    assert torch.isfinite(raw_logits).all()
    assert torch.isfinite(comm_logits).all()
    assert torch.isfinite(h_next).all()

    forced_mask = torch.zeros(B, 5, dtype=torch.bool)
    forced_mask[:, 4] = True
    dist = actor.masked_dist_stats(raw_logits, forced_mask, comm_logits)
    assert (dist["actions"] == 4).all()
    assert torch.isfinite(dist["logp"]).all()
    assert torch.isfinite(dist["entropy"]).all()
    assert torch.isfinite(dist["comm_entropy"]).all()
    assert torch.allclose(dist["entropy"], torch.zeros(B), atol=1e-6)

    loss = -(dist["logp"] + dist["entropy"] + dist["comm_entropy"] - dist["p_unsafe"]).mean()
    loss.backward()
    for name, p in actor.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in actor.{name}"


def test_gru_chunk_done_reset_isolates_episodes():
    torch.manual_seed(2)
    actor = ShieldedHybridActor().eval()
    L, B = 8, 4
    t_cut = 3
    grid_a = torch.randn(L, B, 6, 11, 11)
    nbr_a = torch.randn(L, B, 12, 10)
    prop_a = torch.randn(L, B, 5)
    dones = torch.zeros(L, B, dtype=torch.bool)
    dones[t_cut, 0] = True
    h_init = torch.randn(B, 256)

    grid_b = grid_a.clone()
    grid_b[: t_cut + 1, 0] += 50.0
    with torch.no_grad():
        out_a, comm_a = actor.forward_chunk(grid_a, nbr_a, prop_a, dones, h_init)
        out_b, comm_b = actor.forward_chunk(grid_b, nbr_a, prop_a, dones, h_init)
    assert torch.allclose(out_a[t_cut + 1 :, 0], out_b[t_cut + 1 :, 0], atol=1e-6), (
        "GRU hidden state leaked across mid-chunk episode boundary!"
    )
    assert torch.allclose(comm_a[t_cut + 1 :, 0], comm_b[t_cut + 1 :, 0], atol=1e-6)


class _PrivilegedTestBuffer:
    def __init__(self, L: int = 8, M: int = 16, num_chunks: int = 2, device: str = "cpu"):
        T = L * num_chunks
        self.returns = torch.randn(T, M, device=device) * 5.0
        self._batches = []
        for _ in range(2):
            mask = torch.ones(L, M, 5, dtype=torch.bool, device=device)
            mask[: L // 2, :, :4] = False  # Half forced single-action shield steps
            nbr = torch.randn(L, M, 12, 10, device=device)
            nbr[:, : M // 2] = 0.0         # Half zero neighbors
            dones = torch.zeros(L, M, dtype=torch.bool, device=device)
            dones[L // 2, ::2] = True
            self._batches.append({
                "obs_grid": torch.randn(L, M, 6, 11, 11, device=device),
                "obs_nbr": nbr,
                "obs_prop": torch.randn(L, M, 5, device=device),
                "priv_grid": torch.randn(L, M, 9, 11, 11, device=device),
                "priv_nbr": nbr.clone(),
                "global_ctx": torch.randn(L, M, 5, device=device),
                "action_mask": mask,
                "actions": torch.full((L, M), 4, dtype=torch.long, device=device),
                "comm_actions": torch.randint(0, 2, (L, M), dtype=torch.long, device=device),
                "old_logp": torch.full((L, M), -0.9, dtype=torch.float32, device=device),
                "advantages": torch.randn(L, M, device=device),
                "returns": torch.randn(L, M, device=device) * 5.0,
                "old_values": torch.randn(L, M, device=device),
                "dones": dones,
                "h_actor_init": torch.zeros(M, 256, device=device),
                "h_critic_init": torch.zeros(M, 256, device=device),
            })

    def iter_bptt_minibatches(self, num_minibatches: int = 2):
        yield from self._batches


def test_full_mappo_update_zero_nans_under_adversarial_masks():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for use_comm in (False, True):
        actor = ShieldedHybridActor(use_comm_head=use_comm).to(device)
        critic = PrivilegedCentralizedCritic().to(device)
        trainer = MAPPOTrainer(actor, critic, ppo_epochs=2, num_minibatches=2)
        buf = _PrivilegedTestBuffer(device=device)
        metrics = trainer.update(buf)
        for k, v in metrics.items():
            assert np.isfinite(v), f"Non-finite MAPPO metric {k}={v} (use_comm={use_comm})"
        assert 0.45 <= metrics["forced_shield_frac"] <= 0.55
        for model_name, model in [("actor", actor), ("critic", critic)]:
            for name, p in model.named_parameters():
                assert torch.isfinite(p).all(), f"Non-finite weight in {model_name}.{name}"
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {model_name}.{name}"


# =============================================================================
# 5. End-to-End VecMapfEnv + Oracle + Eval Harness + Privileged Rollout Smoke
# =============================================================================
def test_zero_delay_packet_delivery_is_immediate():
    """Verifies that delay==0 packets deliver on the same tick (AoI dt==0), not 8 ticks later."""
    sim, _ = get_sim_module()
    env = sim.VecMapfEnv(B=1, H=11, W=11, N=2, p_drop=0.0, tau_max=0, d_min=1, d_max=1)
    grid = np.zeros((11, 11), dtype=np.uint8)
    starts = np.array([[5, 4], [5, 6]], dtype=np.int32)
    goals = np.array([[5, 8], [5, 2]], dtype=np.int32)
    obs_grid = torch.zeros((1, 2, 6, 11, 11), dtype=torch.float32)
    obs_nbr = torch.zeros((1, 2, 12, 10), dtype=torch.float32)
    obs_prop = torch.zeros((1, 2, 5), dtype=torch.float32)
    mask = torch.ones((1, 2, 5), dtype=torch.uint8)
    rew = torch.zeros((1, 2), dtype=torch.float32)
    rdy = torch.ones((1, 2), dtype=torch.uint8)
    done = torch.zeros((1,), dtype=torch.uint8)

    env.reset_instance(0, grid, starts, goals, 0.0, 0, 1, obs_grid, obs_nbr, obs_prop, mask)
    # Agent 0 sees Agent 1 immediately at t=0 with AoI=0 (obs_nbr[:, :, 0, 8] == tanh(0) == 0)
    assert obs_nbr[0, 0, 0, :2].abs().sum() > 0.0, "Agent 0 should observe Agent 1 at t=0"
    assert abs(float(obs_nbr[0, 0, 0, 8])) < 1e-6, "t=0 packet must have AoI=0"

    # Step 1: Agent 0 moves East (2), Agent 1 stays WAIT (4)
    actions = torch.tensor([[2, 4]], dtype=torch.int64)
    env.step(actions, obs_grid, obs_nbr, obs_prop, mask, rew, rdy, done)
    # Agent 0 is now at (5,5), Agent 1 is at (5,6); AoI must still be 0 (not 1 or 8)
    assert abs(float(obs_nbr[0, 0, 0, 8])) < 1e-6, "delay=0 packet must deliver immediately on tick 1"
    assert abs(float(obs_nbr[0, 0, 0, 1]) - (1.0 / 5.0)) < 1e-5, "Agent 0 should see updated rel_x = +1/5"


def test_end_to_end_env_oracle_and_eval_harness():
    sim, _ = get_sim_module()
    inst = generate_synthetic_instance(14, 14, num_agents=4, topology="random", obstacle_density=0.12, seed=7)
    ref = compute_full_map_reference(inst.grid, inst.starts, inst.goals, max_ticks=64)
    assert ref.solved, "Full-map Space-Time A* reference should solve 4-agent 14x14 grid"
    assert ref.feasible_soc >= ref.single_agent_lb_soc

    actor = ShieldedHybridActor(use_comm_head=True)
    policies = [
        ClassicalDStarPolicy("Classical_DStar_Blind", filter_mode="blind"),
        ClassicalDStarPolicy("Classical_DStar_Aware", filter_mode="aware"),
        RecurrentRLBaseline("Pure_MARL_Penalty", actor, PolicyConfig.from_mode("pure_marl")),
        RecurrentRLBaseline("Hybrid_Staleness_Blind", actor, PolicyConfig.from_mode("blind_shield")),
        RecurrentRLBaseline("Hybrid_Staleness_Aware", actor, PolicyConfig.from_mode("aware_shield", use_comm_head=True)),
    ]
    env = sim.VecMapfEnv(B=1, H=14, W=14, N=4, d_min=1, d_max=2)
    with tempfile.TemporaryDirectory() as tmpdir:
        df = run_benchmark_sweep(
            env, policies, [inst],
            delays=(0, 2), drop_rates=(0.0, 0.3), seeds=(0,),
            max_ticks=40, out_dir=tmpdir, device="cpu",
        )
        assert len(df) == len(policies) * 4
        assert (Path(tmpdir) / "raw_episodes.csv").exists()
        assert (Path(tmpdir) / "summary_ci95.csv").exists()
        assert (Path(tmpdir) / "results_table.tex").exists()
        assert (Path(tmpdir) / "degradation_heatmaps.pdf").exists()


if __name__ == "__main__":
    tests = [
        test_dstar_lite_matches_bfs_on_dynamic_walls,
        test_dstar_lite_epoch_reset_leaves_no_stale_cells,
        test_reachable_set_contains_all_valid_delayed_trajectories,
        test_tier1_hard_shield_blocks_edge_swap_and_tier2_fallback_never_empty,
        test_semimdp_variable_discount_gae_exactness,
        test_popart_exact_output_invariance,
        test_actor_zero_neighbors_and_forced_single_action_no_nan,
        test_gru_chunk_done_reset_isolates_episodes,
        test_full_mappo_update_zero_nans_under_adversarial_masks,
        test_zero_delay_packet_delivery_is_immediate,
        test_end_to_end_env_oracle_and_eval_harness,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} verification tests passed!")
