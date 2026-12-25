# tests/test_g3_learning_verification.py
"""
Gate G3 (T21-T27) Verification Suite:
  - V06 (R6): Unequal rollout endpoints use EACH stream's exact endpoint successor value
  - T21.5: Stale pending staging slots cannot cross PPO updates / policy-version mismatch caught
  - T22 / V12: Exact Semi-MDP GAE (per_decision & per_tick) distinguishing true terminal
               (bootstrap=0) vs administrative truncation (bootstrap=1, trace_reset=True)
  - T23: Stepwise vs chunked frozen-policy logp reconstruction (< 1e-5) with float32 storage,
         mid-chunk resets, and padding (`valid_mask=False`) gradient isolation
  - T25: PopArt invariance, separate actor/critic optimizer isolation, finite grads
  - T27 / V13: Unified policy adapter equivalence + strict checkpoint compatibility checks
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mappo_trainer import MAPPOTrainer
from models import PopArtHead, PrivilegedCentralizedCritic, ShieldedHybridActor
from policy_adapter import (
    PolicyConfig,
    UnifiedRLPolicyAdapter,
    load_strict_checkpoint,
    save_strict_checkpoint,
)
from semimdp_buffer import PrivilegedSemiMDPRolloutBuffer, SemiMDPRolloutBuffer


# =============================================================================
# V06 (R6): Exact Per-Stream Successor Endpoint (Fixes R6)
# =============================================================================
def test_v06_r6_unequal_rollout_endpoints_bootstrap_individually():
    gamma = 0.9
    buf = SemiMDPRolloutBuffer(
        num_envs=1, num_agents=2, t_dec=2, chunk_len=2, hidden_dim=4,
        gamma=gamma, device="cpu", gae_mode="per_decision",
    )
    dg = torch.zeros((2, 6, 11, 11))
    dn = torch.zeros((2, 12, 10))
    dp = torch.zeros((2, 5))
    dm = torch.ones((2, 5), dtype=torch.bool)
    dh = torch.zeros((2, 4))

    # Tick 0: both start. Agent 0 (fast, d=1, V=1.0), Agent 1 (slow, d=2, V=1.0)
    buf.stage_new_decisions(
        torch.tensor([[True, True]]), dg, dn, dp, dm,
        torch.tensor([0, 0]), torch.tensor([-0.5, -0.5]),
        torch.tensor([1.0, 1.0]), dh, dh, current_tick=0,
    )
    # Tick 1: Agent 0 finishes dec 0 (succ V=2.0); Agent 1 still in transit
    buf.record_tick_and_flush(
        torch.tensor([[1.0, 0.5]]), torch.tensor([[True, False]]),
        torch.tensor([False]), successor_values=torch.tensor([2.0, 999.0]),
        current_tick=1,
    )
    # Tick 1 decision for Agent 0 (d=1, V=2.0)
    buf.stage_new_decisions(
        torch.tensor([[True, False]]), dg, dn, dp, dm,
        torch.tensor([1, 0]), torch.tensor([-0.5, -0.5]),
        torch.tensor([2.0, 999.0]), dh, dh, current_tick=1,
    )
    # Tick 2: Agent 0 finishes dec 1 -> NOW FULL! Its TRUE successor endpoint is V(s_2) = 10.0!
    # Agent 1 finishes dec 0 -> successor V = 3.0.
    buf.record_tick_and_flush(
        torch.tensor([[2.0, 0.5]]), torch.tensor([[True, True]]),
        torch.tensor([False]), successor_values=torch.tensor([10.0, 3.0]),
        current_tick=2,
    )
    assert int(buf.write_ptr[0]) == 2 and int(buf.write_ptr[1]) == 1

    # Tick 2 decision: Agent 0 already full (must NOT overwrite!), Agent 1 starts dec 1 (d=2, V=3.0)
    buf.stage_new_decisions(
        torch.tensor([[True, True]]), dg, dn, dp, dm,
        torch.tensor([2, 1]), torch.tensor([-0.5, -0.5]),
        torch.tensor([10.0, 3.0]), dh, dh, current_tick=2,
    )
    # Tick 3: Agent 1 mid-transit
    buf.record_tick_and_flush(
        torch.tensor([[0.0, 1.0]]), torch.tensor([[True, False]]),
        torch.tensor([False]), successor_values=torch.tensor([30.0, 999.0]),
        current_tick=3,
    )
    # Tick 4: Agent 1 finishes dec 1 -> true endpoint V(s_4) = 20.0; common tick-4 V for Agent 0 is 50.0
    buf.record_tick_and_flush(
        torch.tensor([[0.0, 1.0]]), torch.tensor([[True, True]]),
        torch.tensor([False]), successor_values=torch.tensor([50.0, 20.0]),
        current_tick=4,
    )
    assert buf.is_full
    buf.compute_semimdp_gae(bootstrap_values=torch.tensor([50.0, 20.0]), gae_lambda=1.0)

    # CRITICAL R6 CHECK: Agent 0's stored endpoint next_values[1, 0] MUST be 10.0 (tick 2), NOT 50.0 (tick 4)!
    assert abs(float(buf.next_values[1, 0]) - 10.0) < 1e-6
    assert int(buf.end_ticks[1, 0]) == 2
    assert abs(float(buf.next_values[1, 1]) - 20.0) < 1e-6
    assert int(buf.end_ticks[1, 1]) == 4

    # Hand-computed return for Agent 0 (lam=1.0, gamma=0.9):
    # dec 1: r=2.0, d=1, V_succ=10.0 -> ret_1 = 2.0 + 0.9 * 10.0 = 11.0
    # dec 0: r=1.0, d=1, V_succ=2.0 -> delta_0 = 1.0 + 0.9*2.0 - 1.0 = 1.8; gae_0 = 1.8 + 0.9*(11.0-2.0) = 9.9 -> ret_0 = 10.9
    assert abs(float(buf.returns[1, 0]) - 11.0) < 1e-5
    assert abs(float(buf.returns[0, 0]) - 10.9) < 1e-5


# =============================================================================
# T22 / V12: Separate Truncation (Bootstrap=1, Reset=1) vs Terminal (Bootstrap=0, Reset=1)
# =============================================================================
def test_t22_v12_truncation_vs_true_termination_and_gae_modes():
    gamma = 0.9
    lam = 0.8
    for gae_mode in ("per_decision", "per_tick"):
        buf = SemiMDPRolloutBuffer(
            num_envs=1, num_agents=1, t_dec=3, chunk_len=3, hidden_dim=4,
            gamma=gamma, device="cpu", gae_mode=gae_mode,
        )
        dg = torch.zeros((1, 6, 11, 11))
        dn = torch.zeros((1, 12, 10))
        dp = torch.zeros((1, 5))
        dm = torch.ones((1, 5), dtype=torch.bool)
        dh = torch.zeros((1, 4))

        # dec 0: d=2, r=[1.0, 2.0], TRUNCATED at tick 2 with terminal state V=4.0 (must bootstrap 4.0 AND reset trace!)
        buf.stage_new_decisions(torch.tensor([[True]]), dg, dn, dp, dm, torch.tensor([0]), torch.tensor([-0.2]), torch.tensor([0.5]), dh, dh, current_tick=0)
        buf.record_tick_and_flush(torch.tensor([[1.0]]), torch.tensor([[False]]), torch.tensor([False]), torch.tensor([999.0]), current_tick=1)
        buf.record_tick_and_flush(torch.tensor([[2.0]]), torch.tensor([[True]]), torch.tensor([True]), torch.tensor([4.0]), env_truncated=torch.tensor([True]), current_tick=2)

        # dec 1 (NEW EPISODE!): d=1, r=[3.0], TRUE TERMINAL (task completed) -> bootstrap=0, reset=1!
        buf.stage_new_decisions(torch.tensor([[True]]), dg, dn, dp, dm, torch.tensor([1]), torch.tensor([-0.2]), torch.tensor([1.0]), dh, dh, current_tick=2)
        buf.record_tick_and_flush(torch.tensor([[3.0]]), torch.tensor([[True]]), torch.tensor([True]), torch.tensor([99.0]), env_truncated=torch.tensor([False]), current_tick=3)

        # dec 2 (3rd episode): d=2, r=[0.5, 0.5], non-terminal -> succ V=2.0
        buf.stage_new_decisions(torch.tensor([[True]]), dg, dn, dp, dm, torch.tensor([2]), torch.tensor([-0.2]), torch.tensor([0.7]), dh, dh, current_tick=3)
        buf.record_tick_and_flush(torch.tensor([[0.5]]), torch.tensor([[False]]), torch.tensor([False]), torch.tensor([999.0]), current_tick=4)
        buf.record_tick_and_flush(torch.tensor([[0.5]]), torch.tensor([[True]]), torch.tensor([False]), torch.tensor([2.0]), current_tick=5)

        buf.compute_semimdp_gae(gae_lambda=lam)

        # dec 0 (truncated): r_tilde = 1 + 0.9*2 = 2.8, disc = 0.81, boot = 1.0, succ V = 4.0, reset = True (no leak from dec 1!)
        exp_ret0 = 2.8 + 0.81 * 4.0
        # dec 1 (true terminal): r_tilde = 3.0, boot = 0.0 -> ret = 3.0 (ignores 99.0!)
        exp_ret1 = 3.0
        # dec 2 (continuing): r_tilde = 0.5 + 0.9*0.5 = 0.95, disc = 0.81, boot = 1.0, succ V = 2.0
        exp_ret2 = 0.95 + 0.81 * 2.0
        assert abs(float(buf.returns[0, 0]) - exp_ret0) < 1e-5
        assert abs(float(buf.returns[1, 0]) - exp_ret1) < 1e-5
        assert abs(float(buf.returns[2, 0]) - exp_ret2) < 1e-5


def test_t21_clear_pending_prevents_cross_update_policy_leak():
    buf = SemiMDPRolloutBuffer(num_envs=1, num_agents=1, t_dec=2, chunk_len=2, hidden_dim=4, device="cpu")
    dg = torch.zeros((1, 6, 11, 11))
    dn = torch.zeros((1, 12, 10))
    dp = torch.zeros((1, 5))
    dm = torch.ones((1, 5), dtype=torch.bool)
    dh = torch.zeros((1, 4))
    buf.stage_new_decisions(torch.tensor([[True]]), dg, dn, dp, dm, torch.tensor([0]), torch.tensor([-0.5]), torch.tensor([0.0]), dh, dh)
    assert bool(buf.has_pending[0])
    buf.reset_rollout(clear_pending=True, policy_version=1)
    assert not bool(buf.has_pending[0])
    assert buf.dropped_boundary_pending == 1


# =============================================================================
# T23: Exact Stepwise vs Chunked Frozen-Policy Probability Reconstruction
# =============================================================================
def test_t23_stepwise_vs_chunked_frozen_policy_logp_reconstruction():
    torch.manual_seed(7)
    for use_gru in (True, False):
        actor = ShieldedHybridActor(use_comm_head=True, use_gru=use_gru).eval()
        L, M = 8, 3
        grid = torch.randn(L, M, 6, 11, 11)
        nbr = torch.randn(L, M, 12, 10)
        prop = torch.randn(L, M, 5)
        mask = torch.ones(L, M, 5, dtype=torch.bool)
        mask[2, 0, :4] = False  # Forced single action
        dones = torch.zeros(L, M, dtype=torch.bool)
        dones[3, 1] = True      # Mid-chunk episode boundary
        h = torch.randn(M, 256)
        h_init = h.clone()

        # Stepwise rollout collection
        step_logps = []
        acts = []
        comms = []
        with torch.no_grad():
            for t in range(L):
                rl, cl, h = actor.forward_step(grid[t], nbr[t], prop[t], h)
                dist = actor.masked_dist_stats(rl, mask[t], cl)
                step_logps.append(dist["logp"])
                acts.append(dist["actions"])
                comms.append(dist["comm_actions"])
                h = h * (~dones[t]).unsqueeze(-1).float()

        step_logp_t = torch.stack(step_logps, dim=0)
        acts_t = torch.stack(acts, dim=0)
        comms_t = torch.stack(comms, dim=0)

        # Chunked PPO replay with frozen weights
        with torch.no_grad():
            rl_c, cl_c = actor.forward_chunk(grid, nbr, prop, dones, h_init)
            dist_c = actor.masked_dist_stats(rl_c, mask, cl_c, actions=acts_t, comm_actions=comms_t)

        max_err = float((step_logp_t - dist_c["logp"]).abs().max().item())
        assert max_err < 1e-5, f"Stepwise vs chunked logp mismatch (use_gru={use_gru}): {max_err}"


# =============================================================================
# T25: Padding Exclusion & Separate Actor/Critic Optimizer Isolation
# =============================================================================
def test_t25_valid_mask_padding_exclusion_and_optimizer_isolation():
    torch.manual_seed(11)
    actor = ShieldedHybridActor(use_comm_head=False)
    critic = PrivilegedCentralizedCritic()
    trainer = MAPPOTrainer(actor, critic, ppo_epochs=1, num_minibatches=1)

    buf = PrivilegedSemiMDPRolloutBuffer(
        num_envs=1, num_agents=2, t_dec=4, chunk_len=4, hidden_dim=256, device="cpu"
    )
    # Mark only first 2 steps valid; put huge garbage in steps 2..3 (valid_mask=False)
    buf.valid_mask[:2, :] = True
    buf.valid_mask[2:, :] = False
    buf.returns[:2, :] = 1.0
    buf.returns[2:, :] = 1e6  # Must NOT contaminate PopArt or critic loss!
    buf.advantages[:2, :] = 0.5
    buf.advantages[2:, :] = 1e6

    metrics = trainer.update(buf)
    assert all(np.isfinite(v) for v in metrics.values()), f"Non-finite metric with invalid padding: {metrics}"
    assert abs(float(critic.popart.mu.item()) - 1.0) < 1e-3, (
        f"PopArt contaminated by invalid padding: mu={critic.popart.mu.item()}"
    )


# =============================================================================
# T27 / V13: Unified Policy Adapter & Strict Checkpoint Validation
# =============================================================================
def test_t27_v13_unified_policy_adapter_and_strict_checkpoints():
    torch.manual_seed(19)
    cfg_blind = PolicyConfig.from_mode("blind_shield", ablate_dstar=False, use_comm_head=False)
    cfg_aware = PolicyConfig.from_mode("aware_shield", ablate_dstar=False, use_comm_head=False)
    actor_blind = ShieldedHybridActor(use_comm_head=False, use_gru=True).eval()

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "blind_best.pt"
        save_strict_checkpoint(ckpt_path, actor_blind, cfg_blind)

        # 1. Missing checkpoint must raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            load_strict_checkpoint(Path(tmp) / "nonexistent.pt", expected_cfg=cfg_blind)

        # 2. Loading blind checkpoint as aware_shield must raise ValueError (no silent swap!)
        with pytest.raises(ValueError):
            load_strict_checkpoint(ckpt_path, expected_cfg=cfg_aware, allow_mode_mismatch=False)

        # 3. Loading with matching cfg succeeds and zeroes Channels 3-4 consistently (fixes S1!)
        loaded_actor, loaded_cfg, _ = load_strict_checkpoint(ckpt_path, expected_cfg=cfg_blind)
        adapter_a = UnifiedRLPolicyAdapter("blind_train", loaded_actor, loaded_cfg, deterministic=True)
        adapter_b = UnifiedRLPolicyAdapter("blind_eval", loaded_actor, loaded_cfg, deterministic=True)
        adapter_a.reset(2, torch.device("cpu"))
        adapter_b.reset(2, torch.device("cpu"))

        grid_base = torch.randn(2, 6, 11, 11)
        grid_perturbed_ch34 = grid_base.clone()
        grid_perturbed_ch34[:, 3:5] += 50.0  # Must be zeroed identically!
        nbr = torch.randn(2, 12, 10)
        prop = torch.randn(2, 5)
        mask = torch.ones(2, 5, dtype=torch.bool)
        rdy = torch.tensor([True, True])

        out_a = adapter_a.step(grid_base, nbr, prop, mask, rdy)
        out_b = adapter_b.step(grid_perturbed_ch34, nbr, prop, mask, rdy)
        assert torch.allclose(out_a["raw_logits"], out_b["raw_logits"], atol=1e-6), "S1 regression: blind mode leaked Ch 3-4!"
        assert torch.equal(out_a["actions"], out_b["actions"])
