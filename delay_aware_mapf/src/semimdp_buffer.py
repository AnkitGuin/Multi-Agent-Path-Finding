# src/semimdp_buffer.py
"""
Repaired Two-Stage Semi-MDP Rollout Buffer (T21, T22, T23 — Fixes R6, V06, V12).

Key guarantees:
  1. Per-transition exact successor values (`next_values[k, m]`) recorded at each
     stream's OWN transition endpoint tick, eliminating R6 (fast streams never receive
     a later common-tick bootstrap value).
  2. Separate `bootstrap_mask` (0 for true task/safety termination, 1 for continuation
     and administrative time-limit truncation) and `trace_reset` (True for any episode
     end, resetting both GAE recursion and GRU hidden state).
  3. Float32 observation storage so frozen-policy chunked replay reproduces behavior
     log-probabilities to < 1e-5 without float16 quantization drift (T23).
  4. Pending staging slots are cleared on `reset_rollout(clear_pending=True)` so no
     transition silently combines stale behavior logp across PPO updates (T21.5).
  5. Explicit GAE trace convention (`gae_mode="per_decision"` vs `"per_tick"`).
"""
from __future__ import annotations

import torch


class SemiMDPRolloutBuffer:
    def __init__(
        self,
        num_envs: int,
        num_agents: int,
        t_dec: int = 256,
        chunk_len: int = 16,
        hidden_dim: int = 256,
        gamma: float = 0.99,
        win: int = 11,
        k_nbr: int = 12,
        nbr_dim: int = 10,
        prop_dim: int = 5,
        num_actions: int = 5,
        device: str = "cuda",
        gae_mode: str = "per_decision",
    ):
        assert t_dec % chunk_len == 0, "t_dec must be divisible by chunk_len"
        assert gae_mode in {"per_decision", "per_tick"}
        self.B = num_envs
        self.N = num_agents
        self.M = num_envs * num_agents
        self.T = t_dec
        self.L = chunk_len
        self.num_chunks = t_dec // chunk_len
        self.gamma = float(gamma)
        self.gae_mode = gae_mode
        self.device = torch.device(device)
        self.policy_version = 0
        self.dropped_boundary_pending = 0

        # ---- Stage A: Pending Staging Slot [M, ...] ----
        self.has_pending = torch.zeros(self.M, dtype=torch.bool, device=self.device)
        self.accum_rew = torch.zeros(self.M, dtype=torch.float32, device=self.device)
        self.gamma_pow = torch.ones(self.M, dtype=torch.float32, device=self.device)
        self.p_start_tick = torch.zeros(self.M, dtype=torch.long, device=self.device)
        self.p_duration = torch.zeros(self.M, dtype=torch.long, device=self.device)
        self.p_policy_ver = torch.zeros(self.M, dtype=torch.long, device=self.device)

        self.p_grid = torch.zeros((self.M, 6, win, win), dtype=torch.float32, device=self.device)
        self.p_nbr = torch.zeros((self.M, k_nbr, nbr_dim), dtype=torch.float32, device=self.device)
        self.p_prop = torch.zeros((self.M, prop_dim), dtype=torch.float32, device=self.device)
        self.p_mask = torch.ones((self.M, num_actions), dtype=torch.bool, device=self.device)
        self.p_act = torch.zeros(self.M, dtype=torch.long, device=self.device)
        self.p_comm = torch.ones(self.M, dtype=torch.long, device=self.device)
        self.p_logp = torch.zeros(self.M, dtype=torch.float32, device=self.device)
        self.p_val = torch.zeros(self.M, dtype=torch.float32, device=self.device)
        self.p_h_act = torch.zeros((self.M, hidden_dim), dtype=torch.float32, device=self.device)
        self.p_h_cri = torch.zeros((self.M, hidden_dim), dtype=torch.float32, device=self.device)

        # ---- Stage B: Dense Decision-Indexed Storage [T_dec, M, ...] ----
        self.obs_grid = torch.zeros((self.T, self.M, 6, win, win), dtype=torch.float32, device=self.device)
        self.obs_nbr = torch.zeros((self.T, self.M, k_nbr, nbr_dim), dtype=torch.float32, device=self.device)
        self.obs_prop = torch.zeros((self.T, self.M, prop_dim), dtype=torch.float32, device=self.device)
        self.action_mask = torch.ones((self.T, self.M, num_actions), dtype=torch.bool, device=self.device)
        self.actions = torch.zeros((self.T, self.M), dtype=torch.long, device=self.device)
        self.comm_actions = torch.ones((self.T, self.M), dtype=torch.long, device=self.device)
        self.logp = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.discounts = torch.ones((self.T, self.M), dtype=torch.float32, device=self.device)
        self.durations = torch.ones((self.T, self.M), dtype=torch.long, device=self.device)
        self.start_ticks = torch.zeros((self.T, self.M), dtype=torch.long, device=self.device)
        self.end_ticks = torch.zeros((self.T, self.M), dtype=torch.long, device=self.device)

        # Separate trace_reset (episode boundary) vs bootstrap_mask (0 only on true terminal)
        self.dones = torch.zeros((self.T, self.M), dtype=torch.bool, device=self.device)         # = trace_reset
        self.bootstrap_mask = torch.ones((self.T, self.M), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.next_values = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.valid_mask = torch.zeros((self.T, self.M), dtype=torch.bool, device=self.device)

        self.h_actor_init = torch.zeros((self.num_chunks, self.M, hidden_dim), dtype=torch.float32, device=self.device)
        self.h_critic_init = torch.zeros((self.num_chunks, self.M, hidden_dim), dtype=torch.float32, device=self.device)

        self.advantages = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((self.T, self.M), dtype=torch.float32, device=self.device)
        self.write_ptr = torch.zeros(self.M, dtype=torch.long, device=self.device)

    def reset_rollout(self, clear_pending: bool = True, policy_version: int | None = None):
        """
        Resets dense storage pointers between PPO updates.
        By default clears in-progress staging slots so no transition mixes a
        previous policy's logp with the updated policy (T21.5).
        """
        self.write_ptr.zero_()
        self.valid_mask.zero_()
        if clear_pending:
            self.dropped_boundary_pending += int(self.has_pending.sum().item())
            self.has_pending.zero_()
            self.accum_rew.zero_()
            self.gamma_pow.fill_(1.0)
            self.p_duration.zero_()
        if policy_version is not None:
            self.policy_version = int(policy_version)

    @property
    def is_full(self) -> bool:
        return bool((self.write_ptr >= self.T).all().item())

    @torch.no_grad()
    def record_tick_and_flush(
        self,
        tick_rewards: torch.Tensor,          # [B, N] float32
        ready_mask: torch.Tensor,            # [B, N] bool/uint8
        env_dones: torch.Tensor,             # [B] bool/uint8 (any episode end)
        successor_values: torch.Tensor,      # [M] float32 V(s_succ) at THIS tick's true endpoint!
        env_truncated: torch.Tensor | None = None,  # [B] bool/uint8 (True = administrative cutoff -> bootstrap!)
        current_tick: int = 0,
    ):
        """
        Called after every env.step():
          1. Accumulates discounted reward into active staging slots.
          2. Flushes completed transitions with their EXACT endpoint successor_values[m],
             separate trace_reset (`dones`) and `bootstrap_mask` (0 only on true terminal).
        """
        rew = tick_rewards.reshape(self.M).to(self.device, non_blocking=True)
        rdy = ready_mask.reshape(self.M).to(self.device, dtype=torch.bool, non_blocking=True)
        done = (
            env_dones.unsqueeze(1)
            .expand(self.B, self.N)
            .reshape(self.M)
            .to(self.device, dtype=torch.bool, non_blocking=True)
        )
        if env_truncated is not None:
            trunc = (
                env_truncated.unsqueeze(1)
                .expand(self.B, self.N)
                .reshape(self.M)
                .to(self.device, dtype=torch.bool, non_blocking=True)
            )
        else:
            trunc = torch.zeros(self.M, dtype=torch.bool, device=self.device)

        succ_v = successor_values.reshape(self.M).to(self.device, dtype=torch.float32, non_blocking=True)

        active = self.has_pending
        self.accum_rew[active] += self.gamma_pow[active] * rew[active]
        self.gamma_pow[active] *= self.gamma
        self.p_duration[active] += 1

        # True terminal = done AND NOT administrative truncation
        true_term = done & (~trunc)
        boot_m = (~true_term).float()

        flush_mask = active & (rdy | done) & (self.write_ptr < self.T)
        if flush_mask.any():
            m_idx = flush_mask.nonzero(as_tuple=False).squeeze(-1)
            t_idx = self.write_ptr[m_idx]

            # Verify no stale policy version leaked into buffer (T21.5)
            assert bool((self.p_policy_ver[m_idx] == self.policy_version).all().item()), (
                "Policy-version mismatch in staged transition!"
            )

            self.obs_grid[t_idx, m_idx] = self.p_grid[m_idx]
            self.obs_nbr[t_idx, m_idx] = self.p_nbr[m_idx]
            self.obs_prop[t_idx, m_idx] = self.p_prop[m_idx]
            self.action_mask[t_idx, m_idx] = self.p_mask[m_idx]
            self.actions[t_idx, m_idx] = self.p_act[m_idx]
            self.comm_actions[t_idx, m_idx] = self.p_comm[m_idx]
            self.logp[t_idx, m_idx] = self.p_logp[m_idx]
            self.values[t_idx, m_idx] = self.p_val[m_idx]
            self.next_values[t_idx, m_idx] = succ_v[m_idx]
            self.rewards[t_idx, m_idx] = self.accum_rew[m_idx]
            self.discounts[t_idx, m_idx] = self.gamma_pow[m_idx]
            self.durations[t_idx, m_idx] = self.p_duration[m_idx]
            self.start_ticks[t_idx, m_idx] = self.p_start_tick[m_idx]
            self.end_ticks[t_idx, m_idx] = int(current_tick)
            self.dones[t_idx, m_idx] = done[m_idx]
            self.bootstrap_mask[t_idx, m_idx] = boot_m[m_idx]
            self.valid_mask[t_idx, m_idx] = True

            is_chunk_start = (t_idx % self.L) == 0
            if is_chunk_start.any():
                c_m = m_idx[is_chunk_start]
                c_k = t_idx[is_chunk_start] // self.L
                self.h_actor_init[c_k, c_m] = self.p_h_act[c_m]
                self.h_critic_init[c_k, c_m] = self.p_h_cri[c_m]

            self.write_ptr[m_idx] += 1

        clear_mask = active & (rdy | done)
        self.has_pending[clear_mask] = False
        self.accum_rew[clear_mask] = 0.0
        self.gamma_pow[clear_mask] = 1.0
        self.p_duration[clear_mask] = 0

    @torch.no_grad()
    def stage_new_decisions(
        self,
        ready_mask: torch.Tensor,
        obs_grid: torch.Tensor,
        obs_nbr: torch.Tensor,
        obs_prop: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        logp: torch.Tensor,
        values: torch.Tensor,
        h_actor_pre: torch.Tensor,
        h_critic_pre: torch.Tensor,
        comm_actions: torch.Tensor | None = None,
        current_tick: int = 0,
    ):
        """Stores newly sampled decisions for ready agents whose streams still need samples."""
        rdy = ready_mask.reshape(self.M).to(self.device, dtype=torch.bool) & (self.write_ptr < self.T)
        if not rdy.any():
            return
        self.p_grid[rdy] = obs_grid[rdy].float()
        self.p_nbr[rdy] = obs_nbr[rdy].float()
        self.p_prop[rdy] = obs_prop[rdy].float()
        self.p_mask[rdy] = action_mask[rdy]
        self.p_act[rdy] = actions[rdy]
        self.p_comm[rdy] = comm_actions[rdy] if comm_actions is not None else 1
        self.p_logp[rdy] = logp[rdy]
        self.p_val[rdy] = values[rdy]
        self.p_h_act[rdy] = h_actor_pre[rdy]
        self.p_h_cri[rdy] = h_critic_pre[rdy]
        self.p_start_tick[rdy] = int(current_tick)
        self.p_duration[rdy] = 0
        self.p_policy_ver[rdy] = self.policy_version
        self.has_pending[rdy] = True
        self.accum_rew[rdy] = 0.0
        self.gamma_pow[rdy] = 1.0

    @torch.no_grad()
    def compute_semimdp_gae(
        self,
        bootstrap_values: torch.Tensor | None = None,  # Kept for API check; NOT used to overwrite per-stream endpoints!
        gae_lambda: float = 0.95,
    ):
        """
        Exact variable-discount Semi-MDP GAE using EACH transition's own recorded
        successor value `next_values[k, m]`, `bootstrap_mask[k, m]`, and `trace_reset` (`dones[k, m]`).
        """
        gae = torch.zeros(self.M, dtype=torch.float32, device=self.device)
        for k in reversed(range(self.T)):
            valid_k = self.valid_mask[k].float()
            boot_k = self.bootstrap_mask[k]
            not_reset_k = (~self.dones[k]).float()
            disc_k = self.discounts[k]
            delta = self.rewards[k] + disc_k * boot_k * self.next_values[k] - self.values[k]
            if self.gae_mode == "per_tick":
                lam_k = torch.pow(
                    torch.full_like(disc_k, float(gae_lambda)),
                    self.durations[k].float(),
                )
            else:
                lam_k = float(gae_lambda)
            gae = torch.where(
                self.valid_mask[k],
                delta + disc_k * lam_k * not_reset_k * gae,
                torch.zeros_like(gae),
            )
            self.advantages[k] = gae * valid_k

        self.returns.copy_(self.advantages + self.values)
        # Normalize advantages over valid transitions ONLY (T23.6)
        v_adv = self.advantages[self.valid_mask]
        if v_adv.numel() > 1:
            mean = v_adv.mean()
            std = v_adv.std().clamp_min(1e-8)
            self.advantages = torch.where(
                self.valid_mask,
                (self.advantages - mean) / std,
                torch.zeros_like(self.advantages),
            )

    def _to_chunks(self, x: torch.Tensor) -> torch.Tensor:
        total_chunks = self.num_chunks * self.M
        feat = x.shape[2:]
        return (
            x.view(self.num_chunks, self.L, self.M, *feat)
            .permute(1, 0, 2, *range(3, 3 + len(feat)))
            .reshape(self.L, total_chunks, *feat)
        )

    def iter_bptt_minibatches(self, num_minibatches: int = 4):
        total_chunks = self.num_chunks * self.M
        assert total_chunks % num_minibatches == 0, (
            f"total_chunks={total_chunks} must be divisible by num_minibatches={num_minibatches}"
        )
        mb_size = total_chunks // num_minibatches
        perm = torch.randperm(total_chunks, device=self.device)

        c_grid = self._to_chunks(self.obs_grid)
        c_nbr = self._to_chunks(self.obs_nbr)
        c_prop = self._to_chunks(self.obs_prop)
        c_mask = self._to_chunks(self.action_mask)
        c_act = self._to_chunks(self.actions)
        c_comm = self._to_chunks(self.comm_actions)
        c_logp = self._to_chunks(self.logp)
        c_adv = self._to_chunks(self.advantages)
        c_ret = self._to_chunks(self.returns)
        c_val = self._to_chunks(self.values)
        c_done = self._to_chunks(self.dones)
        c_valid = self._to_chunks(self.valid_mask)
        c_h_act = self.h_actor_init.reshape(total_chunks, -1)
        c_h_cri = self.h_critic_init.reshape(total_chunks, -1)

        for start in range(0, total_chunks, mb_size):
            idx = perm[start : start + mb_size]
            yield {
                "obs_grid": c_grid[:, idx],
                "obs_nbr": c_nbr[:, idx],
                "obs_prop": c_prop[:, idx],
                "action_mask": c_mask[:, idx],
                "actions": c_act[:, idx],
                "comm_actions": c_comm[:, idx],
                "old_logp": c_logp[:, idx],
                "advantages": c_adv[:, idx],
                "returns": c_ret[:, idx],
                "old_values": c_val[:, idx],
                "dones": c_done[:, idx],
                "valid_mask": c_valid[:, idx],
                "h_actor_init": c_h_act[idx],
                "h_critic_init": c_h_cri[idx],
            }


class PrivilegedSemiMDPRolloutBuffer(SemiMDPRolloutBuffer):
    """Extends SemiMDPRolloutBuffer with training-only privileged critic tensors (float32)."""

    def __init__(self, *args, priv_channels: int = 9, global_ctx_dim: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        win = self.obs_grid.shape[-1]
        k_nbr, nbr_dim = self.obs_nbr.shape[2], self.obs_nbr.shape[3]

        self.p_priv_grid = torch.zeros((self.M, priv_channels, win, win), dtype=torch.float32, device=self.device)
        self.p_priv_nbr = torch.zeros((self.M, k_nbr, nbr_dim), dtype=torch.float32, device=self.device)
        self.p_global_ctx = torch.zeros((self.M, global_ctx_dim), dtype=torch.float32, device=self.device)

        self.priv_grid = torch.zeros((self.T, self.M, priv_channels, win, win), dtype=torch.float32, device=self.device)
        self.priv_nbr = torch.zeros((self.T, self.M, k_nbr, nbr_dim), dtype=torch.float32, device=self.device)
        self.global_ctx = torch.zeros((self.T, self.M, global_ctx_dim), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def stage_privileged(
        self,
        ready_mask: torch.Tensor,
        priv_grid: torch.Tensor,
        priv_nbr: torch.Tensor,
        global_ctx: torch.Tensor,
    ):
        rdy = ready_mask.reshape(self.M).to(self.device, dtype=torch.bool) & (self.write_ptr < self.T)
        if not rdy.any():
            return
        self.p_priv_grid[rdy] = priv_grid[rdy].float()
        self.p_priv_nbr[rdy] = priv_nbr[rdy].float()
        self.p_global_ctx[rdy] = global_ctx[rdy].float()

    @torch.no_grad()
    def record_tick_and_flush(
        self,
        tick_rewards: torch.Tensor,
        ready_mask: torch.Tensor,
        env_dones: torch.Tensor,
        successor_values: torch.Tensor,
        env_truncated: torch.Tensor | None = None,
        current_tick: int = 0,
    ):
        rdy = ready_mask.reshape(self.M).to(self.device, dtype=torch.bool, non_blocking=True)
        done = (
            env_dones.unsqueeze(1)
            .expand(self.B, self.N)
            .reshape(self.M)
            .to(self.device, dtype=torch.bool, non_blocking=True)
        )
        flush_mask = self.has_pending & (rdy | done) & (self.write_ptr < self.T)
        if flush_mask.any():
            m_idx = flush_mask.nonzero(as_tuple=False).squeeze(-1)
            t_idx = self.write_ptr[m_idx]
            self.priv_grid[t_idx, m_idx] = self.p_priv_grid[m_idx]
            self.priv_nbr[t_idx, m_idx] = self.p_priv_nbr[m_idx]
            self.global_ctx[t_idx, m_idx] = self.p_global_ctx[m_idx]
        super().record_tick_and_flush(
            tick_rewards, ready_mask, env_dones, successor_values,
            env_truncated=env_truncated, current_tick=current_tick,
        )

    def iter_bptt_minibatches(self, num_minibatches: int = 4):
        total_chunks = self.num_chunks * self.M
        assert total_chunks % num_minibatches == 0
        mb_size = total_chunks // num_minibatches
        perm = torch.randperm(total_chunks, device=self.device)

        c_grid = self._to_chunks(self.obs_grid)
        c_nbr = self._to_chunks(self.obs_nbr)
        c_prop = self._to_chunks(self.obs_prop)
        c_pgrid = self._to_chunks(self.priv_grid)
        c_pnbr = self._to_chunks(self.priv_nbr)
        c_gctx = self._to_chunks(self.global_ctx)
        c_mask = self._to_chunks(self.action_mask)
        c_act = self._to_chunks(self.actions)
        c_comm = self._to_chunks(self.comm_actions)
        c_logp = self._to_chunks(self.logp)
        c_adv = self._to_chunks(self.advantages)
        c_ret = self._to_chunks(self.returns)
        c_val = self._to_chunks(self.values)
        c_done = self._to_chunks(self.dones)
        c_valid = self._to_chunks(self.valid_mask)
        c_h_act = self.h_actor_init.reshape(total_chunks, -1)
        c_h_cri = self.h_critic_init.reshape(total_chunks, -1)

        for start in range(0, total_chunks, mb_size):
            idx = perm[start : start + mb_size]
            yield {
                "obs_grid": c_grid[:, idx],
                "obs_nbr": c_nbr[:, idx],
                "obs_prop": c_prop[:, idx],
                "priv_grid": c_pgrid[:, idx],
                "priv_nbr": c_pnbr[:, idx],
                "global_ctx": c_gctx[:, idx],
                "action_mask": c_mask[:, idx],
                "actions": c_act[:, idx],
                "comm_actions": c_comm[:, idx],
                "old_logp": c_logp[:, idx],
                "advantages": c_adv[:, idx],
                "returns": c_ret[:, idx],
                "old_values": c_val[:, idx],
                "dones": c_done[:, idx],
                "valid_mask": c_valid[:, idx],
                "h_actor_init": c_h_act[idx],
                "h_critic_init": c_h_cri[idx],
            }
