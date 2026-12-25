# src/models.py
"""
Decentralized AoI-Attentive Actor (3-layer strided CNN + Cross-Attention +
GRU or capacity-matched MLP + Masked Movement Head + Optional Binary Comm Head)
and Asymmetric Privileged PopArt Critic (T23, T25, T33).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)):
    """Standard MAPPO orthogonal initialization for stable recurrent RL."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRUCell):
        for name, param in module.named_parameters():
            if "weight_ih" in name or "weight_hh" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(param)


class SpatialEncoder(nn.Module):
    """3-layer strided CNN (strides 1, 1, 2; 11x11 -> 6x6) over an egocentric patch -> 128-d."""

    def __init__(self, in_channels: int, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 11x11 -> 6x6
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 * 6 * 6, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).flatten(1)
        return self.proj(h)


class AoICrossAttention(nn.Module):
    """Permutation-invariant 4-head cross-attention over K variable neighbors."""

    def __init__(self, nbr_dim: int = 10, d_model: int = 64, num_heads: int = 4):
        super().__init__()
        self.nbr_proj = nn.Sequential(
            nn.Linear(nbr_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, batch_first=True
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.no_nbr_token = nn.Parameter(torch.zeros(1, d_model))
        self.nbr_proj.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))

    def forward(
        self,
        nbr: torch.Tensor,
        ego_query: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if valid_mask is None:
            valid_mask = nbr.abs().sum(dim=-1) > 1e-6
        has_any = valid_mask.any(dim=-1)

        safe_valid = valid_mask.clone()
        safe_valid[~has_any, 0] = True
        key_padding_mask = ~safe_valid

        kv = self.nbr_proj(nbr)
        q = ego_query.unsqueeze(1)
        attn_out, _ = self.mha(
            q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False
        )
        attn_out = self.out_norm(attn_out.squeeze(1) + ego_query)
        fallback = self.no_nbr_token.expand(nbr.size(0), -1)
        return torch.where(has_any.unsqueeze(-1), attn_out, fallback)


class PopArtHead(nn.Module):
    """Unbiased EMA PopArt value head preserving exact denormalized predictions."""

    def __init__(self, in_dim: int, beta: float = 1e-3, min_std: float = 1e-2):
        super().__init__()
        self.beta = beta
        self.min_std = min_std
        self.linear = nn.Linear(in_dim, 1)
        ortho_init(self.linear, gain=1.0)
        self.register_buffer("running_mean", torch.zeros(1))
        self.register_buffer("running_sq_mean", torch.zeros(1))
        self.register_buffer("debias", torch.zeros(1))
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("sigma", torch.ones(1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v_norm = self.linear(h).squeeze(-1)
        v_denorm = v_norm * self.sigma + self.mu
        return v_denorm, v_norm

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        return (targets - self.mu) / self.sigma

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor):
        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()

        b_mean = targets.mean()
        b_sq = (targets ** 2).mean()
        self.running_mean.mul_(1.0 - self.beta).add_(b_mean * self.beta)
        self.running_sq_mean.mul_(1.0 - self.beta).add_(b_sq * self.beta)
        self.debias.mul_(1.0 - self.beta).add_(self.beta)

        new_mu = self.running_mean / self.debias.clamp_min(1e-6)
        new_nu = self.running_sq_mean / self.debias.clamp_min(1e-6)
        new_sigma = torch.sqrt((new_nu - new_mu ** 2).clamp_min(self.min_std ** 2))

        self.mu.copy_(new_mu)
        self.sigma.copy_(new_sigma)

        self.linear.weight.data.mul_(old_sigma / new_sigma)
        self.linear.bias.data.mul_(old_sigma).add_(old_mu - new_mu).div_(new_sigma)


class ShieldedHybridActor(nn.Module):
    """
    Decentralized parameter-shared actor:
      Spatial CNN (128) + AoI Cross-Attention (64) + Proprio (64) + Local 5-Action Cell Features (32)
      -> GRU(256) [or capacity-matched 2-layer MLP when use_gru=False]
      -> Masked Movement Head (5) with Action-Aligned Local Residual + Optional Binary Comm Head (2).

    Recurrent hidden state updates strictly at decision events (T23).
    """

    # Center-relative coordinates for candidate actions (N, S, E, W, WAIT) in 11x11 FoV
    _ACT_R = (4, 6, 5, 5, 5)
    _ACT_C = (5, 5, 6, 4, 5)

    def __init__(
        self,
        grid_channels: int = 6,
        nbr_dim: int = 10,
        prop_dim: int = 5,
        hidden_dim: int = 256,
        num_actions: int = 5,
        use_comm_head: bool = True,
        use_gru: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_comm_head = use_comm_head
        self.use_gru = use_gru
        self.num_actions = num_actions
        self.spatial = SpatialEncoder(grid_channels, out_dim=128)
        self.prop_enc = nn.Sequential(
            nn.Linear(prop_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.local_act_enc = nn.Sequential(
            nn.Linear(grid_channels * num_actions, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.nbr_attn = AoICrossAttention(nbr_dim=nbr_dim, d_model=64, num_heads=4)
        fused_dim = 128 + 64 + 64 + 32
        if use_gru:
            self.gru = nn.GRUCell(fused_dim, hidden_dim)
            self.ff_fusion = None
            ortho_init(self.gru)
        else:
            # Capacity-conscious feed-forward control (matched param count to GRUCell)
            self.gru = None
            self.ff_fusion = nn.Sequential(
                nn.Linear(fused_dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.ff_fusion.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))

        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.ctx_to_act = nn.Linear(hidden_dim, 16)
        self.action_res_head = nn.Sequential(
            nn.Linear(grid_channels + 2 + 16, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.comm_head = nn.Linear(hidden_dim, 2)

        self.register_buffer(
            "is_wait_flag",
            torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32).view(1, 5, 1),
            persistent=False,
        )

        self.prop_enc.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))
        self.local_act_enc.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))
        self.action_res_head.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))
        ortho_init(self.ctx_to_act, gain=1.0)
        ortho_init(self.policy_head, gain=0.01)
        ortho_init(self.action_res_head[-1], gain=0.01)
        ortho_init(self.comm_head, gain=0.01)

    def _extract_action_cells(self, obs_grid: torch.Tensor) -> torch.Tensor:
        # obs_grid: [..., C, 11, 11] -> [..., 5, C]
        cells = obs_grid[..., self._ACT_R, self._ACT_C]  # [..., C, 5]
        return cells.transpose(-1, -2).contiguous()

    def _action_logits(self, h: torch.Tensor, obs_grid: torch.Tensor, obs_prop: torch.Tensor) -> torch.Tensor:
        # h: [..., H], obs_grid: [..., C, 11, 11], obs_prop: [..., 5]
        base = self.policy_head(h)
        act_cells = self._extract_action_cells(obs_grid)  # [..., 5, C]
        at_goal = obs_prop[..., 4:5].unsqueeze(-2).expand(*act_cells.shape[:-1], 1)
        wait_f = self.is_wait_flag.expand(*act_cells.shape[:-1], 1)
        ctx = self.ctx_to_act(h).unsqueeze(-2).expand(*act_cells.shape[:-1], 16)
        res_in = torch.cat([act_cells, at_goal, wait_f, ctx], dim=-1)
        res = self.action_res_head(res_in).squeeze(-1)
        return base + res

    def _fuse(self, obs_grid: torch.Tensor, obs_nbr: torch.Tensor, obs_prop: torch.Tensor) -> torch.Tensor:
        h_grid = self.spatial(obs_grid)
        h_prop = self.prop_enc(obs_prop)
        h_loc = self.local_act_enc(self._extract_action_cells(obs_grid).flatten(1))
        h_nbr = self.nbr_attn(obs_nbr, h_prop)
        return torch.cat([h_grid, h_nbr, h_prop, h_loc], dim=-1)

    def forward_step(
        self,
        obs_grid: torch.Tensor,
        obs_nbr: torch.Tensor,
        obs_prop: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self._fuse(obs_grid, obs_nbr, obs_prop)
        if self.use_gru:
            assert self.gru is not None
            h_next = self.gru(fused, h_prev)
        else:
            assert self.ff_fusion is not None
            h_next = self.ff_fusion(fused)
        return self._action_logits(h_next, obs_grid, obs_prop), self.comm_head(h_next), h_next

    def forward_chunk(
        self,
        obs_grid: torch.Tensor,  # [L, B, 6, 11, 11]
        obs_nbr: torch.Tensor,   # [L, B, K, 10]
        obs_prop: torch.Tensor,  # [L, B, 5]
        dones: torch.Tensor,     # [L, B] bool (trace_reset: True if episode ended after step t)
        h_init: torch.Tensor,    # [B, H]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L, B = obs_grid.shape[:2]
        fused = self._fuse(
            obs_grid.reshape(L * B, *obs_grid.shape[2:]),
            obs_nbr.reshape(L * B, *obs_nbr.shape[2:]),
            obs_prop.reshape(L * B, -1),
        ).view(L, B, -1)

        if not self.use_gru:
            assert self.ff_fusion is not None
            h_seq = self.ff_fusion(fused.reshape(L * B, -1)).view(L, B, self.hidden_dim)
            return self._action_logits(h_seq, obs_grid, obs_prop), self.comm_head(h_seq)

        assert self.gru is not None
        h = h_init
        out_h = []
        for t in range(L):
            h = self.gru(fused[t], h)
            out_h.append(h)
            h = h * (~dones[t]).unsqueeze(-1).float()
        h_seq = torch.stack(out_h, dim=0)
        return self._action_logits(h_seq, obs_grid, obs_prop), self.comm_head(h_seq)

    @staticmethod
    def masked_dist_stats(
        raw_logits: torch.Tensor,
        action_mask: torch.Tensor,
        comm_logits: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        comm_actions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Applies action mask to movement logits and optionally combines with the
        binary communication head. Handles empty masks defensively without NaNs.
        """
        raw_probs = F.softmax(raw_logits, dim=-1)
        p_unsafe = (raw_probs * (~action_mask).float()).sum(dim=-1)

        # Defensive guard: if any mask row is all-False, allow WAIT (index 4) only for numeric finiteness
        has_any = action_mask.any(dim=-1, keepdim=True)
        safe_mask = action_mask.clone()
        if not bool(has_any.all().item()):
            safe_mask[~has_any.squeeze(-1), 4] = True

        masked_logits = raw_logits.masked_fill(~safe_mask, -1e9)
        log_probs_all = F.log_softmax(masked_logits, dim=-1)
        probs_safe = log_probs_all.exp() * safe_mask.float()
        probs_safe = probs_safe / probs_safe.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if actions is None:
            actions = torch.multinomial(
                probs_safe.reshape(-1, probs_safe.size(-1)), 1
            ).squeeze(-1)
            actions = actions.view(probs_safe.shape[:-1])

        move_logp = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        safe_logp = torch.where(safe_mask, log_probs_all, torch.zeros_like(log_probs_all))
        move_entropy = -(probs_safe * safe_logp).sum(dim=-1)

        if comm_logits is not None:
            comm_log_probs = F.log_softmax(comm_logits, dim=-1)
            comm_probs = comm_log_probs.exp()
            if comm_actions is None:
                comm_actions = torch.multinomial(comm_probs.reshape(-1, 2), 1).squeeze(-1)
                comm_actions = comm_actions.view(comm_probs.shape[:-1])
            comm_logp = comm_log_probs.gather(-1, comm_actions.unsqueeze(-1)).squeeze(-1)
            comm_entropy = -(comm_probs * comm_log_probs).sum(dim=-1)
            joint_logp = move_logp + comm_logp
        else:
            comm_actions = torch.ones_like(actions)
            comm_entropy = torch.zeros_like(move_entropy)
            joint_logp = move_logp

        return {
            "actions": actions,
            "comm_actions": comm_actions,
            "logp": joint_logp,
            "move_logp": move_logp,
            "entropy": move_entropy,
            "comm_entropy": comm_entropy,
            "p_unsafe": p_unsafe,
        }


class PrivilegedCentralizedCritic(nn.Module):
    """
    Training-only privileged critic (separate weights from actor):
      9-channel local ground-truth patch + zero-delay local neighbors + global regime context
      -> GRU(256) -> PopArt value head.
    Note: Receives local privileged patches + global scalar summaries (not the full global graph).
    """

    def __init__(
        self,
        priv_grid_channels: int = 9,
        nbr_dim: int = 10,
        prop_dim: int = 5,
        global_ctx_dim: int = 5,
        hidden_dim: int = 256,
        popart_beta: float = 1e-3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.spatial = SpatialEncoder(priv_grid_channels, out_dim=128)
        self.ego_ctx_enc = nn.Sequential(
            nn.Linear(prop_dim + global_ctx_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.nbr_attn = AoICrossAttention(nbr_dim=nbr_dim, d_model=64, num_heads=4)
        self.gru = nn.GRUCell(128 + 64 + 64, hidden_dim)
        self.popart = PopArtHead(hidden_dim, beta=popart_beta)

        self.ego_ctx_enc.apply(lambda m: ortho_init(m, gain=math.sqrt(2.0)))
        ortho_init(self.gru)

    def forward_step(
        self,
        priv_grid: torch.Tensor,
        priv_nbr: torch.Tensor,
        obs_prop: torch.Tensor,
        global_ctx: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_grid = self.spatial(priv_grid)
        h_ego = self.ego_ctx_enc(torch.cat([obs_prop, global_ctx], dim=-1))
        h_nbr = self.nbr_attn(priv_nbr, h_ego)
        h_next = self.gru(torch.cat([h_grid, h_nbr, h_ego], dim=-1), h_prev)
        v_denorm, v_norm = self.popart(h_next)
        return v_denorm, v_norm, h_next

    def forward_chunk(
        self,
        priv_grid: torch.Tensor,
        priv_nbr: torch.Tensor,
        obs_prop: torch.Tensor,
        global_ctx: torch.Tensor,
        dones: torch.Tensor,
        h_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        L, B = priv_grid.shape[:2]
        h_grid = self.spatial(priv_grid.reshape(L * B, *priv_grid.shape[2:]))
        ego_in = torch.cat([obs_prop, global_ctx], dim=-1).reshape(L * B, -1)
        h_ego = self.ego_ctx_enc(ego_in)
        h_nbr = self.nbr_attn(priv_nbr.reshape(L * B, *priv_nbr.shape[2:]), h_ego)
        fused = torch.cat([h_grid, h_nbr, h_ego], dim=-1).view(L, B, -1)

        h = h_init
        out_h = []
        for t in range(L):
            h = self.gru(fused[t], h)
            out_h.append(h)
            h = h * (~dones[t]).unsqueeze(-1).float()
        h_seq = torch.stack(out_h, dim=0)
        return self.popart(h_seq)
