# src/mappo_trainer.py
"""
Chunked-BPTT Masked-Entropy Semi-MDP CTDE MAPPO Trainer (T23, T25).

Ensures:
  - Padding/invalid transitions (`valid_mask == False`) are excluded from all losses,
    entropy, PopArt statistics, KL, and clipping diagnostics.
  - PopArt updates once per rollout over valid returns only while preserving
    denormalized V(s) invariance.
  - Separate actor and critic optimizers with finite gradient-norm reporting.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import PrivilegedCentralizedCritic, ShieldedHybridActor


class MAPPOTrainer:
    def __init__(
        self,
        actor: ShieldedHybridActor,
        critic: PrivilegedCentralizedCritic,
        actor_lr: float = 3e-4,
        critic_lr: float = 5e-4,
        clip_eps: float = 0.2,
        ent_coef: float = 0.02,
        unsafe_aux_coef: float = 0.05,
        huber_delta: float = 10.0,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,
        num_minibatches: int = 4,
    ):
        self.actor = actor
        self.critic = critic
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.unsafe_aux_coef = unsafe_aux_coef
        self.huber_delta = huber_delta
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.num_minibatches = num_minibatches

        self.actor_opt = torch.optim.AdamW(
            actor.parameters(), lr=actor_lr, eps=1e-5, weight_decay=1e-4
        )
        self.critic_opt = torch.optim.AdamW(
            critic.parameters(), lr=critic_lr, eps=1e-5, weight_decay=1e-4
        )

    def update(self, buf) -> dict[str, float]:
        self.actor.train()
        self.critic.train()

        # 1. Update PopArt statistics once per rollout on valid returns ONLY
        if hasattr(buf, "valid_mask"):
            valid_ret = buf.returns[buf.valid_mask]
        else:
            valid_ret = buf.returns.reshape(-1)
        if valid_ret.numel() > 0:
            self.critic.popart.update_stats(valid_ret)

        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "comm_entropy": 0.0,
            "comm_rate": 0.0,
            "p_unsafe": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
            "forced_shield_frac": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "explained_var": 0.0,
        }
        num_updates = 0
        use_comm = bool(getattr(self.actor, "use_comm_head", False))
        amp_cuda = next(self.actor.parameters()).is_cuda

        for _ in range(self.ppo_epochs):
            for mb in buf.iter_bptt_minibatches(self.num_minibatches):
                valid = mb.get("valid_mask", torch.ones_like(mb["advantages"], dtype=torch.bool)).float()
                valid_sum = valid.sum().clamp_min(1.0)

                # ---- Actor Forward (Chunked BPTT, BF16 autocast on CUDA, FP32 dist/loss) ----
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_cuda):
                    raw_logits, comm_logits = self.actor.forward_chunk(
                        obs_grid=mb["obs_grid"],
                        obs_nbr=mb["obs_nbr"],
                        obs_prop=mb["obs_prop"],
                        dones=mb["dones"],
                        h_init=mb["h_actor_init"],
                    )
                raw_logits = raw_logits.float()
                comm_logits = comm_logits.float()
                dist = self.actor.masked_dist_stats(
                    raw_logits=raw_logits,
                    action_mask=mb["action_mask"],
                    comm_logits=comm_logits if use_comm else None,
                    actions=mb["actions"],
                    comm_actions=mb.get("comm_actions") if use_comm else None,
                )

                log_ratio = dist["logp"] - mb["old_logp"]
                ratio = log_ratio.exp()
                adv = mb["advantages"]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                policy_loss = -(torch.min(surr1, surr2) * valid).sum() / valid_sum

                # Movement entropy excludes forced |A_safe| <= 1 and invalid padding steps
                valid_ent = ((mb["action_mask"].sum(dim=-1) > 1).float()) * valid
                mean_move_ent = (dist["entropy"] * valid_ent).sum() / valid_ent.sum().clamp_min(1.0)
                mean_comm_ent = (
                    (dist["comm_entropy"] * valid).sum() / valid_sum
                    if use_comm
                    else torch.tensor(0.0, device=raw_logits.device)
                )
                mean_p_unsafe = (dist["p_unsafe"] * valid).sum() / valid_sum

                ent_term = mean_move_ent + (0.5 * mean_comm_ent if use_comm else 0.0)
                actor_loss = (
                    policy_loss
                    - self.ent_coef * ent_term
                    + self.unsafe_aux_coef * mean_p_unsafe
                )

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                a_gnorm = float(nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm).item())
                self.actor_opt.step()

                # ---- Privileged Critic Forward (BF16 autocast on CUDA, FP32 PopArt Huber Loss) ----
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_cuda):
                    v_denorm, v_norm = self.critic.forward_chunk(
                        priv_grid=mb["priv_grid"],
                        priv_nbr=mb["priv_nbr"],
                        obs_prop=mb["obs_prop"],
                        global_ctx=mb["global_ctx"],
                        dones=mb["dones"],
                        h_init=mb["h_critic_init"],
                    )
                v_denorm = v_denorm.float()
                v_norm = v_norm.float()
                ret_norm = self.critic.popart.normalize(mb["returns"])
                old_v_norm = self.critic.popart.normalize(mb["old_values"])

                v_clipped = old_v_norm + torch.clamp(
                    v_norm - old_v_norm, -self.clip_eps, self.clip_eps
                )
                v_loss_unclipped = F.huber_loss(v_norm, ret_norm, delta=self.huber_delta, reduction="none")
                v_loss_clipped = F.huber_loss(v_clipped, ret_norm, delta=self.huber_delta, reduction="none")
                value_loss = 0.5 * (torch.max(v_loss_unclipped, v_loss_clipped) * valid).sum() / valid_sum

                self.critic_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                c_gnorm = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item())
                self.critic_opt.step()

                with torch.no_grad():
                    approx_kl = (((ratio - 1.0) - log_ratio) * valid).sum().item() / valid_sum.item()
                    clip_frac = (((ratio - 1.0).abs() > self.clip_eps).float() * valid).sum().item() / valid_sum.item()
                    forced_frac = (((mb["action_mask"].sum(dim=-1) <= 1).float()) * valid).sum().item() / valid_sum.item()
                    comm_rate = (
                        (mb["comm_actions"].float() * valid).sum().item() / valid_sum.item()
                        if "comm_actions" in mb
                        else 1.0
                    )
                    v_mask_b = valid > 0.5
                    if v_mask_b.sum() > 1:
                        y_true = mb["returns"][v_mask_b]
                        y_pred = v_denorm[v_mask_b]
                        var_y = y_true.var()
                        ev = float(1.0 - (y_true - y_pred).var() / var_y.clamp_min(1e-8)) if var_y > 1e-8 else 0.0
                    else:
                        ev = 0.0

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += mean_move_ent.item()
                metrics["comm_entropy"] += mean_comm_ent.item()
                metrics["comm_rate"] += comm_rate
                metrics["p_unsafe"] += mean_p_unsafe.item()
                metrics["approx_kl"] += approx_kl
                metrics["clip_frac"] += clip_frac
                metrics["forced_shield_frac"] += forced_frac
                metrics["actor_grad_norm"] += a_gnorm
                metrics["critic_grad_norm"] += c_gnorm
                metrics["explained_var"] += ev
                num_updates += 1

        return {k: v / max(1, num_updates) for k, v in metrics.items()}
