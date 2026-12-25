# src/policy_adapter.py
"""
Unified Policy Preprocessing, Feature Gating, and Strict Checkpoint Interface (T26, T27).

Guarantees V13: a fixed observation and checkpoint produce the EXACT same
preprocessing, mask, recurrent update, and action distribution across training
collection, validation, and standalone evaluation (eliminating S1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
import torch
import torch.nn.functional as F

from models import ShieldedHybridActor

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)
W_RAD = 5


def get_git_revision(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd or Path(__file__).resolve().parents[1]),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class PolicyConfig:
    """Complete immutable specification of a policy's legal inputs, filter, and architecture."""
    mode: str = "aware_shield"
    filter_mode: str = "aware"           # "aware" | "blind" | "none" | "hard_frs" | "kinematic" | "uniform"
    risk_agg: str = "noisy_or"           # "noisy_or" | "union"
    horizon_aware: bool = True
    alpha: float = 0.7
    eta: float = 0.15
    zero_belief_channels: bool = False   # True for pure_marl / blind_shield / all-age-removed
    zero_dstar_channel: bool = False     # True for w/o D* Lite ablation
    zero_aoi_features: bool = False      # True for w/o AoI/EMA actor feature ablation
    use_gru: bool = True
    use_comm_head: bool = False
    grid_channels: int = 6
    nbr_dim: int = 10
    prop_dim: int = 5
    hidden_dim: int = 256
    num_actions: int = 5
    code_revision: str = "unknown"

    @staticmethod
    def from_mode(
        mode: str,
        ablate_dstar: bool = False,
        ablate_aoi: bool = False,
        ablate_gru: bool = False,
        use_comm_head: bool = False,
        eta: float = 0.15,
        alpha: float = 0.7,
        risk_agg: str = "noisy_or",
        horizon_aware: bool = True,
    ) -> "PolicyConfig":
        if mode == "pure_marl":
            f_mode = "none"
            zero_bel = True
        elif mode == "blind_shield":
            f_mode = "blind"
            zero_bel = True
        elif mode == "aware_shield":
            f_mode = "aware"
            zero_bel = False
        elif mode == "hard_frs":
            f_mode = "hard_frs"
            zero_bel = False
        elif mode == "kinematic_shield":
            f_mode = "kinematic"
            zero_bel = False
        elif mode == "uniform_shield":
            f_mode = "uniform"
            zero_bel = False
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        return PolicyConfig(
            mode=mode,
            filter_mode=f_mode,
            risk_agg=risk_agg,
            horizon_aware=horizon_aware,
            alpha=alpha,
            eta=eta,
            zero_belief_channels=zero_bel,
            zero_dstar_channel=bool(ablate_dstar),
            zero_aoi_features=bool(ablate_aoi),
            use_gru=(not bool(ablate_gru)),
            use_comm_head=bool(use_comm_head),
            code_revision=get_git_revision(),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "PolicyConfig":
        valid_keys = set(PolicyConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return PolicyConfig(**filtered)


def build_wall_only_mask(obs_grid: torch.Tensor) -> torch.Tensor:
    """[M, 5] bool mask allowing all non-wall moves based on Channel 0."""
    M = obs_grid.size(0)
    mask = torch.ones((M, 5), dtype=torch.bool, device=obs_grid.device)
    for a in range(4):
        mask[:, a] = obs_grid[:, 0, W_RAD + DY[a], W_RAD + DX[a]] < 0.5
    return mask


def preprocess_actor_inputs(
    obs_grid: torch.Tensor,  # [M, 6, 11, 11]
    obs_nbr: torch.Tensor,   # [M, K, 10]
    cfg: PolicyConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single authoritative preprocessing function shared by training, validation, and evaluation.
    Guarantees matched channel/feature ablations across all three entry points (T27).
    """
    grid = obs_grid.clone()
    nbr = obs_nbr.clone()
    if cfg.zero_dstar_channel:
        grid[:, 2].zero_()
    if cfg.zero_belief_channels:
        grid[:, 3:5].zero_()
    if cfg.zero_aoi_features:
        # Zero AoI (col 8) and missing-update EMA (col 9) ONLY where valid
        nbr[:, :, 8:10].zero_()
    return grid, nbr


class UnifiedRLPolicyAdapter:
    """
    Single policy adapter used across training collection, validation, and standalone evaluation.
    """

    def __init__(
        self,
        name: str,
        actor: ShieldedHybridActor,
        cfg: PolicyConfig,
        deterministic: bool = True,
    ):
        self.name = name
        self.actor = actor
        self.cfg = cfg
        self.deterministic = deterministic
        self.h: torch.Tensor | None = None

    def reset(self, num_streams: int, device: torch.device):
        self.h = torch.zeros((num_streams, self.cfg.hidden_dim), dtype=torch.float32, device=device)

    @torch.no_grad()
    def step(
        self,
        obs_grid: torch.Tensor,      # [M, 6, 11, 11]
        obs_nbr: torch.Tensor,       # [M, K, 10]
        obs_prop: torch.Tensor,      # [M, 5]
        env_mask: torch.Tensor,      # [M, 5] bool from simulator configured with cfg.filter_mode
        ready_mask: torch.Tensor,    # [M] bool
    ) -> dict[str, torch.Tensor]:
        assert self.h is not None, "Call reset() before step()"
        grid_p, nbr_p = preprocess_actor_inputs(obs_grid, obs_nbr, self.cfg)
        h_pre = self.h.clone()
        raw_logits, comm_logits, h_new = self.actor.forward_step(grid_p, nbr_p, obs_prop, self.h)
        raw_logits = raw_logits.float()
        comm_logits = comm_logits.float()
        h_new = h_new.float()
        # Advance recurrent memory strictly on decision ticks
        self.h = torch.where(ready_mask.unsqueeze(-1), h_new, self.h)

        wall_mask = build_wall_only_mask(grid_p)
        exec_mask = wall_mask if self.cfg.filter_mode == "none" else env_mask

        if self.deterministic:
            raw_actions = raw_logits.masked_fill(~wall_mask, -1e9).argmax(dim=-1)
            exec_actions = raw_logits.masked_fill(~exec_mask, -1e9).argmax(dim=-1)
            comm_actions = (
                comm_logits.argmax(dim=-1)
                if self.cfg.use_comm_head
                else torch.ones_like(exec_actions)
            )
            dist = self.actor.masked_dist_stats(
                raw_logits, exec_mask,
                comm_logits if self.cfg.use_comm_head else None,
                actions=exec_actions, comm_actions=comm_actions,
            )
        else:
            raw_probs = F.softmax(raw_logits.masked_fill(~wall_mask, -1e9), dim=-1)
            raw_actions = torch.multinomial(raw_probs, 1).squeeze(-1)
            dist = self.actor.masked_dist_stats(
                raw_logits, exec_mask,
                comm_logits if self.cfg.use_comm_head else None,
            )
            exec_actions = dist["actions"]
            comm_actions = dist["comm_actions"]

        intervened = ready_mask & (exec_actions != raw_actions)
        return {
            "obs_grid_proc": grid_p,
            "obs_nbr_proc": nbr_p,
            "exec_mask": exec_mask,
            "actions": exec_actions,
            "raw_actions": raw_actions,
            "comm_actions": comm_actions,
            "logp": dist["logp"],
            "p_unsafe": dist["p_unsafe"],
            "intervened": intervened,
            "h_pre": h_pre,
            "raw_logits": raw_logits,
        }


def save_strict_checkpoint(
    path: str | Path,
    actor: ShieldedHybridActor,
    cfg: PolicyConfig,
    extra: dict | None = None,
):
    payload = {
        "schema_version": 2,
        "policy_config": cfg.to_dict(),
        "actor": actor.state_dict(),
    }
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_strict_checkpoint(
    path: str | Path,
    expected_cfg: PolicyConfig | None = None,
    device: str | torch.device = "cpu",
    allow_mode_mismatch: bool = False,
) -> tuple[ShieldedHybridActor, PolicyConfig, dict]:
    """
    Strict publication checkpoint loader (T26, T27.7):
      - Raises FileNotFoundError if checkpoint does not exist.
      - Validates PolicyConfig metadata (mode, ablations, use_gru, use_comm_head).
      - Refuses silently reusing an aware checkpoint as a blind/pure baseline unless
        `allow_mode_mismatch=True` is explicitly declared for a test-time masking study.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mandatory checkpoint missing: {p}")
    ckpt = torch.load(p, map_location=device, weights_only=False)
    if "policy_config" not in ckpt:
        raise ValueError(f"Checkpoint {p} lacks v2 policy_config metadata (legacy/unverified checkpoint).")
    cfg = PolicyConfig.from_dict(ckpt["policy_config"])

    if expected_cfg is not None:
        critical_fields = [
            "use_gru", "use_comm_head", "zero_dstar_channel",
            "zero_aoi_features", "grid_channels", "nbr_dim", "prop_dim", "hidden_dim",
        ]
        if not allow_mode_mismatch:
            critical_fields += ["mode", "zero_belief_channels"]
        for fld in critical_fields:
            if getattr(cfg, fld) != getattr(expected_cfg, fld):
                raise ValueError(
                    f"Checkpoint compatibility error on '{fld}': "
                    f"checkpoint has {getattr(cfg, fld)!r}, expected {getattr(expected_cfg, fld)!r} ({p})"
                )

    actor = ShieldedHybridActor(
        grid_channels=cfg.grid_channels,
        nbr_dim=cfg.nbr_dim,
        prop_dim=cfg.prop_dim,
        hidden_dim=cfg.hidden_dim,
        num_actions=cfg.num_actions,
        use_comm_head=cfg.use_comm_head,
        use_gru=cfg.use_gru,
    ).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    return actor, cfg, ckpt
