# src/train_curriculum.py
"""
Repaired Stage 1 -> Stage 4 Automated Curriculum MAPPO Training Pipeline (G3: T21-T27).

Key fixes over baseline commit aab1290:
  - Uses UnifiedRLPolicyAdapter & PolicyConfig across collection, validation, and checkpoints (T27)
  - Records exact per-transition successor critic values at each stream's OWN endpoint (fixes R6)
  - Separates administrative truncation (bootstrap=1, trace_reset=1 using pre-reset terminal obs)
    from true task/safety termination (bootstrap=0, trace_reset=1) (T22, V12)
  - Clears pending staging slots across PPO updates to eliminate cross-policy logp mixing (T21.5)
  - Configures simulator with exact `filter_mode`, `gamma`, `horizon_aware`, `risk_agg`
  - Saves full v2 checkpoint metadata (`save_strict_checkpoint`) + run manifest JSON (T26)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import RecurrentRLBaseline
from eval_harness import evaluate_single_episode
from mappo_trainer import MAPPOTrainer
from models import PrivilegedCentralizedCritic, ShieldedHybridActor
from movingai_loader import MapfInstance, load_movingai_map, sample_submap_instance
from policy_adapter import (
    PolicyConfig,
    UnifiedRLPolicyAdapter,
    get_git_revision,
    preprocess_actor_inputs,
    save_strict_checkpoint,
)
from semimdp_buffer import PrivilegedSemiMDPRolloutBuffer
from sim_backend import get_sim_module


@dataclass(frozen=True)
class StageSpec:
    stage_id: int
    name: str
    map_h: int
    map_w: int
    num_agents: int
    num_envs: int
    obstacle_density: float
    known_frac: float
    d_min: int
    d_max: int
    tau_max: int
    p_drop_max: float
    max_ticks: int
    t_dec: int
    ent_coef: float
    clip_eps: float
    eta: float
    promote_success: float
    promote_max_coll: float
    min_iters: int
    max_iters: int
    val_regimes: tuple[tuple[int, float], ...]


CURRICULUM_STAGES: list[StageSpec] = [
    StageSpec(
        stage_id=1, name="stage1_core_hybrid",
        map_h=16, map_w=16, num_agents=8, num_envs=32,
        obstacle_density=0.15, known_frac=0.50,
        d_min=1, d_max=1, tau_max=0, p_drop_max=0.0,
        max_ticks=96, t_dec=128, ent_coef=0.020, clip_eps=0.20, eta=0.15,
        promote_success=0.85, promote_max_coll=0.005,
        min_iters=25, max_iters=120, val_regimes=((0, 0.0),),
    ),
    StageSpec(
        stage_id=2, name="stage2_unknown_async",
        map_h=24, map_w=24, num_agents=12, num_envs=32,
        obstacle_density=0.18, known_frac=0.0,
        d_min=1, d_max=3, tau_max=1, p_drop_max=0.10,
        max_ticks=160, t_dec=128, ent_coef=0.015, clip_eps=0.18, eta=0.15,
        promote_success=0.80, promote_max_coll=0.005,
        min_iters=30, max_iters=160, val_regimes=((1, 0.10),),
    ),
    StageSpec(
        stage_id=3, name="stage3_lossy_delayed",
        map_h=32, map_w=32, num_agents=16, num_envs=32,
        obstacle_density=0.20, known_frac=0.0,
        d_min=1, d_max=3, tau_max=5, p_drop_max=0.50,
        max_ticks=224, t_dec=128, ent_coef=0.010, clip_eps=0.15, eta=0.15,
        promote_success=0.75, promote_max_coll=0.005,
        min_iters=40, max_iters=220,
        val_regimes=((1, 0.10), (3, 0.25), (5, 0.45)),
    ),
    StageSpec(
        stage_id=4, name="stage4_scale_topology",
        map_h=32, map_w=32, num_agents=24, num_envs=16,
        obstacle_density=0.20, known_frac=0.0,
        d_min=1, d_max=3, tau_max=5, p_drop_max=0.50,
        max_ticks=256, t_dec=128, ent_coef=0.005, clip_eps=0.12, eta=0.15,
        promote_success=1.01, promote_max_coll=0.005,
        min_iters=50, max_iters=250,
        val_regimes=((1, 0.10), (3, 0.25), (5, 0.50)),
    ),
]


class ExperimentLogger:
    def __init__(self, run_dir: Path, config: dict):
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "run_manifest.json").write_text(json.dumps(config, indent=2))
        self._csv_writers: dict[str, tuple[object, csv.DictWriter]] = {}

    def log(self, table: str, row: dict):
        if table not in self._csv_writers:
            f = open(self.run_dir / f"{table}.csv", "a", newline="")
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if f.tell() == 0:
                writer.writeheader()
            self._csv_writers[table] = (f, writer)
        f, writer = self._csv_writers[table]
        writer.writerow(row)
        f.flush()

    def close(self):
        for f, _ in self._csv_writers.values():
            f.close()


def build_validation_bank(
    stage: StageSpec,
    map_dir: Path | None,
    num_instances: int = 8,
    val_seed_base: int = 90000,
) -> list[MapfInstance]:
    """Deterministic validation-only bank (strictly disjoint from held-out test split)."""
    map_files = sorted(map_dir.glob("*.map")) if (map_dir and map_dir.exists()) else []
    full_grids = [load_movingai_map(p) for p in map_files] if map_files else []
    instances: list[MapfInstance] = []
    for k in range(num_instances):
        seed = val_seed_base + stage.stage_id * 1000 + k
        if full_grids:
            fg = full_grids[k % len(full_grids)]
            ch = min(stage.map_h, fg.shape[0])
            cw = min(stage.map_w, fg.shape[1])
            inst = sample_submap_instance(
                fg, ch, cw, stage.num_agents, seed=seed,
                name=f"val_s{stage.stage_id}_m{k}_{map_files[k % len(map_files)].stem}",
            )
        else:
            rng = np.random.default_rng(seed)
            synth = (rng.random((stage.map_h, stage.map_w)) < stage.obstacle_density).astype(np.uint8)
            inst = sample_submap_instance(
                synth, stage.map_h, stage.map_w, stage.num_agents, seed=seed + 7,
                name=f"val_s{stage.stage_id}_synth{k}",
            )
        instances.append(inst)
    return instances


@torch.no_grad()
def run_stage_validation(
    sim_mod,
    actor: ShieldedHybridActor,
    policy_cfg: PolicyConfig,
    stage: StageSpec,
    val_instances: list[MapfInstance],
    device: torch.device,
) -> dict[str, float]:
    """Validation using the EXACT same UnifiedRLPolicyAdapter as collection and test eval (T27)."""
    eval_env = sim_mod.VecMapfEnv(
        B=1, H=stage.map_h, W=stage.map_w, N=stage.num_agents,
        p_drop=0.0, tau_max=stage.tau_max,
        d_min=stage.d_min, d_max=stage.d_max,
        alpha=policy_cfg.alpha, eta=policy_cfg.eta, seed=777,
        filter_mode=policy_cfg.filter_mode,
        risk_agg=policy_cfg.risk_agg,
        horizon_aware=policy_cfg.horizon_aware,
    )
    eval_dev = torch.device("cpu")
    actor.to(eval_dev)
    policy = RecurrentRLBaseline(
        name=policy_cfg.mode, actor=actor, cfg=policy_cfg, deterministic=True,
    )
    agg: dict[str, list[float]] = {
        "task_completed": [],
        "collision_free_completed": [],
        "violation_rate_per_1k_agent_ticks": [],
        "wait_frac_active": [],
        "makespan": [],
        "comm_rate": [],
    }
    for idx, inst in enumerate(val_instances):
        for tau, p_drop in stage.val_regimes:
            ep = evaluate_single_episode(
                eval_env, policy, inst, tau_max=tau, p_drop=p_drop,
                seed=500 + idx, max_ticks=stage.max_ticks, device="cpu",
                compute_counterfactual=False,
            )
            for k in agg:
                agg[k].append(float(ep[k]))
    actor.to(device)
    actor.train()
    return {f"val_{k}": float(np.mean(v)) for k, v in agg.items()}


def train(args: argparse.Namespace):
    sim_mod, backend = get_sim_module(backend=args.backend)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    policy_cfg = PolicyConfig.from_mode(
        mode=args.mode,
        ablate_dstar=args.ablate_dstar,
        ablate_aoi=args.ablate_aoi,
        ablate_gru=args.ablate_gru,
        use_comm_head=args.use_comm_head,
        eta=args.eta,
        alpha=args.alpha,
        risk_agg=args.risk_agg,
        horizon_aware=(not args.single_step_horizon),
    )

    tag_parts = [
        args.mode,
        f"dstar{int(not args.ablate_dstar)}",
        f"aoi{int(not args.ablate_aoi)}",
        f"gru{int(not args.ablate_gru)}",
        f"comm{int(args.use_comm_head)}",
        f"h{int(not args.single_step_horizon)}",
        f"seed{args.seed}",
    ]
    if args.run_tag:
        tag_parts.append(args.run_tag)
    run_name = "_".join(tag_parts)
    run_dir = Path(args.out_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_name": run_name,
        "git_revision": get_git_revision(),
        "backend": backend,
        "device": str(device),
        "policy_config": policy_cfg.to_dict(),
        "args": vars(args),
    }
    logger = ExperimentLogger(run_dir, config=manifest)
    print(f"[TRAIN] Run={run_name} | Backend={backend} | Device={device} | Git={manifest['git_revision']}")

    actor = ShieldedHybridActor(
        grid_channels=6, nbr_dim=10, prop_dim=5, hidden_dim=256,
        num_actions=5, use_comm_head=policy_cfg.use_comm_head, use_gru=policy_cfg.use_gru,
    ).to(device)
    critic = PrivilegedCentralizedCritic(
        priv_grid_channels=9, nbr_dim=10, prop_dim=5, global_ctx_dim=5, hidden_dim=256,
    ).to(device)

    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        actor.load_state_dict(init_ckpt["actor"], strict=False)
        if "critic" in init_ckpt:
            critic.load_state_dict(init_ckpt["critic"], strict=False)
        print(f"[TRAIN] Warm-started actor/critic weights from {args.init_from}")

    use_unsafe_penalties = (args.mode != "pure_marl")
    lambda_unsafe = args.lambda_unsafe if use_unsafe_penalties else 0.0
    unsafe_aux_coef = args.unsafe_aux_coef if use_unsafe_penalties else 0.0

    trainer = MAPPOTrainer(
        actor=actor, critic=critic,
        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
        clip_eps=CURRICULUM_STAGES[0].clip_eps,
        ent_coef=CURRICULUM_STAGES[0].ent_coef,
        unsafe_aux_coef=unsafe_aux_coef,
        ppo_epochs=args.ppo_epochs,
        num_minibatches=args.num_minibatches,
    )

    global_iter = 0
    total_env_steps = 0
    total_decisions = 0
    best_val_score = -1e9
    map_dir = Path(args.map_dir) if args.map_dir else None

    stage_iters_list = [int(x) for x in args.stage_iters.split(",")] if args.stage_iters else None

    for stage_idx in range(args.start_stage - 1, min(args.end_stage, len(CURRICULUM_STAGES))):
        stage = CURRICULUM_STAGES[stage_idx]
        B = args.num_envs_override if args.num_envs_override > 0 else stage.num_envs
        N = args.num_agents_override if args.num_agents_override > 0 else stage.num_agents
        M = B * N
        t_dec = args.t_dec_override if args.t_dec_override > 0 else stage.t_dec
        if stage_iters_list is not None and stage_idx < len(stage_iters_list):
            stage_max_iters = stage_iters_list[stage_idx]
        else:
            stage_max_iters = args.max_iters_override if args.max_iters_override > 0 else stage.max_iters
        stage_min_iters = min(stage.min_iters, stage_max_iters)

        print(
            f"\n=== Entering {stage.name} | Grid {stage.map_h}x{stage.map_w} | N={N}, B={B} | "
            f"tau<={stage.tau_max}, p_drop<={stage.p_drop_max}, d=[{stage.d_min},{stage.d_max}] ==="
        )
        trainer.clip_eps = stage.clip_eps
        trainer.ent_coef = stage.ent_coef

        env = sim_mod.VecMapfEnv(
            B=B, H=stage.map_h, W=stage.map_w, N=N,
            p_drop=stage.p_drop_max, tau_max=stage.tau_max,
            d_min=stage.d_min, d_max=stage.d_max,
            alpha=policy_cfg.alpha, eta=policy_cfg.eta,
            seed=args.seed * 100 + stage.stage_id,
            gamma=args.gamma,
            filter_mode=policy_cfg.filter_mode,
            risk_agg=policy_cfg.risk_agg,
            horizon_aware=policy_cfg.horizon_aware,
            check_invariants=False,
        )
        env.configure_stage(
            stage.obstacle_density,
            stage.known_frac,
            (stage.tau_max > 0 or stage.p_drop_max > 0.0),
            stage.max_ticks,
        )
        stage_lambda_comm = (
            args.lambda_comm if (args.use_comm_head and stage.stage_id >= args.comm_start_stage) else 0.0
        )
        env.set_lambda_comm(stage_lambda_comm)

        buf = PrivilegedSemiMDPRolloutBuffer(
            num_envs=B, num_agents=N, t_dec=t_dec, chunk_len=args.chunk_len,
            hidden_dim=256, gamma=args.gamma, device=str(device), gae_mode=args.gae_mode,
        )

        pin = (device.type == "cuda")
        obs_grid_cpu = torch.zeros((B, N, 6, 11, 11), dtype=torch.float32, pin_memory=pin)
        obs_nbr_cpu = torch.zeros((B, N, 12, 10), dtype=torch.float32, pin_memory=pin)
        obs_prop_cpu = torch.zeros((B, N, 5), dtype=torch.float32, pin_memory=pin)
        priv_grid_cpu = torch.zeros((B, N, 9, 11, 11), dtype=torch.float32, pin_memory=pin)
        priv_nbr_cpu = torch.zeros((B, N, 12, 10), dtype=torch.float32, pin_memory=pin)
        gctx_cpu = torch.zeros((B, N, 5), dtype=torch.float32, pin_memory=pin)
        term_pgrid_cpu = torch.zeros((B, N, 9, 11, 11), dtype=torch.float32, pin_memory=pin)
        term_pnbr_cpu = torch.zeros((B, N, 12, 10), dtype=torch.float32, pin_memory=pin)
        term_prop_cpu = torch.zeros((B, N, 5), dtype=torch.float32, pin_memory=pin)
        term_gctx_cpu = torch.zeros((B, N, 5), dtype=torch.float32, pin_memory=pin)
        mask_cpu = torch.ones((B, N, 5), dtype=torch.uint8, pin_memory=pin)
        rew_cpu = torch.zeros((B, N), dtype=torch.float32, pin_memory=pin)
        ready_cpu = torch.ones((B, N), dtype=torch.uint8, pin_memory=pin)
        done_cpu = torch.zeros((B,), dtype=torch.uint8, pin_memory=pin)
        term_reason_cpu = torch.zeros((B,), dtype=torch.uint8, pin_memory=pin)
        actions_cpu = torch.full((B, N), 4, dtype=torch.int64, pin_memory=pin)
        comm_cpu = torch.ones((B, N), dtype=torch.int64, pin_memory=pin)

        env.reset_all(
            obs_grid_cpu, obs_nbr_cpu, obs_prop_cpu,
            priv_grid_cpu, priv_nbr_cpu, gctx_cpu, mask_cpu,
        )

        # Shared adapter for rollout collection (same preprocessing as validation & test!)
        collector = UnifiedRLPolicyAdapter(run_name, actor, policy_cfg, deterministic=False)
        collector.reset(M, device)
        h_critic = torch.zeros((M, 256), dtype=torch.float32, device=device)

        val_instances = build_validation_bank(stage, map_dir, num_instances=args.val_instances)
        consecutive_passes = 0
        stage_best_score = -1e9
        sim_tick_global = 0

        for stage_iter in range(stage_max_iters):
            t0 = time.perf_counter()
            buf.reset_rollout(clear_pending=True, policy_version=global_iter)
            sim_ticks = 0

            if stage_idx == min(args.end_stage, len(CURRICULUM_STAGES)) - 1:
                frac = max(0.1, 1.0 - stage_iter / float(max(1, stage_max_iters)))
                for pg in trainer.actor_opt.param_groups:
                    pg["lr"] = args.actor_lr * frac
                for pg in trainer.critic_opt.param_groups:
                    pg["lr"] = args.critic_lr * frac

            actor.eval()
            critic.eval()
            while not buf.is_full:
                rdy_gpu = ready_cpu.reshape(M).to(device, dtype=torch.bool, non_blocking=True)
                grid_gpu = obs_grid_cpu.reshape(M, 6, 11, 11).to(device, non_blocking=True)
                nbr_gpu = obs_nbr_cpu.reshape(M, 12, 10).to(device, non_blocking=True)
                prop_gpu = obs_prop_cpu.reshape(M, 5).to(device, non_blocking=True)
                pgrid_gpu = priv_grid_cpu.reshape(M, 9, 11, 11).to(device, non_blocking=True)
                pnbr_gpu = priv_nbr_cpu.reshape(M, 12, 10).to(device, non_blocking=True)
                gctx_gpu = gctx_cpu.reshape(M, 5).to(device, non_blocking=True)
                env_mask_gpu = mask_cpu.reshape(M, 5).to(device, dtype=torch.bool, non_blocking=True)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    step_out = collector.step(grid_gpu, nbr_gpu, prop_gpu, env_mask_gpu, rdy_gpu)
                    h_cri_pre = h_critic.clone()
                    v_denorm, _, h_cri_new = critic.forward_step(
                        pgrid_gpu, pnbr_gpu, prop_gpu, gctx_gpu, h_critic
                    )
                    h_critic = torch.where(rdy_gpu.unsqueeze(-1), h_cri_new.float(), h_critic)
                v_denorm = v_denorm.float()

                buf.stage_new_decisions(
                    ready_mask=ready_cpu,
                    obs_grid=step_out["obs_grid_proc"],
                    obs_nbr=step_out["obs_nbr_proc"],
                    obs_prop=prop_gpu,
                    action_mask=step_out["exec_mask"],
                    actions=step_out["actions"],
                    logp=step_out["logp"],
                    values=v_denorm,
                    h_actor_pre=step_out["h_pre"],
                    h_critic_pre=h_cri_pre,
                    comm_actions=step_out["comm_actions"],
                    current_tick=sim_tick_global,
                )
                buf.stage_privileged(
                    ready_mask=ready_cpu,
                    priv_grid=pgrid_gpu,
                    priv_nbr=pnbr_gpu,
                    global_ctx=gctx_gpu,
                )
                if lambda_unsafe > 0.0:
                    need_pen = rdy_gpu & (buf.write_ptr < buf.T)
                    buf.accum_rew[need_pen] -= lambda_unsafe * step_out["p_unsafe"][need_pen]

                actions_cpu.copy_(step_out["actions"].view(B, N), non_blocking=False)
                comm_cpu.copy_(step_out["comm_actions"].view(B, N), non_blocking=False)
                total_decisions += int(rdy_gpu.sum().item())

                env.step_with_priv(
                    actions_cpu, obs_grid_cpu, obs_nbr_cpu, obs_prop_cpu,
                    priv_grid_cpu, priv_nbr_cpu, gctx_cpu,
                    mask_cpu, rew_cpu, ready_cpu, done_cpu, comm_cpu,
                    term_reasons=term_reason_cpu,
                    terminal_priv_grid=term_pgrid_cpu,
                    terminal_priv_nbr=term_pnbr_cpu,
                    terminal_obs_prop=term_prop_cpu,
                    terminal_global_ctx=term_gctx_cpu,
                )
                sim_ticks += 1
                sim_tick_global += 1

                # Compute EXACT per-transition successor critic value V(s_succ) at THIS tick (fixes R6 & V12!)
                done_b = done_cpu.to(device, dtype=torch.bool)
                trunc_b = (term_reason_cpu.to(device) == 3)  # TERM_TRUNCATED == 3
                done_agents = done_b.unsqueeze(1).expand(B, N).reshape(M)

                # For done envs, evaluate successor value on pre-reset terminal obs; for active envs, current obs
                next_pgrid = torch.where(
                    done_agents.view(M, 1, 1, 1),
                    term_pgrid_cpu.reshape(M, 9, 11, 11).to(device),
                    priv_grid_cpu.reshape(M, 9, 11, 11).to(device),
                )
                next_pnbr = torch.where(
                    done_agents.view(M, 1, 1),
                    term_pnbr_cpu.reshape(M, 12, 10).to(device),
                    priv_nbr_cpu.reshape(M, 12, 10).to(device),
                )
                next_prop = torch.where(
                    done_agents.view(M, 1),
                    term_prop_cpu.reshape(M, 5).to(device),
                    obs_prop_cpu.reshape(M, 5).to(device),
                )
                next_gctx = torch.where(
                    done_agents.view(M, 1),
                    term_gctx_cpu.reshape(M, 5).to(device),
                    gctx_cpu.reshape(M, 5).to(device),
                )

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    v_succ, _, _ = critic.forward_step(
                        next_pgrid, next_pnbr, next_prop, next_gctx, h_critic
                    )
                v_succ = v_succ.float()

                buf.record_tick_and_flush(
                    tick_rewards=rew_cpu,
                    ready_mask=ready_cpu,
                    env_dones=done_cpu,
                    successor_values=v_succ,
                    env_truncated=trunc_b,
                    current_tick=sim_tick_global,
                )

                if done_b.any():
                    assert collector.h is not None
                    collector.h[done_agents] = 0.0
                    h_critic[done_agents] = 0.0

            buf.compute_semimdp_gae(gae_lambda=args.gae_lambda)
            train_metrics = trainer.update(buf)

            elapsed = max(1e-6, time.perf_counter() - t0)
            step_delta = sim_ticks * M
            total_env_steps += step_delta
            global_iter += 1

            train_row = {
                "global_iter": global_iter,
                "stage_id": stage.stage_id,
                "stage_iter": stage_iter,
                "total_env_steps": total_env_steps,
                "total_decisions": total_decisions,
                "sps": step_delta / elapsed,
                "mean_dec_reward": float(buf.rewards[buf.valid_mask].mean().item()),
                "popart_mu": float(critic.popart.mu.item()),
                "popart_sigma": float(critic.popart.sigma.item()),
                **train_metrics,
            }
            logger.log("train", train_row)

            if stage_iter % args.log_every == 0:
                print(
                    f"[S{stage.stage_id} | it {stage_iter:03d}] "
                    f"sps={train_row['sps']:6.0f} | rew={train_row['mean_dec_reward']:+.3f} | "
                    f"ent={train_row['entropy']:.3f} | p_uns={train_row['p_unsafe']:.3f} | "
                    f"ev={train_row['explained_var']:+.2f} | kl={train_row['approx_kl']:.4f}"
                )

            if (stage_iter + 1) % args.eval_every == 0 or (stage_iter + 1) == stage_max_iters:
                val_metrics = run_stage_validation(
                    sim_mod, actor, policy_cfg, stage, val_instances, device=device,
                )
                val_row = {
                    "global_iter": global_iter,
                    "stage_id": stage.stage_id,
                    "stage_iter": stage_iter,
                    "total_env_steps": total_env_steps,
                    **val_metrics,
                }
                logger.log("val", val_row)

                # Validation model-selection criterion: collision-free completion primary, task completion tie-breaker
                val_score = (
                    val_metrics["val_collision_free_completed"]
                    + 0.2 * val_metrics["val_task_completed"]
                    - 0.05 * val_metrics["val_violation_rate_per_1k_agent_ticks"]
                )
                print(
                    f"  -> [VAL S{stage.stage_id}] cf_succ={val_metrics['val_collision_free_completed']*100:.1f}% | "
                    f"task={val_metrics['val_task_completed']*100:.1f}% | "
                    f"viol/1k={val_metrics['val_violation_rate_per_1k_agent_ticks']:.2f} | "
                    f"wait={val_metrics['val_wait_frac_active']*100:.1f}%"
                )

                extra_meta = {
                    "critic": critic.state_dict(),
                    "stage_id": stage.stage_id,
                    "stage_iter": stage_iter + 1,
                    "global_iter": global_iter,
                    "total_env_steps": total_env_steps,
                    "val_metrics": val_metrics,
                    "val_score": val_score,
                    "seed": args.seed,
                }
                if val_score > stage_best_score:
                    stage_best_score = val_score
                    best_val_score = max(best_val_score, val_score)
                    save_strict_checkpoint(ckpt_dir / f"stage{stage.stage_id}_best.pt", actor, policy_cfg, extra_meta)
                    save_strict_checkpoint(ckpt_dir / "best.pt", actor, policy_cfg, extra_meta)
                save_strict_checkpoint(ckpt_dir / "latest.pt", actor, policy_cfg, extra_meta)

                succ_ok = val_metrics["val_task_completed"] >= stage.promote_success
                coll_ok = (
                    True
                    if args.mode == "pure_marl"
                    else (val_metrics["val_violation_rate_per_1k_agent_ticks"] <= stage.promote_max_coll * 1e3)
                )
                if (stage_iter + 1) >= stage_min_iters and succ_ok and coll_ok:
                    consecutive_passes += 1
                    if consecutive_passes >= args.consecutive_passes and stage_idx < min(args.end_stage, len(CURRICULUM_STAGES)) - 1:
                        print(f"*** Promoting from {stage.name} -> next stage ***")
                        break
                else:
                    consecutive_passes = 0

        save_strict_checkpoint(
            ckpt_dir / f"stage{stage.stage_id}_final.pt",
            actor, policy_cfg,
            {"stage_id": stage.stage_id, "global_iter": global_iter, "total_env_steps": total_env_steps, "seed": args.seed},
        )

    logger.close()
    print(f"\nTraining complete: {run_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v2.0 Curriculum MAPPO Training Pipeline")
    p.add_argument("--mode", choices=["pure_marl", "blind_shield", "aware_shield", "hard_frs", "kinematic_shield", "uniform_shield"], default="aware_shield")
    p.add_argument("--ablate-dstar", action="store_true")
    p.add_argument("--ablate-aoi", action="store_true")
    p.add_argument("--ablate-gru", action="store_true")
    p.add_argument("--single-step-horizon", action="store_true")
    p.add_argument("--risk-agg", choices=["noisy_or", "union"], default="noisy_or")
    p.add_argument("--use-comm-head", action="store_true")
    p.add_argument("--lambda-comm", type=float, default=0.0)
    p.add_argument("--comm-start-stage", type=int, default=4)
    p.add_argument("--eta", type=float, default=0.15)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-tag", type=str, default="")
    p.add_argument("--backend", choices=["auto", "python", "cpp"], default="auto")
    p.add_argument("--map-dir", type=str, default="maps/train_val")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--start-stage", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--end-stage", type=int, default=4, choices=[1, 2, 3, 4])
    p.add_argument("--cpu", action="store_true")

    p.add_argument("--actor-lr", type=float, default=5e-4)
    p.add_argument("--critic-lr", type=float, default=8e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--gae-mode", choices=["per_decision", "per_tick"], default="per_decision")
    p.add_argument("--lambda-unsafe", type=float, default=0.20)
    p.add_argument("--unsafe-aux-coef", type=float, default=0.05)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)

    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--val-instances", type=int, default=8)
    p.add_argument("--consecutive-passes", type=int, default=2)
    p.add_argument("--num-envs-override", type=int, default=0)
    p.add_argument("--num-agents-override", type=int, default=0)
    p.add_argument("--t-dec-override", type=int, default=0)
    p.add_argument("--max-iters-override", type=int, default=0)
    p.add_argument("--stage-iters", type=str, default="")
    p.add_argument("--init-from", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
