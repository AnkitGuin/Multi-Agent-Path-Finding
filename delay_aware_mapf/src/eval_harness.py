# src/eval_harness.py
"""
Authoritative v2.0 Evaluation Harness (T28, T29, T30, T34, T35, T36).

Features:
  - Complete event-count and exposure-denominator recording (T28 / V20 exact reconstruction)
  - Separate Task Completion vs Collision-Free Completion, Physical Violations vs
    Arbitration Cancellations, Completed Costs vs Censored Accrued Costs
  - Valid Full-Info Feasible Reference & Duration-Aware Lower Bounds (T29 / V16)
  - Cloned-state Asynchronous 1-Step Counterfactual Diagnostic (T30 / V14)
  - Hierarchical/Cluster Bootstrap CIs & Bernoulli/Clustered Rare-Event Bounds (T34)
  - Common heatmap scales and clean publication tables/figures (T37)
  - Strict publication mode refusing missing or mismatched checkpoints (T26, T27)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import (
    ClassicalDStarPolicy,
    ClassicalPriorityCoordPolicy,
    EvalPolicy,
    RecurrentRLBaseline,
    compute_full_map_reference,
)
from movingai_loader import MapfInstance, generate_synthetic_instance, load_movingai_instance
from policy_adapter import PolicyConfig, get_git_revision, load_strict_checkpoint
from sim_backend import get_sim_module


# =============================================================================
# 1. Cloned-State Asynchronous Counterfactual Diagnostic (T30 / V14)
# =============================================================================
def counterfactual_async_conflicts_1step(
    env,
    raw_actions: torch.Tensor,  # [1, N] int64
    comm_actions: torch.Tensor, # [1, N] int64
    obs_grid: torch.Tensor,
    obs_nbr: torch.Tensor,
    obs_prop: torch.Tensor,
    mask: torch.Tensor,
    rew: torch.Tensor,
    ready: torch.Tensor,
    done: torch.Tensor,
) -> int:
    """
    Clones the COMPLETE pre-decision simulator state (including all ongoing
    multi-tick transits, remaining durations, and paired event keys), executes
    one step with raw unfiltered actions, counts primary physical conflicts
    under the exact asynchronous interval model, and restores the state.
    Never modifies the actual decentralized rollout!
    """
    saved = env.clone_env_state(0)
    og_tmp = obs_grid.clone()
    on_tmp = obs_nbr.clone()
    op_tmp = obs_prop.clone()
    m_tmp = mask.clone()
    r_tmp = rew.clone()
    rdy_tmp = ready.clone()
    dn_tmp = done.clone()
    env.step(raw_actions, og_tmp, on_tmp, op_tmp, m_tmp, r_tmp, rdy_tmp, dn_tmp, comm_actions)
    cf_conflicts = int(env.get_detailed_snapshot(0)["primary_conflicts"])
    env.restore_env_state(0, saved)
    return cf_conflicts


# =============================================================================
# 2. Single-Episode Evaluation with Full Metric Dictionary (T28)
# =============================================================================
def evaluate_single_episode(
    env,
    policy: EvalPolicy,
    instance: MapfInstance,
    tau_max: int,
    p_drop: float,
    seed: int,
    max_ticks: int = 256,
    device: str = "cuda",
    channel_mode: str = "iid",
    compute_counterfactual: bool = True,
    record_trace: bool = False,
) -> dict:
    """
    Runs one deterministic evaluation episode on a single-env VecMapfEnv(B=1)
    configured to match `policy.filter_mode`, `policy.risk_agg`, `policy.horizon_aware`,
    `policy.alpha`, and `policy.eta`.
    """
    dev = torch.device(device)
    N = len(instance.starts)

    # Synchronize environment filter configuration to the evaluated policy
    env.filter_mode = policy.filter_mode
    env.risk_agg = policy.risk_agg
    env.horizon_aware = policy.horizon_aware
    env.alpha = policy.alpha
    env.eta = policy.eta
    env.max_ticks = int(max_ticks)
    if hasattr(env, "set_channel_mode"):
        env.set_channel_mode(0, channel_mode)

    obs_grid = torch.zeros((1, N, 6, 11, 11), dtype=torch.float32)
    obs_nbr = torch.zeros((1, N, 12, 10), dtype=torch.float32)
    obs_prop = torch.zeros((1, N, 5), dtype=torch.float32)
    mask = torch.ones((1, N, 5), dtype=torch.uint8)
    rew = torch.zeros((1, N), dtype=torch.float32)
    ready = torch.ones((1, N), dtype=torch.uint8)
    done = torch.zeros((1,), dtype=torch.uint8)
    term_reason = torch.zeros((1,), dtype=torch.uint8)
    actions = torch.full((1, N), 4, dtype=torch.int64)
    raw_actions_buf = torch.full((1, N), 4, dtype=torch.int64)
    comm_actions = torch.ones((1, N), dtype=torch.int64)

    env.reset_instance(
        0, instance.grid, instance.starts, instance.goals,
        p_drop, tau_max, seed, obs_grid, obs_nbr, obs_prop, mask,
    )
    policy.reset(N, dev, seed=seed)

    total_decisions = 0
    active_decisions = 0
    wait_decisions_off_goal = 0
    filter_interventions = 0
    cf_raw_conflicts = 0
    active_agent_ticks = 0
    accrued_off_goal_ticks = 0
    stall_ticks = 0
    seen_configs: dict[tuple[tuple[int, int], ...], int] = {}
    repeated_config_count = 0
    step_latencies_ms: list[float] = []
    trace_rows: list[dict] = []

    snap0 = env.get_detailed_snapshot(0)
    prev_positions = tuple((int(snap0["pos_y"][i]), int(snap0["pos_x"][i])) for i in range(N))
    seen_configs[prev_positions] = 1
    makespan = int(max_ticks)
    task_completed = False
    safety_failed = False
    truncated = False

    for tick in range(1, max_ticks + 1):
        rdy_bool = ready[0].bool()
        t_start = time.perf_counter()
        exec_a, raw_a, interv, comm_a = policy.act(
            obs_grid[0].to(dev),
            obs_nbr[0].to(dev),
            obs_prop[0].to(dev),
            mask[0].bool().to(dev),
            rdy_bool.to(dev),
        )
        t_ms = (time.perf_counter() - t_start) * 1e3
        step_latencies_ms.append(t_ms)

        exec_cpu = exec_a.cpu()
        raw_cpu = raw_a.cpu()
        comm_cpu = comm_a.cpu()
        actions[0] = exec_cpu
        raw_actions_buf[0] = raw_cpu
        comm_actions[0] = comm_cpu

        if compute_counterfactual and hasattr(env, "clone_env_state") and bool(interv.any().item()):
            cf_raw_conflicts += counterfactual_async_conflicts_1step(
                env, raw_actions_buf, comm_actions,
                obs_grid, obs_nbr, obs_prop, mask, rew, ready, done,
            )

        rdy_n = int(rdy_bool.sum().item())
        at_goal = obs_prop[0, :, 4] > 0.5
        active_rdy = rdy_bool & (~at_goal)
        total_decisions += rdy_n
        active_decisions += int(active_rdy.sum().item())
        wait_decisions_off_goal += int(((exec_cpu == 4) & active_rdy).sum().item())
        filter_interventions += int(interv.sum().item())

        n_off_goal = int((~at_goal).sum().item())
        active_agent_ticks += n_off_goal
        accrued_off_goal_ticks += n_off_goal

        env.step(actions, obs_grid, obs_nbr, obs_prop, mask, rew, ready, done, comm_actions, term_reasons=term_reason)
        snap = env.get_detailed_snapshot(0)
        if compute_counterfactual and (not bool(interv.any().item())):
            cf_raw_conflicts += int(snap["primary_conflicts"])

        cur_positions = tuple((int(snap["pos_y"][i]), int(snap["pos_x"][i])) for i in range(N))
        if cur_positions == prev_positions and not snap["all_at_goal"]:
            stall_ticks += 1
        if cur_positions in seen_configs and not snap["all_at_goal"]:
            repeated_config_count += 1
        seen_configs[cur_positions] = seen_configs.get(cur_positions, 0) + 1
        prev_positions = cur_positions

        if record_trace:
            trace_rows.append({
                "tick": tick,
                "positions": list(cur_positions),
                "actions": exec_cpu.tolist(),
                "raw_actions": raw_cpu.tolist(),
                "primary_conflicts": int(snap["primary_conflicts"]),
                "arb_cancellations": int(snap["arbitration_cancellations"]),
                "filter_status": snap["filter_status"].tolist(),
            })

        if bool(done[0].item()):
            makespan = tick
            tr = int(term_reason[0].item())
            task_completed = (tr == 1)
            safety_failed = (tr == 2)
            truncated = (tr == 3)
            break

    final_snap = env.get_detailed_snapshot(0)
    st = final_snap["stats"]
    phys_agent_ticks = N * makespan

    if task_completed:
        final_arr = final_snap["final_arrival_tick"]
        final_soc = float(np.sum(np.maximum(0, final_arr)))
        censored_cost = np.nan
    else:
        final_soc = np.nan
        censored_cost = float(accrued_off_goal_ticks)

    prim_conf = int(st.primary_conflicts)
    cf_completed = bool(task_completed and prim_conf == 0)
    ep_had_viol = bool(prim_conf > 0)

    lat_arr = np.asarray(step_latencies_ms, dtype=np.float64) if step_latencies_ms else np.zeros(1)
    result = {
        "task_completed": float(task_completed),
        "collision_free_completed": float(cf_completed),
        "episode_had_violation": float(ep_had_viol),
        "safety_failed": float(safety_failed),
        "truncated": float(truncated),
        "makespan": float(makespan),
        "final_arrival_soc": final_soc,
        "censored_accrued_cost": censored_cost,
        "primary_conflicts": float(prim_conf),
        "primary_vertex_conflicts": float(st.primary_vertex_conflicts),
        "primary_edge_conflicts": float(st.primary_edge_conflicts),
        "arbitration_cancellations": float(st.arbitration_cancellations),
        "wall_clip_attempts": float(st.wall_clip_attempts),
        "counterfactual_raw_conflicts": float(cf_raw_conflicts) if compute_counterfactual else np.nan,
        "physical_agent_ticks": float(phys_agent_ticks),
        "active_agent_ticks": float(active_agent_ticks),
        "total_decisions": float(total_decisions),
        "active_decisions": float(active_decisions),
        "violation_rate_per_1k_agent_ticks": 1000.0 * prim_conf / max(1, phys_agent_ticks),
        "violation_rate_per_1k_active_ticks": 1000.0 * prim_conf / max(1, active_agent_ticks),
        "violation_rate_per_1k_decisions": 1000.0 * prim_conf / max(1, total_decisions),
        "arb_cancel_rate_per_1k_decisions": 1000.0 * int(st.arbitration_cancellations) / max(1, total_decisions),
        "wait_decisions_off_goal": float(wait_decisions_off_goal),
        "wait_frac_active": float(wait_decisions_off_goal) / max(1, active_decisions),
        "filter_interventions": float(filter_interventions),
        "filter_intervention_rate": float(filter_interventions) / max(1, total_decisions),
        "soft_relax_events": float(st.soft_relax_events),
        "hard_infeasible_events": float(st.hard_infeasible_events),
        "broadcasts_generated": float(st.broadcasts_generated),
        "link_attempts": float(st.link_attempts),
        "packets_delivered": float(st.packets_delivered),
        "fresh_updates_accepted": float(st.fresh_updates_accepted),
        "bytes_transmitted": float(st.bytes_transmitted),
        "bytes_per_agent_tick": float(st.bytes_transmitted) / max(1, phys_agent_ticks),
        "comm_rate": float(st.broadcasts_generated) / max(1, total_decisions + N),
        "stall_ticks": float(stall_ticks),
        "repeated_config_count": float(repeated_config_count),
        "dstar_budget_exhausted": float(st.dstar_budget_exhausted),
        "dstar_total_pops": float(st.dstar_total_pops),
        "mean_step_latency_ms": float(np.mean(lat_arr)),
        "p95_step_latency_ms": float(np.percentile(lat_arr, 95)),
        "p99_step_latency_ms": float(np.percentile(lat_arr, 99)),
        # Legacy aliases kept for backward compatibility in smoke tests
        "solved": float(task_completed),
        "post_shield_coll_rate": float(prim_conf) / max(1, total_decisions),
        "raw_policy_coll_rate": float(cf_raw_conflicts) / max(1, total_decisions) if compute_counterfactual else np.nan,
        "wait_frac": float(wait_decisions_off_goal) / max(1, total_decisions),
        "shield_intervention_rate": float(filter_interventions) / max(1, total_decisions),
    }
    if record_trace:
        result["trace"] = trace_rows
    return result


# =============================================================================
# 3. Hierarchical / Cluster Bootstrap & Rare-Event Uncertainty (T34)
# =============================================================================
def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Computes (mean, ci_low, ci_high) via cluster bootstrap resampling over
    independent cluster units (e.g., map/scenario IDs or independent training seeds).
    """
    valid = np.isfinite(values)
    vals = values[valid]
    cl = clusters[valid]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    point = float(np.mean(vals))
    uniq = np.unique(cl)
    if len(uniq) <= 1:
        return point, point, point

    # Pre-group indices by cluster
    groups = [vals[cl == u] for u in uniq]
    K = len(groups)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, K, size=K)
        tot_sum = 0.0
        tot_n = 0
        for idx in draw:
            g = groups[idx]
            tot_sum += float(np.sum(g))
            tot_n += len(g)
        boot_means[b] = tot_sum / max(1, tot_n)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return point, lo, hi


def clopper_pearson_upper_zero_events(n_independent: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper failure-probability bound when 0/n independent Bernoulli events occur."""
    if n_independent <= 0:
        return 1.0
    return float(1.0 - (alpha ** (1.0 / n_independent)))


def exposure_weighted_rate_ci(
    events: np.ndarray,
    exposure: np.ndarray,
    clusters: np.ndarray,
    scale: float = 1000.0,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Count-weighted exposure rate `scale * sum(events) / sum(exposure)` with cluster bootstrap CI."""
    tot_exp = float(np.sum(exposure))
    if tot_exp <= 0:
        return np.nan, np.nan, np.nan
    point = scale * float(np.sum(events)) / tot_exp
    uniq = np.unique(clusters)
    if len(uniq) <= 1:
        return point, point, point
    g_ev = [float(np.sum(events[clusters == u])) for u in uniq]
    g_ex = [float(np.sum(exposure[clusters == u])) for u in uniq]
    K = len(uniq)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, K, size=K)
        se = sum(g_ev[i] for i in draw)
        sx = sum(g_ex[i] for i in draw)
        boot[b] = scale * se / max(1.0, sx)
    return point, float(np.quantile(boot, alpha / 2.0)), float(np.quantile(boot, 1.0 - alpha / 2.0))


# =============================================================================
# 4. Multi-Regime Benchmark Sweep, Aggregation, Tables & Plots
# =============================================================================
def run_benchmark_sweep(
    env,
    policies: list[EvalPolicy],
    instances: list[MapfInstance],
    delays: tuple[int, ...] = (0, 1, 2, 3, 5),
    drop_rates: tuple[float, ...] = (0.0, 0.1, 0.25, 0.4, 0.5),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    max_ticks: int = 256,
    out_dir: str | Path = "benchmark_results",
    device: str = "cuda",
    channel_mode: str = "iid",
    compute_counterfactual: bool = False,
    train_seed_map: dict[str, int] | None = None,
) -> pd.DataFrame:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ref_cache = {}
    for inst in instances:
        ref_cache[inst.name] = compute_full_map_reference(
            inst.grid, inst.starts, inst.goals,
            max_ticks=max_ticks, d_min=env.d_min, d_max=env.d_max,
        )

    records = []
    for inst in instances:
        ref = ref_cache[inst.name]
        for tau in delays:
            for p_drop in drop_rates:
                for seed in seeds:
                    for policy in policies:
                        ep = evaluate_single_episode(
                            env, policy, inst, tau, p_drop, seed,
                            max_ticks=max_ticks, device=device,
                            channel_mode=channel_mode,
                            compute_counterfactual=compute_counterfactual,
                        )
                        ts = train_seed_map.get(policy.name, -1) if train_seed_map else -1
                        lb_dur = float(ref.duration_aware_lb_soc) if ref.duration_aware_lb_soc > 0 else np.nan
                        lb_exp = float(ref.expected_duration_lb_soc) if ref.expected_duration_lb_soc > 0 else np.nan
                        ref_soc = float(ref.feasible_soc) if (ref.solved and ref.feasible_soc) else np.nan
                        ep.update({
                            "baseline": policy.name,
                            "train_seed": ts,
                            "instance": inst.name,
                            "num_agents": len(inst.starts),
                            "tau_max": tau,
                            "p_drop": p_drop,
                            "channel_mode": channel_mode,
                            "env_seed": seed,
                            "ref_solved": float(ref.solved),
                            "ref_unit_feasible_soc": ref_soc,
                            "single_agent_lb_soc": float(ref.single_agent_lb_soc),
                            "duration_aware_lb_soc": lb_dur,
                            "expected_duration_lb_soc": lb_exp,
                            "soc_to_dur_lb_ratio": ep["final_arrival_soc"] / lb_dur if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(lb_dur) else np.nan,
                            "soc_to_exp_lb_ratio": ep["final_arrival_soc"] / lb_exp if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(lb_exp) else np.nan,
                            "soc_to_unit_ref_ratio": ep["final_arrival_soc"] / ref_soc if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(ref_soc) else np.nan,
                        })
                        records.append(ep)

    df = pd.DataFrame(records)
    ep_key = ["instance", "tau_max", "p_drop", "channel_mode", "env_seed"]
    mutual = df.groupby(ep_key)["task_completed"].transform("min") > 0.5
    df["mutually_solved"] = mutual.astype(float)
    df.to_csv(out_path / "raw_episodes.csv", index=False)

    summary_rows = []
    for name, g in df.groupby("baseline", sort=False):
        cl = g["instance"].to_numpy()
        cf_m, cf_lo, cf_hi = cluster_bootstrap_ci(g["collision_free_completed"].to_numpy() * 100.0, cl)
        tc_m, tc_lo, tc_hi = cluster_bootstrap_ci(g["task_completed"].to_numpy() * 100.0, cl)
        vr_m, vr_lo, vr_hi = exposure_weighted_rate_ci(
            g["primary_conflicts"].to_numpy(), g["physical_agent_ticks"].to_numpy(), cl, scale=1000.0
        )
        ac_m, ac_lo, ac_hi = exposure_weighted_rate_ci(
            g["arbitration_cancellations"].to_numpy(), g["total_decisions"].to_numpy(), cl, scale=1000.0
        )
        mut_g = g[g["mutually_solved"] > 0.5]
        sr_m, sr_lo, sr_hi = cluster_bootstrap_ci(
            mut_g["soc_to_dur_lb_ratio"].to_numpy(), mut_g["instance"].to_numpy()
        ) if len(mut_g) > 0 else (np.nan, np.nan, np.nan)
        wt_m, wt_lo, wt_hi = cluster_bootstrap_ci(g["wait_frac_active"].to_numpy() * 100.0, cl)
        summary_rows.append({
            "baseline": name,
            "n_episodes": len(g),
            "mutually_solved_coverage": float(len(mut_g)) / max(1, len(g)),
            "cf_completed_pct": cf_m, "cf_lo": cf_lo, "cf_hi": cf_hi,
            "task_completed_pct": tc_m, "tc_lo": tc_lo, "tc_hi": tc_hi,
            "viol_per_1k_ticks": vr_m, "vr_lo": vr_lo, "vr_hi": vr_hi,
            "arb_cancel_per_1k_dec": ac_m, "ac_lo": ac_lo, "ac_hi": ac_hi,
            "mut_soc_to_dur_lb": sr_m, "sr_lo": sr_lo, "sr_hi": sr_hi,
            "wait_active_pct": wt_m, "wt_lo": wt_lo, "wt_hi": wt_hi,
            "mean_latency_ms": float(g["mean_step_latency_ms"].mean()),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_path / "summary_ci95.csv", index=False)

    export_latex_table(sum_df, out_path / "results_table.tex")
    plot_degradation_heatmaps(df, out_path / "degradation_heatmaps.pdf")
    return df


def _fmt_ci(m: float, lo: float, hi: float, fmt: str = ".1f") -> str:
    if not np.isfinite(m):
        return "--"
    return f"${m:{fmt}}$ $[{lo:{fmt}}, {hi:{fmt}}]$"


def export_latex_table(sum_df: pd.DataFrame, tex_path: Path):
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Coll.-Free (\%) & Task Comp. (\%) & Viol. / 1k Ticks & Mut. SoC / LB$_{\mathrm{dur}}$ & Active Wait (\%) & Lat. (ms) \\",
        r"\midrule",
    ]
    for _, r in sum_df.iterrows():
        cells = [
            str(r["baseline"]).replace("_", r"\_"),
            _fmt_ci(r["cf_completed_pct"], r["cf_lo"], r["cf_hi"], ".1f"),
            _fmt_ci(r["task_completed_pct"], r["tc_lo"], r["tc_hi"], ".1f"),
            _fmt_ci(r["viol_per_1k_ticks"], r["vr_lo"], r["vr_hi"], ".2f"),
            _fmt_ci(r["mut_soc_to_dur_lb"], r["sr_lo"], r["sr_hi"], ".2f"),
            _fmt_ci(r["wait_active_pct"], r["wt_lo"], r["wt_hi"], ".1f"),
            f"${r['mean_latency_ms']:.2f}$",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex_path.write_text("\n".join(lines) + "\n")


def plot_degradation_heatmaps(df: pd.DataFrame, fig_path: Path):
    """2D (tau_max x p_drop) degradation surfaces with COMMON shared color scales across all panels (T37)."""
    baselines = list(df["baseline"].unique())
    if not baselines:
        return
    # Compute shared global vmax for violation rate across ALL baselines (common scale!)
    pivs_cf, pivs_vr = [], []
    global_vr_max = 1.0
    for name in baselines:
        sub = df[df["baseline"] == name]
        pcf = sub.pivot_table(index="tau_max", columns="p_drop", values="collision_free_completed", aggfunc="mean") * 100.0
        pvr = sub.pivot_table(index="tau_max", columns="p_drop", values="violation_rate_per_1k_agent_ticks", aggfunc="mean")
        pivs_cf.append(pcf)
        pivs_vr.append(pvr)
        if np.isfinite(pvr.to_numpy()).any():
            global_vr_max = max(global_vr_max, float(np.nanmax(pvr.to_numpy())))

    fig, axes = plt.subplots(2, len(baselines), figsize=(3.5 * len(baselines), 6.2), constrained_layout=True)
    if len(baselines) == 1:
        axes = np.expand_dims(axes, axis=1)

    for col_idx, (name, pcf, pvr) in enumerate(zip(baselines, pivs_cf, pivs_vr)):
        for row_idx, (piv, title, cmap, vmin, vmax) in enumerate([
            (pcf, f"{name}\nColl.-Free Comp. (%)", "viridis", 0.0, 100.0),
            (pvr, "Violations / 1k Agent-Ticks", "magma_r", 0.0, global_vr_max),
        ]):
            ax = axes[row_idx, col_idx]
            im = ax.imshow(piv.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([f"{c:.2f}" for c in piv.columns], fontsize=8)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([str(r) for r in piv.index], fontsize=8)
            ax.set_title(title, fontsize=9)
            if row_idx == 1:
                ax.set_xlabel("Packet Drop $p_{\\mathrm{drop}}$")
            if col_idx == 0:
                ax.set_ylabel("Max Delay $\\tau_{\\max}$")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
