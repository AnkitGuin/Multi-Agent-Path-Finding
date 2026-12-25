#!/usr/bin/env python3
"""
Frozen Confirmatory Experiment, Training, Benchmark & Figure Pipeline (T35, T37, T40).

Strictly enforces:
  - Explicit C++20/OpenMP backend (`backend="cpp"`, never silent Python fallback)
  - Strictly disjoint splits:
      * Training/Validation: procedural + `maps/train_val/`
      * Held-Out Test: `maps/test/` (random-32-32-20, warehouse-10-20-10-2-1, maze-32-32-4)
      * Zero-Shot Scaling: `maps/test_scale/` (random-64-64-20, N in {32, 64})
  - Strict checkpoint loading (`load_strict_checkpoint`) refusing missing/mismatched models
  - Two-level hierarchical bootstrap CIs (resampling both train_seed and instance units)
  - Complete raw CSV preservation + replayable failure-case JSON traces
  - Publication figures & LaTeX tables reconstructed purely from saved raw CSVs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import (
    AdaptedWhenToSwitchPolicy,
    ClassicalDStarPolicy,
    ClassicalPriorityCoordPolicy,
    compute_full_map_reference,
    RecurrentRLBaseline,
)
from eval_harness import (
    clopper_pearson_upper_zero_events,
    cluster_bootstrap_ci,
    evaluate_single_episode,
    exposure_weighted_rate_ci,
)
from movingai_loader import MapfInstance, load_movingai_instance
from policy_adapter import PolicyConfig, get_git_revision, load_strict_checkpoint
from sim_backend import get_sim_module


# =============================================================================
# 1. Two-Level Hierarchical Bootstrap (Train Seeds x Held-Out Instances, T34)
# =============================================================================
def hierarchical_bootstrap_ci(
    df_method: pd.DataFrame,
    metric_col: str,
    scale: float = 1.0,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Resamples independent training seeds (if >1 seed) AND independent held-out
    scenario instances simultaneously, avoiding pseudoreplication across correlated
    episodes or single-seed repeats.
    """
    sub = df_method[np.isfinite(df_method[metric_col].to_numpy())]
    if len(sub) == 0:
        return np.nan, np.nan, np.nan
    point = float(sub[metric_col].mean() * scale)
    seeds = np.sort(sub["train_seed"].unique())
    insts = np.sort(sub["instance"].unique())
    if len(insts) <= 1 and len(seeds) <= 1:
        return point, point, point

    # Build (S, I) cell-mean matrix
    S, I = len(seeds), len(insts)
    mat = np.full((S, I), np.nan, dtype=np.float64)
    for si, s in enumerate(seeds):
        ds = sub[sub["train_seed"] == s]
        for ii, inst in enumerate(insts):
            di = ds[ds["instance"] == inst]
            if len(di) > 0:
                mat[si, ii] = float(di[metric_col].mean() * scale)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S) if S > 1 else np.zeros(1, dtype=int)
        i_idx = rng.integers(0, I, size=I) if I > 1 else np.zeros(1, dtype=int)
        sample = mat[np.ix_(s_idx, i_idx)]
        boots[b] = float(np.nanmean(sample))
    return point, float(np.nanquantile(boots, alpha / 2.0)), float(np.nanquantile(boots, 1.0 - alpha / 2.0))


def hierarchical_exposure_rate_ci(
    df_method: pd.DataFrame,
    event_col: str,
    denom_col: str,
    scale: float = 1000.0,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    tot_d = float(df_method[denom_col].sum())
    if tot_d <= 0:
        return np.nan, np.nan, np.nan
    point = scale * float(df_method[event_col].sum()) / tot_d
    seeds = np.sort(df_method["train_seed"].unique())
    insts = np.sort(df_method["instance"].unique())
    S, I = len(seeds), len(insts)
    ev_m = np.zeros((S, I), dtype=np.float64)
    dn_m = np.zeros((S, I), dtype=np.float64)
    for si, s in enumerate(seeds):
        ds = df_method[df_method["train_seed"] == s]
        for ii, inst in enumerate(insts):
            di = ds[ds["instance"] == inst]
            ev_m[si, ii] = float(di[event_col].sum())
            dn_m[si, ii] = float(di[denom_col].sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S) if S > 1 else np.zeros(1, dtype=int)
        i_idx = rng.integers(0, I, size=I) if I > 1 else np.zeros(1, dtype=int)
        se = float(ev_m[np.ix_(s_idx, i_idx)].sum())
        sd = float(dn_m[np.ix_(s_idx, i_idx)].sum())
        boots[b] = scale * se / max(1.0, sd)
    return point, float(np.quantile(boots, alpha / 2.0)), float(np.quantile(boots, 1.0 - alpha / 2.0))


# =============================================================================
# 2. Held-Out Benchmark Loaders (Strictly Disjoint from maps/train_val/)
# =============================================================================
def load_heldout_test_instances(num_agents: int = 16, n_scens: int = 5) -> list[MapfInstance]:
    test_dir = ROOT / "maps" / "test"
    instances = []
    for map_stem, fam in [
        ("random-32-32-20", "random"),
        ("warehouse-10-20-10-2-1", "warehouse"),
        ("maze-32-32-4", "maze"),
    ]:
        mp = test_dir / f"{map_stem}.map"
        scens = sorted(test_dir.glob(f"{map_stem}-random-*.scen"))[:n_scens]
        for sp in scens:
            instances.append(load_movingai_instance(mp, sp, num_agents=num_agents, offset=0, family=fam))
    return instances


def load_scaling_instances(n_scens: int = 4) -> dict[int, list[MapfInstance]]:
    test_dir = ROOT / "maps" / "test"
    scale_dir = ROOT / "maps" / "test_scale"
    by_n: dict[int, list[MapfInstance]] = {}
    for n_ag in (8, 16, 32):
        by_n[n_ag] = []
        for map_stem, fam in [("random-32-32-20", "random"), ("warehouse-10-20-10-2-1", "warehouse")]:
            mp = test_dir / f"{map_stem}.map"
            for sp in sorted(test_dir.glob(f"{map_stem}-random-*.scen"))[:n_scens]:
                by_n[n_ag].append(load_movingai_instance(mp, sp, num_agents=n_ag, offset=0, family=fam))
    # N=64 zero-shot scaling on 64x64 random map
    mp64 = scale_dir / "random-64-64-20.map"
    by_n[64] = [
        load_movingai_instance(mp64, sp, num_agents=64, offset=0, family="random64")
        for sp in sorted(scale_dir.glob("random-64-64-20-random-*.scen"))[:n_scens]
    ]
    return by_n


# =============================================================================
# 3. Main Evaluation, Ablations, Stress, Scaling, Comm Frontier & Failure Gallery
# =============================================================================
def _load_seed_policies(
    runs_dir: Path,
    prefix: str,
    expected_cfg: PolicyConfig,
    seeds: list[int],
    label: str,
    device: str,
    wrap_wts: bool = False,
) -> list[tuple[str, int, object]]:
    loaded = []
    for s in seeds:
        # Locate run folder matching prefix and seed
        matches = [
            p for p in sorted(runs_dir.glob(f"{prefix}*_seed{s}"))
            if p.is_dir()
        ]
        if not matches:
            raise FileNotFoundError(f"No trained run directory for prefix={prefix!r}, seed={s} in {runs_dir}")
        ckpt_path = matches[0] / "checkpoints" / "best.pt"
        actor, cfg, _ = load_strict_checkpoint(ckpt_path, expected_cfg=expected_cfg, device=device)
        if wrap_wts:
            pol = AdaptedWhenToSwitchPolicy(label, actor, cfg, deterministic=True)
        else:
            pol = RecurrentRLBaseline(label, actor, cfg, deterministic=True)
        loaded.append((label, s, pol))
    return loaded


def _instance_max_ticks(inst: MapfInstance, base_ticks: int = 256) -> int:
    H, W = inst.grid.shape
    return min(512, max(base_ticks, 2 * (H + W) + 64))


def _get_cached_env(env_cache: dict, sim, H: int, W: int, N: int, eta: float, horizon_aware: bool):
    key = (H, W, N)
    if key not in env_cache:
        env_cache[key] = sim.VecMapfEnv(
            B=1, H=H, W=W, N=N, d_min=1, d_max=3, eta=eta, horizon_aware=horizon_aware, check_invariants=False
        )
    return env_cache[key]


def run_heldout_main_benchmark(
    runs_dir: Path,
    out_dir: Path,
    eta: float,
    horizon_aware: bool,
    headline_seeds: list[int],
    device: str,
    backend_req: str = "cpp",
):
    sim, backend = get_sim_module(backend=backend_req)
    print(f"[T37-MAIN] Backend={backend} | Device={device} | eta={eta} | horizon_aware={horizon_aware}", flush=True)
    instances = load_heldout_test_instances(num_agents=16, n_scens=5)
    N = 16
    env_cache: dict = {}

    # Precompute full-info feasible reference & duration-aware lower bounds once per test instance
    ref_cache = {
        inst.name: compute_full_map_reference(
            inst.grid, inst.starts, inst.goals, max_ticks=_instance_max_ticks(inst), d_min=1, d_max=3
        )
        for inst in instances
    }

    # Assemble all matched Tier-1 decentralized policies
    eval_entries: list[tuple[str, int, object]] = [
        ("Classical_DStar_Blind", -1, ClassicalDStarPolicy("Classical_DStar_Blind", filter_mode="blind")),
        ("Classical_DStar_Kinematic", -1, ClassicalDStarPolicy("Classical_DStar_Kinematic", filter_mode="kinematic", eta=eta, horizon_aware=horizon_aware)),
        ("Classical_DStar_HardFRS", -1, ClassicalDStarPolicy("Classical_DStar_HardFRS", filter_mode="hard_frs", eta=eta, horizon_aware=horizon_aware)),
        ("Classical_DStar_Aware", -1, ClassicalDStarPolicy("Classical_DStar_Aware", filter_mode="aware", eta=eta, horizon_aware=horizon_aware)),
        ("Classical_Priority_Aware", -1, ClassicalPriorityCoordPolicy("Classical_Priority_Aware", filter_mode="aware", horizon_aware=horizon_aware, eta=eta)),
    ]

    cfg_pure = PolicyConfig.from_mode("pure_marl", eta=eta, horizon_aware=horizon_aware)
    cfg_blind = PolicyConfig.from_mode("blind_shield", eta=eta, horizon_aware=horizon_aware)
    cfg_aware = PolicyConfig.from_mode("aware_shield", eta=eta, horizon_aware=horizon_aware)

    eval_entries += _load_seed_policies(runs_dir, "pure_marl_dstar1_aoi1_gru1_comm0", cfg_pure, headline_seeds, "Pure_MARL_Unshielded", device)
    eval_entries += _load_seed_policies(runs_dir, "blind_shield_dstar1_aoi1_gru1_comm0", cfg_blind, headline_seeds, "Hybrid_RL_Blind", device)
    eval_entries += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, headline_seeds, "Adapted_WhenToSwitch", device, wrap_wts=True)
    eval_entries += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, headline_seeds, "Ours_RL_DelayAware", device)

    regimes = [
        (0, 0.0, "iid"),
        (2, 0.25, "iid"),
        (3, 0.30, "iid"),
        (5, 0.50, "iid"),
    ]
    rows = []
    failure_traces = []
    t0 = time.perf_counter()

    for inst in instances:
        H_i, W_i = inst.grid.shape
        env = _get_cached_env(env_cache, sim, H_i, W_i, N, eta, horizon_aware)
        mt = _instance_max_ticks(inst)
        ref = ref_cache[inst.name]
        lb_dur = float(ref.duration_aware_lb_soc) if ref.duration_aware_lb_soc > 0 else np.nan
        lb_exp = float(ref.expected_duration_lb_soc) if ref.expected_duration_lb_soc > 0 else np.nan
        ref_soc = float(ref.feasible_soc) if (ref.solved and ref.feasible_soc) else np.nan
        for tau, p_drop, ch_mode in regimes:
            for label, t_seed, pol in eval_entries:
                # Enable counterfactual diagnostic on a representative subset (seed 0 & classical)
                do_cf = (t_seed in (-1, 0)) and (tau in (0, 5))
                do_trace = (label in ("Ours_RL_DelayAware", "Hybrid_RL_Blind", "Classical_DStar_Aware")) and (t_seed in (-1, 0)) and (tau == 5) and (len(failure_traces) < 12)
                ep = evaluate_single_episode(
                    env, pol, inst, tau_max=tau, p_drop=p_drop, seed=200,
                    max_ticks=mt, device=device, channel_mode=ch_mode,
                    compute_counterfactual=do_cf, record_trace=do_trace,
                )
                if do_trace and (ep["collision_free_completed"] < 0.5):
                    failure_traces.append({
                        "baseline": label, "train_seed": t_seed, "instance": inst.name,
                        "family": inst.family, "tau": tau, "p_drop": p_drop,
                        "task_completed": ep["task_completed"],
                        "primary_conflicts": ep["primary_conflicts"],
                        "makespan": ep["makespan"],
                        "trace": ep.pop("trace"),
                    })
                elif "trace" in ep:
                    ep.pop("trace")

                ep.update({
                    "baseline": label, "train_seed": t_seed,
                    "instance": inst.name, "family": inst.family, "num_agents": N,
                    "tau_max": tau, "p_drop": p_drop, "channel_mode": ch_mode, "env_seed": 200,
                    "ref_solved": float(ref.solved),
                    "ref_unit_feasible_soc": ref_soc,
                    "single_agent_lb_soc": float(ref.single_agent_lb_soc),
                    "duration_aware_lb_soc": lb_dur,
                    "expected_duration_lb_soc": lb_exp,
                    "soc_to_dur_lb_ratio": ep["final_arrival_soc"] / lb_dur if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(lb_dur) else np.nan,
                    "soc_to_exp_lb_ratio": ep["final_arrival_soc"] / lb_exp if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(lb_exp) else np.nan,
                    "soc_to_unit_ref_ratio": ep["final_arrival_soc"] / ref_soc if np.isfinite(ep["final_arrival_soc"]) and np.isfinite(ref_soc) else np.nan,
                })
                rows.append(ep)
        print(f"  [T37-MAIN] Completed held-out instance {inst.name} ({time.perf_counter()-t0:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "raw_main_benchmark.csv", index=False)
    (out_dir / "failure_gallery_traces.json").write_text(json.dumps(failure_traces, indent=2))
    print(f"[T37-MAIN] Saved {len(df)} episodes and {len(failure_traces)} failure traces to {out_dir}")
    return df


def run_ood_stress_and_comm_and_ablations(
    runs_dir: Path,
    out_dir: Path,
    eta: float,
    horizon_aware: bool,
    headline_seeds: list[int],
    ablation_seeds: list[int],
    device: str,
    backend_req: str = "cpp",
):
    sim, _ = get_sim_module(backend=backend_req)
    instances = load_heldout_test_instances(num_agents=16, n_scens=5)
    N = 16
    env_cache: dict = {}
    balanced_9 = [instances[i] for i in (0, 1, 2, 5, 6, 7, 10, 11, 12)]

    cfg_aware = PolicyConfig.from_mode("aware_shield", eta=eta, horizon_aware=horizon_aware)
    cfg_blind = PolicyConfig.from_mode("blind_shield", eta=eta, horizon_aware=horizon_aware)

    # ---- A. OOD & Stress Channel Regimes (T35 / T37.7) ----
    stress_regimes = [
        (7, 0.65, "iid", "OOD_Heavy_tau7_p0.65"),
        (5, 0.30, "burst", "Burst_GilbertElliott"),
        (5, 0.35, "asymmetric", "Asymmetric_Links"),
        (6, 0.30, "out_of_order", "OutOfOrder_Jitter"),
    ]
    stress_policies = [
        ("Classical_DStar_Blind", -1, ClassicalDStarPolicy("Classical_DStar_Blind", filter_mode="blind")),
        ("Classical_DStar_Aware", -1, ClassicalDStarPolicy("Classical_DStar_Aware", filter_mode="aware", eta=eta, horizon_aware=horizon_aware)),
        ("Classical_Priority_Aware", -1, ClassicalPriorityCoordPolicy("Classical_Priority_Aware", filter_mode="aware", horizon_aware=horizon_aware, eta=eta)),
    ]
    stress_policies += _load_seed_policies(runs_dir, "blind_shield_dstar1_aoi1_gru1_comm0", cfg_blind, headline_seeds, "Hybrid_RL_Blind", device)
    stress_policies += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, headline_seeds, "Ours_RL_DelayAware", device)

    stress_rows = []
    for inst in balanced_9:  # 3 per family (random, warehouse, maze)
        H_i, W_i = inst.grid.shape
        env = _get_cached_env(env_cache, sim, H_i, W_i, N, eta, horizon_aware)
        mt = _instance_max_ticks(inst)
        for tau, pd_r, cmode, rlabel in stress_regimes:
            for label, t_seed, pol in stress_policies:
                ep = evaluate_single_episode(
                    env, pol, inst, tau_max=tau, p_drop=pd_r, seed=300,
                    max_ticks=mt, device=device, channel_mode=cmode, compute_counterfactual=False,
                )
                ep.update({
                    "baseline": label, "train_seed": t_seed, "instance": inst.name,
                    "family": inst.family, "regime_label": rlabel, "tau_max": tau,
                    "p_drop": pd_r, "channel_mode": cmode,
                })
                stress_rows.append(ep)
    pd.DataFrame(stress_rows).to_csv(out_dir / "raw_stress_regimes.csv", index=False)
    print(f"[T37-STRESS] Saved {len(stress_rows)} stress-test episodes", flush=True)

    # ---- B. Matched Core Ablations at (tau=3, p_drop=0.30) (T33) ----
    abl_entries: list[tuple[str, int, object]] = []
    abl_entries += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, ablation_seeds, "Full_Ours", device)
    abl_entries.append(("Classical_Same_Filter", -1, ClassicalDStarPolicy("Classical_Same_Filter", filter_mode="aware", eta=eta, horizon_aware=horizon_aware)))
    abl_entries += _load_seed_policies(runs_dir, "blind_shield_dstar1_aoi1_gru1_comm0", cfg_blind, ablation_seeds, "Retrained_Blind_Filter", device)

    # Test-time predictor / aggregation / horizon ablations using the SAME trained aware actors
    for s in ablation_seeds:
        m = [p for p in sorted(runs_dir.glob(f"aware_shield_dstar1_aoi1_gru1_comm0*_seed{s}")) if p.is_dir()][0]
        actor, _, _ = load_strict_checkpoint(m / "checkpoints" / "best.pt", expected_cfg=cfg_aware, device=device)
        for alabel, fmode, ragg, haw in [
            ("TestTime_Uniform_Diffusion", "uniform", "noisy_or", horizon_aware),
            ("TestTime_Kinematic_Predictor", "kinematic", "noisy_or", horizon_aware),
            ("TestTime_Union_RiskAgg", "aware", "union", horizon_aware),
            ("TestTime_AltHorizon", "aware", "noisy_or", not horizon_aware),
            ("TestTime_HardFRS", "hard_frs", "noisy_or", horizon_aware),
        ]:
            c_alt = PolicyConfig.from_mode("aware_shield", eta=eta, risk_agg=ragg, horizon_aware=haw)
            # Override filter_mode for test-time filter swap
            c_alt = PolicyConfig(**{**c_alt.to_dict(), "filter_mode": fmode})
            abl_entries.append((alabel, s, RecurrentRLBaseline(alabel, actor, c_alt, deterministic=True)))

    # Retrained component ablations (if present)
    for prefix, alabel, kw in [
        ("aware_shield_dstar0_aoi1_gru1_comm0", "Retrained_wo_DStar", dict(ablate_dstar=True)),
        ("aware_shield_dstar1_aoi0_gru1_comm0", "Retrained_wo_AoI_Actor", dict(ablate_aoi=True)),
        ("aware_shield_dstar1_aoi1_gru0_comm0", "Retrained_wo_GRU_MLP", dict(ablate_gru=True)),
        ("aware_shield_dstar1_aoi1_gru1_comm0", "Retrained_wo_UnsafeAux", dict()),
    ]:
        tag_filter = "*nopen*" if alabel == "Retrained_wo_UnsafeAux" else ""
        matches_s0 = sorted(runs_dir.glob(f"{prefix}*_seed0{tag_filter}"))
        if not matches_s0:
            continue
        c_exp = PolicyConfig.from_mode("aware_shield", eta=eta, horizon_aware=horizon_aware, **kw)
        for s in ablation_seeds:
            ms = sorted(runs_dir.glob(f"{prefix}*_seed{s}{tag_filter}"))
            if not ms:
                continue
            actor, cfg_l, _ = load_strict_checkpoint(ms[0] / "checkpoints" / "best.pt", expected_cfg=c_exp, device=device)
            abl_entries.append((alabel, s, RecurrentRLBaseline(alabel, actor, cfg_l, deterministic=True)))

    abl_rows = []
    for inst in instances:
        H_i, W_i = inst.grid.shape
        env = _get_cached_env(env_cache, sim, H_i, W_i, N, eta, horizon_aware)
        mt = _instance_max_ticks(inst)
        for label, t_seed, pol in abl_entries:
            ep = evaluate_single_episode(
                env, pol, inst, tau_max=3, p_drop=0.30, seed=400,
                max_ticks=mt, device=device, compute_counterfactual=False,
            )
            ep.update({"baseline": label, "train_seed": t_seed, "instance": inst.name, "family": inst.family, "tau_max": 3, "p_drop": 0.30})
            abl_rows.append(ep)
    pd.DataFrame(abl_rows).to_csv(out_dir / "raw_ablations.csv", index=False)
    print(f"[T37-ABL] Saved {len(abl_rows)} ablation episodes", flush=True)

    # ---- C. Zero-Shot Team-Size Scaling N in {8, 16, 32, 64} (T31 / T37) ----
    scale_by_n = load_scaling_instances(n_scens=4)
    scale_rows = []
    for n_ag, inst_list in scale_by_n.items():
        scale_pols = [
            ("Classical_DStar_Blind", -1, ClassicalDStarPolicy("Classical_DStar_Blind", filter_mode="blind")),
            ("Classical_DStar_Aware", -1, ClassicalDStarPolicy("Classical_DStar_Aware", filter_mode="aware", eta=eta, horizon_aware=horizon_aware)),
        ]
        scale_pols += _load_seed_policies(runs_dir, "blind_shield_dstar1_aoi1_gru1_comm0", cfg_blind, headline_seeds[:3], "Hybrid_RL_Blind", device)
        scale_pols += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, headline_seeds[:3], "Ours_RL_DelayAware", device)
        for inst in inst_list:
            H_s, W_s = inst.grid.shape
            env_s = _get_cached_env(env_cache, sim, H_s, W_s, n_ag, eta, horizon_aware)
            mt = _instance_max_ticks(inst, base_ticks=320 if n_ag >= 64 else 256)
            for label, t_seed, pol in scale_pols:
                ep = evaluate_single_episode(
                    env_s, pol, inst, tau_max=3, p_drop=0.30, seed=500,
                    max_ticks=mt, device=device, compute_counterfactual=False,
                )
                ep.update({"baseline": label, "train_seed": t_seed, "instance": inst.name, "family": inst.family, "num_agents": n_ag})
                scale_rows.append(ep)
        print(f"  [T37-SCALE] Finished N={n_ag}", flush=True)
    pd.DataFrame(scale_rows).to_csv(out_dir / "raw_scaling.csv", index=False)

    # ---- D. Communication Cost Frontier (T35) ----
    comm_pols: list[tuple[str, int, object]] = [
        ("Classical_Always", -1, ClassicalDStarPolicy("Classical_Always", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="always")),
        ("Classical_Periodic2", -1, ClassicalDStarPolicy("Classical_Periodic2", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="periodic_2")),
        ("Classical_Periodic3", -1, ClassicalDStarPolicy("Classical_Periodic3", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="periodic_3")),
        ("Classical_EventRisk", -1, ClassicalDStarPolicy("Classical_EventRisk", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="event_risk")),
    ]
    comm_pols += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, ablation_seeds, "Ours_AlwaysBroadcast", device)
    cfg_comm = PolicyConfig.from_mode("aware_shield", use_comm_head=True, eta=eta, horizon_aware=horizon_aware)
    for lc_tag in ("lc005", "lc02", "lc05"):
        matches = sorted(runs_dir.glob(f"aware_shield_dstar1_aoi1_gru1_comm1*_seed*_{lc_tag}"))
        for m in matches:
            s_val = int(m.name.split("_seed")[1].split("_")[0])
            actor, cfg_l, _ = load_strict_checkpoint(m / "checkpoints" / "best.pt", expected_cfg=cfg_comm, device=device)
            comm_pols.append((f"Ours_Selective_{lc_tag}", s_val, RecurrentRLBaseline(f"Ours_Selective_{lc_tag}", actor, cfg_l, deterministic=True)))

    comm_rows = []
    for inst in balanced_9:
        H_i, W_i = inst.grid.shape
        env = _get_cached_env(env_cache, sim, H_i, W_i, N, eta, horizon_aware)
        mt = _instance_max_ticks(inst)
        for label, t_seed, pol in comm_pols:
            ep = evaluate_single_episode(
                env, pol, inst, tau_max=3, p_drop=0.30, seed=600,
                max_ticks=mt, device=device, compute_counterfactual=False,
            )
            ep.update({"baseline": label, "train_seed": t_seed, "instance": inst.name, "family": inst.family})
            comm_rows.append(ep)
    pd.DataFrame(comm_rows).to_csv(out_dir / "raw_comm_frontier.csv", index=False)
    print(f"[T37-COMM] Saved {len(comm_rows)} comm-frontier episodes", flush=True)


# =============================================================================
# 4. Aggregate Tables & Publication-Grade Vector Figures from Raw CSVs (T37/T40)
# =============================================================================
def _fmt_ci(m: float, lo: float, hi: float, fmt: str = ".1f") -> str:
    if not np.isfinite(m):
        return "--"
    return f"{m:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def generate_tables_and_figures(out_dir: Path):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    figs_dir = out_dir / "figures"
    tabs_dir = out_dir / "tables"
    figs_dir.mkdir(parents=True, exist_ok=True)
    tabs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main Benchmark Table + Degradation Heatmaps + Safety-Efficiency Scatter
    main_csv = out_dir / "raw_main_benchmark.csv"
    if main_csv.exists():
        df = pd.read_csv(main_csv)
        ep_key = ["instance", "tau_max", "p_drop", "channel_mode", "env_seed"]
        # Mutually solved across headline baselines (averaging across seeds per baseline)
        b_solved = df.groupby(ep_key + ["baseline"])["task_completed"].mean().unstack("baseline")
        mut_keys = b_solved[b_solved.min(axis=1) > 0.5].index
        df["mutually_solved_all"] = df.set_index(ep_key).index.isin(mut_keys).astype(float)

        summary_rows = []
        for subset_name, sub_df in [("all_regimes", df), ("degraded_tau2_5", df[df["tau_max"] >= 2]), ("heavy_tau5_p50", df[df["tau_max"] == 5])]:
            for name, g in sub_df.groupby("baseline", sort=False):
                cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
                tc = hierarchical_bootstrap_ci(g, "task_completed", scale=100.0)
                vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
                va = hierarchical_exposure_rate_ci(g, "primary_conflicts", "active_agent_ticks", scale=1000.0)
                ac = hierarchical_exposure_rate_ci(g, "arbitration_cancellations", "total_decisions", scale=1000.0)
                wt = hierarchical_bootstrap_ci(g, "wait_frac_active", scale=100.0)
                sr = hierarchical_bootstrap_ci(g[g["task_completed"] > 0.5], "soc_to_dur_lb_ratio", scale=1.0)
                summary_rows.append({
                    "subset": subset_name, "baseline": name, "n_episodes": len(g),
                    "n_seeds": int(g["train_seed"].nunique()),
                    "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                    "task_pct": tc[0], "task_lo": tc[1], "task_hi": tc[2],
                    "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
                    "viol_1k_active": va[0], "va_lo": va[1], "va_hi": va[2],
                    "arb_1k_dec": ac[0], "ac_lo": ac[1], "ac_hi": ac[2],
                    "solved_soc_dur_lb": sr[0], "sr_lo": sr[1], "sr_hi": sr[2],
                    "wait_pct": wt[0], "wt_lo": wt[1], "wt_hi": wt[2],
                    "soft_relax_mean": float(g["soft_relax_events"].mean()),
                    "hard_infeas_mean": float(g["hard_infeasible_events"].mean()),
                })
        sum_df = pd.DataFrame(summary_rows)
        sum_df.to_csv(tabs_dir / "main_summary_hierarchical_ci.csv", index=False)

        # Per-map-family breakdown on degraded regimes
        fam_rows = []
        deg = df[df["tau_max"] >= 2]
        for (fam, name), g in deg.groupby(["family", "baseline"], sort=False):
            cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
            tc = hierarchical_bootstrap_ci(g, "task_completed", scale=100.0)
            vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
            fam_rows.append({
                "family": fam, "baseline": name,
                "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                "task_pct": tc[0], "task_lo": tc[1], "task_hi": tc[2],
                "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
            })
        pd.DataFrame(fam_rows).to_csv(tabs_dir / "per_family_degraded_ci.csv", index=False)

        # Figure 1: Safety-Efficiency Trade-off on Degraded Regimes
        s_deg = sum_df[sum_df["subset"] == "degraded_tau2_5"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
        for idx, r in s_deg.iterrows():
            ax1.errorbar(
                r["viol_1k_ticks"], r["cf_pct"],
                xerr=[[max(0, r["viol_1k_ticks"] - r["vr_lo"])], [max(0, r["vr_hi"] - r["viol_1k_ticks"])]],
                yerr=[[max(0, r["cf_pct"] - r["cf_lo"])], [max(0, r["cf_hi"] - r["cf_pct"])]],
                fmt="o", capsize=3, label=r["baseline"].replace("_", " "),
            )
        ax1.set_xlabel("Physical Violations / 1k Agent-Ticks (lower better)")
        ax1.set_ylabel("Collision-Free Completion (%) (higher better)")
        ax1.set_title("(a) Safety vs. Collision-Free Completion (Degraded)")
        ax1.grid(True, alpha=0.3)

        # Bar chart of Collision-Free vs Task Completion on Heavy Regime (tau=5, p=0.5)
        s_hv = sum_df[sum_df["subset"] == "heavy_tau5_p50"].reset_index(drop=True)
        x = np.arange(len(s_hv))
        ax2.barh(x - 0.18, s_hv["task_pct"], height=0.35, color="#9ecae1", label="Task Completion (%)")
        ax2.barh(x + 0.18, s_hv["cf_pct"], height=0.35, color="#08519c", label="Collision-Free Comp. (%)")
        ax2.set_yticks(x)
        ax2.set_yticklabels([b.replace("_", " ") for b in s_hv["baseline"]], fontsize=7.5)
        ax2.set_xlabel("Rate (%)")
        ax2.set_xlim(0, 105)
        ax2.set_title("(b) Heavy Degradation ($\\tau_{\\max}=5, p_{\\mathrm{drop}}=0.5$)")
        ax2.legend(fontsize=7.5, loc="lower right")
        ax2.grid(True, axis="x", alpha=0.3)
        ax1.legend(fontsize=6.8, loc="best")
        fig.savefig(figs_dir / "safety_efficiency_tradeoff.pdf", dpi=300)
        plt.close(fig)

        # Figure 2: Regime Degradation Curves (common scales!)
        key_methods = [
            "Classical_DStar_Blind", "Classical_DStar_Aware", "Classical_Priority_Aware",
            "Pure_MARL_Unshielded", "Hybrid_RL_Blind", "Adapted_WhenToSwitch", "Ours_RL_DelayAware",
        ]
        avail_methods = [m for m in key_methods if m in df["baseline"].unique()]
        reg_order = [(0, 0.0), (2, 0.25), (3, 0.30), (5, 0.50)]
        reg_labels = ["(0, 0.0)", "(2, 0.25)", "(3, 0.30)", "(5, 0.50)"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
        for m in avail_methods:
            gm = df[df["baseline"] == m]
            cfs, vrs = [], []
            for tau, pd_r in reg_order:
                sub = gm[(gm["tau_max"] == tau) & (np.isclose(gm["p_drop"], pd_r))]
                cfs.append(100.0 * float(sub["collision_free_completed"].mean()))
                vrs.append(1000.0 * float(sub["primary_conflicts"].sum()) / max(1.0, float(sub["physical_agent_ticks"].sum())))
            lw = 2.4 if m == "Ours_RL_DelayAware" else 1.4
            mk = "o" if "RL" in m or "Ours" in m or "WhenToSwitch" in m else "s"
            ax1.plot(range(len(reg_order)), cfs, marker=mk, linewidth=lw, label=m.replace("_", " "))
            ax2.plot(range(len(reg_order)), vrs, marker=mk, linewidth=lw, label=m.replace("_", " "))
        for ax, yl, tit in [
            (ax1, "Collision-Free Completion (%)", "(a) Collision-Free Completion vs. Degradation"),
            (ax2, "Violations / 1k Agent-Ticks", "(b) Physical Violation Exposure vs. Degradation"),
        ]:
            ax.set_xticks(range(len(reg_order)))
            ax.set_xticklabels(reg_labels)
            ax.set_xlabel("Channel Regime ($\\tau_{\\max}, p_{\\mathrm{drop}}$)")
            ax.set_ylabel(yl)
            ax.set_title(tit)
            ax.grid(True, alpha=0.3)
        ax1.set_ylim(-2, 105)
        ax2.legend(fontsize=7.2, loc="center left")
        fig.savefig(figs_dir / "degradation_curves.pdf", dpi=300)
        plt.close(fig)

    # 2. Ablations Summary Table
    abl_csv = out_dir / "raw_ablations.csv"
    if abl_csv.exists():
        dfa = pd.read_csv(abl_csv)
        arows = []
        for name, g in dfa.groupby("baseline", sort=False):
            cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
            tc = hierarchical_bootstrap_ci(g, "task_completed", scale=100.0)
            vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
            wt = hierarchical_bootstrap_ci(g, "wait_frac_active", scale=100.0)
            arows.append({
                "variant": name, "n_seeds": int(g["train_seed"].nunique()),
                "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                "task_pct": tc[0], "task_lo": tc[1], "task_hi": tc[2],
                "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
                "wait_pct": wt[0], "wt_lo": wt[1], "wt_hi": wt[2],
            })
        pd.DataFrame(arows).to_csv(tabs_dir / "ablations_ci.csv", index=False)

    # 3. Stress Regimes Summary
    st_csv = out_dir / "raw_stress_regimes.csv"
    if st_csv.exists():
        dfs = pd.read_csv(st_csv)
        srows = []
        for (rl, name), g in dfs.groupby(["regime_label", "baseline"], sort=False):
            cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
            tc = hierarchical_bootstrap_ci(g, "task_completed", scale=100.0)
            vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
            srows.append({
                "regime": rl, "baseline": name,
                "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                "task_pct": tc[0], "task_lo": tc[1], "task_hi": tc[2],
                "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
            })
        pd.DataFrame(srows).to_csv(tabs_dir / "stress_regimes_ci.csv", index=False)

    # 4. Scaling & Comm Frontier Figures + CSVs
    sc_csv = out_dir / "raw_scaling.csv"
    if sc_csv.exists():
        dfsc = pd.read_csv(sc_csv)
        sc_rows = []
        for (n_ag, name), g in dfsc.groupby(["num_agents", "baseline"], sort=False):
            cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
            tc = hierarchical_bootstrap_ci(g, "task_completed", scale=100.0)
            vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
            sc_rows.append({
                "N": n_ag, "baseline": name,
                "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                "task_pct": tc[0], "task_lo": tc[1], "task_hi": tc[2],
                "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
                "mean_step_ms": float(g["mean_step_latency_ms"].mean()),
            })
        sc_sum = pd.DataFrame(sc_rows)
        sc_sum.to_csv(tabs_dir / "scaling_ci.csv", index=False)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
        for name, g in sc_sum.groupby("baseline", sort=False):
            lw = 2.2 if name == "Ours_RL_DelayAware" else 1.4
            ax1.plot(g["N"], g["cf_pct"], marker="o", linewidth=lw, label=name.replace("_", " "))
            ax2.plot(g["N"], g["viol_1k_ticks"], marker="o", linewidth=lw, label=name.replace("_", " "))
        ax1.set_xticks([8, 16, 32, 64]); ax2.set_xticks([8, 16, 32, 64])
        ax1.set_xlabel("Team Size $N$"); ax2.set_xlabel("Team Size $N$")
        ax1.set_ylabel("Collision-Free Completion (%)"); ax2.set_ylabel("Violations / 1k Agent-Ticks")
        ax1.set_title("(a) Zero-Shot Scaling: Coll.-Free Completion"); ax2.set_title("(b) Zero-Shot Scaling: Violation Exposure")
        ax1.grid(True, alpha=0.3); ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.5)
        fig.savefig(figs_dir / "scaling_comparison.pdf", dpi=300)
        plt.close(fig)

    cm_csv = out_dir / "raw_comm_frontier.csv"
    if cm_csv.exists():
        dfcm = pd.read_csv(cm_csv)
        crows = []
        for name, g in dfcm.groupby("baseline", sort=False):
            cf = hierarchical_bootstrap_ci(g, "collision_free_completed", scale=100.0)
            vr = hierarchical_exposure_rate_ci(g, "primary_conflicts", "physical_agent_ticks", scale=1000.0)
            bp = hierarchical_bootstrap_ci(g, "bytes_per_agent_tick", scale=1.0)
            cr = hierarchical_bootstrap_ci(g, "comm_rate", scale=100.0)
            crows.append({
                "method": name,
                "bytes_per_agent_tick": bp[0], "bp_lo": bp[1], "bp_hi": bp[2],
                "comm_rate_pct": cr[0],
                "cf_pct": cf[0], "cf_lo": cf[1], "cf_hi": cf[2],
                "viol_1k_ticks": vr[0], "vr_lo": vr[1], "vr_hi": vr[2],
            })
        cm_sum = pd.DataFrame(crows)
        cm_sum.to_csv(tabs_dir / "comm_frontier_ci.csv", index=False)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
        for _, r in cm_sum.iterrows():
            ax1.errorbar(r["bytes_per_agent_tick"], r["cf_pct"], yerr=[[max(0, r["cf_pct"]-r["cf_lo"])], [max(0, r["cf_hi"]-r["cf_pct"])]], fmt="o", capsize=3, label=r["method"].replace("_", " "))
            ax2.errorbar(r["bytes_per_agent_tick"], r["viol_1k_ticks"], yerr=[[max(0, r["viol_1k_ticks"]-r["vr_lo"])], [max(0, r["vr_hi"]-r["viol_1k_ticks"])]], fmt="o", capsize=3, label=r["method"].replace("_", " "))
        ax1.set_xlabel("Broadcast Payload (Bytes / Agent-Tick)"); ax2.set_xlabel("Broadcast Payload (Bytes / Agent-Tick)")
        ax1.set_ylabel("Collision-Free Completion (%)"); ax2.set_ylabel("Violations / 1k Agent-Ticks")
        ax1.set_title("(a) Communication Cost vs. Coll.-Free Completion"); ax2.set_title("(b) Communication Cost vs. Violations")
        ax1.grid(True, alpha=0.3); ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.0)
        fig.savefig(figs_dir / "comm_frontier.pdf", dpi=300)
        plt.close(fig)

    print(f"[T37-AGG] Generated all tables & figures in {tabs_dir} and {figs_dir}", flush=True)


def run_comm_frontier_only(
    runs_dir: Path,
    out_dir: Path,
    eta: float,
    horizon_aware: bool,
    ablation_seeds: list[int],
    device: str,
    backend_req: str = "cpp",
):
    sim, _ = get_sim_module(backend=backend_req)
    instances = load_heldout_test_instances(num_agents=16, n_scens=5)
    # 6 unseen 32x32 held-out instances (3 random-32-32-20 + 3 maze-32-32-4)
    comm_insts = [instances[i] for i in (0, 1, 2, 10, 11, 12)]
    N = 16
    env_cache: dict = {}
    cfg_aware = PolicyConfig.from_mode("aware_shield", eta=eta, horizon_aware=horizon_aware)
    cfg_comm = PolicyConfig.from_mode("aware_shield", use_comm_head=True, eta=eta, horizon_aware=horizon_aware)

    comm_pols: list[tuple[str, int, object]] = [
        ("Classical_Always", -1, ClassicalDStarPolicy("Classical_Always", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="always")),
        ("Classical_Periodic2", -1, ClassicalDStarPolicy("Classical_Periodic2", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="periodic_2")),
        ("Classical_Periodic3", -1, ClassicalDStarPolicy("Classical_Periodic3", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="periodic_3")),
        ("Classical_EventRisk", -1, ClassicalDStarPolicy("Classical_EventRisk", filter_mode="aware", eta=eta, horizon_aware=horizon_aware, comm_policy="event_risk")),
    ]
    comm_pols += _load_seed_policies(runs_dir, "aware_shield_dstar1_aoi1_gru1_comm0", cfg_aware, ablation_seeds, "Ours_AlwaysBroadcast", device)
    for lc_tag in ("lc005", "lc02", "lc05"):
        matches = sorted(runs_dir.glob(f"aware_shield_dstar1_aoi1_gru1_comm1*_seed*_{lc_tag}"))
        for m in matches:
            s_val = int(m.name.split("_seed")[1].split("_")[0])
            if s_val not in ablation_seeds:
                continue
            actor, cfg_l, _ = load_strict_checkpoint(m / "checkpoints" / "best.pt", expected_cfg=cfg_comm, device=device)
            comm_pols.append((f"Ours_Selective_{lc_tag}", s_val, RecurrentRLBaseline(f"Ours_Selective_{lc_tag}", actor, cfg_l, deterministic=True)))

    comm_rows = []
    for inst in comm_insts:
        H_i, W_i = inst.grid.shape
        env = _get_cached_env(env_cache, sim, H_i, W_i, N, eta, horizon_aware)
        mt = _instance_max_ticks(inst)
        for label, t_seed, pol in comm_pols:
            ep = evaluate_single_episode(
                env, pol, inst, tau_max=3, p_drop=0.30, seed=600,
                max_ticks=mt, device=device, compute_counterfactual=False,
            )
            ep.update({"baseline": label, "train_seed": t_seed, "instance": inst.name, "family": inst.family})
            comm_rows.append(ep)
        print(f"  [T37-COMM] Completed {inst.name}", flush=True)
    pd.DataFrame(comm_rows).to_csv(out_dir / "raw_comm_frontier.csv", index=False)
    print(f"[T37-COMM] Saved {len(comm_rows)} comm-frontier episodes", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["main", "secondary", "comm", "figures", "comm_and_figures", "all"], default="all")
    p.add_argument("--runs-dir", type=str, default="runs_v2")
    p.add_argument("--out-dir", type=str, default="results_v2")
    p.add_argument("--eta", type=float, default=0.15)
    p.add_argument("--single-step-horizon", action="store_true")
    p.add_argument("--headline-seeds", type=str, default="0,1,2")
    p.add_argument("--ablation-seeds", type=str, default="0,1")
    p.add_argument("--backend", choices=["cpp", "python", "auto"], default="cpp")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    runs_dir = ROOT / args.runs_dir
    out_dir = ROOT / args.out_dir
    h_seeds = [int(s) for s in args.headline_seeds.split(",")]
    a_seeds = [int(s) for s in args.ablation_seeds.split(",")]
    h_aware = not args.single_step_horizon

    if args.stage in ("main", "all"):
        run_heldout_main_benchmark(runs_dir, out_dir, args.eta, h_aware, h_seeds, args.device, args.backend)
    if args.stage in ("secondary", "all"):
        run_ood_stress_and_comm_and_ablations(runs_dir, out_dir, args.eta, h_aware, h_seeds, a_seeds, args.device, args.backend)
    if args.stage in ("comm", "comm_and_figures"):
        run_comm_frontier_only(runs_dir, out_dir, args.eta, h_aware, a_seeds, args.device, args.backend)
    if args.stage in ("figures", "comm_and_figures", "all"):
        generate_tables_and_figures(out_dir)


if __name__ == "__main__":
    main()
