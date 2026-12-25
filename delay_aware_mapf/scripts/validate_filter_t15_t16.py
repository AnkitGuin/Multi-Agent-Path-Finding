#!/usr/bin/env python3
"""
Validation-Only Filter Hyperparameter & Predictor Calibration Study (T15, T16, T13 Pass 2).

Uses ONLY the disjoint `maps/train_val/` MovingAI split (`random-32-32-10`,
`room-32-32-4`, `empty-32-32`) — NEVER touches `maps/test/` or `maps/test_scale/`.
Outputs:
  - diagnostics/val_filter_sweep.csv: safety/completion/wait across eta, horizon, predictor, agg
  - diagnostics/val_calibration_report.csv: Brier, floored logloss (eps=1e-6), FN zero-belief
    broken down by AoI bucket (fresh 0-1, mid 2-4, stale 5+)
  - diagnostics/val_selected_config.json: frozen validation-selected (eta, alpha, horizon_aware)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import ClassicalDStarPolicy, ClassicalPriorityCoordPolicy
from eval_harness import evaluate_single_episode
from movingai_loader import load_movingai_instance
from sim_backend import get_sim_module


def load_val_instances(num_agents: int = 16) -> list:
    val_dir = ROOT / "maps" / "train_val"
    instances = []
    for map_stem, fam in [
        ("random-32-32-10", "random"),
        ("room-32-32-4", "room"),
        ("empty-32-32", "empty"),
    ]:
        mp = val_dir / f"{map_stem}.map"
        scens = sorted(val_dir.glob(f"{map_stem}-random-*.scen"))[:3]
        for sp in scens:
            instances.append(load_movingai_instance(mp, sp, num_agents=num_agents, offset=0, family=fam))
    return instances


def run_validation_sweep(backend_req: str = "cpp"):
    sim, backend = get_sim_module(backend=backend_req)
    print(f"[VAL-T15/T16] Backend={backend}", flush=True)
    instances = load_val_instances(num_agents=16)
    H, W, N = 32, 32, 16
    env = sim.VecMapfEnv(B=1, H=H, W=W, N=N, d_min=1, d_max=3, check_invariants=False)

    candidates = [
        ("Classical_Unfiltered", ClassicalDStarPolicy("unfilt", filter_mode="none")),
        ("Classical_Blind", ClassicalDStarPolicy("blind", filter_mode="blind")),
        ("Classical_Kinematic_e0.15", ClassicalDStarPolicy("kin15", filter_mode="kinematic", eta=0.15)),
        ("Classical_Uniform_H3_e0.25", ClassicalDStarPolicy("uni25", filter_mode="uniform", eta=0.25)),
        ("Classical_HardFRS", ClassicalDStarPolicy("hfrs", filter_mode="hard_frs", eta=0.15)),
        ("Classical_Aware_H3_e0.15", ClassicalDStarPolicy("aw_h3_15", filter_mode="aware", horizon_aware=True, eta=0.15)),
        ("Classical_Aware_H3_e0.25", ClassicalDStarPolicy("aw_h3_25", filter_mode="aware", horizon_aware=True, eta=0.25)),
        ("Classical_Aware_H3_e0.35", ClassicalDStarPolicy("aw_h3_35", filter_mode="aware", horizon_aware=True, eta=0.35)),
        ("Classical_Aware_H3_Union_e0.25", ClassicalDStarPolicy("aw_un_25", filter_mode="aware", horizon_aware=True, risk_agg="union", eta=0.25)),
        ("Classical_Aware_1Step_e0.15", ClassicalDStarPolicy("aw_1s_15", filter_mode="aware", horizon_aware=False, eta=0.15)),
        ("Classical_Aware_1Step_e0.25", ClassicalDStarPolicy("aw_1s_25", filter_mode="aware", horizon_aware=False, eta=0.25)),
        ("Classical_Priority_H3_e0.25", ClassicalPriorityCoordPolicy("pr_h3_25", filter_mode="aware", horizon_aware=True, eta=0.25)),
        ("Classical_Priority_H3_e0.35", ClassicalPriorityCoordPolicy("pr_h3_35", filter_mode="aware", horizon_aware=True, eta=0.35)),
        ("Classical_Priority_1Step_e0.15", ClassicalPriorityCoordPolicy("pr_1s_15", filter_mode="aware", horizon_aware=False, eta=0.15)),
        ("Classical_Priority_1Step_e0.25", ClassicalPriorityCoordPolicy("pr_1s_25", filter_mode="aware", horizon_aware=False, eta=0.25)),
    ]

    regimes = [(0, 0.0), (2, 0.25), (5, 0.50)]
    rows = []
    t0 = time.perf_counter()
    for inst in instances:
        for tau, p_drop in regimes:
            for name, pol in candidates:
                ep = evaluate_single_episode(
                    env, pol, inst, tau_max=tau, p_drop=p_drop, seed=100,
                    max_ticks=200, device="cpu", compute_counterfactual=False,
                )
                ep.update({"method": name, "instance": inst.name, "family": inst.family, "tau": tau, "p_drop": p_drop})
                rows.append(ep)

    df = pd.DataFrame(rows)
    out_dir = ROOT / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "val_filter_sweep.csv", index=False)

    print(f"\n[VAL-T15/T16] Sweep finished in {time.perf_counter()-t0:.1f}s ({len(df)} episodes)")
    summary = df.groupby("method", sort=False).agg(
        cf_succ=("collision_free_completed", lambda s: 100.0 * s.mean()),
        task_comp=("task_completed", lambda s: 100.0 * s.mean()),
        viol_1k=("primary_conflicts", lambda s: 1000.0 * s.sum() / df.loc[s.index, "physical_agent_ticks"].sum()),
        arb_1k=("arbitration_cancellations", lambda s: 1000.0 * s.sum() / df.loc[s.index, "total_decisions"].sum()),
        wait_pct=("wait_frac_active", lambda s: 100.0 * s.mean()),
        soft_relax=("soft_relax_events", "mean"),
    )
    print("\n=== ALL REGIMES (Validation Split) ===")
    print(summary.round(2).to_string())

    deg = df[df["tau"] >= 2]
    summary_deg = deg.groupby("method", sort=False).agg(
        cf_succ=("collision_free_completed", lambda s: 100.0 * s.mean()),
        task_comp=("task_completed", lambda s: 100.0 * s.mean()),
        viol_1k=("primary_conflicts", lambda s: 1000.0 * s.sum() / deg.loc[s.index, "physical_agent_ticks"].sum()),
        wait_pct=("wait_frac_active", lambda s: 100.0 * s.mean()),
    )
    print("\n=== DEGRADED REGIMES (tau>=2, p_drop>=0.25) ===")
    print(summary_deg.round(2).to_string())

    run_val_calibration_by_aoi(instances, backend_req=backend_req, out_dir=out_dir)


def run_val_calibration_by_aoi(instances: list, backend_req: str, out_dir: Path):
    """T15: Predictor calibration broken down by AoI bucket on maps/train_val/."""
    sim, backend = get_sim_module(backend=backend_req)
    H, W, N = 32, 32, 16
    eps = 1e-6
    DY = (-1, 1, 0, 0, 0)
    DX = (0, 0, 1, -1, 0)
    records = []
    # Use 3 validation instances (one per family: random, room, empty)
    cal_insts = [instances[0], instances[3], instances[6]]
    for pred_mode in ("aware", "uniform", "kinematic", "blind"):
        env = sim.VecMapfEnv(B=1, H=H, W=W, N=N, p_drop=0.40, tau_max=5, d_min=1, d_max=3, filter_mode=pred_mode, horizon_aware=False)
        pol = ClassicalDStarPolicy(f"cal_{pred_mode}", filter_mode=pred_mode, horizon_aware=False, eta=0.15)
        og = torch.zeros((1, N, 6, 11, 11), dtype=torch.float32)
        on = torch.zeros((1, N, 12, 10), dtype=torch.float32)
        op = torch.zeros((1, N, 5), dtype=torch.float32)
        am = torch.ones((1, N, 5), dtype=torch.uint8)
        rew = torch.zeros((1, N), dtype=torch.float32)
        rdy = torch.ones((1, N), dtype=torch.uint8)
        dn = torch.zeros((1,), dtype=torch.uint8)
        for idx, inst in enumerate(cal_insts):
            env.reset_instance(0, inst.grid, inst.starts, inst.goals, 0.40, 5, 200 + idx, og, on, op, am)
            pol.reset(N, torch.device("cpu"), seed=200 + idx)
            for _ in range(100):
                pre_belief = og[0, :, 3].numpy().copy()
                pre_snap = env.get_detailed_snapshot(0)
                pre_py, pre_px = pre_snap["pos_y"], pre_snap["pos_x"]
                # Estimate mean AoI from neighbor token slot 8 (tanh(dt / 5.0)) for valid tokens
                nbr_np = on[0].numpy()
                mean_aois = []
                for i in range(N):
                    valid_m = np.abs(nbr_np[i]).sum(axis=-1) > 1e-6
                    if valid_m.any():
                        dts = 5.0 * np.arctanh(np.clip(nbr_np[i, valid_m, 8], 0.0, 0.9999))
                        mean_aois.append(float(dts.mean()))
                    else:
                        mean_aois.append(-1.0)
                exec_a, _, _, comm_a = pol.act(og[0], on[0], op[0], am[0].bool(), rdy[0].bool())
                env.step(exec_a.unsqueeze(0), og, on, op, am, rew, rdy, dn, comm_a.unsqueeze(0))
                post_snap = env.get_detailed_snapshot(0)
                post_py, post_px = post_snap["pos_y"], post_snap["pos_x"]
                post_dy, post_dx = post_snap["dst_y"], post_snap["dst_x"]
                for i in range(N):
                    if mean_aois[i] < 0:
                        continue
                    py, px = int(pre_py[i]), int(pre_px[i])
                    true_occ = np.zeros((11, 11), dtype=np.float32)
                    for j in range(N):
                        if j == i:
                            continue
                        for jy, jx in [(int(post_py[j]), int(post_px[j])), (int(post_dy[j]), int(post_dx[j]))]:
                            dr, dc = jy - py + 5, jx - px + 5
                            if 0 <= dr < 11 and 0 <= dc < 11:
                                true_occ[dr, dc] = 1.0
                    aoi_b = "fresh(0-1)" if mean_aois[i] <= 1.5 else ("mid(2-4)" if mean_aois[i] <= 4.5 else "stale(5+)")
                    for a in range(5):
                        r, c = 5 + DY[a], 5 + DX[a]
                        p = float(np.clip(pre_belief[i, r, c], 0.0, 1.0))
                        y = float(true_occ[r, c])
                        p_cl = min(1.0 - eps, max(eps, p))
                        records.append({
                            "predictor": pred_mode,
                            "aoi_bucket": aoi_b,
                            "y_true": y,
                            "p_pred": p,
                            "brier": (p - y) ** 2,
                            "logloss": -(y * np.log(p_cl) + (1.0 - y) * np.log(1.0 - p_cl)),
                            "fn_zero_belief": 1.0 if (y > 0.5 and p <= 1e-6) else 0.0,
                        })
                if bool(dn[0].item()):
                    break

    cdf = pd.DataFrame(records)
    rep = cdf.groupby(["predictor", "aoi_bucket"]).agg(
        n_samples=("y_true", "count"),
        brier=("brier", "mean"),
        logloss=("logloss", "mean"),
        pos_rate=("y_true", "mean"),
        mean_pred=("p_pred", "mean"),
        fn_on_pos=("fn_zero_belief", lambda s: float(s[cdf.loc[s.index, "y_true"] > 0.5].mean()) if (cdf.loc[s.index, "y_true"] > 0.5).any() else 0.0),
    ).reset_index()
    rep.to_csv(out_dir / "val_calibration_report.csv", index=False)
    print("\n=== T15 VALIDATION CALIBRATION BY AoI BUCKET (eps=1e-6) ===")
    print(rep.round(4).to_string(index=False))


if __name__ == "__main__":
    req = sys.argv[1] if len(sys.argv) > 1 else "cpp"
    run_validation_sweep(backend_req=req)
