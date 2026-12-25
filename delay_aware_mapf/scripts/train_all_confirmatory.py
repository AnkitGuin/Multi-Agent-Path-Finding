#!/usr/bin/env python3
"""
Master Resumable Multi-Seed Confirmatory Training Suite (T35).

Frozen hyperparameters (selected strictly on disjoint maps/train_val/):
  - eta = 0.15, alpha = 0.7, horizon_aware = True, risk_agg = noisy_or
  - Bounded non-negative Semi-MDP PBRS Phi(h) = 20 exp(-h/20), beta = 0.25
  - 4-stage curriculum: S1 (40 iters), S2 (20 iters), S3 (35 iters), S4 (40 iters)
    with t_dec = 64, ppo_epochs = 3, BF16 autocast on CUDA, C++20/OpenMP backend.

Phases:
  - headline:  3 independent seeds (0..2) x {aware_shield, blind_shield, pure_marl} (9 runs)
  - ablations: 2 independent seeds (0..1) x {wo_dstar, wo_aoi, wo_gru, wo_unsafe_aux} (8 runs)
  - comm:      2 independent seeds (0..1) x {lc=0.005, 0.02, 0.05} Stage-4 warm-start from
               matched aware_shield seed stage3_final.pt (6 runs)

Preserves EVERY run (including any weak/failed seeds) and records wall-clock & exit status
in runs_v2/training_manifest.jsonl. Safely resumes by skipping completed runs (stage4_final.pt).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY_BIN = sys.executable


def _run_one(cmd: list[str], run_dir: Path, manifest_path: Path, label: str):
    done_marker = run_dir / "checkpoints" / "stage4_final.pt"
    if done_marker.exists():
        print(f"[SKIP-DONE] {label} ({run_dir.name})", flush=True)
        return
    print(f"\n[START] {label} -> {run_dir.name}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.perf_counter() - t0
    rec = {
        "label": label,
        "run_dir": run_dir.name,
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "cmd": " ".join(cmd),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[END] {label} rc={proc.returncode} elapsed={elapsed/60.0:.1f}m", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Training run failed: {label} (rc={proc.returncode})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["headline", "ablations", "comm", "all"], default="all")
    p.add_argument("--out-dir", type=str, default="runs_v2")
    p.add_argument("--stage-iters", type=str, default="40,20,35,40")
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--t-dec", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--headline-seeds", type=str, default="0,1,2")
    p.add_argument("--ablation-seeds", type=str, default="0,1")
    args = p.parse_args()

    h_seeds = [int(s) for s in args.headline_seeds.split(",")]
    a_seeds = [int(s) for s in args.ablation_seeds.split(",")]
    out_dir = ROOT / args.out_dir
    manifest_path = out_dir / "training_manifest.jsonl"

    base = [
        PY_BIN, "-u", str(ROOT / "src" / "train_curriculum.py"),
        "--backend", "cpp",
        "--map-dir", "maps/train_val",
        "--out-dir", args.out_dir,
        "--eta", "0.15",
        "--alpha", "0.7",
        "--t-dec-override", str(args.t_dec),
        "--ppo-epochs", str(args.ppo_epochs),
        "--stage-iters", args.stage_iters,
        "--eval-every", str(args.eval_every),
        "--log-every", "10",
    ]

    if args.phase in ("headline", "all"):
        for mode in ("aware_shield", "blind_shield", "pure_marl"):
            for seed in h_seeds:
                rname = f"{mode}_dstar1_aoi1_gru1_comm0_h1_seed{seed}"
                cmd = base + ["--mode", mode, "--seed", str(seed)]
                _run_one(cmd, out_dir / rname, manifest_path, f"headline/{mode}/seed{seed}")

    if args.phase in ("ablations", "all"):
        abl_specs = [
            ("wo_dstar", ["--ablate-dstar"], "aware_shield_dstar0_aoi1_gru1_comm0_h1"),
            ("wo_aoi", ["--ablate-aoi"], "aware_shield_dstar1_aoi0_gru1_comm0_h1"),
            ("wo_gru", ["--ablate-gru"], "aware_shield_dstar1_aoi1_gru0_h1"),
            ("wo_unsafe_aux", ["--lambda-unsafe", "0.0", "--unsafe-aux-coef", "0.0", "--run-tag", "nopen"], "aware_shield_dstar1_aoi1_gru1_comm0_h1"),
        ]
        for aname, extra, prefix in abl_specs:
            for seed in a_seeds:
                suffix = f"_seed{seed}_nopen" if aname == "wo_unsafe_aux" else f"_seed{seed}"
                rname = prefix + suffix
                cmd = base + ["--mode", "aware_shield", "--seed", str(seed)] + extra
                _run_one(cmd, out_dir / rname, manifest_path, f"ablation/{aname}/seed{seed}")

    if args.phase in ("comm", "all"):
        for lc_val, lc_tag in [("0.005", "lc005"), ("0.02", "lc02"), ("0.05", "lc05")]:
            for seed in a_seeds:
                init_ckpt = out_dir / f"aware_shield_dstar1_aoi1_gru1_comm0_h1_seed{seed}" / "checkpoints" / "stage3_final.pt"
                rname = f"aware_shield_dstar1_aoi1_gru1_comm1_h1_seed{seed}_{lc_tag}"
                cmd = base + [
                    "--mode", "aware_shield",
                    "--use-comm-head",
                    "--lambda-comm", lc_val,
                    "--comm-start-stage", "4",
                    "--start-stage", "4",
                    "--end-stage", "4",
                    "--init-from", str(init_ckpt),
                    "--seed", str(seed),
                    "--run-tag", lc_tag,
                ]
                _run_one(cmd, out_dir / rname, manifest_path, f"comm/{lc_tag}/seed{seed}")

    print("\n=== ALL REQUESTED CONFIRMATORY TRAINING RUNS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
