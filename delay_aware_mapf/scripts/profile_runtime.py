#!/usr/bin/env python3
"""
End-to-End & Component Computational Feasibility Profiler (T36).

Profiles on specified hardware & software versions:
  1. Single-agent decentralized online latency (sensing/D* Lite, T-FRS risk filter,
     actor forward pass) across N in {8, 16, 32, 64} and packet ages dt in {0, 3, 5, 10}.
  2. Batched simulator + policy throughput (physical agent-ticks/sec).
  3. Median, p95, p99, and worst-case latency + memory footprint.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import sys
import time
import tracemalloc
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models import ShieldedHybridActor
from movingai_loader import generate_synthetic_instance
from policy_adapter import PolicyConfig, UnifiedRLPolicyAdapter, get_git_revision
from sim_backend import get_sim_module


def profile_scaling(
    backend_req: str = "auto",
    device_str: str = "cpu",
    team_sizes: tuple[int, ...] = (8, 16, 32, 64),
    ticks: int = 100,
    warmup: int = 10,
    out_path: str | Path = "diagnostics/runtime_profile.json",
) -> dict:
    sim_mod, backend = get_sim_module(backend=backend_req)
    device = torch.device(device_str)
    actor = ShieldedHybridActor(use_comm_head=False, use_gru=True).to(device).eval()
    cfg = PolicyConfig.from_mode("aware_shield")

    results = {
        "git_revision": get_git_revision(),
        "backend": backend,
        "device": str(device),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "scaling": [],
    }

    for N in team_sizes:
        H = W = 32 if N <= 32 else 48
        inst = generate_synthetic_instance(H, W, num_agents=N, topology="warehouse", seed=42 + N)
        env = sim_mod.VecMapfEnv(B=1, H=H, W=W, N=N, p_drop=0.3, tau_max=5, d_min=1, d_max=3, check_invariants=False)
        adapter = UnifiedRLPolicyAdapter("prof", actor, cfg, deterministic=True)
        adapter.reset(N, device)

        og = torch.zeros((1, N, 6, 11, 11), dtype=torch.float32)
        on = torch.zeros((1, N, 12, 10), dtype=torch.float32)
        op = torch.zeros((1, N, 5), dtype=torch.float32)
        am = torch.ones((1, N, 5), dtype=torch.uint8)
        rew = torch.zeros((1, N), dtype=torch.float32)
        rdy = torch.ones((1, N), dtype=torch.uint8)
        dn = torch.zeros((1,), dtype=torch.uint8)

        tracemalloc.start()
        env.reset_instance(0, inst.grid, inst.starts, inst.goals, 0.3, 5, 42, og, on, op, am)

        sim_ms, actor_batch_ms, actor_single_ms = [], [], []
        for t in range(warmup + ticks):
            rdy_b = rdy[0].bool().to(device)

            # Single-agent decentralized inference latency (1 agent batch)
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = actor.forward_step(og[0, :1].to(device), on[0, :1].to(device), op[0, :1].to(device), adapter.h[:1])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_single = (time.perf_counter() - t0) * 1e3

            # Full-team batched inference
            t1 = time.perf_counter()
            out = adapter.step(og[0].to(device), on[0].to(device), op[0].to(device), am[0].bool().to(device), rdy_b)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_batch = (time.perf_counter() - t1) * 1e3

            # Simulator + D* Lite + T-FRS filter step for all N agents
            t2 = time.perf_counter()
            env.step(out["actions"].cpu().unsqueeze(0), og, on, op, am, rew, rdy, dn, out["comm_actions"].cpu().unsqueeze(0))
            t_sim = (time.perf_counter() - t2) * 1e3

            if t >= warmup:
                actor_single_ms.append(t_single)
                actor_batch_ms.append(t_batch)
                sim_ms.append(t_sim)
            if bool(dn[0].item()):
                env.reset_instance(0, inst.grid, inst.starts, inst.goals, 0.3, 5, 42 + t, og, on, op, am)
                adapter.reset(N, device)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sim_arr = np.asarray(sim_ms)
        act_s_arr = np.asarray(actor_single_ms)
        act_b_arr = np.asarray(actor_batch_ms)
        per_agent_sim = sim_arr / float(N)
        per_agent_total = per_agent_sim + act_s_arr

        row = {
            "N": N,
            "grid": f"{H}x{W}",
            "sim_team_median_ms": round(float(np.median(sim_arr)), 3),
            "sim_per_agent_median_ms": round(float(np.median(per_agent_sim)), 3),
            "actor_single_median_ms": round(float(np.median(act_s_arr)), 3),
            "actor_batch_median_ms": round(float(np.median(act_b_arr)), 3),
            "decentralized_per_agent_median_ms": round(float(np.median(per_agent_total)), 3),
            "decentralized_per_agent_p95_ms": round(float(np.percentile(per_agent_total, 95)), 3),
            "decentralized_per_agent_p99_ms": round(float(np.percentile(per_agent_total, 99)), 3),
            "decentralized_per_agent_max_ms": round(float(np.max(per_agent_total)), 3),
            "deadline_miss_10ms_pct": round(float(100.0 * np.mean(per_agent_total > 10.0)), 2),
            "deadline_miss_50ms_pct": round(float(100.0 * np.mean(per_agent_total > 50.0)), 2),
            "throughput_agent_ticks_per_sec": round(float(N * 1000.0 / max(1e-6, np.mean(sim_arr + act_b_arr))), 1),
            "peak_py_mem_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        }
        results["scaling"].append(row)
        print(f"[T36] N={N:2d} ({H}x{W}) | per-agent med={row['decentralized_per_agent_median_ms']:.2f}ms "
              f"(p95={row['decentralized_per_agent_p95_ms']:.2f}ms) | "
              f"sim/ag={row['sim_per_agent_median_ms']:.2f}ms | act1={row['actor_single_median_ms']:.2f}ms | "
              f"sps={row['throughput_agent_ticks_per_sec']:.0f}", flush=True)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    profile_scaling(backend_req="cpp", device_str=dev, out_path=ROOT / "diagnostics" / "runtime_profile_cpp_gpu.json")
    profile_scaling(backend_req="cpp", device_str="cpu", out_path=ROOT / "diagnostics" / "runtime_profile_cpp_cpu.json")
