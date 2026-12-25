"""Run a small delay-aware classical baseline without datasets or checkpoints."""
from pathlib import Path
import argparse
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from baselines import ClassicalDStarPolicy
from eval_harness import evaluate_single_episode
from movingai_loader import generate_synthetic_instance
from sim_backend import get_sim_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-ticks", type=int, default=128)
    args = parser.parse_args()
    if args.max_ticks < 1:
        parser.error("--max-ticks must be positive")
    torch.set_num_threads(1)
    instance = generate_synthetic_instance(
        height=14, width=14, num_agents=4, obstacle_density=0.1, seed=args.seed
    )
    sim, backend = get_sim_module(backend="python")
    env = sim.VecMapfEnv(B=1, H=14, W=14, N=4, seed=args.seed)
    policy = ClassicalDStarPolicy(name="Classical_DStar_Aware", filter_mode="aware")
    result = evaluate_single_episode(
        env, policy, instance, tau_max=3, p_drop=0.2,
        seed=args.seed, max_ticks=args.max_ticks, device="cpu",
    )
    result = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in result.items()
    }
    print(json.dumps({"backend": backend, "episode": result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
