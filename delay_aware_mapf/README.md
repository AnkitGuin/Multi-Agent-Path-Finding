# Delay-aware decentralized multi-agent pathfinding

Author: Ankit Guin

This directory contains the main research implementation: decentralized navigation when moves take multiple ticks and neighbor messages can arrive late or be lost. It combines local D* Lite guidance, temporal action filters, and recurrent multi-agent reinforcement learning. The original classical MAPF project remains at the repository root, preserving the project's development history.

For the problem formulation, research contribution, method, benchmark summary, and limitations, start with the [main project README](../README.md). This page explains installation and execution.

## Included implementation

- Python simulator and optional C++/nanobind backend for asynchronous movement and communication.
- D* Lite classical baselines and several action-filter variants.
- Recurrent actor/critic models, MAPPO training, and semi-Markov rollout handling.
- Curriculum training, ablation orchestration, checkpoint validation, and evaluation utilities.
- Tests covering simulator behavior, filtering, training components, evaluation, and optional backend parity.

This is research code. The filters are model-based risk estimates; they do not establish unconditional collision avoidance, completeness, or optimality. A successful synthetic example is a functionality check, not evidence of research performance. This release includes no trained weights, raw benchmark result artifacts, or manuscript. The main README summarizes development-study results. Full experiments require training and evaluation with the intended datasets, seeds, and settings.

## Install and run

Use Python 3.10 or newer in a separate virtual environment. Run these commands from this directory:

```bash
python -m pip install -r requirements.txt
python examples/run_synthetic.py
python -m pytest tests -q
```

The example uses the Python backend on CPU, generates its own four-agent map, and prints episode metrics. It needs neither downloaded data nor trained weights. Tests requiring a compiled backend are skipped when it is unavailable.

For the optional C++ backend, install CMake, Ninja, a C++20 compiler, and the Python dependencies. On Linux or WSL:

```bash
bash scripts/build_sim.sh
python -m pytest tests/test_cpp_parity_v19.py -q
```

The build and sanitizer helper scripts target Linux/WSL. The Python example works independently of them.

## Training and evaluation

Inspect the available options before a full run:

```bash
python src/train_curriculum.py --help
python scripts/train_all_confirmatory.py --help
python scripts/run_confirmatory_experiments.py --help
```

For a short CPU training smoke run with procedural maps:

```bash
python src/train_curriculum.py --mode aware_shield --backend python --cpu --start-stage 1 --end-stage 1 --num-envs-override 2 --num-agents-override 4 --t-dec-override 16 --max-iters-override 1 --num-minibatches 1 --out-dir runs_smoke
```

This checks the training pipeline; it does not produce a converged policy. Full runs are substantially more expensive and benefit from the compiled simulator and suitable compute. `scripts/download_movingai.py` can fetch benchmark maps separately; inspect its options and observe the dataset provider's terms. Downloaded maps are excluded from Git.

Evaluation expects compatible trained checkpoints and associated run metadata. For example, after producing the required runs:

```bash
python scripts/run_confirmatory_experiments.py --stage main --runs-dir runs_v2 --out-dir results_v2 --backend cpp
```

`configs/` contains experiment matrices. `src/` contains the implementation, `cpp/` the optional backend, `scripts/` the experiment tools, and `tests/` the verification suite. Some internal task identifiers in comments are implementation traceability labels; they are not publication claims.

The YAML matrices retain an earlier five-seed experiment plan. The reported main study used three learned-policy seeds (0, 1, 2), and retrained ablations used two (0, 1). The orchestration scripts' current defaults match those reported counts; pass explicit seed options when changing the protocol. The YAML matrices are descriptive and are not automatically loaded by those scripts.

## Public release scope

Manuscripts, reference-paper PDFs, similarity/AI reports, private reviews, research notes, downloaded datasets, generated outputs, and checkpoints are excluded from this code release. The repository does not redistribute the background literature.
