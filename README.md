# Delay-Aware Decentralized Multi-Agent Path Finding

**Temporal risk filtering, D* Lite planning, and recurrent multi-agent reinforcement learning under delayed and lossy communication.**

**Author:** Ankit Guin

**Status:** Research implementation; manuscript prepared, not yet submitted.

How can multiple agents navigate an initially unknown map when moves take different amounts of time and information about neighboring agents may already be out of date?

This project studies that question with a Python/C++ simulator and a hybrid controller that combines incremental planning, message-age-aware temporal risk filtering, and a recurrent policy trained with semi-Markov MAPPO. The focus is the interaction between **unknown maps, asynchronous movement, and unreliable single-round communication**.

[Run the code](delay_aware_mapf/README.md#install-and-run) | [Method](#method) | [Results](#experimental-results) | [Implementation guide](delay_aware_mapf/README.md) | [Original classical project](docs/CLASSICAL_PROJECT.md)

## Problem setting

- Agents discover static obstacles through a local **11 x 11** field of view and maintain individual map beliefs.
- Moves are non-preemptive and take bounded integer durations. An agent already in transit must finish that move before making another movement decision.
- Neighbors are observed through received state packets. There is no instantaneous global neighbor-state feed at execution time.
- Single-round broadcasts can be delayed, lost, bursty, asymmetric, or delivered out of order. Agents cannot negotiate repeatedly within a tick before acting.
- The simulator records temporal vertex and edge conflicts separately from the cancellation mechanism used to keep its continuing execution state consistent.

A rollout that finishes after simulator cancellations is not necessarily collision-free. Evaluation counts conflicts before repair.

## Research contribution

The research idea is to make **message staleness and movement duration part of the planning-and-learning loop**. D* Lite, recurrent networks, attention, and MAPPO are established components; the proposed contribution lies in their age- and duration-aware filtering formulation and integration under this execution model.

| Component | What it contributes | Implementation |
|---|---|---|
| Asynchronous execution model | Multi-tick interval occupancy, temporal conflicts, packet queues, and explicit repair accounting | [Python simulator](delay_aware_mapf/src/py_mapf_sim.py), [C++ backend](delay_aware_mapf/cpp/vec_mapf_sim.cpp) |
| Age- and duration-aware temporal filter | Estimates neighbor occupancy from the last received state, message age, and bounded movement duration; checks candidate actions across their commitment horizon | [Filter implementation](delay_aware_mapf/src/py_mapf_sim.py) |
| Hybrid decentralized controller | Combines incremental D* Lite guidance with local spatial features, neighbor attention including Age of Information (AoI), recurrent memory, and action-aligned local features | [Models](delay_aware_mapf/src/models.py), [policy adapter](delay_aware_mapf/src/policy_adapter.py) |
| Semi-Markov training | Handles different times between decisions, recurrent rollouts, endpoint bootstrapping, and duration-dependent returns; uses bounded potential-based shaping | [Rollout buffer](delay_aware_mapf/src/semimdp_buffer.py), [MAPPO trainer](delay_aware_mapf/src/mappo_trainer.py) |
| Controlled evaluation | Separates filtering from learned coordination through same-filter classical baselines, retrained ablations, and channel stress tests | [Baselines](delay_aware_mapf/src/baselines.py), [evaluation harness](delay_aware_mapf/src/eval_harness.py) |

### How this differs from the original project

The original project compared Independent A*, Prioritized Planning, and Conflict-Based Search on known grids with synchronous, unit-duration movement. This research implementation moves to local map discovery, variable-duration execution, and stale or missing neighbor information, and learns decentralized coordination rather than only comparing classical planners.

Relative to broader MAPF research, the contribution is a particular formulation and evaluated combination of these constraints. This repository does not claim that hybrid planning, AoI, action filtering, or MAPPO individually originated here, or that this method outperforms every existing MAPF solver.

## Method

At each decision event, an agent:

1. Updates its local obstacle map and incremental D* Lite guidance.
2. Reads the latest accepted packets and computes their ages. Out-of-order stale packets do not replace newer information.
3. Builds temporal occupancy-risk estimates over the candidate move's commitment horizon. Older packets permit a wider range of possible neighbor motion; movement durations affect occupancy over time.
4. Combines spatial observations, planning guidance, neighbor features, and recurrent memory to propose a movement action.
5. Applies the temporal filter and its explicit fallback rules, then commits to the executed action. Only ready agents make new movement decisions.

Training uses a privileged critic while the deployed actor uses local information. This is centralized training with decentralized execution; critic inputs are not available to the execution-time actor.

The filter combines committed-transit constraints with heuristic risk thresholding. The manuscript's scoped reachable-set containment argument is distinct from a guarantee that the entire decentralized system avoids collisions. Simultaneous decisions and neighbors whose packets have never arrived remain important failure cases.

## Experimental results

The following are **development-study results**, checked against locally saved episode logs. The manuscript, raw research logs, and trained checkpoints are not included in this public code release. These experiments were not rerun for this README update, and an external reader must obtain or regenerate the artifacts to independently reproduce the numbers.

The main comparison uses **15 held-out MovingAI scenarios**, three map families, **16 agents**, movement durations **1-3 ticks**, and three paired degraded-channel settings: maximum delay/drop probability **(2, 25%), (3, 30%), and (5, 50%)**. Learned headline policies use **three independent training seeds**. Each classical baseline has 45 degraded-channel episodes; the proposed learned method has 135 across its three seeds.

| Method | Task completion | Collision-free completion | Physical conflicts / 1,000 agent-ticks |
|---|---:|---:|---:|
| Classical D* Lite + staleness-blind filter | 15.6% | 13.3% | 43.20 |
| Classical D* Lite + proposed delay-aware filter | 26.7% | 13.3% | 2.57 |
| Classical priority controller + delay-aware filter | 48.9% | 4.4% | 3.99 |
| Adapted planning/RL switcher | 39.3% | 20.0% | 1.85 |
| **Proposed recurrent hybrid + delay-aware filter** | **40.7%** | **14.8%** | **1.42** |

- Changing only the classical controller's filter from staleness-blind to delay-aware lowers conflict exposure **16.8x**.
- Adding learned coordination to the same delay-aware filter raises observed task completion from **26.7% to 40.7%**, reduces conflict exposure **44.7%**, and lowers active waiting from **36.0% to 10.2%**.
- The full hybrid has **30.4x lower conflict exposure** than blind classical D* Lite in this comparison. This is a rate per agent-tick, not a claim of 30.4x greater collision-free completion.

**Interpretation:** Task completion permits episodes with conflicts; collision-free completion requires both completion and zero recorded primary conflicts. The method does not lead every metric. For example, the priority controller completes more tasks, and the adapted switcher has higher collision-free completion. The manuscript reports hierarchical bootstrap intervals; completion intervals overlap, so the point estimates above do not establish statistically significant superiority.

### Evaluation scope and limitations

- All tested methods fail to complete the narrow unknown-maze family in the main study.
- Zero-shot completion deteriorates at 32 and 64 agents; profiling those team sizes does not establish reliable task scalability.
- Reduced broadcast payload can worsen outcomes: communication savings are not a free improvement in safety or completion.
- The abstraction uses static obstacles, cooperative agents, and discrete grid motion. Physical robot dynamics, localization errors, and continuous low-level collision avoidance are outside the implemented model.
- The temporal filter provides empirical risk reduction, not unconditional collision avoidance, completeness, or optimality.

## Quick start

Use Python 3.10+ and a fresh virtual environment. From the repository root:

```bash
cd delay_aware_mapf
python -m pip install -r requirements.txt
python examples/run_synthetic.py
python -m pytest tests -q
```

The synthetic example runs a classical D* Lite controller with the delay-aware filter on CPU using the Python backend. It requires no downloaded maps or pretrained weights. It exercises simulation and evaluation; it is not the trained recurrent policy or a reproduction of the result table.

For the optional C++ backend, training, benchmark data preparation, and checkpoint-based evaluation, follow the [implementation guide](delay_aware_mapf/README.md).

### Verification status

On the latest local release check, the research suite had **35 passing tests and one skipped C++ parity test**, because the compiled backend was unavailable on that workstation. The synthetic example and a one-iteration CPU training smoke run completed. This check does not independently verify full training results, C++ parity, or sanitizer behavior.

The original root-level classical suite had **111 passing tests and three failures** involving paths that leave the goal after first arrival. These existing failures remain unresolved; see the [original project documentation](docs/CLASSICAL_PROJECT.md).

## Repository guide

| Path | Purpose |
|---|---|
| [`delay_aware_mapf/`](delay_aware_mapf/) | Current research implementation, setup guide, and runnable example |
| [`delay_aware_mapf/src/`](delay_aware_mapf/src/) | Simulation, models, training, baselines, and evaluation |
| [`delay_aware_mapf/cpp/`](delay_aware_mapf/cpp/) | Optional C++20/nanobind simulator |
| [`delay_aware_mapf/scripts/`](delay_aware_mapf/scripts/) | Build, data preparation, training orchestration, and experiment tools |
| [`delay_aware_mapf/tests/`](delay_aware_mapf/tests/) | Simulator, learning, filtering, and evaluation checks |
| [`delay_aware_mapf/configs/`](delay_aware_mapf/configs/) | Baseline and ablation definitions; see implementation guide for seed configuration |
| `planning/`, `environment/`, `app/` | Original classical planners, environment, and browser demo |
| [`docs/CLASSICAL_PROJECT.md`](docs/CLASSICAL_PROJECT.md) | Original project's instructions and historical results |

### Branches and project history

**Use `main` for the current public release.** It includes both the original classical project and the delay-aware implementation in separate directories. No branch switching is needed. The older `research/decentralized-async-mapf` branch is retained as historical development work; it is not required to run this release. Git commit history preserves the project's evolution.

## Release and research status

The manuscript is prepared and has not yet been submitted or peer reviewed. Results are experimental findings with the scope described above. The public release contains implementation, tests, selected configurations, and documentation. Manuscripts, reference-paper PDFs, private reviews, similarity reports, credentials, and unpublished experiment artifacts remain excluded.
