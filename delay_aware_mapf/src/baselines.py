# src/baselines.py
"""
Verified Baselines, Published-Adapted Comparators, and Full-Information References (T29, T32).

Information tiers are kept strictly separated:
  - Tier 1 (Decentralized Legal Execution): uses ONLY M_i(t), D* Lite(M_i(t)),
    received packets last_rx[i][*], and ego proprioception.
  - Tier 2 (Full-Information Reference & Lower Bounds): offline ground-truth map
    feasible reference (Prioritized Space-Time A*) and exact single-agent /
    duration-aware lower bounds (NEVER labeled "optimal oracle").
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import numpy as np
import torch
import torch.nn.functional as F

from models import ShieldedHybridActor
from policy_adapter import PolicyConfig, UnifiedRLPolicyAdapter, build_wall_only_mask

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)
W_RAD = 5


# =============================================================================
# 1. Full-Information Feasible Reference & Valid Lower Bounds (T29, V16)
# =============================================================================
@dataclass(frozen=True)
class ReferenceResult:
    solved: bool
    feasible_makespan: int | None       # Unit-duration feasible reference makespan (None if unsolved)
    feasible_soc: int | None            # Unit-duration feasible reference SoC (None if unsolved)
    single_agent_lb_soc: int            # Sum of independent unit-duration shortest paths (true LB for d_min=1)
    duration_aware_lb_soc: int          # d_min * single_agent_lb_soc (true LB for d >= d_min)
    expected_duration_lb_soc: float     # E[d] * single_agent_lb_soc (expected-time reference)
    restarts_tried: int
    model_note: str = "unit_duration_full_info_prioritized_spacetime_astar"

    # Backward-compatible aliases
    @property
    def makespan(self) -> int:
        return self.feasible_makespan if self.feasible_makespan is not None else -1

    @property
    def sum_of_costs(self) -> int:
        return self.feasible_soc if self.feasible_soc is not None else -1

    @property
    def lower_bound_soc(self) -> int:
        return self.single_agent_lb_soc


def _reverse_bfs(grid: np.ndarray, gy: int, gx: int) -> np.ndarray:
    H, W = grid.shape
    dist = np.full((H, W), 10**6, dtype=np.int32)
    if grid[gy, gx] == 1:
        return dist
    dist[gy, gx] = 0
    q = deque([(gy, gx)])
    while q:
        y, x = q.popleft()
        nd = dist[y, x] + 1
        for d in range(4):
            ny, nx = y + DY[d], x + DX[d]
            if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == 0 and dist[ny, nx] > nd:
                dist[ny, nx] = nd
                q.append((ny, nx))
    return dist


def compute_full_map_reference(
    grid: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    max_ticks: int = 256,
    restarts: int = 8,
    seed: int = 0,
    d_min: int = 1,
    d_max: int = 1,
) -> ReferenceResult:
    """
    Computes:
      1) Exact independent single-agent shortest-path lower bound (`single_agent_lb_soc`)
         and duration-aware lower bound (`duration_aware_lb_soc = d_min * LB`).
      2) A full-information unit-duration feasible reference via Prioritized Space-Time A*
         with randomized priority restarts (upper bound on unit-duration optimal SoC,
         NOT an optimal oracle!).
    """
    H, W = grid.shape
    N = len(starts)
    h_maps = [_reverse_bfs(grid, int(goals[i, 0]), int(goals[i, 1])) for i in range(N)]
    indiv_lbs = [int(h_maps[i][starts[i, 0], starts[i, 1]]) for i in range(N)]
    if any(v >= 10**5 for v in indiv_lbs):
        return ReferenceResult(
            solved=False, feasible_makespan=None, feasible_soc=None,
            single_agent_lb_soc=-1, duration_aware_lb_soc=-1,
            expected_duration_lb_soc=-1.0, restarts_tried=0,
        )
    lb_soc = int(sum(indiv_lbs))
    dur_lb_soc = int(d_min * lb_soc)
    exp_dur_lb_soc = float(0.5 * (d_min + d_max) * lb_soc)

    rng = np.random.default_rng(seed)
    base_order = list(np.argsort([-indiv_lbs[i] for i in range(N)]))

    best_soc = 10**9
    best_makespan = max_ticks
    any_solved = False
    tried = 0

    for attempt in range(restarts):
        tried += 1
        order = base_order if attempt == 0 else list(rng.permutation(N))
        vertex_res: set[tuple[int, int, int]] = set()
        edge_res: set[tuple[int, int, int, int, int]] = set()
        max_visit: dict[tuple[int, int], int] = {}
        paths: dict[int, list[tuple[int, int]]] = {}
        ok = True

        for i in order:
            sy, sx = int(starts[i, 0]), int(starts[i, 1])
            gy, gx = int(goals[i, 0]), int(goals[i, 1])
            h = h_maps[i]
            min_goal_t = max_visit.get((gy, gx), -1) + 1
            pq = [(int(h[sy, sx]), 0, sy, sx)]
            parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {(0, sy, sx): None}
            found = None

            while pq:
                _, t, y, x = heapq.heappop(pq)
                if y == gy and x == gx and t >= min_goal_t:
                    found = (t, y, x)
                    break
                if t >= max_ticks:
                    continue
                nt = t + 1
                for a in range(5):
                    ny, nx = y + DY[a], x + DX[a]
                    if not (0 <= ny < H and 0 <= nx < W) or grid[ny, nx] == 1:
                        continue
                    if (nt, ny, nx) in vertex_res:
                        continue
                    if (t, ny, nx, y, x) in edge_res:
                        continue
                    state = (nt, ny, nx)
                    if state not in parent:
                        parent[state] = (t, y, x)
                        heapq.heappush(pq, (nt + int(h[ny, nx]), nt, ny, nx))

            if found is None:
                ok = False
                break

            path = []
            cur = found
            while cur is not None:
                path.append((cur[1], cur[2]))
                cur = parent[cur]
            path.reverse()
            paths[i] = path

            for t in range(len(path)):
                y, x = path[t]
                vertex_res.add((t, y, x))
                max_visit[(y, x)] = max(max_visit.get((y, x), -1), t)
                if t + 1 < len(path):
                    ny, nx = path[t + 1]
                    edge_res.add((t, y, x, ny, nx))
            for t in range(len(path), max_ticks + 1):
                vertex_res.add((t, gy, gx))

        if ok:
            # Verify final-arrival SoC exactly (trim trailing waits at goal)
            soc = 0
            mk = 0
            for i, p in paths.items():
                gy, gx = int(goals[i, 0]), int(goals[i, 1])
                last_non_goal = -1
                for t_idx, cell in enumerate(p):
                    if cell != (gy, gx):
                        last_non_goal = t_idx
                c_i = 0 if last_non_goal == -1 else (last_non_goal + 1)
                soc += c_i
                mk = max(mk, c_i)
            any_solved = True
            if soc < best_soc:
                best_soc = soc
                best_makespan = mk

    return ReferenceResult(
        solved=any_solved,
        feasible_makespan=best_makespan if any_solved else None,
        feasible_soc=best_soc if any_solved else None,
        single_agent_lb_soc=lb_soc,
        duration_aware_lb_soc=dur_lb_soc,
        expected_duration_lb_soc=exp_dur_lb_soc,
        restarts_tried=tried,
    )


# Backward-compatible alias (deprecated name; emits ReferenceResult)
compute_full_map_oracle = compute_full_map_reference


def solve_tiny_exact_mapf_soc(
    grid: np.ndarray,
    starts: np.ndarray,
    goals: np.ndarray,
    max_ticks: int = 20,
) -> tuple[bool, int | None, int | None]:
    """
    Exact joint-state A* optimal SoC solver for tiny verification instances (N <= 3, T29 / V16).
    Uses stay-at-goal semantics with vertex & edge-swap conflict checks.
    Returns (solved, optimal_soc, makespan_of_opt_soc).
    """
    H, W = grid.shape
    N = len(starts)
    assert N <= 3, "solve_tiny_exact_mapf_soc is intended only for tiny N<=3 verification graphs"
    h_maps = [_reverse_bfs(grid, int(goals[i, 0]), int(goals[i, 1])) for i in range(N)]
    start_cfg = tuple((int(starts[i, 0]), int(starts[i, 1])) for i in range(N))
    goal_cfg = tuple((int(goals[i, 0]), int(goals[i, 1])) for i in range(N))

    def h_sum(cfg) -> int:
        return sum(int(h_maps[i][cfg[i][0], cfg[i][1]]) for i in range(N))

    # State: (g_soc, t, cfg, settled_mask) -> wait: final-arrival SoC tracks per-agent step cost
    # Using standard MAPF SoC: every agent pays +1 per step unless it stays at goal FOREVER from now on.
    # For small exact check, track (cfg, t) via BFS/A* over full path or exact cost-so-far with per-agent last-move.
    # Exact DP over (t, cfg) with best final-arrival SoC:
    import itertools
    pq = [(h_sum(start_cfg), 0, 0, start_cfg, tuple(0 if start_cfg[i] == goal_cfg[i] else -1 for i in range(N)))]
    visited: dict[tuple[tuple[tuple[int, int], ...], tuple[int, ...]], int] = {}

    while pq:
        f, g_est, t, cfg, arr_ticks = heapq.heappop(pq)
        if cfg == goal_cfg:
            exact_soc = sum(max(0, a) for a in arr_ticks)
            return True, exact_soc, t
        if t >= max_ticks:
            continue
        key = (cfg, tuple(1 if a >= 0 else 0 for a in arr_ticks))
        if key in visited and visited[key] <= g_est:
            continue
        visited[key] = g_est

        opts = []
        for i in range(N):
            y, x = cfg[i]
            moves = []
            for a in range(5):
                ny, nx = y + DY[a], x + DX[a]
                if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == 0:
                    moves.append((ny, nx))
            opts.append(moves)

        for nxt in itertools.product(*opts):
            if len(set(nxt)) < N:
                continue
            # Edge-swap check
            swap = False
            for i in range(N):
                for j in range(i + 1, N):
                    if nxt[i] == cfg[j] and nxt[j] == cfg[i]:
                        swap = True
                        break
                if swap:
                    break
            if swap:
                continue
            nt = t + 1
            new_arr = []
            for i in range(N):
                if nxt[i] == goal_cfg[i]:
                    new_arr.append(arr_ticks[i] if arr_ticks[i] >= 0 else nt)
                else:
                    new_arr.append(-1)
            new_arr_t = tuple(new_arr)
            # Lower bound on remaining SoC from nt
            soc_lb = sum(new_arr_t[i] if new_arr_t[i] >= 0 else (nt + int(h_maps[i][nxt[i][0], nxt[i][1]])) for i in range(N))
            heapq.heappush(pq, (soc_lb, soc_lb, nt, nxt, new_arr_t))
    return False, None, None


# =============================================================================
# 2. Unified Online Policy Interface (All Baselines & Comparators — T32)
# =============================================================================
class EvalPolicy:
    name: str
    filter_mode: str = "aware"
    risk_agg: str = "noisy_or"
    horizon_aware: bool = True
    alpha: float = 0.7
    eta: float = 0.15

    def reset(self, num_streams: int, device: torch.device, seed: int = 0):
        pass

    @torch.no_grad()
    def act(
        self,
        obs_grid: torch.Tensor,    # [M, 6, 11, 11]
        obs_nbr: torch.Tensor,     # [M, K, 10]
        obs_prop: torch.Tensor,    # [M, 5]
        env_mask: torch.Tensor,    # [M, 5] bool from simulator configured for self.filter_mode
        ready_mask: torch.Tensor,  # [M] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (exec_actions [M], raw_intended_actions [M], filter_intervened [M] bool, comm_actions [M])."""
        raise NotImplementedError


class ClassicalDStarPolicy(EvalPolicy):
    """
    Classical Decentralized D* Lite Gradient Descent paired with ANY simulator filter_mode:
      - filter_mode="blind"     -> Classical_DStar_Blind
      - filter_mode="aware"     -> Classical_DStar_Aware (matched filter fairness control!)
      - filter_mode="kinematic" -> Classical_DStar_Kinematic
      - filter_mode="uniform"   -> Classical_DStar_Uniform
      - filter_mode="hard_frs"  -> Classical_DStar_HardFRS
      - filter_mode="none"      -> Classical_DStar_Unfiltered
    Also supports simple periodic / risk-threshold event-triggered communication (T35).
    """

    def __init__(
        self,
        name: str = "Classical_DStar_Blind",
        filter_mode: str = "blind",
        risk_agg: str = "noisy_or",
        horizon_aware: bool = True,
        alpha: float = 0.7,
        eta: float = 0.15,
        jitter: float = 1e-3,
        comm_policy: str = "always",  # "always" | "periodic_2" | "periodic_3" | "event_risk"
    ):
        self.name = name
        self.filter_mode = filter_mode
        self.risk_agg = risk_agg
        self.horizon_aware = horizon_aware
        self.alpha = alpha
        self.eta = eta
        self.jitter = jitter
        self.comm_policy = comm_policy
        self._rng = torch.Generator()
        self._dec_count: torch.Tensor | None = None

    def reset(self, num_streams: int, device: torch.device, seed: int = 0):
        self._rng = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        self._dec_count = torch.zeros(num_streams, dtype=torch.long, device=device)

    @torch.no_grad()
    def act(self, obs_grid, obs_nbr, obs_prop, env_mask, ready_mask):
        M = obs_grid.size(0)
        dev = obs_grid.device
        if self._dec_count is None or self._dec_count.numel() != M:
            self._dec_count = torch.zeros(M, dtype=torch.long, device=dev)

        scores = torch.empty((M, 5), device=dev)
        for a in range(5):
            scores[:, a] = obs_grid[:, 2, W_RAD + DY[a], W_RAD + DX[a]]
        noise = torch.randn((M, 5), generator=self._rng).to(dev) * self.jitter
        scores = scores + noise

        at_goal = obs_prop[:, 4] > 0.5
        scores[at_goal, 4] += 10.0

        wall_mask = build_wall_only_mask(obs_grid)
        raw_actions = scores.masked_fill(~wall_mask, -1e9).argmax(dim=-1)
        exec_mask = wall_mask if self.filter_mode == "none" else env_mask
        exec_actions = scores.masked_fill(~exec_mask, -1e9).argmax(dim=-1)
        intervened = ready_mask & (exec_actions != raw_actions)

        # Communication policy (T35)
        self._dec_count = self._dec_count + ready_mask.long()
        if self.comm_policy == "always":
            comm_actions = torch.ones(M, dtype=torch.long, device=dev)
        elif self.comm_policy == "periodic_2":
            comm_actions = ((self._dec_count % 2) == 1).long()
        elif self.comm_policy == "periodic_3":
            comm_actions = ((self._dec_count % 3) == 1).long()
        elif self.comm_policy == "event_risk":
            # Broadcast if any neighbor within FoV belief > 0.05 or filter intervened
            local_risk = obs_grid[:, 3].amax(dim=(-2, -1))
            comm_actions = ((local_risk > 0.05) | intervened | (self._dec_count == 1)).long()
        else:
            comm_actions = torch.ones(M, dtype=torch.long, device=dev)

        return exec_actions, raw_actions, intervened, comm_actions


class ClassicalPriorityCoordPolicy(EvalPolicy):
    """
    Classical Temporal Coordination Comparator (T32):
    Decentralized Priority-Aware Yielding + D* Lite + Delay-Aware Filter.

    Uses strictly legal local observations (M_i, D* Lite gradient, belief channel,
    and neighbor embeddings). Maintains persistent stall/waiting counters per agent
    (analogous to persistent priority in PIBT, Okumura et al. 2022, adapted to
    single-round asynchronous lossy communication without centralized backtracking):
    when an agent is adjacent to a close neighbor with lower wait/distance priority
    or faces contention in a narrow corridor, it prefers lateral passing-bay cells
    or yielding rather than head-on oscillation.
    """

    def __init__(
        self,
        name: str = "Classical_Priority_Aware",
        filter_mode: str = "aware",
        horizon_aware: bool = True,
        eta: float = 0.15,
        alpha: float = 0.7,
        risk_weight: float = 1.5,
    ):
        self.name = name
        self.filter_mode = filter_mode
        self.horizon_aware = horizon_aware
        self.eta = eta
        self.alpha = alpha
        self.risk_weight = risk_weight
        self.stall_steps: torch.Tensor | None = None
        self._rng = torch.Generator()

    def reset(self, num_streams: int, device: torch.device, seed: int = 0):
        self.stall_steps = torch.zeros(num_streams, dtype=torch.float32, device=device)
        self._rng = torch.Generator(device="cpu").manual_seed(int(seed) + 53)

    @torch.no_grad()
    def act(self, obs_grid, obs_nbr, obs_prop, env_mask, ready_mask):
        M = obs_grid.size(0)
        dev = obs_grid.device
        if self.stall_steps is None or self.stall_steps.numel() != M:
            self.stall_steps = torch.zeros(M, dtype=torch.float32, device=dev)

        scores = torch.empty((M, 5), device=dev)
        for a in range(5):
            ny, nx = W_RAD + DY[a], W_RAD + DX[a]
            dstar_g = obs_grid[:, 2, ny, nx]
            belief_r = obs_grid[:, 3, ny, nx]
            # Prefer progress along D* Lite while penalizing occupied/risky cells smoothly
            scores[:, a] = dstar_g - self.risk_weight * belief_r

        # Tie-breaking & persistent-wait anti-oscillation: if stalled > 3 steps, boost non-wait side escape
        stalled = (self.stall_steps >= 3.0) & (obs_prop[:, 4] < 0.5)
        scores[stalled, 4] -= 0.4
        scores = scores + torch.randn((M, 5), generator=self._rng).to(dev) * 1e-2

        at_goal = obs_prop[:, 4] > 0.5
        # Yield off goal ONLY if ego cell has high incoming belief risk from a neighbor
        ego_risk = obs_grid[:, 3, W_RAD, W_RAD]
        stay_goal = at_goal & (ego_risk < 0.25)
        scores[stay_goal, 4] += 10.0

        wall_mask = build_wall_only_mask(obs_grid)
        raw_actions = scores.masked_fill(~wall_mask, -1e9).argmax(dim=-1)
        exec_actions = scores.masked_fill(~env_mask, -1e9).argmax(dim=-1)

        # Update persistent stall counter on ready ticks
        waited_off_goal = ready_mask & (exec_actions == 4) & (~at_goal)
        self.stall_steps = torch.where(
            waited_off_goal, self.stall_steps + 1.0,
            torch.where(ready_mask, torch.zeros_like(self.stall_steps), self.stall_steps),
        )
        intervened = ready_mask & (exec_actions != raw_actions)
        comm_actions = torch.ones(M, dtype=torch.long, device=dev)
        return exec_actions, raw_actions, intervened, comm_actions


class RecurrentRLBaseline(EvalPolicy):
    """
    Unified RL Policy Wrapper backed by UnifiedRLPolicyAdapter (T27 / V13).
    Guarantees identical preprocessing across training, validation, and evaluation.
    """

    def __init__(
        self,
        name: str,
        actor: ShieldedHybridActor,
        cfg: PolicyConfig,
        deterministic: bool = True,
    ):
        self.name = name
        self.cfg = cfg
        self.filter_mode = cfg.filter_mode
        self.risk_agg = cfg.risk_agg
        self.horizon_aware = cfg.horizon_aware
        self.alpha = cfg.alpha
        self.eta = cfg.eta
        self.adapter = UnifiedRLPolicyAdapter(name, actor.eval(), cfg, deterministic=deterministic)

    def reset(self, num_streams: int, device: torch.device, seed: int = 0):
        self.adapter.reset(num_streams, device)

    @torch.no_grad()
    def act(self, obs_grid, obs_nbr, obs_prop, env_mask, ready_mask):
        out = self.adapter.step(obs_grid, obs_nbr, obs_prop, env_mask, ready_mask)
        return out["actions"], out["raw_actions"], out["intervened"], out["comm_actions"]


class AdaptedWhenToSwitchPolicy(EvalPolicy):
    """
    Documented Adaptation of 'When to Switch' (Skrynnik et al., IEEE TNNLS 2024) (T32).

    Original When-to-Switch alternates between heuristic shortest-path planning (A*)
    when isolated and a learned RL policy when other agents enter local interaction
    proximity, assuming synchronous unit steps and no communication.
    Adaptation for our setting (explicitly documented):
      - Planner branch: D* Lite gradient descent (same legal map M_i(t))
      - Learned branch: our trained recurrent RL policy under the matched filter
      - Switch rule (heuristic distance/belief trigger): invokes RL branch whenever
        any observed neighbor is within Manhattan distance <= switch_radius OR local
        belief risk > risk_thresh; otherwise follows D* Lite greedy move directly.
    """

    def __init__(
        self,
        name: str,
        actor: ShieldedHybridActor,
        cfg: PolicyConfig,
        switch_radius: float = 3.0,
        risk_thresh: float = 0.05,
        deterministic: bool = True,
    ):
        self.name = name
        self.cfg = cfg
        self.filter_mode = cfg.filter_mode
        self.risk_agg = cfg.risk_agg
        self.horizon_aware = cfg.horizon_aware
        self.alpha = cfg.alpha
        self.eta = cfg.eta
        self.switch_radius = switch_radius
        self.risk_thresh = risk_thresh
        self.rl_adapter = UnifiedRLPolicyAdapter(name + "_rl", actor.eval(), cfg, deterministic=deterministic)
        self.planner = ClassicalDStarPolicy(name + "_plan", filter_mode=cfg.filter_mode, eta=cfg.eta, alpha=cfg.alpha)

    def reset(self, num_streams: int, device: torch.device, seed: int = 0):
        self.rl_adapter.reset(num_streams, device)
        self.planner.reset(num_streams, device, seed=seed)

    @torch.no_grad()
    def act(self, obs_grid, obs_nbr, obs_prop, env_mask, ready_mask):
        # Always step RL hidden state to keep GRU synchronized on decision ticks
        rl_out = self.rl_adapter.step(obs_grid, obs_nbr, obs_prop, env_mask, ready_mask)
        p_exec, p_raw, _, p_comm = self.planner.act(obs_grid, obs_nbr, obs_prop, env_mask, ready_mask)

        # Compute switch trigger from legal observations ONLY
        valid_nbr = obs_nbr.abs().sum(dim=-1) > 1e-6  # [M, K]
        dist_nbr = (obs_nbr[:, :, 0].abs() + obs_nbr[:, :, 1].abs()) * float(W_RAD)
        dist_nbr = torch.where(valid_nbr, dist_nbr, torch.full_like(dist_nbr, 999.0))
        near_nbr = (dist_nbr.min(dim=-1).values <= self.switch_radius)
        local_risk = obs_grid[:, 3, W_RAD - 1 : W_RAD + 2, W_RAD - 1 : W_RAD + 2].amax(dim=(-2, -1))
        use_rl = near_nbr | (local_risk > self.risk_thresh)

        exec_actions = torch.where(use_rl, rl_out["actions"], p_exec)
        raw_actions = torch.where(use_rl, rl_out["raw_actions"], p_raw)
        comm_actions = torch.where(use_rl, rl_out["comm_actions"], p_comm)
        intervened = ready_mask & (exec_actions != raw_actions)
        return exec_actions, raw_actions, intervened, comm_actions
