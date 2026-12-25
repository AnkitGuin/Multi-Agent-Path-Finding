# tests/reference_async_model.py
"""
Independent Small Reference Transition Model (T05).

Written directly from docs/problem_spec.md (v2.0) using explicit set-based
vertex/edge interval checks rather than copying production simulator internals.
Used for bounded exhaustive verification against py_mapf_sim and vec_mapf_sim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)
NUM_ACTIONS = 5


@dataclass
class RefAgent:
    pos: tuple[int, int]
    dst: tuple[int, int]
    goal: tuple[int, int]
    rem: int = 0
    total_dur: int = 1
    prev_act: int = 4
    reached_goal_once: bool = False
    final_arrival_tick: int = -1


@dataclass
class RefStepResult:
    tick: int
    positions: list[tuple[int, int]]
    destinations: list[tuple[int, int]]
    rem_transit: list[int]
    primary_conflicts: int
    primary_vertex_conflicts: int
    primary_edge_conflicts: int
    primary_collided_agents: list[bool]
    arbitration_cancellations: int
    wall_clip_attempts: int
    rewards: list[float]
    task_completed: bool
    safety_failed: bool
    truncated: bool
    done: bool


class ReferenceAsyncModel:
    """Deliberately simple, specification-driven asynchronous MAPF transition model."""

    def __init__(
        self,
        grid: np.ndarray,
        starts: list[tuple[int, int]],
        goals: list[tuple[int, int]],
        max_ticks: int = 64,
        gamma: float = 0.99,
        terminate_on_collision: bool = False,
        lambda_comm: float = 0.0,
        use_shaping: bool = False,
        r_first_goal: float = 2.0,
        r_team_done: float = 5.0,
        r_collision: float = -5.0,
        c_move: float = -0.02,
        c_wait: float = -0.03,
    ):
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.H, self.W = self.grid.shape
        self.N = len(starts)
        self.max_ticks = int(max_ticks)
        self.gamma = float(gamma)
        self.terminate_on_collision = bool(terminate_on_collision)
        self.lambda_comm = float(lambda_comm)
        self.use_shaping = bool(use_shaping)
        self.r_first_goal = float(r_first_goal)
        self.r_team_done = float(r_team_done)
        self.r_collision = float(r_collision)
        self.c_move = float(c_move)
        self.c_wait = float(c_wait)

        assert len(set(starts)) == self.N, "Starts must be distinct"
        assert len(set(goals)) == self.N, "Goals must be distinct"
        for s, g in zip(starts, goals):
            assert self.grid[s[0], s[1]] == 0, f"Start {s} is on an obstacle"
            assert self.grid[g[0], g[1]] == 0, f"Goal {g} is on an obstacle"

        self.tick = 0
        self.agents = [
            RefAgent(
                pos=tuple(s),
                dst=tuple(s),
                goal=tuple(g),
                rem=0,
                total_dur=1,
                prev_act=4,
                reached_goal_once=(tuple(s) == tuple(g)),
                final_arrival_tick=(0 if tuple(s) == tuple(g) else -1),
            )
            for s, g in zip(starts, goals)
        ]
        self.assert_invariants()

    def assert_invariants(self):
        """Checks state invariants (I1)-(I3) from docs/problem_spec.md."""
        positions = [a.pos for a in self.agents]
        assert len(set(positions)) == self.N, f"(I1) Duplicate anchor positions: {positions}"
        for a in self.agents:
            assert 0 <= a.pos[0] < self.H and 0 <= a.pos[1] < self.W
            assert self.grid[a.pos[0], a.pos[1]] == 0
            if a.rem == 0:
                assert a.dst == a.pos, f"Ready agent has dst != pos: {a}"
            else:
                assert 0 <= a.dst[0] < self.H and 0 <= a.dst[1] < self.W
                assert self.grid[a.dst[0], a.dst[1]] == 0

        pos_set = set(positions)
        claimed_dsts: set[tuple[int, int]] = set()
        claimed_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for a in self.agents:
            if a.rem > 0 and a.dst != a.pos:
                assert a.dst not in pos_set, f"(I2) In-transit dst {a.dst} overlaps anchor pos"
                assert a.dst not in claimed_dsts, f"(I2) Duplicate in-transit dst {a.dst}"
                claimed_dsts.add(a.dst)
                edge = (min(a.pos, a.dst), max(a.pos, a.dst))
                assert edge not in claimed_edges, f"(I3) Duplicate in-transit edge {edge}"
                claimed_edges.add(edge)

    @staticmethod
    def _detect_conflicts(proposals: list[tuple[tuple[int, int], tuple[int, int], int]]):
        """
        proposals[i] = (u_i, v_i, r_i).
        Returns (vertex_pairs, edge_pairs, conflicting_agents_set).
        Each unordered pair (i, j) is classified once: edge_swap takes precedence over vertex.
        """
        N = len(proposals)
        vertex_pairs: set[tuple[int, int]] = set()
        edge_pairs: set[tuple[int, int]] = set()
        conf_agents: set[int] = set()

        for i in range(N):
            u_i, v_i, r_i = proposals[i]
            mov_i = (v_i != u_i)
            holds_src_i = (not mov_i) or (r_i > 1)
            for j in range(i + 1, N):
                u_j, v_j, r_j = proposals[j]
                mov_j = (v_j != u_j)
                holds_src_j = (not mov_j) or (r_j > 1)

                is_edge = mov_i and mov_j and (u_i == v_j) and (v_i == u_j)
                is_vert = (
                    (mov_i and mov_j and v_i == v_j)
                    or (mov_i and holds_src_j and v_i == u_j)
                    or (mov_j and holds_src_i and v_j == u_i)
                    or (holds_src_i and holds_src_j and u_i == u_j)
                )
                if is_edge:
                    edge_pairs.add((i, j))
                    conf_agents.add(i)
                    conf_agents.add(j)
                elif is_vert:
                    vertex_pairs.add((i, j))
                    conf_agents.add(i)
                    conf_agents.add(j)
        return vertex_pairs, edge_pairs, conf_agents

    def step(
        self,
        actions: list[int],
        durations: list[int],
        comm_flags: list[int] | None = None,
    ) -> RefStepResult:
        """
        Executes one tick t -> t+1 with explicit actions & durations for ready agents.
        """
        if comm_flags is None:
            comm_flags = [1] * self.N

        # Phase 2 & 3: Build proposals
        proposals: list[tuple[tuple[int, int], tuple[int, int], int]] = []
        is_new = [False] * self.N
        exec_act = [a.prev_act for a in self.agents]
        tx_flag = [0] * self.N
        wall_clips = 0

        for i, ag in enumerate(self.agents):
            if ag.rem == 0:
                is_new[i] = True
                tx_flag[i] = 1 if comm_flags[i] != 0 else 0
                a = int(actions[i])
                if a < 0 or a >= NUM_ACTIONS:
                    a = 4
                ny, nx = ag.pos[0] + DY[a], ag.pos[1] + DX[a]
                if a != 4 and (not (0 <= ny < self.H and 0 <= nx < self.W) or self.grid[ny, nx] == 1):
                    wall_clips += 1
                    a = 4
                    ny, nx = ag.pos
                dur = 1 if a == 4 else max(1, int(durations[i]))
                exec_act[i] = a
                proposals.append((ag.pos, (ny, nx), dur))
            else:
                is_new[i] = False
                proposals.append((ag.pos, ag.dst, ag.rem))

        # Phase 4: Primary conflict detection BEFORE cancellation
        v_pairs, e_pairs, primary_conf_set = self._detect_conflicts(proposals)
        primary_v = len(v_pairs)
        primary_e = len(e_pairs)
        primary_total = primary_v + primary_e
        primary_collided = [i in primary_conf_set for i in range(self.N)]

        if self.terminate_on_collision and primary_total > 0:
            self.tick += 1
            rewards = [
                (self.r_collision if primary_collided[i] else 0.0)
                - (self.lambda_comm if tx_flag[i] else 0.0)
                for i in range(self.N)
            ]
            return RefStepResult(
                tick=self.tick,
                positions=[a.pos for a in self.agents],
                destinations=[a.dst for a in self.agents],
                rem_transit=[a.rem for a in self.agents],
                primary_conflicts=primary_total,
                primary_vertex_conflicts=primary_v,
                primary_edge_conflicts=primary_e,
                primary_collided_agents=primary_collided,
                arbitration_cancellations=0,
                wall_clip_attempts=wall_clips,
                rewards=rewards,
                task_completed=False,
                safety_failed=True,
                truncated=False,
                done=True,
            )

        # Fixed-point cancellation cascade
        cancelled = [False] * self.N
        while True:
            _, _, conf_now = self._detect_conflicts(proposals)
            if not conf_now:
                break
            changed = False
            for i in conf_now:
                u_i, v_i, _ = proposals[i]
                if is_new[i] and v_i != u_i:
                    proposals[i] = (u_i, u_i, 1)
                    exec_act[i] = 4
                    if not cancelled[i]:
                        cancelled[i] = True
                    changed = True
            assert changed, f"Conflict among non-new moves detected (invariant broken): {proposals}"

        arb_cancels = sum(1 for c in cancelled if c)

        # Phase 5: Advance kinematics, rewards, and goal tracking
        self.tick += 1
        rewards = [0.0] * self.N
        for i, ag in enumerate(self.agents):
            u_i, v_i, r_i = proposals[i]
            was_idle_at_goal = (ag.pos == ag.goal and ag.rem == 0 and v_i == ag.pos)
            r_val = 0.0 if was_idle_at_goal else (self.c_wait if exec_act[i] == 4 else self.c_move)
            if tx_flag[i] and self.lambda_comm > 0.0:
                r_val -= self.lambda_comm
            if primary_collided[i]:
                r_val += self.r_collision

            if is_new[i]:
                ag.total_dur = r_i
                ag.prev_act = exec_act[i]
            ag.dst = v_i
            ag.rem = r_i - 1
            if ag.rem == 0:
                ag.pos = ag.dst
                if (not ag.reached_goal_once) and ag.pos == ag.goal:
                    ag.reached_goal_once = True
                    r_val += self.r_first_goal

            if ag.pos == ag.goal and ag.rem == 0:
                if ag.final_arrival_tick == -1:
                    ag.final_arrival_tick = self.tick
            else:
                ag.final_arrival_tick = -1

            rewards[i] = r_val

        self.assert_invariants()

        # Phase 6: Termination vs Truncation
        task_completed = all(a.pos == a.goal and a.rem == 0 for a in self.agents)
        if task_completed:
            for i in range(self.N):
                rewards[i] += self.r_team_done
        truncated = (not task_completed) and (self.tick >= self.max_ticks)
        done = task_completed or truncated

        return RefStepResult(
            tick=self.tick,
            positions=[a.pos for a in self.agents],
            destinations=[a.dst for a in self.agents],
            rem_transit=[a.rem for a in self.agents],
            primary_conflicts=primary_total,
            primary_vertex_conflicts=primary_v,
            primary_edge_conflicts=primary_e,
            primary_collided_agents=primary_collided,
            arbitration_cancellations=arb_cancels,
            wall_clip_attempts=wall_clips,
            rewards=rewards,
            task_completed=task_completed,
            safety_failed=False,
            truncated=truncated,
            done=done,
        )

    def final_arrival_soc(self) -> int:
        assert all(a.final_arrival_tick >= 0 for a in self.agents), "Not all agents at goal"
        return sum(a.final_arrival_tick for a in self.agents)
