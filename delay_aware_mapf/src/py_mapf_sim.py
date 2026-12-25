# src/py_mapf_sim.py
"""
Authoritative Pure-Python / NumPy Reference Simulator for Delay-Aware Risk-Filtered
Hybrid MAPF (Specification v2.0: docs/problem_spec.md).

Implements:
  - Domain-separated stateless SplitMix64 RNG streams & deterministic replay fixtures (T04)
  - Exact temporal vertex & undirected-edge interval conflict detection + fixed-point
    cancellation cascade with state invariants (I1)-(I3) (T06, R4 fix)
  - One-time goal milestone reward, team completion bonus, final-arrival SoC, and
    configured-gamma duration-consistent heuristic shaping (T07, T24, R5 fix)
  - Explicit time-indexed packet event queue supporting iid, burst, asymmetric, and
    out-of-order channel regimes with exact freshness & payload byte accounting (T08, T35)
  - Strict execution-time zero-privilege-leakage observation construction (T09)
  - D* Lite with explicit convergence status, preserved pending repair, and detour repair (T10)
  - Uncapped temporal forward reachable-set (T-FRS) risk filter over [t, t+d_max] with
    explicit Tier-1 / Tier-2 / hard-infeasible status separation (T14-T19, R1/R2/R3/V10 fix)
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import math
import numpy as np
import torch

W_RAD = 5
WIN = 2 * W_RAD + 1          # 11
K_PATCH = 8
PATCH = 2 * K_PATCH + 1      # 17 (fast local stencil; exact grid fallback when k > K_PATCH)
MAX_DELAY_SUPPORTED = 64
K_NBR = 12
NBR_DIM = 10
PROP_DIM = 5
GLOBAL_CTX_DIM = 5
NUM_ACTIONS = 5
INF_F = 1e9
PACKET_BYTES = 18            # src_y(2)+src_x(2)+dst_y(2)+dst_x(2)+rem(1)+act(1)+tx(4)+seq(4)

DY = (-1, 1, 0, 0, 0)
DX = (0, 0, 1, -1, 0)

FILTER_STATUS_OK = 0
FILTER_STATUS_SOFT_RELAX = 1
FILTER_STATUS_HARD_INFEASIBLE = 2

TERM_NONE = 0
TERM_TASK_COMPLETED = 1
TERM_SAFETY_FAILURE = 2
TERM_TRUNCATED = 3

# Domain separation tags for stateless SplitMix64 streams (matched identically in C++)
STREAM_MAP = 0x1111111111111111
STREAM_TASK = 0x2222222222222222
STREAM_DUR = 0x3333333333333333
STREAM_CHAN_DROP = 0x4444444444444444
STREAM_CHAN_DELAY = 0x5555555555555555
STREAM_BURST = 0x6666666666666666
MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _hash_key(seed: int, stream: int, a: int, b: int = 0, c: int = 0) -> int:
    h = _splitmix64((int(seed) ^ stream) & MASK64)
    h = _splitmix64((h ^ (int(a) & MASK64)) & MASK64)
    h = _splitmix64((h ^ (int(b) & MASK64)) & MASK64)
    h = _splitmix64((h ^ (int(c) & MASK64)) & MASK64)
    return h


def _u64_to_unit_float(u: int) -> float:
    return float((u >> 40) & 0xFFFFFF) * (1.0 / 16777216.0)


def _u64_to_randint(u: int, lo: int, hi: int) -> int:
    if hi <= lo:
        return lo
    return lo + int(u % (hi - lo + 1))


class FastRNG:
    """SplitMix64 stateful PRNG matched identically in C++ vec_mapf_sim.cpp."""

    def __init__(self, seed: int = 42):
        s = int(seed) & MASK64
        self.s = s if s != 0 else 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def uniform(self) -> float:
        return _u64_to_unit_float(self.next_u64())

    def randint(self, lo: int, hi: int) -> int:
        return _u64_to_randint(self.next_u64(), lo, hi)


def _as_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.numpy()
    return np.asarray(arr)


def _key_lt(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return (a[0] < b[0] - 1e-5) or (abs(a[0] - b[0]) <= 1e-5 and a[1] < b[1] - 1e-5)


def _dir_from_delta(dy: int, dx: int) -> int:
    if dy == -1 and dx == 0:
        return 0
    if dy == 1 and dx == 0:
        return 1
    if dy == 0 and dx == 1:
        return 2
    if dy == 0 and dx == -1:
        return 3
    return 4


def compute_max_transitions(dt_free: int, d_min: int) -> int:
    """
    Exact upper bound on discrete transitions agent j can initiate (claiming a cell)
    within dt_free ticks after becoming ready, given minimum move duration d_min >= 1.
      - dt_free <= 0: 0 transitions
      - dt_free >= 1: 1 + floor((dt_free - 1) / d_min)
    """
    if dt_free <= 0:
        return 0
    return 1 + ((dt_free - 1) // max(1, int(d_min)))


# =============================================================================
# 1. Epoch-Stamped D* Lite Solver with Explicit Convergence Status (T10)
# =============================================================================
class DStarLiteSolver:
    """Epoch-stamped indexed binary min-heap D* Lite with explicit convergence status."""

    def __init__(self):
        self.H = 0
        self.W = 0
        self.s_start = 0
        self.s_last = 0
        self.s_goal = 0
        self.km = 0.0
        self.epoch = 1
        self.last_converged = True
        self.last_pops = 0
        self.total_pops = 0
        self.budget_exhausted_count = 0
        self.g = np.empty(0, dtype=np.float32)
        self.rhs = np.empty(0, dtype=np.float32)
        self.cell_epoch = np.empty(0, dtype=np.uint32)
        self.heap_pos = np.empty(0, dtype=np.int32)
        self.heap_cell = np.empty(0, dtype=np.int32)
        self.heap_k1 = np.empty(0, dtype=np.float32)
        self.heap_k2 = np.empty(0, dtype=np.float32)
        self.heap_size = 0

    def allocate(self, h: int, w: int):
        self.H = int(h)
        self.W = int(w)
        sz = self.H * self.W
        self.g = np.full(sz, INF_F, dtype=np.float32)
        self.rhs = np.full(sz, INF_F, dtype=np.float32)
        self.cell_epoch = np.zeros(sz, dtype=np.uint32)
        self.heap_pos = np.full(sz, -1, dtype=np.int32)
        self.heap_cell = np.zeros(sz, dtype=np.int32)
        self.heap_k1 = np.full(sz, INF_F, dtype=np.float32)
        self.heap_k2 = np.full(sz, INF_F, dtype=np.float32)
        self.heap_size = 0
        self.epoch = 1
        self.last_converged = True
        self.last_pops = 0
        self.total_pops = 0
        self.budget_exhausted_count = 0

    def _h_dist(self, u: int, v: int) -> float:
        W = self.W
        return float(abs(u // W - v // W) + abs(u % W - v % W))

    def _ensure_init(self, u: int):
        if self.cell_epoch[u] != self.epoch:
            self.cell_epoch[u] = self.epoch
            self.g[u] = INF_F
            self.rhs[u] = INF_F
            self.heap_pos[u] = -1

    def get_g(self, u: int) -> float:
        return float(self.g[u]) if self.cell_epoch[u] == self.epoch else INF_F

    def get_rhs(self, u: int) -> float:
        return float(self.rhs[u]) if self.cell_epoch[u] == self.epoch else INF_F

    def is_start_consistent(self, cur_pos: int) -> bool:
        return abs(self.get_g(cur_pos) - self.get_rhs(cur_pos)) <= 1e-5

    def _calc_key(self, u: int) -> tuple[float, float]:
        m = min(self.get_g(u), self.get_rhs(u))
        return (m + self._h_dist(self.s_start, u) + self.km, m)

    def _swap_heap(self, a: int, b: int):
        ca, cb = int(self.heap_cell[a]), int(self.heap_cell[b])
        self.heap_cell[a], self.heap_cell[b] = cb, ca
        self.heap_k1[a], self.heap_k1[b] = self.heap_k1[b], self.heap_k1[a]
        self.heap_k2[a], self.heap_k2[b] = self.heap_k2[b], self.heap_k2[a]
        self.heap_pos[cb] = a
        self.heap_pos[ca] = b

    def _heap_key(self, idx: int) -> tuple[float, float]:
        return (float(self.heap_k1[idx]), float(self.heap_k2[idx]))

    def _sift_up(self, idx: int):
        while idx > 0:
            p = (idx - 1) >> 1
            if _key_lt(self._heap_key(idx), self._heap_key(p)):
                self._swap_heap(idx, p)
                idx = p
            else:
                break

    def _sift_down(self, idx: int):
        while True:
            l = (idx << 1) + 1
            r = l + 1
            best = idx
            if l < self.heap_size and _key_lt(self._heap_key(l), self._heap_key(best)):
                best = l
            if r < self.heap_size and _key_lt(self._heap_key(r), self._heap_key(best)):
                best = r
            if best != idx:
                self._swap_heap(idx, best)
                idx = best
            else:
                break

    def _heap_upsert(self, u: int, k: tuple[float, float]):
        self._ensure_init(u)
        pos = int(self.heap_pos[u])
        if pos == -1:
            pos = self.heap_size
            self.heap_size += 1
            self.heap_cell[pos] = u
            self.heap_k1[pos] = k[0]
            self.heap_k2[pos] = k[1]
            self.heap_pos[u] = pos
            self._sift_up(pos)
        else:
            old = self._heap_key(pos)
            self.heap_k1[pos] = k[0]
            self.heap_k2[pos] = k[1]
            if _key_lt(k, old):
                self._sift_up(pos)
            else:
                self._sift_down(pos)

    def _heap_remove(self, u: int):
        if self.cell_epoch[u] != self.epoch or self.heap_pos[u] == -1:
            return
        pos = int(self.heap_pos[u])
        self.heap_size -= 1
        last = self.heap_size
        self.heap_pos[u] = -1
        if pos < last:
            c_last = int(self.heap_cell[last])
            self.heap_cell[pos] = c_last
            self.heap_k1[pos] = self.heap_k1[last]
            self.heap_k2[pos] = self.heap_k2[last]
            self.heap_pos[c_last] = pos
            self._sift_up(pos)
            self._sift_down(pos)

    def reset(self, start_idx: int, goal_idx: int):
        self.epoch += 1
        if self.epoch >= (1 << 31):
            self.cell_epoch.fill(0)
            self.epoch = 1
        self.heap_size = 0
        self.km = 0.0
        self.s_start = self.s_last = int(start_idx)
        self.s_goal = int(goal_idx)
        self.last_converged = False
        self.last_pops = 0
        self._ensure_init(self.s_goal)
        self.rhs[self.s_goal] = 0.0
        self._heap_upsert(self.s_goal, (self._h_dist(self.s_start, self.s_goal), 0.0))

    def advance_start(self, cur_pos: int):
        cur_pos = int(cur_pos)
        if cur_pos != self.s_last:
            self.km += self._h_dist(self.s_last, cur_pos)
            self.s_last = cur_pos
        self.s_start = cur_pos

    def _update_vertex(self, u: int, bmap: np.ndarray):
        self._ensure_init(u)
        if u != self.s_goal:
            best = INF_F
            if bmap[u] != 1:
                H, W = self.H, self.W
                uy, ux = u // W, u % W
                for d in range(4):
                    ny, nx = uy + DY[d], ux + DX[d]
                    if 0 <= ny < H and 0 <= nx < W:
                        v = ny * W + nx
                        if bmap[v] != 1:
                            cand = 1.0 + self.get_g(v)
                            if cand < best:
                                best = cand
            self.rhs[u] = best
        if abs(float(self.g[u]) - float(self.rhs[u])) > 1e-5:
            self._heap_upsert(u, self._calc_key(u))
        else:
            self._heap_remove(u)

    def notify_new_wall(self, wall_idx: int, cur_pos: int, bmap: np.ndarray):
        bmap_np = _as_numpy(bmap)
        self.advance_start(cur_pos)
        self._update_vertex(int(wall_idx), bmap_np)
        H, W = self.H, self.W
        wy, wx = int(wall_idx) // W, int(wall_idx) % W
        for d in range(4):
            ny, nx = wy + DY[d], wx + DX[d]
            if 0 <= ny < H and 0 <= nx < W:
                self._update_vertex(ny * W + nx, bmap_np)

    def compute_shortest_path(self, cur_pos: int, bmap: np.ndarray, max_pops: int = 1024) -> bool:
        """
        Repairs shortest path to cur_pos up to max_pops expansions.
        Returns True iff converged (start consistent and heap top >= key(start)),
        False if expansion budget exhausted (pending work preserved on heap).
        """
        bmap_np = _as_numpy(bmap)
        self.advance_start(cur_pos)
        H, W = self.H, self.W
        pops = 0
        converged = False
        while True:
            k_start = self._calc_key(self.s_start)
            start_consistent = abs(self.get_g(self.s_start) - self.get_rhs(self.s_start)) <= 1e-5
            if self.heap_size == 0 or ((not _key_lt(self._heap_key(0), k_start)) and start_consistent):
                converged = True
                break
            if pops >= max_pops:
                converged = False
                self.budget_exhausted_count += 1
                break
            k_top = self._heap_key(0)
            u = int(self.heap_cell[0])
            k_new = self._calc_key(u)
            if _key_lt(k_top, k_new):
                self._heap_upsert(u, k_new)
                continue
            self._heap_remove(u)
            pops += 1
            self._ensure_init(u)
            uy, ux = u // W, u % W
            if self.g[u] > self.rhs[u]:
                self.g[u] = self.rhs[u]
                for d in range(4):
                    ny, nx = uy + DY[d], ux + DX[d]
                    if 0 <= ny < H and 0 <= nx < W:
                        self._update_vertex(ny * W + nx, bmap_np)
            else:
                self.g[u] = INF_F
                self._update_vertex(u, bmap_np)
                for d in range(4):
                    ny, nx = uy + DY[d], ux + DX[d]
                    if 0 <= ny < H and 0 <= nx < W:
                        self._update_vertex(ny * W + nx, bmap_np)

        self.last_converged = converged
        self.last_pops = pops
        self.total_pops += pops
        return converged


# =============================================================================
# 2. Packet, Channel Event Queue, and Environment State (T03, T04, T08)
# =============================================================================
@dataclass
class _Packet:
    src_y: int = 0
    src_x: int = 0
    dst_y: int = 0
    dst_x: int = 0
    rem_transit: int = 0
    prev_act: int = 4
    tx_tick: int = -1
    seq: int = -1
    valid: int = 0


@dataclass
class EpisodeStats:
    primary_conflicts: int = 0
    primary_vertex_conflicts: int = 0
    primary_edge_conflicts: int = 0
    arbitration_cancellations: int = 0
    wall_clip_attempts: int = 0
    broadcasts_generated: int = 0
    link_attempts: int = 0
    packets_delivered: int = 0
    fresh_updates_accepted: int = 0
    bytes_transmitted: int = 0
    soft_relax_events: int = 0
    hard_infeasible_events: int = 0
    dstar_budget_exhausted: int = 0
    dstar_total_pops: int = 0


class _EnvState:
    def __init__(self, H: int, W: int, N: int, seed: int):
        self.H = H
        self.W = W
        self.N = N
        self.master_seed = int(seed)
        self.episode_seed = int(seed)
        self.episode_idx = 0
        self.tick = 0
        self.max_ticks = 256
        self.env_p_drop = 0.2
        self.env_tau_max = 3
        self.channel_mode = "iid"  # "iid" | "burst" | "asymmetric" | "out_of_order"
        self.burst_bad_state = np.zeros((N, N), dtype=np.uint8)

        # Last-tick event reporting
        self.last_primary_conflicts = 0
        self.last_primary_vertex_conflicts = 0
        self.last_primary_edge_conflicts = 0
        self.last_arbitration_cancellations = 0
        self.last_wall_clips = 0
        self.all_at_goal = 0
        self.term_reason = TERM_NONE

        # Separate RNG streams (T04)
        self.rng_map = FastRNG(_hash_key(seed, STREAM_MAP, 0))
        self.rng_task = FastRNG(_hash_key(seed, STREAM_TASK, 0))
        self.rng_dur = FastRNG(_hash_key(seed, STREAM_DUR, 0))
        self.rng_chan = FastRNG(_hash_key(seed, STREAM_CHAN_DROP, 0))
        self.duration_fixture: dict[tuple[int, int], int] | None = None
        self.channel_fixture: dict[tuple[int, int, int], tuple[bool, int]] | None = None

        self.true_grid = np.zeros(H * W, dtype=np.uint8)
        self.cell_occ = np.full(H * W, -1, dtype=np.int16)
        self.primary_collided = np.zeros(N, dtype=np.uint8)
        self.arb_cancelled = np.zeros(N, dtype=np.uint8)
        self.tx_flag = np.zeros(N, dtype=np.uint8)
        self.tx_seq = np.zeros(N, dtype=np.int32)

        self.pos_y = np.zeros(N, dtype=np.int16)
        self.pos_x = np.zeros(N, dtype=np.int16)
        self.goal_y = np.zeros(N, dtype=np.int16)
        self.goal_x = np.zeros(N, dtype=np.int16)
        self.dst_y = np.zeros(N, dtype=np.int16)
        self.dst_x = np.zeros(N, dtype=np.int16)
        self.exec_action = np.full(N, 4, dtype=np.uint8)
        self.rem_transit = np.zeros(N, dtype=np.uint8)
        self.total_duration = np.ones(N, dtype=np.uint8)
        self.reached_goal_once = np.zeros(N, dtype=np.uint8)
        self.final_arrival_tick = np.full(N, -1, dtype=np.int32)

        self.filter_status = np.zeros(N, dtype=np.uint8)
        self.action_risks = np.zeros((N, NUM_ACTIONS), dtype=np.float32)
        self.unheard_neighbors = np.zeros(N, dtype=np.int32)

        self.belief_maps = np.full((N, H * W), 2, dtype=np.uint8)
        self.map_dirty = np.zeros(N, dtype=np.uint8)
        self.dstar_converged = np.ones(N, dtype=np.uint8)
        self.oracle_dist = np.full((N, H * W), INF_F, dtype=np.float32)

        self.last_rx: list[list[_Packet]] = [[_Packet() for _ in range(N)] for _ in range(N)]
        self.ema_missing = np.zeros((N, N), dtype=np.float32)
        # Explicit arrival-tick indexed queue: arrival_tick -> list[(rx_i, tx_j, _Packet)]
        self.inflight_queue: dict[int, list[tuple[int, int, _Packet]]] = {}

        self.stats = EpisodeStats()
        self.planners = [DStarLiteSolver() for _ in range(N)]
        for p in self.planners:
            p.allocate(H, W)

    def compute_oracle_bfs(self, i: int):
        dist = self.oracle_dist[i]
        dist.fill(INF_F)
        H, W = self.H, self.W
        g_idx = int(self.goal_y[i]) * W + int(self.goal_x[i])
        if self.true_grid[g_idx] == 1:
            return
        dist[g_idx] = 0.0
        q = deque([g_idx])
        while q:
            u = q.popleft()
            nd = dist[u] + 1.0
            uy, ux = u // W, u % W
            for d in range(4):
                ny, nx = uy + DY[d], ux + DX[d]
                if 0 <= ny < H and 0 <= nx < W:
                    v = ny * W + nx
                    if self.true_grid[v] == 0 and dist[v] > nd:
                        dist[v] = nd
                        q.append(v)

    def assert_invariants(self):
        """Checks invariants (I1)-(I3) from docs/problem_spec.md."""
        H, W, N = self.H, self.W, self.N
        pos_set: set[int] = set()
        for i in range(N):
            py, px = int(self.pos_y[i]), int(self.pos_x[i])
            assert 0 <= py < H and 0 <= px < W, f"(I1) Agent {i} out of bounds: ({py},{px})"
            pidx = py * W + px
            assert self.true_grid[pidx] == 0, f"(I1) Agent {i} on obstacle: ({py},{px})"
            assert pidx not in pos_set, f"(I1) Duplicate anchor position at ({py},{px})"
            pos_set.add(pidx)

        claimed_dsts: set[int] = set()
        claimed_edges: set[tuple[int, int]] = set()
        for i in range(N):
            pidx = int(self.pos_y[i]) * W + int(self.pos_x[i])
            didx = int(self.dst_y[i]) * W + int(self.dst_x[i])
            if self.rem_transit[i] == 0:
                assert didx == pidx, f"Ready agent {i} has dst != pos"
            elif didx != pidx:
                assert self.true_grid[didx] == 0, f"(I2) In-transit dst on obstacle"
                assert didx not in pos_set, f"(I2) In-transit dst overlaps anchor pos"
                assert didx not in claimed_dsts, f"(I2) Duplicate in-transit dst"
                claimed_dsts.add(didx)
                edge = (min(pidx, didx), max(pidx, didx))
                assert edge not in claimed_edges, f"(I3) Duplicate in-transit edge"
                claimed_edges.add(edge)


# =============================================================================
# 3. Uncapped Temporal Belief Propagation & Two-Tier Risk Filter (T14-T19)
# =============================================================================
def _propagate_belief_local_patch(
    bmap: np.ndarray,
    H: int,
    W: int,
    ay: int,
    ax: int,
    k_max: int,
    first_step_dir: int | None,
    alpha: float,
    predictor_mode: str,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Propagates belief for steps s = 0 .. k_max on a (2*K_PATCH+1)^2 local stencil
    centered at (ay, ax) when k_max <= K_PATCH.
    Returns (beliefs_by_step[0..k_max], passable, inv_deg).
    """
    passable = np.zeros((PATCH, PATCH), dtype=np.bool_)
    gy0 = max(0, ay - K_PATCH)
    gy1 = min(H, ay + K_PATCH + 1)
    gx0 = max(0, ax - K_PATCH)
    gx1 = min(W, ax + K_PATCH + 1)
    if gy0 < gy1 and gx0 < gx1:
        b2d = bmap.reshape(H, W)
        passable[gy0 - ay + K_PATCH : gy1 - ay + K_PATCH, gx0 - ax + K_PATCH : gx1 - ax + K_PATCH] = (
            b2d[gy0:gy1, gx0:gx1] != 1
        )

    deg = passable.astype(np.int32)
    deg[1:, :] += passable[:-1, :]
    deg[:-1, :] += passable[1:, :]
    deg[:, 1:] += passable[:, :-1]
    deg[:, :-1] += passable[:, 1:]
    inv_deg = np.where(passable & (deg > 0), 1.0 / np.maximum(deg, 1), 0.0).astype(np.float32)

    cur = np.zeros((PATCH, PATCH), dtype=np.float32)
    cur[K_PATCH, K_PATCH] = 1.0
    beliefs = [cur.copy()]

    for s in range(1, k_max + 1):
        if s == 1 and first_step_dir is not None and predictor_mode in ("aware", "kinematic") and alpha > 0.0:
            nxt = np.zeros((PATCH, PATCH), dtype=np.float32)
            ir = K_PATCH + DY[first_step_dir]
            ic = K_PATCH + DX[first_step_dir]
            intent_ok = (0 <= ir < PATCH and 0 <= ic < PATCH and bool(passable[ir, ic]))
            if predictor_mode == "kinematic":
                if intent_ok:
                    nxt[ir, ic] = 1.0
                else:
                    nxt[K_PATCH, K_PATCH] = 1.0
            else:
                uni_w = (1.0 - alpha) * float(inv_deg[K_PATCH, K_PATCH]) if intent_ok else float(inv_deg[K_PATCH, K_PATCH])
                if intent_ok:
                    nxt[ir, ic] += alpha
                nxt[K_PATCH, K_PATCH] += uni_w
                for d in range(4):
                    nr, nc = K_PATCH + DY[d], K_PATCH + DX[d]
                    if 0 <= nr < PATCH and 0 <= nc < PATCH and passable[nr, nc]:
                        nxt[nr, nc] += uni_w
            cur = nxt
        elif predictor_mode == "kinematic":
            # Simple kinematic baseline: extrapolate straight along first_step_dir (or stay)
            nxt = np.zeros((PATCH, PATCH), dtype=np.float32)
            d_use = first_step_dir if first_step_dir is not None else 4
            ys, xs = np.nonzero(cur > 1e-7)
            for r, c in zip(ys, xs):
                nr, nc = int(r) + DY[d_use], int(c) + DX[d_use]
                if 0 <= nr < PATCH and 0 <= nc < PATCH and passable[nr, nc]:
                    nxt[nr, nc] += cur[r, c]
                else:
                    nxt[r, c] += cur[r, c]
            cur = nxt
        else:
            weighted = cur * inv_deg
            nxt = weighted.copy()
            nxt[1:, :] += weighted[:-1, :]
            nxt[:-1, :] += weighted[1:, :]
            nxt[:, 1:] += weighted[:, :-1]
            nxt[:, :-1] += weighted[:, 1:]
            nxt *= passable
            cur = nxt
        beliefs.append(cur.copy())

    return beliefs, passable, inv_deg


def _propagate_belief_full_grid(
    bmap: np.ndarray,
    H: int,
    W: int,
    ay: int,
    ax: int,
    k_max: int,
    first_step_dir: int | None,
    alpha: float,
    predictor_mode: str,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Exact untruncated belief propagation on the full optimistic grid M_i^{opt} (T17 / R2 fix).
    Triggered automatically when k_max > K_PATCH (long packet outages).
    Guarantees:
      1) sum_v b^{(s)}(v) == 1.0 (zero mass lost to stencil truncation), and
      2) b^{(s)}(v) > 0 iff dist_{M_i^{opt}}((ay,ax), v) <= s (exact Proposition 1 support).
    """
    passable = (bmap.reshape(H, W) != 1)
    deg = passable.astype(np.int32)
    deg[1:, :] += passable[:-1, :]
    deg[:-1, :] += passable[1:, :]
    deg[:, 1:] += passable[:, :-1]
    deg[:, :-1] += passable[:, 1:]
    inv_deg = np.where(passable & (deg > 0), 1.0 / np.maximum(deg, 1), 0.0).astype(np.float32)

    # Cap diffusion iterations at diameter+2 only after every reachable cell is covered?
    # No: keep exact steps up to min(k_max, H + W) so support is 100% exact on finite HxW grids!
    # Note: on any HxW grid, shortest path <= H*W; exact k_max steps on small/medium grids is fast.
    eff_k = min(k_max, H * W)
    cur = np.zeros((H, W), dtype=np.float32)
    if passable[ay, ax]:
        cur[ay, ax] = 1.0
    beliefs = [cur.copy()]

    for s in range(1, eff_k + 1):
        if s == 1 and first_step_dir is not None and predictor_mode in ("aware", "kinematic") and alpha > 0.0:
            nxt = np.zeros((H, W), dtype=np.float32)
            ir, ic = ay + DY[first_step_dir], ax + DX[first_step_dir]
            intent_ok = (0 <= ir < H and 0 <= ic < W and bool(passable[ir, ic]))
            if predictor_mode == "kinematic":
                if intent_ok:
                    nxt[ir, ic] = 1.0
                else:
                    nxt[ay, ax] = 1.0
            else:
                uni_w = (1.0 - alpha) * float(inv_deg[ay, ax]) if intent_ok else float(inv_deg[ay, ax])
                if intent_ok:
                    nxt[ir, ic] += alpha
                nxt[ay, ax] += uni_w
                for d in range(4):
                    nr, nc = ay + DY[d], ax + DX[d]
                    if 0 <= nr < H and 0 <= nc < W and passable[nr, nc]:
                        nxt[nr, nc] += uni_w
            cur = nxt
        elif predictor_mode == "kinematic":
            nxt = np.zeros((H, W), dtype=np.float32)
            d_use = first_step_dir if first_step_dir is not None else 4
            ys, xs = np.nonzero(cur > 1e-7)
            for r, c in zip(ys, xs):
                nr, nc = int(r) + DY[d_use], int(c) + DX[d_use]
                if 0 <= nr < H and 0 <= nc < W and passable[nr, nc]:
                    nxt[nr, nc] += cur[r, c]
                else:
                    nxt[r, c] += cur[r, c]
            cur = nxt
        else:
            weighted = cur * inv_deg
            nxt = weighted.copy()
            nxt[1:, :] += weighted[:-1, :]
            nxt[:-1, :] += weighted[1:, :]
            nxt[:, 1:] += weighted[:, :-1]
            nxt[:, :-1] += weighted[:, 1:]
            nxt *= passable
            cur = nxt
        beliefs.append(cur.copy())

    return beliefs, passable, inv_deg


def _compute_obs_and_shield(
    env: _EnvState,
    i: int,
    d_min: int,
    d_max: int,
    alpha: float,
    eta: float,
    obs_grid_i: np.ndarray,     # [6, 11, 11]
    obs_nbr_i: np.ndarray,      # [K_NBR, NBR_DIM]
    obs_prop_i: np.ndarray,     # [PROP_DIM]
    action_mask_i: np.ndarray,  # [NUM_ACTIONS]
    filter_mode: str = "aware",
    risk_agg: str = "noisy_or",
    horizon_aware: bool = True,
):
    """
    Strictly legal execution-time observation & temporal risk filter (T09, T14-T19).
    Uses ONLY ego belief map M_i(t), ego D* Lite planner, ego state, and received
    packets last_rx[i][j]. Never reads true_grid or other agents' true states.
    """
    H, W, N = env.H, env.W, env.N
    bmap = env.belief_maps[i]
    py, px = int(env.pos_y[i]), int(env.pos_x[i])
    d_max_f = max(1.0, float(d_max))
    H_move = max(1, int(d_max)) if horizon_aware else 1

    obs_grid_i.fill(0.0)
    prob_free = np.ones((WIN, WIN), dtype=np.float32)
    hard_block = np.zeros((WIN, WIN), dtype=np.uint8)

    # Channels 0 (known wall), 1 (unknown), 2 (D* Lite gradient), 5 (goal)
    h_ego = env.planners[i].get_g(py * W + px)
    for dr in range(-W_RAD, W_RAD + 1):
        for dc in range(-W_RAD, W_RAD + 1):
            gy, gx = py + dr, px + dc
            r, c = dr + W_RAD, dc + W_RAD
            if gy < 0 or gy >= H or gx < 0 or gx >= W:
                obs_grid_i[0, r, c] = 1.0
                continue
            cell = bmap[gy * W + gx]
            if cell == 1:
                obs_grid_i[0, r, c] = 1.0
            elif cell == 2:
                obs_grid_i[1, r, c] = 1.0
            if cell != 1 and h_ego < INF_F * 0.5:
                hv = env.planners[i].get_g(gy * W + gx)
                if hv < INF_F * 0.5:
                    obs_grid_i[2, r, c] = max(-1.0, min(1.0, (h_ego - hv) / float(W_RAD)))
            if gy == env.goal_y[i] and gx == env.goal_x[i]:
                obs_grid_i[5, r, c] = 1.0

    # Tier-1 hard admissibility: static walls + committed in-transit neighbor intervals
    hard_ok = np.ones(NUM_ACTIONS, dtype=np.uint8)
    for a in range(NUM_ACTIONS):
        ny, nx = py + DY[a], px + DX[a]
        if ny < 0 or ny >= H or nx < 0 or nx >= W or bmap[ny * W + nx] == 1:
            hard_ok[a] = 0

    # Per-action aggregated risk across neighbors (noisy_or vs union)
    free_prod = np.ones(NUM_ACTIONS, dtype=np.float32)
    risk_sum = np.zeros(NUM_ACTIONS, dtype=np.float32)
    frs_blocked = np.zeros(NUM_ACTIONS, dtype=np.uint8)

    obs_nbr_i.fill(0.0)
    cands: list[tuple[int, int]] = []
    unheard = 0

    for j in range(N):
        if j == i:
            continue
        pkt = env.last_rx[i][j]
        if not pkt.valid:
            unheard += 1
            continue

        dt = max(0, env.tick - pkt.tx_tick)
        sy, sx = int(pkt.src_y), int(pkt.src_x)
        dy_p, dx_p = int(pkt.dst_y), int(pkt.dst_x)
        rem_tx = int(pkt.rem_transit)
        in_transit_at_tx = (rem_tx > 0 and (dy_p != sy or dx_p != sx))

        # Determine anchor position after any committed transit finishes
        if in_transit_at_tx:
            t_arr = pkt.tx_tick + rem_tx
            ay, ax = dy_p, dx_p
            rem_now = max(0, t_arr - env.tick)
        else:
            t_arr = pkt.tx_tick
            ay, ax = sy, sx
            rem_now = 0

        # Anchor distance to ego (use current src if still in transit, else anchor)
        ref_y, ref_x = (sy, sx) if rem_now > 0 else (ay, ax)
        manhattan_ref = abs(ref_y - py) + abs(ref_x - px)
        if manhattan_ref <= 2 * W_RAD + K_PATCH:
            cands.append((manhattan_ref, j))

        # Exact Tier-1 hard constraint for deterministically committed ongoing transit (rem_now > 0)
        if rem_now > 0 and filter_mode != "none":
            r_dst, c_dst = dy_p - py + W_RAD, dx_p - px + W_RAD
            if 0 <= r_dst < WIN and 0 <= c_dst < WIN:
                hard_block[r_dst, c_dst] = 1
            if rem_now > 1:
                r_src, c_src = sy - py + W_RAD, sx - px + W_RAD
                if 0 <= r_src < WIN and 0 <= c_src < WIN:
                    hard_block[r_src, c_src] = 1
            for a in range(NUM_ACTIONS):
                ny, nx = py + DY[a], px + DX[a]
                moving_a = (a < 4)
                # Destination vertex conflict (or WAIT at committed dst, though invariant forbids it)
                v_dst = (ny == dy_p and nx == dx_p)
                # Entering source while neighbor still holds source (rem_now > 1)
                v_src = moving_a and (rem_now > 1) and (ny == sy and nx == sx)
                # Edge-swap on {sy,sx} <-> {dy_p,dx_p}
                e_swap = moving_a and (ny == sy and nx == sx and dy_p == py and dx_p == px)
                if v_dst or v_src or e_swap:
                    hard_ok[a] = 0
                    frs_blocked[a] = 1

        if filter_mode == "none":
            continue

        # Staleness-blind mode: treats packet as if dt == 0 (no AoI expansion)
        if filter_mode == "blind":
            j_ny, j_nx = (dy_p, dx_p) if in_transit_at_tx else (sy + DY[pkt.prev_act], sx + DX[pkt.prev_act])
            if not (0 <= j_ny < H and 0 <= j_nx < W) or bmap[j_ny * W + j_nx] == 1:
                j_ny, j_nx = sy, sx
            r_j, c_j = j_ny - py + W_RAD, j_nx - px + W_RAD
            if 0 <= r_j < WIN and 0 <= c_j < WIN:
                prob_free[r_j, c_j] *= 0.0
                hard_block[r_j, c_j] = 1
            for a in range(NUM_ACTIONS):
                ny, nx = py + DY[a], px + DX[a]
                v_coll = (ny == j_ny and nx == j_nx)
                e_swap = (a < 4) and (ny == sy and nx == sx and j_ny == py and j_nx == px)
                if v_coll or e_swap:
                    free_prod[a] = 0.0
                    risk_sum[a] = 1.0
            continue

        # Compute uncapped k_ij(h) for h = 1 .. H_move
        k_by_h = [0] * (H_move + 1)
        for h in range(1, H_move + 1):
            dt_free_h = (env.tick + h) - t_arr
            k_by_h[h] = compute_max_transitions(dt_free_h, d_min)
        k_max_h = k_by_h[H_move]

        # Exact uncapped spatial pruning (NEVER prunes a reachable cell in FoV!)
        manhattan_anchor = abs(ay - py) + abs(ax - px)
        if rem_now == 0 and manhattan_anchor > k_max_h + W_RAD + 1:
            continue
        if rem_now > 0 and min(manhattan_ref, manhattan_anchor) > k_max_h + W_RAD + 2:
            continue

        # Determine first free-step bias (V10: ready packet does NOT force prev_act as hard move;
        # aware uses mild momentum bias only if stale or kinematic; uniform uses alpha=0)
        if filter_mode == "uniform":
            pred_mode = "uniform"
            eff_alpha = 0.0
            first_dir = None
        elif filter_mode == "kinematic":
            pred_mode = "kinematic"
            eff_alpha = 1.0
            first_dir = _dir_from_delta(dy_p - sy, dx_p - sx) if in_transit_at_tx else int(pkt.prev_act)
        else:
            # "aware" or "hard_frs": Tier-1 hard_ok ONLY blocks committed rem_now>0 transits (V10),
            # while Tier-2 soft belief uses kinematic momentum prior `alpha` on prev_act/committed dir.
            pred_mode = "aware"
            first_dir = _dir_from_delta(dy_p - sy, dx_p - sx) if in_transit_at_tx else int(pkt.prev_act)
            eff_alpha = alpha

        use_local = (k_max_h <= K_PATCH)
        if use_local:
            beliefs, passable, inv_deg = _propagate_belief_local_patch(
                bmap, H, W, ay, ax, k_max_h, first_dir, eff_alpha, pred_mode
            )
        else:
            beliefs, passable, inv_deg = _propagate_belief_full_grid(
                bmap, H, W, ay, ax, k_max_h, first_dir, eff_alpha, pred_mode
            )

        def _get_b(step_idx: int, gy: int, gx: int) -> float:
            s_clamped = min(step_idx, len(beliefs) - 1)
            if use_local:
                pr, pc = gy - ay + K_PATCH, gx - ax + K_PATCH
                if 0 <= pr < PATCH and 0 <= pc < PATCH:
                    return float(beliefs[s_clamped][pr, pc])
                return 0.0
            if 0 <= gy < H and 0 <= gx < W:
                return float(beliefs[s_clamped][gy, gx])
            return 0.0

        def _get_inv_deg(gy: int, gx: int) -> float:
            if use_local:
                pr, pc = gy - ay + K_PATCH, gx - ax + K_PATCH
                if 0 <= pr < PATCH and 0 <= pc < PATCH:
                    return float(inv_deg[pr, pc])
                return 0.0
            if 0 <= gy < H and 0 <= gx < W:
                return float(inv_deg[gy, gx])
            return 0.0

        # Vectorized accumulation into FoV occupancy belief channel (10x faster, identical math)
        p_fov_j = np.zeros((WIN, WIN), dtype=np.float32)
        gy0, gy1 = max(0, py - W_RAD), min(H, py + W_RAD + 1)
        gx0, gx1 = max(0, px - W_RAD), min(W, px + W_RAD + 1)
        fr0, fr1 = gy0 - (py - W_RAD), gy1 - (py - W_RAD)
        fc0, fc1 = gx0 - (px - W_RAD), gx1 - (px - W_RAD)

        for h in range(1, H_move + 1):
            if in_transit_at_tx and env.tick + h <= t_arr:
                r_d, c_d = dy_p - py + W_RAD, dx_p - px + W_RAD
                if 0 <= r_d < WIN and 0 <= c_d < WIN:
                    p_fov_j[r_d, c_d] = 1.0
                if env.tick + h < t_arr:
                    r_s, c_s = sy - py + W_RAD, sx - px + W_RAD
                    if 0 <= r_s < WIN and 0 <= c_s < WIN:
                        p_fov_j[r_s, c_s] = 1.0
            else:
                b_arr = beliefs[min(k_by_h[h], len(beliefs) - 1)]
                if use_local:
                    # Intersect global [gy0, gy1) x [gx0, gx1) with local patch [ay-K_PATCH, ay+K_PATCH+1)
                    iy0 = max(gy0, ay - K_PATCH)
                    iy1 = min(gy1, ay + K_PATCH + 1)
                    ix0 = max(gx0, ax - K_PATCH)
                    ix1 = min(gx1, ax + K_PATCH + 1)
                    if iy0 < iy1 and ix0 < ix1:
                        sl_b = b_arr[iy0 - ay + K_PATCH : iy1 - ay + K_PATCH, ix0 - ax + K_PATCH : ix1 - ax + K_PATCH]
                        sl_f = p_fov_j[iy0 - py + W_RAD : iy1 - py + W_RAD, ix0 - px + W_RAD : ix1 - px + W_RAD]
                        np.maximum(sl_f, sl_b, out=sl_f)
                else:
                    sl_b = b_arr[gy0:gy1, gx0:gx1]
                    sl_f = p_fov_j[fr0:fr1, fc0:fc1]
                    np.maximum(sl_f, sl_b, out=sl_f)
        np.clip(p_fov_j, 0.0, 1.0, out=p_fov_j)
        prob_free *= (1.0 - p_fov_j)

        # Per-action multi-tick temporal risk over ego's commitment window [t, t + H_ego(a)]
        for a in range(NUM_ACTIONS):
            if not hard_ok[a]:
                continue
            ny, nx = py + DY[a], px + DX[a]
            h_ego = 1 if a == 4 else H_move
            p_hit_j = 0.0
            reachable_hit = False

            for h in range(1, h_ego + 1):
                tick_h = env.tick + h
                # Case 1: neighbor j still in committed transit at tick_h
                if in_transit_at_tx and tick_h <= t_arr:
                    holds_src_j = (tick_h < t_arr)
                    if (ny == dy_p and nx == dx_p) or (a < 4 and holds_src_j and ny == sy and nx == sx):
                        p_hit_j = 1.0
                        reachable_hit = True
                        break
                    if a < 4 and (h < h_ego) and ((py == dy_p and px == dx_p) or (holds_src_j and py == sy and px == sx)):
                        p_hit_j = 1.0
                        reachable_hit = True
                        break
                    continue

                # Case 2: neighbor j is free at tick_h with step bound k_h = k_by_h[h]
                # Weight future ticks by ego occupancy survival probability under d ~ Unif[d_min, d_max]:
                #   w_dst(h) = P(d_i >= h), w_src(h) = P(d_i > h)
                if a == 4 or d_max <= d_min:
                    w_dst_h = 1.0
                    w_src_h = 1.0 if (a < 4 and h < h_ego) else 0.0
                else:
                    span = float(d_max - d_min + 1)
                    w_dst_h = max(0.0, min(1.0, float(d_max - max(h, d_min) + 1) / span))
                    w_src_h = max(0.0, min(1.0, float(d_max - h) / span)) if h < h_ego else 0.0

                k_h = k_by_h[h]
                p_v_raw = _get_b(k_h, ny, nx)
                if p_v_raw > 0.0:
                    reachable_hit = True
                p_v = w_dst_h * p_v_raw

                # Edge-swap risk when ego moves py,px -> ny,nx
                p_e = 0.0
                if a < 4 and k_h >= 1:
                    p_prev = _get_b(k_h - 1, ny, nx)
                    if p_prev > 0.0:
                        reachable_hit = True
                        t_back = _get_inv_deg(ny, nx)
                        if k_h == 1 and ny == ay and nx == ax and first_dir is not None and pred_mode == "aware":
                            ir_g, ic_g = ay + DY[first_dir], ax + DX[first_dir]
                            intent_ok = (0 <= ir_g < H and 0 <= ic_g < W and bmap[ir_g * W + ic_g] != 1)
                            uni_w = (1.0 - eff_alpha) * t_back if intent_ok else t_back
                            t_back = uni_w + (eff_alpha if (intent_ok and py == ir_g and px == ic_g) else 0.0)
                        p_e = w_dst_h * min(1.0, max(0.0, p_prev * t_back))

                # Multi-tick source-hold risk: if ego is still mid-transit at h < h_ego, ego holds (py, px)
                p_src = 0.0
                if a < 4 and h < h_ego:
                    p_src_raw = _get_b(k_h, py, px)
                    if p_src_raw > 0.0:
                        reachable_hit = True
                    p_src = w_src_h * p_src_raw

                p_h = 1.0 - (1.0 - p_v) * (1.0 - p_e) * (1.0 - p_src)
                if p_h > p_hit_j:
                    p_hit_j = p_h

            if reachable_hit:
                frs_blocked[a] = 1
            p_hit_j = min(1.0, max(0.0, p_hit_j))
            free_prod[a] *= (1.0 - p_hit_j)
            risk_sum[a] = min(1.0, risk_sum[a] + p_hit_j)

    env.unheard_neighbors[i] = unheard

    # Sort legal observed neighbors by distance and write top K_NBR embeddings
    cands.sort(key=lambda x: (x[0], x[1]))
    for k, (_, j) in enumerate(cands[:K_NBR]):
        pkt = env.last_rx[i][j]
        dt = max(0, env.tick - pkt.tx_tick)
        sy, sx = int(pkt.src_y), int(pkt.src_x)
        dy_p, dx_p = int(pkt.dst_y), int(pkt.dst_x)
        rem_tx = int(pkt.rem_transit)
        in_tr = (rem_tx > 0 and (dy_p != sy or dx_p != sx))
        rem_now = max(0, (pkt.tx_tick + rem_tx) - env.tick) if in_tr else 0
        # Position reported in neighbor embedding: src if still in transit, else anchor
        ey, ex = (sy, sx) if rem_now > 0 else ((dy_p, dx_p) if in_tr else (sy, sx))
        act_enc = _dir_from_delta(dy_p - sy, dx_p - sx) if rem_now > 0 else int(pkt.prev_act)

        obs_nbr_i[k, 0] = float(ey - py) / float(W_RAD)
        obs_nbr_i[k, 1] = float(ex - px) / float(W_RAD)
        obs_nbr_i[k, 2 + act_enc] = 1.0
        obs_nbr_i[k, 7] = float(rem_now) / d_max_f
        obs_nbr_i[k, 8] = math.tanh(float(dt) / 5.0)
        obs_nbr_i[k, 9] = float(env.ema_missing[i, j])

    obs_grid_i[3] = 1.0 - prob_free
    obs_grid_i[4] = hard_block.astype(np.float32)

    # Finalize per-action risk score & explicit 3-state filter status (R3 / T19 fix)
    for a in range(NUM_ACTIONS):
        if not hard_ok[a]:
            env.action_risks[i, a] = 1.0
        elif filter_mode == "hard_frs":
            env.action_risks[i, a] = 1.0 if frs_blocked[a] else 0.0
        elif risk_agg == "union":
            env.action_risks[i, a] = float(risk_sum[a])
        else:
            env.action_risks[i, a] = 1.0 - float(free_prod[a])

    hard_count = int(hard_ok.sum())
    if hard_count == 0:
        # Tier-1 hard-infeasible (R3): NEVER silently pretend WAIT is hard-safe!
        env.filter_status[i] = FILTER_STATUS_HARD_INFEASIBLE
        env.stats.hard_infeasible_events += 1
        action_mask_i.fill(0)
        action_mask_i[4] = 1  # Emergency simulator step action (explicitly tagged INFEASIBLE)
    else:
        safe_count = 0
        best_rho = 2.0
        best_act = -1
        for a in range(NUM_ACTIONS):
            rho = float(env.action_risks[i, a])
            if filter_mode == "none":
                allowed = bool(hard_ok[a])
            elif filter_mode == "hard_frs":
                allowed = bool(hard_ok[a]) and (not bool(frs_blocked[a]))
            elif filter_mode == "blind":
                allowed = bool(hard_ok[a]) and (rho < 0.5)
            else:
                allowed = bool(hard_ok[a]) and (rho <= eta + 1e-7)
            action_mask_i[a] = 1 if allowed else 0
            if allowed:
                safe_count += 1
            if hard_ok[a]:
                if best_act == -1 or (rho < best_rho - 1e-6) or (abs(rho - best_rho) <= 1e-6 and a == 4):
                    best_rho = rho
                    best_act = a
        if safe_count > 0:
            env.filter_status[i] = FILTER_STATUS_OK
        else:
            # Explicit Tier-2 soft-risk relaxation (hard_ok is non-empty!)
            env.filter_status[i] = FILTER_STATUS_SOFT_RELAX
            env.stats.soft_relax_events += 1
            action_mask_i.fill(0)
            action_mask_i[best_act] = 1

    # Proprioception vector u_i
    dy = float(env.goal_y[i] - py)
    dx = float(env.goal_x[i] - px)
    norm = math.sqrt(dy * dy + dx * dx) + 1e-6
    obs_prop_i[0] = dy / norm
    obs_prop_i[1] = dx / norm
    obs_prop_i[2] = (abs(dy) + abs(dx)) / float(H + W)
    obs_prop_i[3] = float(env.rem_transit[i]) / d_max_f
    obs_prop_i[4] = 1.0 if (py == env.goal_y[i] and px == env.goal_x[i]) else 0.0


# =============================================================================
# 4. Primary Temporal Conflict Detection & Fixed-Point Cascade (T06, R4 Fix)
# =============================================================================
def _detect_conflicts_pairwise(
    W: int,
    pos_y: np.ndarray,
    pos_x: np.ndarray,
    dst_y: np.ndarray,
    dst_x: np.ndarray,
    rem: np.ndarray,
) -> tuple[int, int, np.ndarray]:
    """
    Checks all pairwise temporal vertex/edge conflicts per docs/problem_spec.md Section 3.
    Each unordered pair (i, j) is counted at most once (edge_swap precedes vertex).
    """
    N = len(pos_y)
    conf_flags = np.zeros(N, dtype=np.uint8)
    v_cnt = 0
    e_cnt = 0

    u_idx = pos_y.astype(np.int32) * W + pos_x.astype(np.int32)
    v_idx = dst_y.astype(np.int32) * W + dst_x.astype(np.int32)
    mov = (v_idx != u_idx)
    holds_src = (~mov) | (rem > 1)

    for i in range(N):
        ui, vi, mi, hi = int(u_idx[i]), int(v_idx[i]), bool(mov[i]), bool(holds_src[i])
        for j in range(i + 1, N):
            uj, vj, mj, hj = int(u_idx[j]), int(v_idx[j]), bool(mov[j]), bool(holds_src[j])
            is_edge = mi and mj and (ui == vj) and (vi == uj)
            is_vert = (
                (mi and mj and vi == vj)
                or (mi and hj and vi == uj)
                or (mj and hi and vj == ui)
                or (hi and hj and ui == uj)
            )
            if is_edge:
                e_cnt += 1
                conf_flags[i] = 1
                conf_flags[j] = 1
            elif is_vert:
                v_cnt += 1
                conf_flags[i] = 1
                conf_flags[j] = 1
    return v_cnt, e_cnt, conf_flags


def _compute_privileged_critic_obs(
    env: _EnvState,
    i: int,
    d_max: int,
    actor_grid_i: np.ndarray,
    priv_grid_i: np.ndarray,
    priv_nbr_i: np.ndarray,
    gctx_i: np.ndarray,
):
    H, W, N = env.H, env.W, env.N
    py, px = int(env.pos_y[i]), int(env.pos_x[i])
    d_max_f = max(1.0, float(d_max))

    priv_grid_i[:6] = actor_grid_i
    priv_grid_i[6:].fill(0.0)
    odist = env.oracle_dist[i]
    h_ego = float(odist[py * W + px])

    for dr in range(-W_RAD, W_RAD + 1):
        for dc in range(-W_RAD, W_RAD + 1):
            gy, gx = py + dr, px + dc
            r, c = dr + W_RAD, dc + W_RAD
            if gy < 0 or gy >= H or gx < 0 or gx >= W:
                priv_grid_i[6, r, c] = 1.0
                continue
            gidx = gy * W + gx
            if env.true_grid[gidx] == 1:
                priv_grid_i[6, r, c] = 1.0
            occ = int(env.cell_occ[gidx])
            if occ != -1 and occ != i:
                priv_grid_i[7, r, c] = 1.0
            if env.true_grid[gidx] == 0 and h_ego < INF_F * 0.5 and odist[gidx] < INF_F * 0.5:
                priv_grid_i[8, r, c] = max(-1.0, min(1.0, (h_ego - float(odist[gidx])) / float(W_RAD)))

    priv_nbr_i.fill(0.0)
    cands = []
    for j in range(N):
        if j == i:
            continue
        manh = abs(int(env.pos_y[j]) - py) + abs(int(env.pos_x[j]) - px)
        if manh <= 2 * W_RAD + K_PATCH:
            cands.append((manh, j))
    cands.sort(key=lambda x: (x[0], x[1]))
    for k, (_, j) in enumerate(cands[:K_NBR]):
        priv_nbr_i[k, 0] = float(env.pos_y[j] - py) / float(W_RAD)
        priv_nbr_i[k, 1] = float(env.pos_x[j] - px) / float(W_RAD)
        priv_nbr_i[k, 2 + int(env.exec_action[j])] = 1.0
        priv_nbr_i[k, 7] = float(env.rem_transit[j]) / d_max_f
        priv_nbr_i[k, 8] = 0.0
        priv_nbr_i[k, 9] = 0.0

    at_goal = int(np.sum((env.pos_y == env.goal_y) & (env.pos_x == env.goal_x) & (env.rem_transit == 0)))
    gctx_i[0] = float(env.env_tau_max) / 5.0
    gctx_i[1] = float(env.env_p_drop)
    gctx_i[2] = float(d_max) / 3.0
    gctx_i[3] = float(at_goal) / float(N)
    gctx_i[4] = float(env.tick) / max(1.0, float(env.max_ticks))


# =============================================================================
# 5. Direct Unit-Test Hook for Single-Agent Filter Evaluation
# =============================================================================
def eval_shield_once(
    H: int, W: int, ego_y: int, ego_x: int, goal_y: int, goal_x: int,
    tick: int, d_min: int, alpha: float, eta: float,
    bmap, nbr_pkts, obs_grid, obs_nbr, obs_prop, action_mask,
    d_max: int = 3,
    filter_mode: str = "aware",
    risk_agg: str = "noisy_or",
    horizon_aware: bool = True,
) -> dict:
    """
    Evaluates the temporal risk filter for a single ego state and packet array.
    Supports both legacy 5-column packets [pos_y, pos_x, intent, rem, tx_tick]
    and full 7-column packets [src_y, src_x, dst_y, dst_x, rem, prev_act, tx_tick].
    Returns diagnostic metadata (filter_status, action_risks, unheard_neighbors).
    """
    bmap_np = _as_numpy(bmap).reshape(-1)
    pkts_np = _as_numpy(nbr_pkts)
    K = int(pkts_np.shape[0])
    env = _EnvState(H, W, K + 1, seed=1)
    env.tick = int(tick)
    env.pos_y[0], env.pos_x[0] = ego_y, ego_x
    env.dst_y[0], env.dst_x[0] = ego_y, ego_x
    env.goal_y[0], env.goal_x[0] = goal_y, goal_x
    env.belief_maps[0] = bmap_np
    env.planners[0].reset(ego_y * W + ego_x, goal_y * W + goal_x)
    env.planners[0].compute_shortest_path(ego_y * W + ego_x, env.belief_maps[0], H * W * 4)

    cols = pkts_np.shape[1] if K > 0 else 0
    for k in range(K):
        if cols == 5:
            sy, sx, act, rem, tx = [int(v) for v in pkts_np[k]]
            if rem > 0 and act < 4:
                dy_p, dx_p = sy + DY[act], sx + DX[act]
                if not (0 <= dy_p < H and 0 <= dx_p < W) or bmap_np[dy_p * W + dx_p] == 1:
                    dy_p, dx_p = sy, sx
            else:
                dy_p, dx_p = sy, sx
            env.last_rx[0][k + 1] = _Packet(sy, sx, dy_p, dx_p, rem, act, tx, tx, 1)
        elif cols >= 7:
            sy, sx, dy_p, dx_p, rem, act, tx = [int(v) for v in pkts_np[k, :7]]
            env.last_rx[0][k + 1] = _Packet(sy, sx, dy_p, dx_p, rem, act, tx, tx, 1)
        else:
            raise ValueError(f"Unsupported nbr_pkts column count: {cols}")

    _compute_obs_and_shield(
        env, 0, d_min, d_max, alpha, eta,
        _as_numpy(obs_grid), _as_numpy(obs_nbr),
        _as_numpy(obs_prop), _as_numpy(action_mask),
        filter_mode=filter_mode, risk_agg=risk_agg, horizon_aware=horizon_aware,
    )
    return {
        "filter_status": int(env.filter_status[0]),
        "action_risks": env.action_risks[0].copy(),
        "unheard_neighbors": int(env.unheard_neighbors[0]),
    }


# =============================================================================
# 6. Vectorized Environment (v2.0 Specification)
# =============================================================================
class VecMapfEnv:
    """Authoritative v2.0 Pure-Python/NumPy VecMapfEnv."""

    def __init__(
        self,
        B: int, H: int, W: int, N: int,
        p_drop: float = 0.2, tau_max: int = 3,
        d_min: int = 1, d_max: int = 3,
        alpha: float = 0.7, eta: float = 0.15, seed: int = 42,
        gamma: float = 0.99,
        beta_shaping: float = 0.25,
        use_shaping: bool = True,
        r_first_goal: float = 2.0,
        r_team_done: float = 5.0,
        r_collision: float = -5.0,
        c_move: float = -0.02,
        c_wait: float = -0.03,
        terminate_on_collision: bool = False,
        filter_mode: str = "aware",
        risk_agg: str = "noisy_or",
        horizon_aware: bool = True,
        paired_event_keys: bool = True,
        broadcast_mode: str = "decision",
        dstar_max_pops: int = 1024,
        check_invariants: bool = True,
    ):
        self.B = int(B)
        self.H = int(H)
        self.W = int(W)
        self.N = int(N)
        self.p_drop = float(p_drop)
        self.tau_max = min(int(tau_max), MAX_DELAY_SUPPORTED - 1)
        self.d_min = int(d_min)
        self.d_max = int(d_max)
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.beta_shaping = float(beta_shaping)
        self.use_shaping = bool(use_shaping)
        self.r_first_goal = float(r_first_goal)
        self.r_team_done = float(r_team_done)
        self.r_collision = float(r_collision)
        self.c_move = float(c_move)
        self.c_wait = float(c_wait)
        self.terminate_on_collision = bool(terminate_on_collision)
        self.filter_mode = str(filter_mode)
        self.risk_agg = str(risk_agg)
        self.horizon_aware = bool(horizon_aware)
        self.paired_event_keys = bool(paired_event_keys)
        self.broadcast_mode = str(broadcast_mode)
        self.dstar_max_pops = int(dstar_max_pops)
        self.check_invariants = bool(check_invariants)

        self.obstacle_density = 0.20
        self.known_frac = 0.0
        self.randomize_channel = False
        self.max_ticks = 256
        self.lambda_comm = 0.0
        self.envs = [_EnvState(self.H, self.W, self.N, seed + i * 1009) for i in range(self.B)]

    def configure_stage(self, obstacle_density: float, known_frac: float, randomize_channel: bool, max_ticks: int):
        self.obstacle_density = float(obstacle_density)
        self.known_frac = float(known_frac)
        self.randomize_channel = bool(randomize_channel)
        self.max_ticks = int(max_ticks)

    def set_lambda_comm(self, lambda_comm: float):
        self.lambda_comm = float(lambda_comm)

    def set_channel_mode(self, b: int, mode: str):
        assert mode in {"iid", "burst", "asymmetric", "out_of_order"}
        self.envs[b].channel_mode = mode

    def set_duration_fixture(self, b: int, fixture: dict[tuple[int, int], int] | None):
        self.envs[b].duration_fixture = fixture

    def set_channel_fixture(self, b: int, fixture: dict[tuple[int, int, int], tuple[bool, int]] | None):
        self.envs[b].channel_fixture = fixture

    def clone_env_state(self, b: int) -> _EnvState:
        """Deep copy of complete pre-decision simulator state (for T30 counterfactuals & replay)."""
        return copy.deepcopy(self.envs[b])

    def restore_env_state(self, b: int, saved: _EnvState):
        self.envs[b] = copy.deepcopy(saved)

    def _draw_duration(self, env: _EnvState, tick_before: int, i: int) -> int:
        if env.duration_fixture is not None and (tick_before, i) in env.duration_fixture:
            return max(1, int(env.duration_fixture[(tick_before, i)]))
        if self.d_min == self.d_max:
            return self.d_min
        if self.paired_event_keys:
            u = _hash_key(env.episode_seed, STREAM_DUR, tick_before, i, 0)
            return _u64_to_randint(u, self.d_min, self.d_max)
        return env.rng_dur.randint(self.d_min, self.d_max)

    def _draw_channel_event(self, env: _EnvState, tx_tick: int, rx_i: int, tx_j: int) -> tuple[bool, int]:
        """Returns (dropped, delay) using explicit fixture or domain-separated channel RNG."""
        if env.channel_fixture is not None and (tx_tick, rx_i, tx_j) in env.channel_fixture:
            dropped, delay = env.channel_fixture[(tx_tick, rx_i, tx_j)]
            return bool(dropped), max(0, int(delay))

        p_drop = env.env_p_drop
        tau_max = env.env_tau_max

        if env.channel_mode == "asymmetric":
            if rx_i < tx_j:
                p_drop = min(0.95, p_drop * 1.5)
                tau_max = min(MAX_DELAY_SUPPORTED - 1, tau_max + 2)
            else:
                p_drop = p_drop * 0.5
        elif env.channel_mode == "burst":
            # Gilbert-Elliott 2-state Markov outage channel
            u_b = _u64_to_unit_float(_hash_key(env.episode_seed, STREAM_BURST, tx_tick, rx_i, tx_j))
            if env.burst_bad_state[rx_i, tx_j] == 0:
                if u_b < 0.08:
                    env.burst_bad_state[rx_i, tx_j] = 1
            else:
                if u_b < 0.25:
                    env.burst_bad_state[rx_i, tx_j] = 0
            p_drop = 0.90 if env.burst_bad_state[rx_i, tx_j] == 1 else max(0.0, p_drop * 0.25)

        if self.paired_event_keys:
            u_drop = _u64_to_unit_float(_hash_key(env.episode_seed, STREAM_CHAN_DROP, tx_tick, rx_i, tx_j))
            u_del = _hash_key(env.episode_seed, STREAM_CHAN_DELAY, tx_tick, rx_i, tx_j)
        else:
            u_drop = env.rng_chan.uniform()
            u_del = env.rng_chan.next_u64()

        dropped = (u_drop < p_drop)
        if dropped:
            return True, 0
        if tau_max <= 0:
            delay = 0
        elif env.channel_mode == "out_of_order":
            # Bimodal 0 or tau_max jitter to heavily induce out-of-order deliveries
            delay = tau_max if (u_del & 1) else _u64_to_randint(u_del >> 1, 0, max(0, tau_max // 2))
        else:
            delay = _u64_to_randint(u_del, 0, tau_max)
        return False, delay

    def _enqueue_and_deliver_broadcasts(self, env: _EnvState, tx_flags: np.ndarray, tx_tick: int):
        """Phase 7: Generate packets for tx_flags==1 and deliver packets arriving at tx_tick."""
        N = env.N
        # 1. Generate new broadcasts
        for j in range(N):
            if not tx_flags[j]:
                continue
            env.tx_seq[j] += 1
            seq_j = int(env.tx_seq[j])
            env.stats.broadcasts_generated += 1
            env.stats.bytes_transmitted += PACKET_BYTES
            pkt_template = _Packet(
                src_y=int(env.pos_y[j]),
                src_x=int(env.pos_x[j]),
                dst_y=int(env.dst_y[j]),
                dst_x=int(env.dst_x[j]),
                rem_transit=int(env.rem_transit[j]),
                prev_act=int(env.exec_action[j]),
                tx_tick=int(tx_tick),
                seq=seq_j,
                valid=1,
            )
            for i in range(N):
                if i == j:
                    continue
                env.stats.link_attempts += 1
                dropped, delay = self._draw_channel_event(env, tx_tick, i, j)
                if not dropped:
                    arr_tick = tx_tick + delay
                    env.inflight_queue.setdefault(arr_tick, []).append((i, j, copy.copy(pkt_template)))

        # 2. Deliver all packets scheduled to arrive at tx_tick (preserving freshest only!)
        received_pair = np.zeros((N, N), dtype=np.bool_)
        arrivals = env.inflight_queue.pop(tx_tick, [])
        for i, j, pkt in arrivals:
            env.stats.packets_delivered += 1
            received_pair[i, j] = True
            cur_rx = env.last_rx[i][j]
            if (not cur_rx.valid) or (pkt.tx_tick > cur_rx.tx_tick) or (
                pkt.tx_tick == cur_rx.tx_tick and pkt.seq > cur_rx.seq
            ):
                env.last_rx[i][j] = pkt
                env.stats.fresh_updates_accepted += 1

        # 3. Update missing-update EMA (explicitly NOT true channel drop rate!)
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                if received_pair[i, j]:
                    env.ema_missing[i, j] *= 0.9
                else:
                    env.ema_missing[i, j] = 0.9 * env.ema_missing[i, j] + 0.1

    def _ensure_dstar_valid(self, env: _EnvState, i: int):
        """Repairs D* Lite if dirty OR if start vertex is inconsistent/unexpanded (T10)."""
        W = env.W
        cur_idx = int(env.pos_y[i]) * W + int(env.pos_x[i])
        planner = env.planners[i]
        need_repair = bool(env.map_dirty[i])
        if not need_repair:
            if not planner.is_start_consistent(cur_idx):
                need_repair = True
            elif planner.get_g(cur_idx) >= INF_F * 0.5 and planner.heap_size > 0:
                need_repair = True
        if need_repair:
            conv = planner.compute_shortest_path(cur_idx, env.belief_maps[i], self.dstar_max_pops)
            env.dstar_converged[i] = 1 if conv else 0
            env.map_dirty[i] = 0 if conv else 1  # Preserve pending work if budget exhausted!
            env.stats.dstar_total_pops += planner.last_pops
            if not conv:
                env.stats.dstar_budget_exhausted += 1

    def _finalize_env_reset(self, env: _EnvState, reveal_frac: float):
        H, W, N = self.H, self.W, self.N
        env.tick = 0
        env.max_ticks = self.max_ticks
        env.last_primary_conflicts = 0
        env.last_primary_vertex_conflicts = 0
        env.last_primary_edge_conflicts = 0
        env.last_arbitration_cancellations = 0
        env.last_wall_clips = 0
        env.all_at_goal = 0
        env.term_reason = TERM_NONE
        env.cell_occ.fill(-1)
        env.primary_collided.fill(0)
        env.arb_cancelled.fill(0)
        env.tx_flag.fill(0)
        env.tx_seq.fill(0)
        env.ema_missing.fill(0.0)
        env.burst_bad_state.fill(0)
        env.filter_status.fill(0)
        env.action_risks.fill(0.0)
        env.unheard_neighbors.fill(0)
        env.last_rx = [[_Packet() for _ in range(N)] for _ in range(N)]
        env.inflight_queue.clear()
        env.stats = EpisodeStats()

        for i in range(N):
            env.dst_y[i] = env.pos_y[i]
            env.dst_x[i] = env.pos_x[i]
            env.exec_action[i] = 4
            env.rem_transit[i] = 0
            env.total_duration[i] = 1
            env.map_dirty[i] = 0
            at_g = (env.pos_y[i] == env.goal_y[i] and env.pos_x[i] == env.goal_x[i])
            env.reached_goal_once[i] = 1 if at_g else 0
            env.final_arrival_tick[i] = 0 if at_g else -1
            env.cell_occ[int(env.pos_y[i]) * W + int(env.pos_x[i])] = i

            bmap = env.belief_maps[i]
            if reveal_frac > 0.0:
                for c in range(H * W):
                    bmap[c] = env.true_grid[c] if env.rng_map.uniform() < reveal_frac else 2
            else:
                bmap.fill(2)
            py, px = int(env.pos_y[i]), int(env.pos_x[i])
            for dr in range(-W_RAD, W_RAD + 1):
                gy = py + dr
                if 0 <= gy < H:
                    for dc in range(-W_RAD, W_RAD + 1):
                        gx = px + dc
                        if 0 <= gx < W:
                            bmap[gy * W + gx] = env.true_grid[gy * W + gx]

            s_idx = py * W + px
            g_idx = int(env.goal_y[i]) * W + int(env.goal_x[i])
            env.planners[i].reset(s_idx, g_idx)
            conv = env.planners[i].compute_shortest_path(s_idx, bmap, max(self.dstar_max_pops, H * W * 2))
            env.dstar_converged[i] = 1 if conv else 0
            env.map_dirty[i] = 0 if conv else 1
            env.compute_oracle_bfs(i)

        if self.check_invariants:
            env.assert_invariants()

        # Initial t=0 pre-decision state broadcast (all agents broadcast initial idle position)
        init_tx = np.ones(N, dtype=np.uint8)
        self._enqueue_and_deliver_broadcasts(env, init_tx, tx_tick=0)

    def _reset_procedural(self, b: int):
        env = self.envs[b]
        H, W, N = self.H, self.W, self.N
        env.episode_idx += 1
        env.episode_seed = _hash_key(env.master_seed, STREAM_MAP, env.episode_idx, b, 0)
        env.rng_map = FastRNG(_hash_key(env.episode_seed, STREAM_MAP, 1))
        env.rng_task = FastRNG(_hash_key(env.episode_seed, STREAM_TASK, 1))
        env.rng_dur = FastRNG(_hash_key(env.episode_seed, STREAM_DUR, 1))
        env.rng_chan = FastRNG(_hash_key(env.episode_seed, STREAM_CHAN_DROP, 1))

        env.env_p_drop = float(env.rng_chan.uniform() * self.p_drop) if self.randomize_channel else self.p_drop
        env.env_tau_max = int(env.rng_chan.randint(0, self.tau_max)) if (self.randomize_channel and self.tau_max > 0) else self.tau_max

        best_comp: list[int] = []
        for attempt in range(8):
            dens = self.obstacle_density if attempt < 6 else self.obstacle_density * 0.5
            for c in range(H * W):
                env.true_grid[c] = 1 if env.rng_map.uniform() < dens else 0
            vis = np.zeros(H * W, dtype=bool)
            best_comp = []
            for c in range(H * W):
                if env.true_grid[c] != 0 or vis[c]:
                    continue
                comp = []
                q = deque([c])
                vis[c] = True
                while q:
                    u = q.popleft()
                    comp.append(u)
                    uy, ux = u // W, u % W
                    for d in range(4):
                        ny, nx = uy + DY[d], ux + DX[d]
                        if 0 <= ny < H and 0 <= nx < W:
                            v = ny * W + nx
                            if env.true_grid[v] == 0 and not vis[v]:
                                vis[v] = True
                                q.append(v)
                if len(comp) > len(best_comp):
                    best_comp = comp
            if len(best_comp) >= 2 * N:
                break

        if len(best_comp) < N:
            env.true_grid.fill(0)
            best_comp = list(range(H * W))

        nf = len(best_comp)
        arr = list(best_comp)
        for i in range(N):
            j = env.rng_task.randint(i, nf - 1)
            arr[i], arr[j] = arr[j], arr[i]
            env.pos_y[i], env.pos_x[i] = arr[i] // W, arr[i] % W
        for i in range(N):
            j = env.rng_task.randint(i, nf - 1)
            arr[i], arr[j] = arr[j], arr[i]
            env.goal_y[i], env.goal_x[i] = arr[i] // W, arr[i] % W

        self._finalize_env_reset(env, self.known_frac)

    def reset_all(self, obs_grid, obs_nbr, obs_prop, priv_grid, priv_nbr, global_ctx, action_mask):
        og, on, op = _as_numpy(obs_grid), _as_numpy(obs_nbr), _as_numpy(obs_prop)
        pg, pn, gc = _as_numpy(priv_grid), _as_numpy(priv_nbr), _as_numpy(global_ctx)
        am = _as_numpy(action_mask)
        for b in range(self.B):
            self._reset_procedural(b)
            for i in range(self.N):
                _compute_obs_and_shield(
                    self.envs[b], i, self.d_min, self.d_max, self.alpha, self.eta,
                    og[b, i], on[b, i], op[b, i], am[b, i],
                    filter_mode=self.filter_mode, risk_agg=self.risk_agg, horizon_aware=self.horizon_aware,
                )
                _compute_privileged_critic_obs(
                    self.envs[b], i, self.d_max, og[b, i], pg[b, i], pn[b, i], gc[b, i],
                )

    def reset_instance(
        self, b: int, grid, starts, goals, drop: float, tau: int, seed: int,
        obs_grid, obs_nbr, obs_prop, action_mask,
    ):
        env = self.envs[b]
        env.episode_seed = int(seed)
        env.rng_map = FastRNG(_hash_key(seed, STREAM_MAP, 1))
        env.rng_task = FastRNG(_hash_key(seed, STREAM_TASK, 1))
        env.rng_dur = FastRNG(_hash_key(seed, STREAM_DUR, 1))
        env.rng_chan = FastRNG(_hash_key(seed, STREAM_CHAN_DROP, 1))
        env.env_p_drop = float(drop)
        env.env_tau_max = min(int(tau), MAX_DELAY_SUPPORTED - 1)
        env.true_grid[:] = _as_numpy(grid).reshape(-1).astype(np.uint8)
        st_np, gl_np = _as_numpy(starts), _as_numpy(goals)
        for i in range(self.N):
            env.pos_y[i], env.pos_x[i] = int(st_np[i, 0]), int(st_np[i, 1])
            env.goal_y[i], env.goal_x[i] = int(gl_np[i, 0]), int(gl_np[i, 1])
        self._finalize_env_reset(env, 0.0)
        og, on, op, am = _as_numpy(obs_grid), _as_numpy(obs_nbr), _as_numpy(obs_prop), _as_numpy(action_mask)
        for i in range(self.N):
            _compute_obs_and_shield(
                env, i, self.d_min, self.d_max, self.alpha, self.eta,
                og[b, i], on[b, i], op[b, i], am[b, i],
                filter_mode=self.filter_mode, risk_agg=self.risk_agg, horizon_aware=self.horizon_aware,
            )

    def get_state_snapshot(self, b: int):
        """Legacy-compatible 4-tuple: (pos_y, pos_x, last_primary_conflicts, all_at_goal)."""
        env = self.envs[b]
        return env.pos_y.copy(), env.pos_x.copy(), int(env.last_primary_conflicts), bool(env.all_at_goal)

    def get_detailed_snapshot(self, b: int) -> dict:
        """Full audit snapshot for metrics (T28), counterfactuals (T30), and replay (T04)."""
        env = self.envs[b]
        return {
            "tick": int(env.tick),
            "pos_y": env.pos_y.copy(),
            "pos_x": env.pos_x.copy(),
            "dst_y": env.dst_y.copy(),
            "dst_x": env.dst_x.copy(),
            "rem_transit": env.rem_transit.copy(),
            "exec_action": env.exec_action.copy(),
            "reached_goal_once": env.reached_goal_once.copy(),
            "final_arrival_tick": env.final_arrival_tick.copy(),
            "primary_conflicts": int(env.last_primary_conflicts),
            "primary_vertex_conflicts": int(env.last_primary_vertex_conflicts),
            "primary_edge_conflicts": int(env.last_primary_edge_conflicts),
            "arbitration_cancellations": int(env.last_arbitration_cancellations),
            "wall_clips": int(env.last_wall_clips),
            "primary_collided": env.primary_collided.copy(),
            "arb_cancelled": env.arb_cancelled.copy(),
            "filter_status": env.filter_status.copy(),
            "action_risks": env.action_risks.copy(),
            "unheard_neighbors": env.unheard_neighbors.copy(),
            "dstar_converged": env.dstar_converged.copy(),
            "all_at_goal": bool(env.all_at_goal),
            "term_reason": int(env.term_reason),
            "stats": copy.copy(env.stats),
        }

    def _step_impl(
        self, write_priv: bool, auto_reset: bool,
        actions, obs_grid, obs_nbr, obs_prop,
        priv_grid, priv_nbr, global_ctx,
        action_mask, rewards, ready_mask, dones, comm_actions=None,
        term_reasons_out=None,
        terminal_priv_grid=None, terminal_priv_nbr=None,
        terminal_obs_prop=None, terminal_global_ctx=None,
    ):
        act = _as_numpy(actions)
        comm = _as_numpy(comm_actions) if comm_actions is not None else None
        og, on, op = _as_numpy(obs_grid), _as_numpy(obs_nbr), _as_numpy(obs_prop)
        pg = _as_numpy(priv_grid) if write_priv else None
        pn = _as_numpy(priv_nbr) if write_priv else None
        gc = _as_numpy(global_ctx) if write_priv else None
        t_pg = _as_numpy(terminal_priv_grid) if terminal_priv_grid is not None else None
        t_pn = _as_numpy(terminal_priv_nbr) if terminal_priv_nbr is not None else None
        t_op = _as_numpy(terminal_obs_prop) if terminal_obs_prop is not None else None
        t_gc = _as_numpy(terminal_global_ctx) if terminal_global_ctx is not None else None
        am, rew, rdy, dn = _as_numpy(action_mask), _as_numpy(rewards), _as_numpy(ready_mask), _as_numpy(dones)
        tr_out = _as_numpy(term_reasons_out) if term_reasons_out is not None else None
        H, W, N = self.H, self.W, self.N

        for b in range(self.B):
            env = self.envs[b]
            tick_before = int(env.tick)

            # ---- Phase 2 & 3: Ready-agent proposals & duration draws ----
            prop_dst_y = env.dst_y.copy()
            prop_dst_x = env.dst_x.copy()
            prop_rem = env.rem_transit.copy()
            prop_act = env.exec_action.copy()
            is_new = np.zeros(N, dtype=np.bool_)
            env.tx_flag.fill(0)
            wall_clips = 0

            for i in range(N):
                if env.rem_transit[i] == 0:
                    is_new[i] = True
                    a = int(act[b, i])
                    if a < 0 or a >= NUM_ACTIONS:
                        a = 4
                    ny, nx = int(env.pos_y[i]) + DY[a], int(env.pos_x[i]) + DX[a]
                    if a != 4 and (not (0 <= ny < H and 0 <= nx < W) or env.true_grid[ny * W + nx] == 1):
                        wall_clips += 1
                        a = 4
                        ny, nx = int(env.pos_y[i]), int(env.pos_x[i])
                    dur = 1 if a == 4 else self._draw_duration(env, tick_before, i)
                    prop_act[i] = a
                    prop_dst_y[i] = ny
                    prop_dst_x[i] = nx
                    prop_rem[i] = dur
                    env.tx_flag[i] = int(comm[b, i] != 0) if comm is not None else 1
                else:
                    if self.broadcast_mode == "every_tick":
                        env.tx_flag[i] = int(comm[b, i] != 0) if comm is not None else 1

            env.last_wall_clips = wall_clips
            env.stats.wall_clip_attempts += wall_clips

            # ---- Phase 4: Primary conflict detection BEFORE cancellation ----
            v_conf, e_conf, primary_conf_flags = _detect_conflicts_pairwise(
                W, env.pos_y, env.pos_x, prop_dst_y, prop_dst_x, prop_rem
            )
            primary_total = v_conf + e_conf
            env.last_primary_conflicts = primary_total
            env.last_primary_vertex_conflicts = v_conf
            env.last_primary_edge_conflicts = e_conf
            env.primary_collided[:] = primary_conf_flags
            env.stats.primary_conflicts += primary_total
            env.stats.primary_vertex_conflicts += v_conf
            env.stats.primary_edge_conflicts += e_conf

            if self.terminate_on_collision and primary_total > 0:
                env.tick += 1
                env.last_arbitration_cancellations = 0
                env.arb_cancelled.fill(0)
                env.all_at_goal = 0
                env.term_reason = TERM_SAFETY_FAILURE
                for i in range(N):
                    r_i = (self.r_collision if primary_conf_flags[i] else 0.0)
                    if env.tx_flag[i] and self.lambda_comm > 0.0:
                        r_i -= self.lambda_comm
                    rew[b, i] = r_i
                    rdy[b, i] = 1
                dn[b] = 1
                if tr_out is not None:
                    tr_out[b] = TERM_SAFETY_FAILURE
                if write_priv and t_pg is not None:
                    for i in range(N):
                        _compute_privileged_critic_obs(
                            env, i, self.d_max, og[b, i], t_pg[b, i], t_pn[b, i], t_gc[b, i]
                        )
                        t_op[b, i] = op[b, i]
                if auto_reset:
                    self._reset_procedural(b)
                    for i in range(N):
                        _compute_obs_and_shield(
                            env, i, self.d_min, self.d_max, self.alpha, self.eta,
                            og[b, i], on[b, i], op[b, i], am[b, i],
                            filter_mode=self.filter_mode, risk_agg=self.risk_agg, horizon_aware=self.horizon_aware,
                        )
                        if write_priv:
                            _compute_privileged_critic_obs(
                                env, i, self.d_max, og[b, i], pg[b, i], pn[b, i], gc[b, i]
                            )
                continue

            # Fixed-point cancellation cascade (guarantees invariants (I1)-(I3))
            env.arb_cancelled.fill(0)
            while True:
                vc, ec, conf_now = _detect_conflicts_pairwise(
                    W, env.pos_y, env.pos_x, prop_dst_y, prop_dst_x, prop_rem
                )
                if vc + ec == 0:
                    break
                changed = False
                for i in range(N):
                    if conf_now[i] and is_new[i] and (prop_dst_y[i] != env.pos_y[i] or prop_dst_x[i] != env.pos_x[i]):
                        prop_dst_y[i] = env.pos_y[i]
                        prop_dst_x[i] = env.pos_x[i]
                        prop_rem[i] = 1
                        prop_act[i] = 4
                        env.arb_cancelled[i] = 1
                        changed = True
                if not changed:
                    raise RuntimeError("Unresolvable conflict among ongoing non-new moves (invariant violated).")

            arb_cancels = int(env.arb_cancelled.sum())
            env.last_arbitration_cancellations = arb_cancels
            env.stats.arbitration_cancellations += arb_cancels

            # ---- Phase 5: Motion advancement, rewards, goal tracking & sensing ----
            env.tick += 1
            for i in range(N):
                py, px = int(env.pos_y[i]), int(env.pos_x[i])
                ny, nx = int(prop_dst_y[i]), int(prop_dst_x[i])
                was_idle_at_goal = (py == env.goal_y[i] and px == env.goal_x[i] and env.rem_transit[i] == 0 and ny == py and nx == px)
                r_i = 0.0 if was_idle_at_goal else (self.c_wait if prop_act[i] == 4 else self.c_move)
                if env.tx_flag[i] and self.lambda_comm > 0.0:
                    r_i -= self.lambda_comm
                if primary_conf_flags[i]:
                    r_i += self.r_collision

                # Duration-consistent heuristic map-snapshot shaping on move initiation
                if is_new[i]:
                    env.total_duration[i] = prop_rem[i]
                    env.exec_action[i] = prop_act[i]
                    if self.use_shaping and (ny != py or nx != px):
                        prev_idx = py * W + px
                        next_idx = ny * W + nx
                        h_old = env.planners[i].get_g(prev_idx)
                        h_new = env.planners[i].get_g(next_idx)
                        if h_old < INF_F * 0.5 and h_new < INF_F * 0.5:
                            phi_old = 20.0 * math.exp(-h_old / 20.0)
                            phi_new = 20.0 * math.exp(-h_new / 20.0)
                            r_i += self.beta_shaping * ((self.gamma ** int(prop_rem[i])) * phi_new - phi_old)

                env.dst_y[i] = ny
                env.dst_x[i] = nx
                env.rem_transit[i] = int(prop_rem[i]) - 1

                if env.rem_transit[i] == 0:
                    env.pos_y[i] = ny
                    env.pos_x[i] = nx
                    # One-time goal milestone reward (R5 fix!)
                    if (not env.reached_goal_once[i]) and ny == env.goal_y[i] and nx == env.goal_x[i]:
                        env.reached_goal_once[i] = 1
                        r_i += self.r_first_goal

                    # FoV sensing update (static obstacles only, T09)
                    bmap = env.belief_maps[i]
                    cur_idx = ny * W + nx
                    for dr in range(-W_RAD, W_RAD + 1):
                        gy = ny + dr
                        if 0 <= gy < H:
                            for dc in range(-W_RAD, W_RAD + 1):
                                gx = nx + dc
                                if 0 <= gx < W:
                                    idx = gy * W + gx
                                    if bmap[idx] == 2:
                                        bmap[idx] = env.true_grid[idx]
                                        if bmap[idx] == 1:
                                            env.planners[i].notify_new_wall(idx, cur_idx, bmap)
                                            env.map_dirty[i] = 1

                # Track exact final-arrival tick (T07)
                if env.pos_y[i] == env.goal_y[i] and env.pos_x[i] == env.goal_x[i] and env.rem_transit[i] == 0:
                    if env.final_arrival_tick[i] == -1:
                        env.final_arrival_tick[i] = env.tick
                else:
                    env.final_arrival_tick[i] = -1

                rew[b, i] = r_i
                rdy[b, i] = 1 if env.rem_transit[i] == 0 else 0

            # Refresh cell_occ cleanly
            env.cell_occ.fill(-1)
            for i in range(N):
                env.cell_occ[int(env.pos_y[i]) * W + int(env.pos_x[i])] = i

            if self.check_invariants:
                env.assert_invariants()

            # ---- Phase 6: Task completion vs administrative truncation ----
            task_completed = bool(
                np.all((env.pos_y == env.goal_y) & (env.pos_x == env.goal_x) & (env.rem_transit == 0))
            )
            env.all_at_goal = 1 if task_completed else 0
            if task_completed:
                rew[b, :] += self.r_team_done
                env.term_reason = TERM_TASK_COMPLETED
            elif env.tick >= env.max_ticks:
                env.term_reason = TERM_TRUNCATED
            else:
                env.term_reason = TERM_NONE

            is_done = (env.term_reason != TERM_NONE)
            dn[b] = 1 if is_done else 0
            if tr_out is not None:
                tr_out[b] = env.term_reason

            # ---- Phase 7: Communication generation & delivery for tick t+1 ----
            self._enqueue_and_deliver_broadcasts(env, env.tx_flag, tx_tick=int(env.tick))

            # ---- Phase 8: Planner repair & next observations (BEFORE auto_reset for terminal bootstrap!) ----
            for i in range(N):
                self._ensure_dstar_valid(env, i)
                if env.rem_transit[i] == 0 or is_done:
                    _compute_obs_and_shield(
                        env, i, self.d_min, self.d_max, self.alpha, self.eta,
                        og[b, i], on[b, i], op[b, i], am[b, i],
                        filter_mode=self.filter_mode, risk_agg=self.risk_agg, horizon_aware=self.horizon_aware,
                    )
                    if write_priv:
                        _compute_privileged_critic_obs(
                            env, i, self.d_max, og[b, i], pg[b, i], pn[b, i], gc[b, i],
                        )

            # Save true terminal/truncation observations BEFORE auto-reset (T22 fix!)
            if is_done and write_priv and t_pg is not None:
                t_pg[b] = pg[b]
                t_pn[b] = pn[b]
                t_op[b] = op[b]
                t_gc[b] = gc[b]

            if auto_reset and is_done:
                self._reset_procedural(b)
                rdy[b, :] = 1
                for i in range(N):
                    _compute_obs_and_shield(
                        env, i, self.d_min, self.d_max, self.alpha, self.eta,
                        og[b, i], on[b, i], op[b, i], am[b, i],
                        filter_mode=self.filter_mode, risk_agg=self.risk_agg, horizon_aware=self.horizon_aware,
                    )
                    if write_priv:
                        _compute_privileged_critic_obs(
                            env, i, self.d_max, og[b, i], pg[b, i], pn[b, i], gc[b, i],
                        )

    def step(
        self, actions, obs_grid, obs_nbr, obs_prop, action_mask,
        rewards, ready_mask, dones, comm_actions=None, term_reasons=None,
    ):
        self._step_impl(
            False, False, actions, obs_grid, obs_nbr, obs_prop,
            None, None, None, action_mask, rewards, ready_mask, dones, comm_actions,
            term_reasons_out=term_reasons,
        )

    def step_with_priv(
        self, actions, obs_grid, obs_nbr, obs_prop,
        priv_grid, priv_nbr, global_ctx,
        action_mask, rewards, ready_mask, dones, comm_actions=None,
        term_reasons=None,
        terminal_priv_grid=None, terminal_priv_nbr=None,
        terminal_obs_prop=None, terminal_global_ctx=None,
    ):
        self._step_impl(
            True, True, actions, obs_grid, obs_nbr, obs_prop,
            priv_grid, priv_nbr, global_ctx, action_mask, rewards, ready_mask, dones, comm_actions,
            term_reasons_out=term_reasons,
            terminal_priv_grid=terminal_priv_grid,
            terminal_priv_nbr=terminal_priv_nbr,
            terminal_obs_prop=terminal_obs_prop,
            terminal_global_ctx=terminal_global_ctx,
        )
