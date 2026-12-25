# src/movingai_loader.py
"""
MovingAI .map and .scen loader with (x, y) -> (y, x) normalization,
largest 4-connected-component cropping, strict instance validation (T31),
and procedural synthetic benchmark generation (random, warehouse, corridor)
for offline smoke testing and split verification.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np

PASSABLE_CHARS = {".", "G"}
DY = (-1, 1, 0, 0)
DX = (0, 0, 1, -1)


@dataclass(frozen=True)
class MapfInstance:
    name: str
    grid: np.ndarray                     # [H, W] uint8: 0=free, 1=wall
    starts: np.ndarray                   # [N, 2] int32: (y, x)
    goals: np.ndarray                    # [N, 2] int32: (y, x)
    scen_opt_lens: np.ndarray | None = None
    family: str = "unknown"
    source_file: str = "synthetic"
    source_sha256: str = ""
    crop_origin: tuple[int, int] | None = None


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_movingai_map(map_path: str | Path) -> np.ndarray:
    """Loads a standard MovingAI .map file into a [H, W] uint8 array (0=free, 1=wall)."""
    lines = Path(map_path).read_text().splitlines()
    height = width = None
    map_start = None
    for idx, line in enumerate(lines):
        s = line.strip()
        if s.startswith("height"):
            height = int(s.split()[1])
        elif s.startswith("width"):
            width = int(s.split()[1])
        elif s == "map":
            map_start = idx + 1
            break
    if height is None or width is None or map_start is None:
        raise ValueError(f"Malformed MovingAI map header in {map_path}")

    grid = np.ones((height, width), dtype=np.uint8)
    for r in range(height):
        row_str = lines[map_start + r].strip()
        for c, ch in enumerate(row_str[:width]):
            if ch in PASSABLE_CHARS:
                grid[r, c] = 0
    return grid


def load_movingai_scen(
    scen_path: str | Path,
    num_agents: int,
    offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads (starts, goals, opt_lens) from MovingAI .scen converting (x,y) -> (y,x)."""
    rows = []
    for line in Path(scen_path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("version"):
            continue
        parts = s.split()
        sx, sy = int(parts[4]), int(parts[5])
        gx, gy = int(parts[6]), int(parts[7])
        opt_len = float(parts[8])
        rows.append(((sy, sx), (gy, gx), opt_len))

    selected = rows[offset : offset + num_agents]
    if len(selected) < num_agents:
        raise ValueError(
            f"{scen_path} has only {len(rows)} tasks; requested {num_agents} from offset {offset}"
        )
    starts = np.array([r[0] for r in selected], dtype=np.int32)
    goals = np.array([r[1] for r in selected], dtype=np.int32)
    opt_lens = np.array([r[2] for r in selected], dtype=np.float32)
    return starts, goals, opt_lens


def load_movingai_instance(
    map_path: str | Path,
    scen_path: str | Path,
    num_agents: int,
    offset: int = 0,
    family: str = "movingai",
) -> MapfInstance:
    grid = load_movingai_map(map_path)
    starts, goals, opt_lens = load_movingai_scen(scen_path, num_agents, offset=offset)
    inst = MapfInstance(
        name=f"{Path(scen_path).stem}_N{num_agents}_off{offset}",
        grid=grid,
        starts=starts,
        goals=goals,
        scen_opt_lens=opt_lens,
        family=family,
        source_file=str(Path(map_path).name),
        source_sha256=file_sha256(map_path),
    )
    validate_instance(inst)
    return inst


def validate_instance(inst: MapfInstance) -> dict:
    """
    Validates bounds, obstacle-free starts/goals, pairwise distinctness, and
    individual 4-connected reachability (T31.7-T31.8).
    Note: individual reachability does NOT guarantee joint MAPF solvability!
    Returns difficulty/topology statistics.
    """
    H, W = inst.grid.shape
    N = len(inst.starts)
    assert inst.starts.shape == (N, 2) and inst.goals.shape == (N, 2)

    s_set = set()
    g_set = set()
    indiv_dists = []

    for i in range(N):
        sy, sx = int(inst.starts[i, 0]), int(inst.starts[i, 1])
        gy, gx = int(inst.goals[i, 0]), int(inst.goals[i, 1])
        assert 0 <= sy < H and 0 <= sx < W, f"Start {i} out of bounds: ({sy},{sx})"
        assert 0 <= gy < H and 0 <= gx < W, f"Goal {i} out of bounds: ({gy},{gx})"
        assert inst.grid[sy, sx] == 0, f"Start {i} on obstacle: ({sy},{sx})"
        assert inst.grid[gy, gx] == 0, f"Goal {i} on obstacle: ({gy},{gx})"
        assert (sy, sx) not in s_set, f"Duplicate start at ({sy},{sx})"
        assert (gy, gx) not in g_set, f"Duplicate goal at ({gy},{gx})"
        s_set.add((sy, sx))
        g_set.add((gy, gx))

        # BFS reachability from start to goal
        dist = -1
        q = deque([(sy, sx, 0)])
        vis = {(sy, sx)}
        while q:
            y, x, d = q.popleft()
            if (y, x) == (gy, gx):
                dist = d
                break
            for k in range(4):
                ny, nx = y + DY[k], x + DX[k]
                if 0 <= ny < H and 0 <= nx < W and inst.grid[ny, nx] == 0 and (ny, nx) not in vis:
                    vis.add((ny, nx))
                    q.append((ny, nx, d + 1))
        assert dist >= 0, f"Agent {i} goal ({gy},{gx}) unreachable from start ({sy},{sx})"
        indiv_dists.append(dist)

    free_cells = int(np.sum(inst.grid == 0))
    return {
        "name": inst.name,
        "family": inst.family,
        "H": H,
        "W": W,
        "N": N,
        "free_cells": free_cells,
        "obstacle_frac": float(1.0 - free_cells / max(1, H * W)),
        "agent_density_on_free": float(N / max(1, free_cells)),
        "mean_indiv_dist": float(np.mean(indiv_dists)),
        "max_indiv_dist": int(np.max(indiv_dists)),
        "lb_soc": int(np.sum(indiv_dists)),
        "individually_reachable": True,
    }


def largest_connected_component(grid: np.ndarray) -> list[tuple[int, int]]:
    H, W = grid.shape
    visited = np.zeros((H, W), dtype=bool)
    best_comp: list[tuple[int, int]] = []
    for r in range(H):
        for c in range(W):
            if grid[r, c] != 0 or visited[r, c]:
                continue
            comp = []
            q = deque([(r, c)])
            visited[r, c] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == 0 and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) > len(best_comp):
                best_comp = comp
    return best_comp


def sample_submap_instance(
    full_grid: np.ndarray,
    crop_h: int,
    crop_w: int,
    num_agents: int,
    seed: int,
    name: str = "crop",
    family: str = "synthetic",
    source_file: str = "synthetic",
    source_sha256: str = "",
) -> MapfInstance:
    """Crops a (crop_h, crop_w) patch and samples individually-reachable unique start/goal pairs."""
    rng = np.random.default_rng(seed)
    H, W = full_grid.shape
    r0 = int(rng.integers(0, max(1, H - crop_h + 1)))
    c0 = int(rng.integers(0, max(1, W - crop_w + 1)))
    patch = full_grid[r0 : r0 + crop_h, c0 : c0 + crop_w].copy()
    comp = largest_connected_component(patch)
    if len(comp) < 2 * num_agents:
        raise ValueError(
            f"Cropped patch has only {len(comp)} connected cells for {num_agents} agents"
        )
    idx_s = rng.choice(len(comp), size=num_agents, replace=False)
    idx_g = rng.choice(len(comp), size=num_agents, replace=False)
    starts = np.array([comp[i] for i in idx_s], dtype=np.int32)
    goals = np.array([comp[i] for i in idx_g], dtype=np.int32)
    return MapfInstance(
        name=name,
        grid=patch,
        starts=starts,
        goals=goals,
        family=family,
        source_file=source_file,
        source_sha256=source_sha256,
        crop_origin=(r0, c0),
    )


def generate_synthetic_instance(
    height: int = 32,
    width: int = 32,
    num_agents: int = 16,
    topology: str = "random",
    obstacle_density: float = 0.20,
    seed: int = 0,
) -> MapfInstance:
    """Generates an individually-reachable synthetic MAPF instance ('random', 'warehouse', or 'corridor')."""
    rng = np.random.default_rng(seed)
    if topology == "warehouse":
        grid = np.zeros((height, width), dtype=np.uint8)
        for r in range(2, height - 2, 3):
            for c in range(2, width - 2):
                if c % 6 not in (0, 1):
                    grid[r, c] = 1
    elif topology == "corridor":
        grid = np.ones((height, width), dtype=np.uint8)
        for r in range(1, height - 1, 3):
            grid[r, 1 : width - 1] = 0
        for c in range(2, width - 2, 4):
            grid[1 : height - 1, c] = 0
    else:
        grid = (rng.random((height, width)) < obstacle_density).astype(np.uint8)
    return sample_submap_instance(
        grid, height, width, num_agents, seed=seed + 13,
        name=f"synth_{topology}_{height}x{width}_N{num_agents}_s{seed}",
        family=f"synthetic_{topology}",
    )
