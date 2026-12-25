#!/usr/bin/env python3
"""
Reproducible MovingAI MAPF Benchmark Acquisition & Split Manifest Builder (T31).

Downloads official MovingAI 2D grid MAPF bulk archives from
https://movingai.com/benchmarks/mapf/ (Stern et al., SoCS 2019), extracts
declared disjoint train/validation and held-out test maps + scenarios,
records SHA-256 checksums, validates every instance (bounds, obstacles,
uniqueness, individual reachability), and writes configs/benchmark_manifest.csv.
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from movingai_loader import load_movingai_instance, validate_instance

MAPS_ZIP_URL = "https://movingai.com/benchmarks/mapf/mapf-map.zip"
SCEN_RANDOM_ZIP_URL = "https://movingai.com/benchmarks/mapf/mapf-scen-random.zip"
# Fallback URLs used on MovingAI mirror
MAPS_ZIP_ALT = "https://movingai.com/benchmarks/mapf/maps.zip"
SCEN_RANDOM_ALT = "https://movingai.com/benchmarks/mapf/random.zip"

# Strictly disjoint map assignment (no map or crop shared between train/val and held-out test!)
SELECTED_MAPS = {
    # Train / Validation maps
    "random-32-32-10": ("train_val", "random"),
    "room-32-32-4": ("train_val", "room"),
    "empty-32-32": ("train_val", "empty"),
    # Held-out Test maps (never touched during training or validation selection!)
    "random-32-32-20": ("test", "random"),
    "warehouse-10-20-10-2-1": ("test", "warehouse"),
    "maze-32-32-4": ("test", "maze"),
    "random-64-64-20": ("test_scale", "random"),
}


def fetch_zip(primary_url: str, fallback_url: str) -> tuple[bytes, str]:
    for url in (primary_url, fallback_url):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DelayAwareMAPF-Research/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
                print(f"[T31] Downloaded {url} ({len(data)/1024:.1f} KB)")
                return data, url
        except Exception as exc:
            print(f"[T31] URL {url} unavailable ({exc}); trying next...")
    raise RuntimeError(f"Failed to download from both {primary_url} and {fallback_url}")


def main():
    maps_root = ROOT / "maps"
    maps_bytes, maps_src = fetch_zip(MAPS_ZIP_URL, MAPS_ZIP_ALT)
    scen_bytes, scen_src = fetch_zip(SCEN_RANDOM_ZIP_URL, SCEN_RANDOM_ALT)

    map_paths: dict[str, Path] = {}
    with zipfile.ZipFile(io.BytesIO(maps_bytes)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if not name.endswith(".map"):
                continue
            stem = Path(name).stem
            if stem in SELECTED_MAPS:
                split, _ = SELECTED_MAPS[stem]
                out_dir = maps_root / split
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / name
                out_file.write_bytes(zf.read(member))
                map_paths[stem] = out_file

    scen_paths: dict[str, list[Path]] = {k: [] for k in SELECTED_MAPS}
    with zipfile.ZipFile(io.BytesIO(scen_bytes)) as zf:
        for member in sorted(zf.namelist()):
            name = Path(member).name
            if not name.endswith(".scen"):
                continue
            for stem, (split, _) in SELECTED_MAPS.items():
                if name.startswith(stem + "-random-") and len(scen_paths[stem]) < 10:
                    out_dir = maps_root / split
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_file = out_dir / name
                    out_file.write_bytes(zf.read(member))
                    scen_paths[stem].append(out_file)

    manifest_rows = []
    for stem, (split, family) in SELECTED_MAPS.items():
        if stem not in map_paths:
            print(f"[WARN] Map {stem} not found in archive")
            continue
        mp = map_paths[stem]
        m_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
        agent_counts = (8, 16, 32) if "64-64" not in stem else (32, 64)
        for sp in sorted(scen_paths[stem])[:5]:
            s_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            for n_agents in agent_counts:
                try:
                    inst = load_movingai_instance(mp, sp, num_agents=n_agents, offset=0, family=family)
                    stats = validate_instance(inst)
                    manifest_rows.append({
                        "split": split,
                        "family": family,
                        "map_name": stem,
                        "map_file": str(mp.relative_to(ROOT)).replace("\\", "/"),
                        "map_sha256": m_sha,
                        "scen_file": str(sp.relative_to(ROOT)).replace("\\", "/"),
                        "scen_sha256": s_sha,
                        "num_agents": n_agents,
                        "offset": 0,
                        **stats,
                    })
                except Exception as exc:
                    print(f"  [SKIP] {stem} {sp.name} N={n_agents}: {exc}")

    manifest_path = ROOT / "configs" / "benchmark_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_rows:
        with open(manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)
        print(f"[T31] Validated & wrote {len(manifest_rows)} benchmark entries to {manifest_path}")
        # Verify strict map disjointness between train_val and test/test_scale
        tr_maps = {r["map_name"] for r in manifest_rows if r["split"] == "train_val"}
        te_maps = {r["map_name"] for r in manifest_rows if r["split"].startswith("test")}
        assert tr_maps.isdisjoint(te_maps), f"Split overlap: {tr_maps & te_maps}"
        print(f"[T31] Disjoint splits verified: train_val={sorted(tr_maps)} | test={sorted(te_maps)}")


if __name__ == "__main__":
    main()
