"""Run the agent on many random scenes and summarise the results.

    python scripts/benchmark.py --scenes 100 --workers 4

Every scene has 1-6 cubes, 0-2 obstacles and a bin at a random pose that is hidden from the agent.
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_episode import select_gl_backend  # noqa: E402

select_gl_backend(viewer=False)            # before anything imports mujoco


def run_scene(seed: int) -> dict:
    from pickplace.agent.agent import PickPlaceAgent
    from pickplace.simulation.config import random_scene
    from pickplace.simulation.evaluator import run_episode

    n_cubes, n_obstacles = 1 + seed % 6, seed % 3
    cfg = random_scene(seed, n_cubes, n_obstacles=n_obstacles, randomize_bin_pose=True, bin_known=False)
    res, _ = run_episode(cfg, PickPlaceAgent)
    return dict(seed=seed, cubes=res.n_targets, obstacles=n_obstacles, placed=res.n_placed,
                collision_steps=res.collision_steps, sim_time=round(res.sim_time, 2), timed_out=res.timed_out,
                error=res.error)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--json", type=Path, help="write the per-scene results to this file")
    a = ap.parse_args()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run_scene, range(a.first_seed, a.first_seed + a.scenes), chunksize=1)
    cubes, placed = sum(r["cubes"] for r in rows), sum(r["placed"] for r in rows)
    complete = sum(r["placed"] == r["cubes"] for r in rows)
    print(f"cubes placed        {placed}/{cubes} ({placed / cubes:.1%})")
    print(f"scenes completed    {complete}/{len(rows)} ({complete / len(rows):.1%})")
    print(f"scenes w/ collision {sum(r['collision_steps'] > 0 for r in rows)}/{len(rows)}")
    print(f"time per cube       {sum(r['sim_time'] for r in rows) / cubes:.1f} s (simulated)")
    for r in rows:
        if r["placed"] < r["cubes"] or r["collision_steps"] or r["error"]:
            print("  incomplete:", r)
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
