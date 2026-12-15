"""Fit a position-feedback policy from probe demonstrations and try new reset seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ego_sim.worlds.cli import verify

from .task import HandleTask, command


def run(world, out):
    bindings = verify(world)
    out.mkdir(parents=True, exist_ok=False)
    env = HandleTask(world / "scene.xml")
    # Use measured probe coordinates and door angle only, no time or target phase.
    states = []
    targets = []
    for seed in range(4):
        obs = env.reset(seed)
        for i in range(120):
            states.append(obs[[0, 1, 4]])
            action = command(i)
            targets.append(action)
            obs, _, _, _, _ = env.step(action)
    X, Y = np.array(states), np.array(targets)
    np.savez_compressed(out / "neighbors.npz", states=X, targets=Y)
    tree = cKDTree(X)
    results = []
    for seed in range(100, 110):
        obs = env.reset(seed)
        for _ in range(160):
            dist, idx = tree.query(obs[[0, 1, 4]], k=4)
            action = np.average(Y[idx], axis=0, weights=1 / (dist + 1e-6))
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                break
        results.append(dict(seed=seed, steps=env.steps, success=done, angle=float(obs[4]), **info))
    payload = dict(
        scene=bindings["scene.xml"],
        task="contact probe imitation on the same geometry, 3 mm reset perturbations",
        method="four-nearest-neighbor regression on simulated x, y and hinge angle",
        train_seeds=[0, 1, 2, 3],
        results=results,
    )
    (out / "scores.json").write_text(json.dumps(payload, indent=2))
    print("probe successes", sum(r["success"] for r in results), len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.world, args.out)
