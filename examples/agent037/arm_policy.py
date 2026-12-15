"""Supervised controller on a physical three-joint arm. No hidden simulation state writes during rollout."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ego_sim.worlds.cli import digest, verify

from .scara import ArmTask, solution


def learn(env):
    X, Y = [], []
    for seed in [0, 1, 2]:
        obs = env.reset(seed)
        states = []
        for i in range(180):
            states.append(obs.copy())
            obs, _, _, _, info = env.step(solution(i))
        if info["other"] or obs[6] < 1.35 or info["contacts"] == 0:
            raise RuntimeError(f"unsafe demonstration seed {seed}: {info}")
        for i, s in enumerate(states):
            X.append(s[[0, 1, 2, 6]])
            Y.append(solution(min(i + 2, 179)))
    return np.stack(X), np.stack(Y)


def rollout(env, inputs, targets, seed, idle=False):
    tree = cKDTree(inputs)
    obs = env.reset(seed)
    initial = obs[:3].copy()
    filtered = initial.copy()
    q = []
    controls = []
    angles = []
    minimum = 0
    for _ in range(180):
        dist, idx = tree.query(obs[[0, 1, 2, 6]], k=3)
        target = initial if idle else np.average(targets[idx], axis=0, weights=1 / (dist + 1e-5))
        # Limit command slew to prevent the door overtaking the hook at the end.
        filtered += 0.36 * (target - filtered)
        obs, _, done, _, info = env.step(filtered)
        if env.hinge.qfrc_applied[0] or not np.isfinite(obs).all():
            raise RuntimeError("invalid dynamics")
        minimum = min([minimum] + [float(c.dist) for c in env.data.contact])
        q.append(env.data.qpos.copy())
        controls.append(filtered.copy())
        angles.append(float(obs[6]))
    a = env.model
    touch = [{a.geom(i).name for i in c.geom} for c in env.data.contact]
    support = {"fridge_pet__collision", "fridge_water_floor__collision"} in touch
    passed = (
        bool(done and support)
        if not idle
        else bool(abs(angles[-1]) < 0.01 and support and info["contacts"] == 0 and not info["other"])
    )
    return dict(
        seed=seed,
        angle_rad=angles[-1],
        max_sampled_penetration_m=-minimum,
        bottle_on_rack=support,
        success=passed,
        **info,
    ), dict(qpos=q, targets=controls, angle=angles)


def train(run, out):
    binding = verify(run)
    out.mkdir(exist_ok=False, parents=True)
    env = ArmTask(run / "scene.xml")
    X, Y = learn(env)
    np.savez_compressed(out / "policy.npz", inputs=X, targets=Y)
    results = []
    for seed in range(200, 210):
        stats, rec = rollout(env, X, Y, seed)
        print(stats, flush=True)
        if seed == 200:
            np.savez_compressed(out / "trace.npz", **rec)
        results.append(stats)
    idle, _ = rollout(env, X, Y, 210, idle=True)
    report = dict(
        scene_sha256=binding["scene.xml"],
        policy_sha256=digest(out / "policy.npz"),
        train_seeds=[0, 1, 2],
        observations=["pan", "elbow", "wrist", "door angle"],
        task="Fixed robot and hook. Initial joints +/-0.002 rad. No grasp or locomotion.",
        negative_control=idle,
        results=results,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))
