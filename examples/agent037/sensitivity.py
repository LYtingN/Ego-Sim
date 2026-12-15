"""Stress-test a frozen controller. Keep the nominal arm, scores and scene unchanged."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from ego_sim.worlds.cli import digest, verify

from .arm_policy import rollout
from .scara import ArmTask


def run(world, policy, output):
    bindings = verify(world)
    report = json.loads((policy / "results.json").read_text())
    if report["scene_sha256"] != bindings["scene.xml"] or report["policy_sha256"] != digest(policy / "policy.npz"):
        raise ValueError("policy or world changed")
    params = np.load(policy / "policy.npz")
    results = []
    # A single fixed reset. One-factor stress checks are not a success-rate estimate.
    for dx, dy, factor in [(0, 0, 1), (-0.02, 0, 1), (0.02, 0, 1), (0, -0.02, 1), (0, 0.02, 1), (0, 0, 0.5), (0, 0, 2)]:
        task = ArmTask(world / "scene.xml")
        m = task.model
        m.body("platform").pos[:2] += [dx, dy]
        hinge = m.joint("fridge_hinge").dofadr[0]
        m.dof_frictionloss[hinge] *= factor
        mj.mj_setConst(m, task.data)
        stats, _ = rollout(task, params["inputs"], params["targets"], seed=400)
        results.append(dict(platform_offset_m=[dx, dy], friction_multiplier=factor, **stats))
        print(dx, dy, factor, round(stats["angle_rad"], 3), stats["success"], stats["other"], flush=True)
    with output.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
