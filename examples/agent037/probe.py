"""Contact-only experiment, negative control and free-body diagnostics on the full world."""

import argparse
import json
from pathlib import Path

import numpy as np

from ego_sim.worlds.clearance import audit
from ego_sim.worlds.cli import verify

from .task import HandleTask, command


def measure(run, out):
    bindings = verify(run)
    task = HandleTask(run / "scene.xml")
    a, d = task.model, task.data
    rows = []
    for seed in range(11):
        task.reset(seed)
        q = []
        forces = []
        minimum = 0.0
        for i in range(135):
            obs, _, _, _, info = task.step(command(i) if seed != 10 else [-0.313, -0.296])
            q.append(d.qpos.copy())
            forces.append([x.qfrc_applied[0] for x in task.joints])
            minimum = min([minimum] + [float(c.dist) for c in d.contact])
            if task.hinge.qfrc_applied[0] or not np.isfinite(obs).all():
                raise RuntimeError("Invalid drive")
        if seed == 0:
            np.savez_compressed(out / "contact.npz", qpos=q, probe_forces=forces, dt=task.substeps * a.opt.timestep)
        touch = [{a.geom(i).name for i in c.geom} for c in d.contact]
        supported = {"fridge_pet__collision", "fridge_water_floor__collision"} in touch
        angle = float(obs[4])
        rows.append(
            dict(
                seed=seed,
                mode="pull" if seed != 10 else "idle",
                final_angle_rad=angle,
                contact_steps=info["contact_steps"],
                max_sampled_penetration_m=-minimum,
                bottle_supported=supported,
                success=bool(angle >= 1.35 and info["contact_steps"] and supported)
                if seed != 10
                else bool(abs(angle) < 0.01 and supported and not info["contact_steps"]),
            )
        )
    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(run / "scene.xml"))
    result = dict(
        scene_sha256=bindings["scene.xml"],
        static_overlap_over_10mm=audit(model),
        scope="Planar probe with small initial offsets. Force actuation. No robot grasp.",
        trials=rows,
    )
    (out / "contact.json").write_text(json.dumps(result, indent=2))
    print(sum(r["success"] for r in rows[:-1]), rows[0], rows[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    measure(args.run, args.out)
