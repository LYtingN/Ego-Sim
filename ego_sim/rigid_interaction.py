"""Exercise an imported rigid body in native mjlab without trajectory overrides.

This is a solver/asset smoke check on a fitted support, not a grasp or a
reconstruction-accuracy test. Geometry is read from the compiled collision model;
the object origin need not coincide with its bounding-box center.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .simulate import RigidEpisode


def check(folder):
    demo = RigidEpisode(folder)
    try:
        model = demo.sim.mj_model
        host = mujoco.MjData(model)
        object_geoms = [g for g in range(model.ngeom)
                        if model.geom(g).name.startswith("object/")
                        and (model.geom_contype[g] or model.geom_conaffinity[g])]
        horizontal_boxes = {obj['name'] for obj in demo.cfg.get('physical_scene', {}).get('static_objects', [])
                            if obj.get('shape', 'box') == 'box'
                            and abs(Rotation.from_quat(obj['quaternion'], scalar_first=True).as_matrix()[2, 2]) > .999}
        supports = [g for g in range(model.ngeom)
                    if model.geom_group[g] == 5
                    and (model.geom_contype[g] or model.geom_conaffinity[g])]
        if not object_geoms or not supports:
            raise ValueError("Expected object colliders and observed support geometry")
        demo.set_object([0, 0, 0, 1, 0, 0, 0])
        demo.sim.forward()
        host.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(model, host)
        def world_vertices(g):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("Expected compiled mesh geometry")
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            return model.mesh_vert[start:start + count] @ host.geom_xmat[g].reshape(3, 3).T + host.geom_xpos[g]

        points = np.concatenate([world_vertices(g) for g in object_geoms])
        lower, upper = points.min(0), points.max(0)
        if horizontal_boxes:
            support = max(supports, key=lambda g: np.prod(np.ptp(world_vertices(g), axis=0)[:2]))
            support_points = world_vertices(support)
            if np.any((upper - lower)[:2] > np.ptp(support_points, axis=0)[:2]):
                raise ValueError("Observed support is too small for the diagnostic object")
            center = (support_points.min(0) + support_points.max(0)) / 2
            surface = support_points[:, 2].max()
        else:
            # Find a supported footprint using native rays, without changing any
            # asset. This works for a mosaic of observed triangle-prism colliders.
            centers = np.array([world_vertices(g).mean(0) for g in supports])
            median = np.median(centers, axis=0)
            candidates = np.argsort(np.linalg.norm(centers[:, :2] - median[:2], axis=1))[:32]
            height = max(world_vertices(g)[:, 2].max() for g in supports) + 1.
            alpha = model.geom_rgba[supports, 3].copy()
            model.geom_rgba[supports, 3] = 1.  # mj_ray skips invisible geoms.
            probes = []
            half = (upper - lower)[:2] / 2
            for candidate in candidates:
                z, hit_ids = [], []
                for dx in [-half[0], 0, half[0]]:
                    for dy in [-half[1], 0, half[1]]:
                        gid = np.zeros(1, np.int32)
                        origin = np.r_[centers[candidate, :2] + [dx, dy], height]
                        distance = mujoco.mj_ray(model, host, origin, np.array([0., 0., -1.]),
                                                 np.array([0, 0, 0, 0, 0, 1], np.uint8), 1, -1, gid)
                        if distance >= 0:
                            z.append(height - distance); hit_ids.append(int(gid[0]))
                if len(z) == 9:
                    probes.append((float(np.ptp(z)), centers[candidate], max(z), hit_ids[4]))
            model.geom_rgba[supports, 3] = alpha
            if not probes:
                raise ValueError('No observed surface supports a full diagnostic footprint')
            _, center, surface, support = min(probes, key=lambda row: row[0])
        root = np.r_[center[:2] - (lower + upper)[:2] / 2, surface - lower[2] + .1]
        demo.set_object([*root, 1, 0, 0, 0])
        rows, states = [], []

        def advance(duration, phase):
            for step in range(round(duration / demo.dt)):
                demo.step()
                if step % 5:
                    continue
                qpos = demo.sim.data.qpos[0].cpu().numpy().copy()
                states.append(qpos)
                host.qpos[:] = qpos
                mujoco.mj_forward(model, host)
                contacts = [c for c in host.contact
                            if (c.geom1 in object_geoms and c.geom2 in supports)
                            or (c.geom2 in object_geoms and c.geom1 in supports)]
                rows.append({"phase": phase, "object_support_contacts": len(contacts),
                             "max_penetration_m": max([max(0., -float(c.dist)) for c in contacts], default=0.)})

        advance(1., "drop")
        demo.sim.forward()
        rested = demo.observation()
        resting_contact = any(r["object_support_contacts"] for r in rows[-10:])
        demo.prop.write_root_link_velocity_to_sim(demo.tensor([.4, 0, 0, 0, 0, 0]))
        advance(.5, "velocity_impulse")
        demo.sim.forward()
        moved = demo.observation()
        displacement = float(moved[0] - rested[0])
        max_penetration = max(r["max_penetration_m"] for r in rows)
        report = {
            "engine": "native mjlab env.step / MuJoCo Warp CPU", "collision_parts": len(object_geoms),
            "support_geom": model.geom(support).name, "drop_height_m": .1,
            "rested_position_m": rested.tolist(), "resting_contact": resting_contact,
            "velocity_impulse_m_s": .4, "displacement_x_m": displacement,
            "max_sampled_object_support_penetration_m": max_penetration,
            "pass": bool(resting_contact and displacement > .002 and max_penetration <= .003
                         and np.isfinite(states).all()),
            "trajectory_overrides_during_step": False,
            "scope": "Imported body gravity/contact and velocity response on observed collision surfaces only",
            "not_validated": ["background collision completeness", "human grasp", "reconstruction accuracy",
                              "measured mass/friction/scale", "robot policy or sim2real transfer"],
        }
        np.savez_compressed(folder / "rigid-interaction.npz", qpos=states, sample_dt=5 * demo.dt)
        (folder / "rigid-interaction.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return report
    finally:
        demo.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    check(parser.parse_args().run)
