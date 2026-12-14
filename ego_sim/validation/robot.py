"""Distances for prescribed robot reference poses, not grasp dynamics."""

import numpy as np


def add_colliders(spec, body, name, asset):
    """Add collision proxies to the diagnostic scene."""
    import mujoco

    keys = sorted(k for k in asset if k.startswith("collision_vertices_"))
    for key in keys:
        index = key.removeprefix("collision_vertices_")
        mesh = f"{name}/collision_{index}"
        spec.add_mesh(name=mesh, uservert=asset[key].ravel(), userface=asset[f"collision_faces_{index}"].ravel())
        body.add_geom(name=mesh, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, group=3, contype=1, conaffinity=0)
    return len(keys)


def closest_pair(model, data, first, second):
    """Find the nearest pair of collision proxies."""
    import mujoco

    best = None
    segment = np.zeros(6)
    tolerance = max(1e-7, 10 * model.opt.ccd_tolerance)
    for a in first:
        for b in second:
            limit = (
                np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b]) + model.geom_rbound[a] + model.geom_rbound[b] + 1
            )
            distance = float(mujoco.mj_geomDistance(model, data, a, b, limit, segment))
            if not np.isfinite(distance) or abs(abs(distance) - np.linalg.norm(segment[:3] - segment[3:])) > tolerance:
                raise ArithmeticError(f"Inconsistent distance/witness pair: {model.geom(a).name}, {model.geom(b).name}")
            if best is None or distance < best["signed_distance_m"]:
                best = dict(signed_distance_m=distance, geoms=[model.geom(a).name, model.geom(b).name])
    return best


class ReferenceGeometry:
    """Represent the reference geometry for a robot feasibility check."""

    def __init__(self, model, side, missing_assets=(), target_prefix="object"):
        import mujoco

        self.model = model
        self.hand = [
            g for g in range(model.ngeom) if model.geom(g).name.startswith(f"{side}/") and model.geom_group[g] == 3
        ]
        self.object = [g for g in range(model.ngeom) if model.geom(g).name.startswith(target_prefix + "/collision_")]
        self.scene = [
            g
            for g in range(model.ngeom)
            if model.geom_group[g] == 3 and not model.geom(g).name.startswith(("left/", "right/", target_prefix + "/"))
        ]
        for g in self.hand + self.object + self.scene:
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.mesh_graphadr[model.geom_dataid[g]] < 0:
                raise ValueError("Distance queries require compiled convex collision meshes")
        self.missing = list(missing_assets)
        if not self.hand:
            self.missing.append(f"{side} hand collision geometry")
        if not self.object:
            self.missing.append("task object collision geometry")
        self.rows = []

    def sample(self, data, index, time, hand_valid, object_valid, contact_certain):
        row = dict(
            index=int(index),
            source_time_s=float(time),
            contact_certain=bool(contact_certain),
            hand_valid=bool(hand_valid),
            object_valid=bool(object_valid),
            object=None,
            scene=None,
        )
        for role, geoms, valid in [
            ("object", self.object, hand_valid and object_valid),
            ("scene", self.scene, hand_valid),
        ]:
            if valid:
                try:
                    row[role] = closest_pair(self.model, data, self.hand, geoms)
                except ArithmeticError as error:
                    row[role + "_error"] = str(error)
        self.rows.append(row)

    def report(self):
        import mujoco

        def worst(role):
            rows = [r for r in self.rows if r[role] is not None]
            if not rows:
                return None
            row = min(rows, key=lambda r: r[role]["signed_distance_m"])
            return dict(index=row["index"], source_time_s=row["source_time_s"], **row[role])

        contact = [r for r in self.rows if r["contact_certain"]]
        measured = [r for r in contact if r["object"] is not None]
        gaps = [max(0.0, r["object"]["signed_distance_m"]) for r in measured]
        deepest = {role: worst(role) for role in ("object", "scene")}
        return dict(
            schema="ego_sim.robot_reference_geometry.v1",
            scope="prescribed_pose_collision_geometry",
            reference_only=True,
            dynamics_steps=0,
            mujoco_version=mujoco.mj_versionString(),
            hand_contact_verified=False,
            finger_pose="existing illustrative half-close template",
            geometry="donor robot colliders and declared scene convex parts; not visual-surface distances",
            excluded=[
                "wrist housing and forearm",
                "self-collision",
                "unmodeled background",
                "force closure",
                "continuous-time collision",
                "full-body reachability",
            ],
            missing_collision_assets=self.missing,
            frames=len(self.rows),
            distance_error_frames=sum(any(k.endswith("_error") for k in r) for r in self.rows),
            contact_frames=len(contact),
            measured_contact_frames=len(measured),
            contact_gap_p90_m=float(np.quantile(gaps, 0.9)) if gaps and len(measured) == len(contact) else None,
            max_penetration_m={
                role: max(0.0, -pair["signed_distance_m"])
                if pair and not self.missing and all(r[role] is not None for r in self.rows if r["hand_valid"])
                else None
                for role, pair in deepest.items()
            },
            deepest_object_pair=deepest["object"],
            deepest_scene_pair=deepest["scene"],
            samples=self.rows,
        )
