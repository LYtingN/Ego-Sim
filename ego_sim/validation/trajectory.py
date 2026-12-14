"""Audit the offset wrist path derived from a task reference without modifying it."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.io import isolated_output, read_json, read_npz, sha256, write_json
from ego_sim.motion.playback import TaskPlayback


def sample_wrist(stored, subdivisions):
    """Sample supported human wrist positions."""
    if not isinstance(subdivisions, int) or subdivisions < 2:
        raise ValueError("Audit must include samples between exported knots")
    times = stored["source_time_s"]
    probes = np.r_[
        np.concatenate([times[:-1] + np.diff(times) * i / subdivisions for i in range(subdivisions)]), times[-1]
    ]
    probes.sort()
    result = TaskPlayback(stored).sample(probes)
    valid = result["task_valid"]
    wrist = np.full_like(result["task_position"], np.nan)
    wrist[valid] = result["task_position"][valid] - Rotation.from_quat(
        result["task_quat_wxyz"][valid], scalar_first=True
    ).apply(stored["wrist_to_task_in_palm_m"])
    result["wrist_position"] = wrist
    knot_valid = stored["task_valid"]
    expected = stored["task_position"][knot_valid] - Rotation.from_quat(
        stored["task_quat_wxyz"][knot_valid], scalar_first=True
    ).apply(stored["wrist_to_task_in_palm_m"])
    consistency = np.linalg.norm(expected - stored["planned_wrist_position"][knot_valid], axis=1)
    if not len(consistency) or not np.isfinite(consistency).all():
        raise ValueError("Finite exported wrist samples are required")
    return result, float(consistency.max())


def rates(bundle):
    """Compute motion rates on the reference timeline."""
    valid = bundle["task_valid"]
    adjacent = valid[:-1] & valid[1:]
    dt = np.diff(bundle["playback_time_s"])
    if not np.isfinite(dt).all() or np.any(dt <= 0) or not adjacent.any():
        raise ValueError("Supported trajectory and increasing playback times required")
    linear = np.full(len(dt), np.nan)
    angular = linear.copy()
    linear[adjacent] = np.linalg.norm(np.diff(bundle["wrist_position"], axis=0)[adjacent], axis=1) / dt[adjacent]
    q = bundle["task_quat_wxyz"]
    angular[adjacent] = (
        Rotation.from_quat(q[1:][adjacent], scalar_first=True)
        * Rotation.from_quat(q[:-1][adjacent], scalar_first=True).inv()
    ).magnitude() / dt[adjacent]
    return linear, angular


def source_files(cfg):
    """Collect the inputs used by the trajectory audit."""
    from ego_sim.motion.task import source_files as event_files

    return event_files(dict(task_trajectory=cfg["trajectory_audit"]))


def audit(request, output):
    """Measure trajectory consistency without changing source motion."""
    import mujoco

    from ego_sim.validation.support import render_options
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    settings = cfg["trajectory_audit"]
    gates = settings["gates"]
    base, output = isolated_output(cfg["baseline_scene"], output)
    events = {e["id"]: e for e in read_json(settings["events"])["episodes"]}
    identities = [e["id"] for e in read_json(base / "parameters.json")["episodes"]]
    if set(identities) != set(settings["episodes"]):
        raise ValueError("Audit every declared scene episode")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    for identity in identities:
        folder = base / identity / "mjlab"
        path = folder / "task-trajectory.npz"
        before = sha256(path)
        bundle, consistency = sample_wrist(read_npz(path), settings["subdivisions"])
        linear, angular = rates(bundle)
        t = bundle["source_time_s"]
        valid = bundle["task_valid"]
        dest = output / identity
        dest.mkdir()
        demo = renderer = None
        try:
            demo = RigidEpisode(folder)
            model = demo.sim.mj_model
            data = mujoco.MjData(model)
            if any((model.body(i).name or "").startswith("robot/") for i in range(model.nbody)):
                raise ValueError("Wrist path audit cannot contain robot embodiment")
            data.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
            data.mocap_pos[:] = demo.sim.data.mocap_pos[0].cpu().numpy()
            data.mocap_quat[:] = demo.sim.data.mocap_quat[0].cpu().numpy()
            marker = model.body(f"{events[identity]['acting_hand']}_0/tracker")
            mid, mg = int(marker.mocapid[0]), int(marker.geomadr[0])
            if mid < 0 or model.geom_type[mg] != mujoco.mjtGeom.mjGEOM_SPHERE:
                raise ValueError("A native sphere mocap marker is required")
            model.geom_size[mg, 0] = settings["wrist_proxy_radius_m"]
            static = [
                g
                for g in range(model.ngeom)
                if (model.geom_contype[g] or model.geom_conaffinity[g])
                and any((model.geom(g).name or "").startswith(p) for p in settings["collision_geom_prefixes"])
            ]
            objects = [
                g
                for g in range(model.ngeom)
                if (model.geom(g).name or "").startswith("object/") and model.geom_contype[g]
            ]
            if not static or not objects:
                raise ValueError("Native object and static collision geometry required")
            body = int(model.geom_bodyid[objects[0]])
            joint = int(model.body_jntadr[body])
            oq = int(model.jnt_qposadr[joint])
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError("Free reference object pose required")
            depths = np.full((len(t), 2), np.nan)
            worst = [None, None]

            def set_pose(i, *, bundle=bundle, data=data, mid=mid, model=model, oq=oq, valid=valid):
                data.mocap_pos[mid] = bundle["wrist_position"][i] if valid[i] else [0, 0, 10]
                data.qpos[oq : oq + 7] = (
                    np.r_[bundle["object_position"][i], bundle["object_quat_wxyz"][i]]
                    if bundle["object_valid"][i]
                    else [0, 0, 10, 1, 0, 0, 0]
                )
                mujoco.mj_kinematics(model, data)

            for i in np.flatnonzero(valid):
                set_pose(i)
                for k, geoms in enumerate([static, objects if bundle["object_valid"][i] else []]):
                    if not geoms:
                        continue
                    depth = 0.0
                    other = None
                    for g in geoms:
                        value = -float(mujoco.mj_geomDistance(model, data, mg, g, 0.05, None))
                        if value > depth:
                            depth, other = value, model.geom(g).name
                    depths[i, k] = depth
                    if worst[k] is None or depth > worst[k]["penetration_m"]:
                        worst[k] = dict(frame=int(i), time_s=float(t[i]), penetration_m=depth, geom=other)
            metrics = dict(
                wrist_coverage=float(valid.mean()),
                export_consistency_max_m=consistency,
                wrist_linear_speed_max_m_s=float(np.nanmax(linear)),
                wrist_angular_speed_max_rad_s=float(np.nanmax(angular)),
                wrist_scene_penetration_max_m=float(np.nanmax(depths[:, 0])),
                wrist_object_penetration_max_m=float(np.nanmax(depths[:, 1])),
                source_file_unchanged=before == sha256(path),
            )
            checks = dict(
                coverage=metrics["wrist_coverage"] >= gates["coverage"],
                exported_wrist_consistency=consistency <= gates["export_consistency_m"],
                linear_speed=metrics["wrist_linear_speed_max_m_s"] <= gates["linear_speed_m_s"],
                angular_speed=metrics["wrist_angular_speed_max_rad_s"] <= gates["angular_speed_rad_s"],
                wrist_scene_collision=metrics["wrist_scene_penetration_max_m"] <= gates["penetration_m"],
                wrist_object_collision=metrics["wrist_object_penetration_max_m"] <= gates["penetration_m"],
                source_file_unchanged=metrics["source_file_unchanged"],
            )
            renderer = mujoco.Renderer(model, height=400, width=640)
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            view = settings["view"]
            camera.lookat[:] = view["lookat"]
            camera.distance = view["distance"]
            camera.azimuth = view["azimuth"]
            camera.elevation = view["elevation"]
            picks = list(
                dict.fromkeys(
                    [
                        int(
                            np.searchsorted(t, events[identity]["events"][key]["time_interval_s"][1]).clip(
                                0, len(t) - 1
                            )
                        )
                        for key in ["first_contact", "lift_off", "set_down", "release"]
                        if events[identity]["events"][key]["time_interval_s"] is not None
                    ]
                    + [w["frame"] for w in worst if w is not None]
                    + [int(np.nanargmax(linear))]
                )
            )
            images = []
            for i in picks:
                set_pose(i)
                renderer.update_scene(data, camera=camera, scene_option=render_options())
                if valid[i]:
                    geom = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.repeat(settings["wrist_proxy_radius_m"], 3),
                        bundle["wrist_position"][i],
                        np.eye(3).ravel(),
                        np.array([1.0, 0.3, 0.1, 1.0]),
                    )
                    renderer.scene.ngeom += 1
                tile = Image.new("RGB", (640, 430), "#19232b")
                tile.paste(Image.fromarray(renderer.render()))
                ImageDraw.Draw(tile).text(
                    (6, 406), f"{identity} t={t[i]:.3f}s | orange wrist point + can; no robot", fill="white"
                )
                images.append(tile)
            sheet = Image.new("RGB", (640 * len(images), 430), "#19232b")
            for i, tile in enumerate(images):
                sheet.paste(tile, (640 * i, 0))
            sheet.save(dest / "comparison.jpg", quality=93)
            tiles.append(images[0])
            np.savez_compressed(
                dest / "audit.npz",
                source_time_s=t,
                playback_time_s=bundle["playback_time_s"],
                wrist_position=bundle["wrist_position"],
                penetration_m=depths,
                linear_speed_m_s=linear,
                angular_speed_rad_s=angular,
            )
            row = dict(
                id=identity,
                metrics=metrics,
                checks=checks,
                automatic_checks_passed=all(checks.values()),
                worst=worst,
                task_sha256=before,
                comparison_sha256=sha256(dest / "comparison.jpg"),
            )
            rows.append(row)
            write_json(dest / "metrics.json", row)
            print(row, flush=True)
        finally:
            if renderer is not None:
                renderer.close()
            if demo is not None:
                demo.env.close()
    sheet = Image.new("RGB", (1280, 430 * ((len(tiles) + 1) // 2)), "#19232b")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * 640, (i // 2) * 430))
    sheet.save(output / "comparison.jpg", quality=93)
    write_json(
        output / "review.json",
        dict(
            scene=str(base),
            episodes=rows,
            scope="derived_wrist_trajectory_diagnostic",
            automatic_gates_passed=bool(rows) and all(r["automatic_checks_passed"] for r in rows),
            robot_model_loaded=False,
            dynamics_steps=0,
            source_modified=False,
            candidate_created=False,
            exact_continuous_collision_detection=False,
            full_hand_geometry_verified=False,
            wrist_proxy_radius_m=settings["wrist_proxy_radius_m"],
            issues=[
                dict(episode=r["id"], failed=[k for k, v in r["checks"].items() if not v])
                for r in rows
                if not r["automatic_checks_passed"]
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.request, args.output)
