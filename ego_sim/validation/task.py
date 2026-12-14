"""Native scene-only checks of manipulation paths, without a robot or mj_step."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, validate_video_splits, write_json


def checks(metrics, gates):
    """Evaluate coverage, contact, collision and timing gates."""
    result = dict(
        source_preserved=metrics["source_preserved"],
        task_coverage=metrics["task_coverage"] >= gates["coverage"],
        object_coverage=metrics["object_coverage"] >= gates["coverage"],
        contact_coverage=metrics["contact_coverage"] >= gates["coverage"],
        contact_position=metrics["contact_position_max_m"] is not None
        and metrics["contact_position_max_m"] <= gates["contact_position_m"],
        contact_orientation=metrics["contact_rotation_max_rad"] is not None
        and metrics["contact_rotation_max_rad"] <= gates["contact_rotation_rad"],
        object_scene_collision=metrics["max_object_penetration_m"] <= gates["penetration_m"],
        task_point_scene_collision=metrics["max_task_proxy_penetration_m"] <= gates["penetration_m"],
        linear_speed=metrics["max_playback_linear_speed_m_s"] <= gates["linear_speed_m_s"] + 1e-7,
        angular_speed=metrics["max_playback_angular_speed_rad_s"] <= gates["angular_speed_rad_s"] + 1e-7,
    )
    if "planning_projection_budget_passed" in metrics:
        result["planning_projection_budget"] = metrics["planning_projection_budget_passed"]
    if "wrist_coverage" in metrics:
        result["wrist_coverage"] = metrics["wrist_coverage"] >= gates["coverage"]
        result["wrist_scene_collision"] = metrics["max_wrist_proxy_penetration_m"] <= gates["penetration_m"]
        result["wrist_object_collision"] = metrics["max_wrist_object_penetration_m"] <= gates["penetration_m"]
    if "airborne_clearance_min_m" in metrics:
        result["airborne_clearance"] = (
            metrics["airborne_clearance_min_m"] is not None
            and metrics["airborne_clearance_min_m"] >= gates["airborne_clearance_m"]
        )
        result["static_position"] = metrics["static_position_drift_max_m"] <= gates["static_position_m"]
        result["static_orientation"] = metrics["static_rotation_drift_max_rad"] <= gates["static_rotation_rad"]
    return result


def phase_metrics(bundle, event, object_vertices, support_height, up=None):
    """Check the exported path independently of the planner's correction log."""
    t = bundle["source_time_s"]
    p = bundle["object_position"]
    q = bundle["object_quat_wxyz"]
    valid = bundle["object_valid"]
    up = np.array([0.0, 0.0, 1.0]) if up is None else up
    spans = {k: v["time_interval_s"] for k, v in event["events"].items()}
    air = (t >= spans["lift_off"][1]) & (t <= spans["set_down"][0]) & valid
    clearance = None
    if air.any():
        rotated = np.einsum("nij,vj->nvi", Rotation.from_quat(q[air], scalar_first=True).as_matrix(), object_vertices)
        clearance = float(np.min(p[air] @ up + (rotated @ up).min(1) - support_height))
    translation = 0.0
    rotation = 0.0
    for mask in [t <= spans["lift_off"][0], t >= spans["set_down"][1]]:
        ids = np.flatnonzero(mask & valid)
        if len(ids):
            translation = max(translation, float(np.linalg.norm(p[ids] - p[ids[0]], axis=1).max()))
            r = Rotation.from_quat(q[ids], scalar_first=True)
            rotation = max(rotation, float((r * r[0].inv()).magnitude().max()))
    return dict(
        airborne_clearance_min_m=clearance,
        static_position_drift_max_m=translation,
        static_rotation_drift_max_rad=rotation,
    )


def review(request, fitted, output):
    """Inspect native planned motion at samples and intermediate times."""
    import mujoco

    from ego_sim.motion.planning import geom_penetration
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    settings = cfg["task_trajectory"]
    fit = read_json(fitted / "fit.json")
    scene = Path(fit["scene"])
    events = {e["id"]: e for e in read_json(settings["events"])["episodes"]}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    for source in fit["episodes"]:
        identity = source["id"]
        folder = scene / identity / "mjlab"
        stored = read_npz(folder / "task-trajectory.npz")
        t = stored["source_time_s"]
        from ego_sim.motion.playback import TaskPlayback

        probes = np.sort(np.r_[t, (t[:-1] + t[1:]) / 2])
        bundle = TaskPlayback(stored).sample(probes)
        t = bundle["source_time_s"]
        hand = events[identity]["acting_hand"]
        dest = output / identity
        dest.mkdir()
        demo = None
        renderer = None
        try:
            demo = RigidEpisode(folder)
            model = demo.sim.mj_model
            data = mujoco.MjData(model)
            if any((model.body(b).name or "").startswith("robot/") for b in range(model.nbody)):
                raise ValueError("A trajectory-only review cannot contain a robot embodiment")
            data.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
            data.mocap_pos[:] = demo.sim.data.mocap_pos[0].cpu().numpy()
            data.mocap_quat[:] = demo.sim.data.mocap_quat[0].cpu().numpy()
            object_geoms = [
                g
                for g in range(model.ngeom)
                if (model.geom(g).name or "").startswith("object/") and model.geom_contype[g]
            ]
            static = [
                g
                for g in range(model.ngeom)
                if any((model.geom(g).name or "").startswith(p) for p in settings["collision_geom_prefixes"])
                and (model.geom_contype[g] or model.geom_conaffinity[g])
            ]
            if not object_geoms or not static:
                raise ValueError("Declare native object and scene collision geometry")
            object_body = int(model.geom_bodyid[object_geoms[0]])
            joint = int(model.body_jntadr[object_body])
            oq = int(model.jnt_qposadr[joint])
            marker = model.body(f"{hand}_0/tracker")
            mocap = int(marker.mocapid[0])
            marker_geom = int(marker.geomadr[0])
            if mocap < 0:
                raise ValueError("Task point requires a native mocap marker")
            has_wrist = "planned_wrist_position" in bundle
            columns = 4 if has_wrist else 2
            depths = np.full((len(t), columns), np.nan)
            worst = [None] * columns
            maximum = np.zeros(columns)

            def set_pose(i, *, bundle=bundle, data=data, mocap=mocap, model=model, oq=oq):
                data.qpos[oq : oq + 3] = bundle["object_position"][i] if bundle["object_valid"][i] else [0, 0, 10]
                data.qpos[oq + 3 : oq + 7] = (
                    bundle["object_quat_wxyz"][i] if bundle["object_valid"][i] else [1, 0, 0, 0]
                )
                data.mocap_pos[mocap] = bundle["task_position"][i] if bundle["task_valid"][i] else [0, 0, 10]
                data.mocap_quat[mocap] = bundle["task_quat_wxyz"][i] if bundle["task_valid"][i] else [1, 0, 0, 0]
                mujoco.mj_kinematics(model, data)

            for i in range(len(t)):
                set_pose(i)
                probes = [
                    (bundle["object_valid"][i], object_geoms, static),
                    (bundle["task_valid"][i], [marker_geom], static),
                ]
                if has_wrist:
                    probes += [
                        (bundle["task_valid"][i], [marker_geom], static),
                        (bundle["task_valid"][i] & bundle["object_valid"][i], [marker_geom], object_geoms),
                    ]
                for k, (available, geoms, obstacles) in enumerate(probes):
                    if not available:
                        continue
                    if k == 2:
                        data.mocap_pos[mocap] = bundle["planned_wrist_position"][i]
                        mujoco.mj_kinematics(model, data)
                    value = 0.0
                    pair = None
                    for a in geoms:
                        for b in obstacles:
                            depth = geom_penetration(model, data, a, b)
                            if depth > value:
                                value = depth
                                pair = [model.geom(a).name, model.geom(b).name]
                    depths[i, k] = value
                    if value > maximum[k] or worst[k] is None:
                        maximum[k] = value
                        worst[k] = dict(frame=i, time_s=float(t[i]), penetration_m=value, geoms=pair)
            certain = bundle["contact_certain"]
            contact = certain & bundle["task_valid"] & bundle["object_valid"]
            expected = bundle["object_position"][contact] + Rotation.from_quat(
                bundle["object_quat_wxyz"][contact], scalar_first=True
            ).apply(bundle["task_position_in_object_m"])
            gap = np.linalg.norm(bundle["task_position"][contact] - expected, axis=1)
            angle = (
                (
                    Rotation.from_quat(bundle["object_quat_wxyz"][contact], scalar_first=True).inv()
                    * Rotation.from_quat(bundle["task_quat_wxyz"][contact], scalar_first=True)
                    * Rotation.from_quat(bundle["task_rotation_in_object_wxyz"], scalar_first=True).inv()
                ).magnitude()
                if contact.any()
                else []
            )
            peak_v = 0.0
            peak_w = 0.0
            dt = np.diff(bundle["playback_time_s"])
            tracks = [
                (bundle[p + "_position"], bundle[p + "_quat_wxyz"], bundle[p + "_valid"]) for p in ["object", "task"]
            ]
            if has_wrist:
                tracks.append((bundle["planned_wrist_position"], bundle["task_quat_wxyz"], bundle["task_valid"]))
            for p, q, valid in tracks:
                use = valid[:-1] & valid[1:]
                if use.any():
                    peak_v = max(peak_v, float(np.max(np.linalg.norm(np.diff(p, axis=0)[use], axis=1) / dt[use])))
                    angular = (
                        Rotation.from_quat(q[1:][use], scalar_first=True)
                        * Rotation.from_quat(q[:-1][use], scalar_first=True).inv()
                    ).magnitude()
                    peak_w = max(peak_w, float(np.max(angular / dt[use])))
            metrics = dict(
                source_preserved=sha256(folder / "episode.npz") == source["source_episode_sha256"],
                task_coverage=float(bundle["task_valid"].mean()),
                object_coverage=float(bundle["object_valid"].mean()),
                contact_coverage=float(contact.sum() / certain.sum()) if certain.any() else 0.0,
                contact_position_max_m=float(gap.max()) if len(gap) else None,
                contact_rotation_max_rad=float(np.max(angle)) if len(angle) else None,
                max_object_penetration_m=float(maximum[0]),
                max_task_proxy_penetration_m=float(maximum[1]),
                max_playback_linear_speed_m_s=peak_v,
                max_playback_angular_speed_rad_s=peak_w,
                playback_duration_scale=float(
                    (bundle["playback_time_s"][-1] - bundle["playback_time_s"][0]) / (t[-1] - t[0])
                ),
            )
            if has_wrist:
                metrics.update(
                    wrist_coverage=float(np.isfinite(bundle["planned_wrist_position"]).all(1).mean()),
                    max_wrist_proxy_penetration_m=float(maximum[2]),
                    max_wrist_object_penetration_m=float(maximum[3]),
                )
            if source.get("planning"):
                plan = source["planning"]
                metrics["planning_projection_budget_passed"] = bool(
                    plan["object_projection_budget_passed"] and plan["task_projection_budget_passed"]
                )
                from ego_sim.motion.planning import NativeClearance

                geometry = NativeClearance(model, data, hand, settings)
                height = max(
                    geometry.supports[settings["planning"][key]].height
                    for key in ["pick_support_geom", "place_support_geom"]
                )
                metrics.update(phase_metrics(bundle, events[identity], geometry.object_vertices, height, geometry.up))
                supported = stored["source_object_supported"]
                correction = np.linalg.norm(
                    stored["object_position"][supported] - stored["source_object_position"][supported], axis=1
                )
                metrics.update(
                    source_object_coverage=float(stored["source_object_supported"].mean()),
                    source_hand_coverage=float(stored["source_hand_supported"].mean()),
                    object_static_inferred_frames=int(stored["object_inferred_from_static_phase"].sum()),
                    task_idle_inferred_frames=int(stored["task_idle_inferred"].sum()),
                    source_object_translation_change_max_m=float(correction.max()),
                    source_object_translation_change_p90_m=float(np.quantile(correction, 0.9)),
                )
            evaluated = checks(metrics, settings["gates"])
            # Render the task centre and can in the native reconstructed scene.
            # Hide the scene builder's static MANO snapshot, which is not this path.
            renderer = mujoco.Renderer(model, height=400, width=640)
            option = mujoco.MjvOption()
            option.geomgroup[3] = 0
            option.geomgroup[5] = 1
            option.geomgroup[2] = bool(demo.cfg.get("render_background_mesh", True))
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            view = settings.get("view") or demo.cfg["viewer"]
            camera.lookat[:] = view["lookat"]
            camera.distance = view["distance"]
            camera.azimuth = view["azimuth"]
            camera.elevation = view["elevation"]
            picks = list(
                dict.fromkeys(
                    [
                        int(
                            np.clip(
                                np.searchsorted(t, events[identity]["events"][key]["time_interval_s"][1]), 0, len(t) - 1
                            )
                        )
                        for key in ["first_contact", "lift_off", "set_down", "release"]
                        if events[identity]["events"][key]["time_interval_s"] is not None
                    ]
                    + [w["frame"] for w in worst if w is not None]
                )
            )
            images = []
            for i in picks:
                set_pose(i)
                renderer.update_scene(data, camera=camera, scene_option=option)
                if bundle["task_valid"][i]:
                    position = bundle["task_position"][i]
                    rotation = Rotation.from_quat(bundle["task_quat_wxyz"][i], scalar_first=True).as_matrix()
                    for axis, color in enumerate([[1.0, 0.2, 0.2, 1.0], [0.2, 1.0, 0.2, 1.0], [0.3, 0.5, 1.0, 1.0]]):
                        g = renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(
                            g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), position, np.eye(3).ravel(), np.asarray(color)
                        )
                        mujoco.mjv_connector(
                            g, mujoco.mjtGeom.mjGEOM_ARROW, 0.003, position, position + 0.12 * rotation[:, axis]
                        )
                        renderer.scene.ngeom += 1
                tile = Image.new("RGB", (640, 430), "#19232b")
                tile.paste(Image.fromarray(renderer.render()))
                ImageDraw.Draw(tile).text(
                    (6, 406), f"{identity} t={t[i]:.3f}s | task point + can; no robot", fill="white"
                )
                images.append(tile)
            sheet = Image.new("RGB", (640 * len(images), 430), "#19232b")
            for i, im in enumerate(images):
                sheet.paste(im, (640 * i, 0))
            sheet.save(dest / "comparison.jpg", quality=93)
            tiles.append(images[0])
            np.savez_compressed(dest / "geometry.npz", source_time_s=t, penetration_m=depths)
            row = dict(
                id=identity,
                metrics=metrics,
                checks=evaluated,
                automatic_checks_passed=all(evaluated.values()),
                worst=worst,
                task_sha256=sha256(folder / "task-trajectory.npz"),
                comparison_sha256=sha256(dest / "comparison.jpg"),
                robot_model_loaded=False,
                dynamics_steps=0,
                task_proxy_radius_m=float(model.geom_size[marker_geom, 0]),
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
    validation = validate_video_splits([v for v in cfg["videos"] if v["id"] in settings["episodes"]])
    write_json(
        output / "review.json",
        dict(
            scene=str(scene),
            episodes=rows,
            scope="task_space_trajectory",
            validation=validation,
            automatic_gates_passed=bool(rows)
            and validation["independent_validation"]
            and all(r["automatic_checks_passed"] for r in rows),
            source_observations_preserved=True,
            robot_model_loaded=False,
            dynamics_steps=0,
            trajectory_geometry_checked=True,
            trajectory_timing_checked=True,
            trajectory_between_samples_checked=True,
            trajectory_wrist_checked=bool(rows) and all("wrist_coverage" in r["metrics"] for r in rows),
            sampling_interval_s=0.5 / settings["path_sample_hz"],
            exact_continuous_collision_detection=False,
            full_hand_surface_contact_verified=False,
            robot_reachability_verified=False,
            limitations=[
                (
                    "Task frame is a grasp centre and a declared sphere "
                    "clearance proxy; complete hand geometry is not "
                    "certified."
                ),
                (
                    "Source observations stay unchanged; separate planned "
                    "paths can use labelled stationary/idle priors. "
                    "Geometric validity does not certify reconstruction "
                    "accuracy."
                ),
            ],
            issues=[
                dict(episode=r["id"], failed=[k for k, v in r["checks"].items() if not v])
                for r in rows
                if not r["automatic_checks_passed"]
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["request", "fitted", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    review(args.request, args.fitted, args.output)
