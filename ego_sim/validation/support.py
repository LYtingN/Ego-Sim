"""Test native support under gravity after one initialization, with hand colliders disabled."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, read_npz, sha256, write_json


def initial_sample(episode, event):
    """Select the initial reference sample."""
    t = episode["t"]
    if not len(t) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("Expected finite increasing episode times")
    ids = np.flatnonzero(np.isfinite(episode["object"]).all((1, 2)))
    if not len(ids):
        return None, dict(issues=["missing_object_pose"], missing_prefix_frames=len(t))
    index = int(ids[0])
    interval = event["events"]["first_contact"]["time_interval_s"]
    if len(interval) != 2 or not np.isfinite(interval).all() or interval[1] < interval[0]:
        raise ValueError("Invalid first-contact evidence interval")
    issues = ["missing_initial_object_pose"] if index else []
    if t[index] >= interval[0]:
        issues.append("no_supported_precontact_pose")
    return index, dict(
        frame=index,
        time_s=float(t[index]),
        missing_prefix_frames=index,
        missing_prefix_s=float(t[index] - t[0]),
        first_contact_interval_s=interval,
        issues=issues,
    )


def source_frame(video, query, tolerance):
    """Resolve the source frame for a support check."""
    frames = sorted((Path(video["hand_geometry"]) / "frames").glob("*.npz"))
    times = []
    for path in frames:
        with np.load(path, allow_pickle=False) as data:
            times.append(float(data["t"]))
    if not times:
        raise ValueError("Missing source image evidence")
    i = int(np.argmin(abs(np.asarray(times) - query)))
    if abs(times[i] - query) > tolerance:
        raise ValueError("No source image within requested timestamp tolerance")
    return frames[i], times[i]


def source_files(cfg):
    """Enumerate the inputs required for support validation."""
    path = Path(cfg["support_audit"]["events"])
    events = {r["id"]: r for r in read_json(path)["episodes"]}
    paths = {path}
    for video in cfg["videos"]:
        event = events[video["id"]]
        if event["source_video_sha256"] != sha256(Path(video["path"])):
            raise ValueError("Reviewed event belongs to another source video")
        for row in event["events"]["first_contact"]["evidence"]:
            evidence = Path(row["source"])
            if sha256(evidence) != row["sha256"]:
                raise ValueError("Reviewed contact evidence changed")
            paths.add(evidence)
        episode = read_npz(Path(cfg["baseline_scene"]) / video["id"] / "mjlab/episode.npz")
        i, _ = initial_sample(episode, event)
        if i is not None:
            image, _ = source_frame(video, episode["t"][i], cfg["support_audit"]["max_source_time_error_s"])
            paths.add(image)
    return paths


def render_options():
    """Configure the native support render."""
    import mujoco

    options = mujoco.MjvOption()
    # MuJoCo's defaults hide groups 3..5; this scene stores furniture in 5.
    options.geomgroup[:] = [1, 1, 1, 0, 0, 1]
    return options


def contact_summary(model, data, object_geoms, expected_geoms, up):
    """Summarize object contacts with declared supports."""
    import mujoco

    force = np.zeros(6)
    expected_force = 0.0
    penetration = 0.0
    others = set()
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = int(contact.geom1), int(contact.geom2)
        if (a in object_geoms) == (b in object_geoms):
            continue
        other = a if b in object_geoms else b
        others.add(model.geom(other).name)
        penetration = max(penetration, -float(contact.dist))
        mujoco.mj_contactForce(model, data, i, force)
        # MuJoCo's normal points from geom1 to geom2. Force is on geom2.
        world = contact.frame.reshape(3, 3).T @ force[:3]
        if a in object_geoms:
            world = -world
        if other in expected_geoms:
            expected_force += float(world @ up)
    return penetration, expected_force, sorted(others)


def rest_rollout(model, data, body_name, support_names, settings, static_body_prefixes=()):
    """Step already-initialized native data; never set object state in the loop."""
    import mujoco

    body = model.body(body_name).id
    if model.neq or model.body_jntnum[body] != 1:
        raise ValueError("Rest audit requires an unconstrained rigid free body")
    joint = int(model.body_jntadr[body])
    if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Object must have a free joint")
    if np.any(model.body_parentid[1:] == body):
        raise ValueError("Articulated object requires a dedicated support backend")
    q = int(model.jnt_qposadr[joint])
    v = int(model.jnt_dofadr[joint])
    object_geoms = set(np.flatnonzero(model.geom_bodyid == body))
    expected = {model.geom(name).id for name in support_names}
    if not expected or expected & object_geoms:
        raise ValueError("Declare independent static support geoms")
    disabled = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        articulated = False
        mocap = False
        declared_static = model.body(b).name.startswith(tuple(static_body_prefixes))
        while b:
            articulated |= bool(model.body_dofnum[b])
            mocap |= bool(model.body_mocapid[b] >= 0)
            b = int(model.body_parentid[b])
        # mjlab may mount static assets on fixed mocap roots. Preserve their
        # copied initial transforms, but never allow undeclared mocap proxies.
        moving = articulated or (mocap and not declared_static)
        if g in expected and (moving or not (model.geom_contype[g] or model.geom_conaffinity[g])):
            raise ValueError("Expected support must be a static collision geom")
        if moving and g not in object_geoms:
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                disabled.append(model.geom(g).name)
            model.geom_contype[g] = model.geom_conaffinity[g] = 0
    gravity = np.linalg.norm(model.opt.gravity)
    weight = float(model.body_mass[body] * gravity)
    if weight <= 0 or not np.isfinite(data.qpos).all():
        raise ValueError("Require positive mass, gravity and finite initial state")
    duration = settings["duration_s"]
    tail = settings["settled_window_s"]
    if not 0 < tail < duration or model.opt.timestep <= 0:
        raise ValueError("Require a positive settle window shorter than rollout")
    up = -model.opt.gravity / gravity
    data.qvel[:] = 0
    data.ctrl[:] = 0
    data.qfrc_applied[:] = 0
    data.xfrc_applied[:] = 0
    mujoco.mj_forward(model, data)
    initial = data.qpos[q : q + 7].copy()
    records = []
    encountered = set()
    states = []
    steps = int(np.ceil(duration / model.opt.timestep))
    for step in range(steps + 1):
        if step:
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Nonfinite free rest simulation")
        penetration, force, contacts = contact_summary(model, data, object_geoms, expected, up)
        encountered.update(contacts)
        records.append(
            [
                step * model.opt.timestep,
                penetration,
                force / weight,
                np.linalg.norm(data.qvel[v : v + 3]),
                np.linalg.norm(data.qvel[v + 3 : v + 6]),
            ]
        )
        states.append(data.qpos[q : q + 7].copy())
    records = np.asarray(records)
    states = np.asarray(states)
    displacement = states[:, :3] - initial[:3]
    vertical = displacement @ up
    angle = 2 * np.arccos(np.clip(abs(states[:, 3:] @ initial[3:]), 0, 1))
    settled = records[:, 0] >= records[-1, 0] - tail
    metrics = dict(
        initial_pose=initial.tolist(),
        final_pose=states[-1].tolist(),
        initial_penetration_m=float(records[0, 1]),
        max_penetration_m=float(records[:, 1].max()),
        max_displacement_m=float(np.linalg.norm(displacement, axis=1).max()),
        max_drop_m=float(max(0, -vertical.min())),
        max_lateral_displacement_m=float(np.linalg.norm(displacement - vertical[:, None] * up, axis=1).max()),
        max_rotation_rad=float(angle.max()),
        settled_linear_speed_max_m_s=float(records[settled, 3].max()),
        settled_angular_speed_max_rad_s=float(records[settled, 4].max()),
        settled_expected_support_weight_ratio_min=float(records[settled, 2].min()),
        contacted_geoms=sorted(encountered),
        disabled_dynamic_colliders=disabled,
        expected_support_geoms=support_names,
        object_weight_n=weight,
        initialized_from_reference_once=True,
        reference_pose_writes_after_initialization=0,
        elapsed_s=float(records[-1, 0]),
    )
    gates = dict(
        penetration=metrics["max_penetration_m"] <= settings["max_penetration_m"],
        displacement=metrics["max_displacement_m"] <= settings["max_displacement_m"],
        rotation=metrics["max_rotation_rad"] <= settings["max_rotation_rad"],
        linear_rest=metrics["settled_linear_speed_max_m_s"] <= settings["max_linear_speed_m_s"],
        angular_rest=metrics["settled_angular_speed_max_rad_s"] <= settings["max_angular_speed_rad_s"],
        expected_support=metrics["settled_expected_support_weight_ratio_min"] >= settings["min_support_weight_ratio"],
    )
    return dict(metrics=metrics, gates=gates, initial_rest_consistent=all(gates.values())), records, states


def audit(request, output):
    """Evaluate the initial pose under gravity."""
    import mujoco

    from ego_sim.viewer.scene import pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    settings = cfg["support_audit"]
    base = Path(cfg["baseline_scene"])
    events = {r["id"]: r for r in read_json(settings["events"])["episodes"]}
    sources = source_files(cfg)  # Recheck source event hashes at execution, too.
    manifest = request.parent / "workflow.json"
    if manifest.exists():
        frozen = read_json(manifest)["source_sha256"]
        for path in sources:
            if frozen.get(str(path.resolve())) != sha256(path):
                raise ValueError("Selected source evidence differs from frozen workflow inputs")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    for video in cfg["videos"]:
        identity = video["id"]
        folder = base / identity / "mjlab"
        dest = output / identity
        dest.mkdir()
        episode = read_npz(folder / "episode.npz")
        i, row = initial_sample(episode, events[identity])
        row["id"] = identity
        row["episode_sha256"] = sha256(folder / "episode.npz")
        if i is not None:
            source, source_time = source_frame(video, episode["t"][i], settings["max_source_time_error_s"])
            row.update(source=str(source), source_sha256=sha256(source), source_time_s=source_time)
            source_rgb = read_npz(source)["rgb"]
            Image.fromarray(source_rgb).save(dest / "source.jpg", quality=94)
        if i is not None and "no_supported_precontact_pose" not in row["issues"]:
            demo = RigidEpisode(folder)
            renderer = None
            try:
                model = demo.sim.mj_model
                data = mujoco.MjData(model)
                for name in ["qpos", "mocap_pos", "mocap_quat"]:
                    getattr(data, name)[:] = getattr(demo.sim.data, name)[0].cpu().numpy()
                body_name = settings.get("object_body", "object/rigid")
                body = model.body(body_name).id
                joint = int(model.body_jntadr[body])
                q = int(model.jnt_qposadr[joint])
                # Override any reset-time placement adjustment with exact source pose.
                data.qpos[q : q + 7] = pose_vector(episode["object"][i])
                mujoco.mj_forward(model, data)
                renderer = mujoco.Renderer(model, height=360, width=512)
                view = mujoco.MjvCamera()
                view.type = mujoco.mjtCamera.mjCAMERA_FREE
                vc = demo.cfg.get("viewer", {})
                view.lookat[:] = vc.get("lookat", [0, 0, 0])
                view.distance = vc.get("distance", 2.0)
                view.azimuth = vc.get("azimuth", 30.0)
                view.elevation = vc.get("elevation", -30.0)
                options = render_options()
                renderer.update_scene(data, camera=view, scene_option=options)
                initial_rgb = renderer.render().copy()
                support_names = video.get("support_geoms", settings["support_geoms"])
                physical = demo.cfg.get("physical_scene", {})
                static_prefixes = tuple(
                    obj["name"] + "/" for obj in physical.get("static_objects", physical.get("static_boxes", []))
                )
                result, trace, poses = rest_rollout(model, data, body_name, support_names, settings, static_prefixes)
                row.update(result)
                row["issues"].extend("initial_rest_" + key for key, ok in result["gates"].items() if not ok)
                np.savez_compressed(
                    dest / "rest.npz",
                    columns=np.array(
                        [
                            "elapsed_s",
                            "penetration_m",
                            "support_weight_ratio",
                            "linear_speed_m_s",
                            "angular_speed_rad_s",
                        ]
                    ),
                    trace=trace,
                    object_pose=poses,
                )
                row["rest_sha256"] = sha256(dest / "rest.npz")
                renderer.update_scene(data, camera=view, scene_option=options)
                final_rgb = renderer.render().copy()
                tile = Image.new("RGB", (1536, 410), "#18222b")
                for x, rgb in enumerate([source_rgb, initial_rgb, final_rgb]):
                    image = Image.fromarray(rgb)
                    image.thumbnail((512, 360))
                    tile.paste(image, (x * 512, 0))
                draw = ImageDraw.Draw(tile)
                draw.text(
                    (5, 364),
                    (
                        f"{identity} source t={source_time:.3f}s | "
                        f"exact initial pose t={episode['t'][i]:.3f}s "
                        f"| free rest {trace[-1, 0]:.2f}s"
                    ),
                    fill="white",
                )
                m = row["metrics"]
                draw.text(
                    (5, 384),
                    f"drop={m['max_drop_m']:.3f}m | penetration={m['max_penetration_m']:.3f}m | issues: "
                    + ", ".join(row["issues"]),
                    fill="white",
                )
                tile.save(dest / "comparison.jpg", quality=94)
                tiles.append(tile)
            finally:
                if renderer is not None:
                    renderer.close()
                demo.env.close()
        row["sample_checks_passed"] = not row["issues"]
        rows.append(row)
        write_json(output / "progress.json", dict(episodes=rows))
        print(dict(id=identity, issues=row["issues"]), flush=True)
    if tiles:
        sheet = Image.new("RGB", (1536, 410 * len(tiles)), "#18222b")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (0, i * 410))
        sheet.save(output / "comparison.jpg", quality=94)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.support_audit.v1",
            scene=str(base),
            audit_only=True,
            automatic_gates_passed=False,
            visual_review_required=False,
            episodes=rows,
            issues=[dict(episode=row["id"], code=code) for row in rows for code in row["issues"]],
            limitations=[
                "Only the first supported pre-contact reference pose is audited; missing prefixes remain missing.",
                (
                    "This is a collider-consistency diagnostic, not "
                    "measured geometry, video accuracy or grasp "
                    "certification."
                ),
                "Dynamic and mocap proxy colliders are disabled; declared static supports must bear the object.",
                "No pose, mesh, threshold, accepted scene or source trajectory is repaired by this audit.",
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    audit(**vars(parser.parse_args()))
