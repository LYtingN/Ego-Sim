"""Prepare, fit and review full-surface hand/object trajectories against frozen observations."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json, write_json_atomic
from ego_sim.motion.playback import actor_poses, fixed_target, fixed_target_poses, linear_at, rotations_at, target_actor


def source_files(cfg):
    """Enumerate contact model inputs and upstream references."""
    from ego_sim.contact.events import source_evidence

    s = cfg["surface_contact"]
    paths = {Path(s["events"]), Path(s["mano"]), Path(s["contactopt_provenance"]), Path(s["contactopt_license"])}
    paths.update(source_evidence(s["events"], cfg["videos"]))
    paths.update((Path(s["dexagent_root"]) / "tool_library/common").glob("*.py"))
    if s.get("review_existing_run"):
        from ego_sim.scene_workflow import file_hashes

        root = Path(s["review_existing_run"])
        state = read_json(root / "workflow.json")
        paths.add(root / "request.json")
        for op in ["surface_contact.prepare", "surface_contact.fit"]:
            folder = root / state["steps"][op][-1]["output"]
            paths.update(folder / name for name in file_hashes(folder))
        paths.update(root / "source-snapshot" / name for name in file_hashes(root / "source-snapshot"))
    for v in cfg["videos"]:
        if v["id"] not in s["episodes"]:
            continue
        if s.get("hand_evidence") == "cached_full_hand":
            folder = Path(cfg["baseline_scene"]) / v["id"]
            paths.add(folder / "mjlab/full-hand.npz")
            paths.update((folder / "capture/images").glob("*.jpg"))
        else:
            paths.update(Path(v["hand_geometry"]).glob("frames/*.npz"))
            paths.add(Path(v["hand_geometry"]) / "inference.json")
            paths.update(Path(v["hand_decoded"]) / n for n in ["hands.npz", "hands.json"])
        if s.get("joint_fit"):
            paths.add(Path(v["object_observations"]) / "masks.npz")
            paths.update((Path(v["object_observations"]) / "images").glob("*.jpg"))
    return paths


def compatible_review_cache(previous, current):
    """Check whether an existing review cache matches this request."""

    def scientific(cfg):
        return dict(
            baseline=cfg["baseline_scene"],
            videos=cfg["videos"],
            settings={k: v for k, v in cfg["surface_contact"].items() if k != "review_existing_run"},
        )

    return scientific(previous) == scientific(current)


def reuse_for_review(cfg, operation, output):
    """Recheck the exact frozen candidate; this does not run the new fitter."""
    from ego_sim.scene_workflow import current_step, file_hashes, inspect

    root = Path(cfg["surface_contact"]["review_existing_run"])
    if not compatible_review_cache(read_json(root / "request.json"), cfg):
        raise ValueError("Review reuse requires identical scientific settings, inputs and gates")
    status = inspect(root)
    if next(r["status"] for r in status["steps"] if r["operation"] == operation) != "complete":
        raise ValueError("Cannot recheck an incomplete or stale candidate")
    state = read_json(root / "workflow.json")
    record = current_step(state, operation)
    source = root / record["output"]
    # Reused evidence keeps the originating fit's code hashes.
    output.mkdir(parents=True, exist_ok=False)
    for p in source.iterdir():
        (output / p.name).symlink_to(p.resolve(), target_is_directory=p.is_dir())
    write_json(
        output / "review-reuse.json",
        dict(
            source=str(source.resolve()),
            verified_artifacts_sha256=file_hashes(source),
            original_code_sha256=state["code_sha256"],
            optimization_rerun=False,
            scientific_settings_unchanged=True,
        ),
    )


def source_contact_probability(frame, inference, acting_hand):
    """Select raw contact evidence by name, independently of decoded hand order."""
    order = inference.get("hand_order")
    if not isinstance(order, list) or len(order) != 2 or set(order) != {"left", "right"}:
        raise ValueError("Raw contact evidence requires an explicit left/right hand_order")
    if acting_hand not in order:
        raise ValueError("Unknown acting hand")
    probability = np.asarray(frame.get("contact_probability", np.zeros((2, 778))))
    if probability.shape != (2, 778):
        raise ValueError("Expected contact probabilities for two MANO hands")
    return probability[order.index(acting_hand)]


def contact_times(begin, end, rate, source_times=None):
    """Select times supported by the annotated contact windows."""
    if not np.isfinite([begin, end, rate]).all() or begin >= end or rate <= 0:
        raise ValueError("Invalid contact sampling interval or rate")
    anchors = np.array([begin, end])
    if source_times is not None:
        source_times = np.asarray(source_times)
        anchors = np.unique(np.r_[begin, source_times[(source_times > begin) & (source_times < end)], end])
    segments = [
        np.linspace(a, b, int(np.ceil((b - a) * rate)) + 1)[:-1]
        for a, b in zip(anchors[:-1], anchors[1:], strict=False)
    ]
    return np.r_[np.concatenate(segments), end]


def hand_scale(hand, side):
    """Resolve the scale applied to hand geometry."""
    scale = np.asarray(hand["inherited_scale"], float)
    if scale.shape not in [(), (2,)] or side not in [0, 1]:
        raise ValueError("Expected scalar or left/right hand scales")
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Hand scales must be finite and positive")
    return float(scale if scale.ndim == 0 else scale[side])


def initial_reference(folder, data, hand, event, video, settings):
    """Choose the configured initial motion reference."""
    from ego_sim.motion.playback import TaskPlayback

    side = ["left", "right"].index(event["acting_hand"])
    begin, end = video.get("optimization_interval_s", [data["t"][0], data["t"][-1]])
    if not data["t"][0] <= begin < end <= data["t"][-1]:
        raise ValueError("Contact repair interval must lie within the source clip")
    t = contact_times(begin, end, settings["sample_hz"], hand["t"] if settings.get("preserve_grasp_center") else None)
    target = video.get("contact_target", "object")
    if target != "object":
        if (
            settings.get("initialization", "task") != "source"
            or settings.get("joint_fit")
            or settings.get("max_object_shift_m", 0) != 0
        ):
            raise ValueError("Moving contact targets require source initialization and fixed object motion")
        model = read_json(folder / "scene.json")
        if model.get("task_trajectory"):
            raise ValueError("Cannot reuse a primary-object task reference for a different contact target")
        poses = actor_poses(data, target_actor(model, target), t)
    if settings.get("initialization", "task") == "source":
        position = poses[:, :3, 3] if target != "object" else linear_at(data["t"], data["object"][:, :3, 3], t)
        rotation = poses[:, :3, :3] if target != "object" else rotations_at(data["t"], data["object"][:, :3, :3], t)
        task = dict(
            object_position=position,
            object_quat_wxyz=Rotation.from_matrix(rotation).as_quat(scalar_first=True),
            task_position=linear_at(
                hand["t"], hand["joints_world"][:, side][:, settings["grasp_center_joints"]].mean(1), t
            ),
            planned_wrist_position=linear_at(hand["t"], hand["joints_world"][:, side, 0], t),
            task_quat_wxyz=Rotation.from_matrix(rotations_at(hand["t"], hand["wrist_rotmat"][:, side], t)).as_quat(
                scalar_first=True
            ),
            playback_time_s=t,
        )
    else:
        task = TaskPlayback(read_npz(folder / "task-trajectory.npz")).sample(t)
    fields = ["object_position", "object_quat_wxyz", "task_position", "planned_wrist_position", "task_quat_wxyz"]
    supported = np.logical_and.reduce([np.isfinite(task[k]).all(1) for k in fields])
    supported &= (np.linalg.norm(task["object_quat_wxyz"], axis=1) > 1e-8) & (
        np.linalg.norm(task["task_quat_wxyz"], axis=1) > 1e-8
    )
    if not supported.all():
        missing = np.flatnonzero(~supported)
        groups = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
        gaps = [(float(t[g[0]]), float(t[g[-1]])) for g in groups]
        raise ValueError(
            "Contact initialization lacks hand/object "
            f"pose support at source intervals {gaps};"
            " repair upstream coverage"
        )
    return t, task


def check_inputs(cfg):
    """Check hand, object and contact coverage before optimization."""
    from ego_sim.motion.task import event_schedule

    s = cfg["surface_contact"]
    events = {e["id"]: e for e in read_json(s["events"])["episodes"]}
    issues = []
    rows = []
    for video in cfg["videos"]:
        identity = video["id"]
        if identity not in s["episodes"]:
            continue
        folder = Path(cfg["baseline_scene"]) / identity / "mjlab"
        row = dict(id=identity, ready=False)
        start = len(issues)
        try:
            model = read_json(folder / "scene.json")
            target = video.get("contact_target", "object")
            if target_actor(model, target).get("shape", "none") == "none":
                issues.append(
                    dict(
                        episode=identity,
                        code="missing_contact_object",
                        action=(
                            "Recover the task object geometry and motion; a parked "
                            "viewer body is not a contact surface."
                        ),
                    )
                )
            data = read_npz(folder / "episode.npz")
            hand = read_npz(folder / "full-hand.npz")
            event = events[identity]
            interval = np.asarray(event.get("contact_certain_interval_s"), float)
            begin, end = video.get("optimization_interval_s", [data["t"][0], data["t"][-1]])
            if (
                interval.shape != (2,)
                or not np.isfinite(interval).all()
                or max(interval[0], begin) >= min(interval[1], end)
            ):
                issues.append(
                    dict(
                        episode=identity,
                        code="contact_interval_unobserved",
                        action=(
                            "Review synchronized source frames and declare a "
                            "certain contact interval overlapping the requested "
                            "repair window."
                        ),
                    )
                )
            hand_scale(hand, ["left", "right"].index(event["acting_hand"]))
            t, _ = initial_reference(folder, data, hand, event, video, s)
            row.update(samples=len(t), interval_s=[float(t[0]), float(t[-1])], target_instance=target)
            try:
                event_schedule(event, t)
            except ValueError as exc:
                issues.append(dict(episode=identity, code="contact_event_schedule_invalid", action=str(exc)))
        except (OSError, KeyError, ValueError) as exc:
            issues.append(dict(episode=identity, code="contact_reference_unavailable", action=str(exc)))
        row["ready"] = len(issues) == start
        rows.append(row)
    return dict(
        ready=bool(rows) and not issues,
        episodes=rows,
        issues=issues,
        scope=(
            "Geometry declaration and initialization coverage only;"
            " native collision and contact quality remain unchecked"
        ),
    )


def native_geometry(folder, prefixes, dexagent_root, target="object"):
    """Load native geometry for contact fitting."""
    import mujoco
    from scipy.spatial import ConvexHull

    from ego_sim.viewer.simulation import RigidEpisode

    sys.path.insert(0, str(dexagent_root))
    from tool_library.common.meshexport import geom_trimesh

    demo = RigidEpisode(folder)
    try:
        m = demo.sim.mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(m, d)
        triangles = []
        visual = []
        planes = []
        bounds = []
        motion_index = []
        motion_keys = []
        actors = demo.cfg.get("physical_scene", {}).get("moving_objects", [])
        moving = {a["name"]: a["trajectory"] for a in actors}
        if target != "object" and demo.cfg.get("object", {}).get("shape", "none") != "none":
            moving["object"] = "object"
        for g in range(m.ngeom):
            name = m.geom(g).name or ""
            obj = name.startswith(target + "/")
            body_name = m.body(int(m.geom_bodyid[g])).name or ""
            track = moving.get(name.split("/", 1)[0])
            selected = (
                not obj and not body_name.startswith(("left_", "right_", "head/"))
                if prefixes is None
                else any(name.startswith(p) for p in prefixes)
            )
            selected = selected or track is not None
            collision = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            if not obj and not (selected and collision):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                normal = d.geom_xmat[g].reshape(3, 3)[:, 2]
                planes.append(np.r_[normal, -normal @ d.geom_xpos[g]][None])
                bounds.append(np.array([[-np.inf] * 3, [np.inf] * 3]))
                motion_index.append(-1)
                continue
            mesh = geom_trimesh(m, g)
            if mesh is None:
                raise ValueError("Unsupported native geometry: " + name)
            xyz = np.asarray(mesh.vertices) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            if obj:
                body = int(m.geom_bodyid[g])
                xyz = (xyz - d.xpos[body]) @ d.xmat[body].reshape(3, 3)
                (triangles if collision else visual).append(xyz[np.asarray(mesh.faces)])
            else:
                if track is not None:
                    body = int(m.geom_bodyid[g])
                    xyz = (xyz - d.xpos[body]) @ d.xmat[body].reshape(3, 3)
                    if track not in motion_keys:
                        motion_keys.append(track)
                motion_index.append(motion_keys.index(track) if track is not None else -1)
                planes.append(ConvexHull(xyz).equations)
                bounds.append(np.stack([xyz.min(0), xyz.max(0)]))
        if not triangles:
            raise ValueError("Native object collision mesh required")
        from ego_sim.contact.geometry import TriangleSurface

        surface = TriangleSurface.from_parts(triangles)
        hinges = {}
        for actor in actors:
            if "hinge" in actor and actor["trajectory"] in motion_keys:
                i = motion_keys.index(actor["trajectory"])
                h = actor["hinge"]
                actor_poses(demo.episode, actor, demo.episode["t"])
                hinges[f"scene_hinge_{i}"] = np.array(json.dumps(h, sort_keys=True))
                hinges[f"scene_angles_{i}"] = demo.episode[h["angle_key"]]
        return dict(
            object_triangles=np.concatenate(triangles),
            object_vertices=surface.vertices,
            object_faces=surface.faces,
            object_component_lengths=np.array([len(p) for p in triangles]),
            visual_triangles=np.concatenate(visual) if visual else np.concatenate(triangles),
            **{f"scene_planes_{i}": p for i, p in enumerate(planes)},
            scene_bounds=np.asarray(bounds),
            scene_motion_index=np.asarray(motion_index, int),
            scene_motion_t=demo.episode["t"],
            scene_motion_poses=np.stack([demo.episode[k] for k in motion_keys], 1)
            if motion_keys
            else np.empty((len(demo.episode["t"]), 0, 4, 4)),
            **hinges,
        )
    finally:
        demo.env.close()


def cached_hand_source(data, hand):
    """Resolve the cached hand observations."""
    capture = dict(
        zip(
            data.get("source_capture_index", np.arange(len(data["t"]))),
            data.get("source_capture_t", data["t"]),
            strict=False,
        )
    )
    if any(i not in capture or abs(capture[i] - stamp) > 1e-6 for i, stamp in enumerate(hand["source_t"])):
        raise ValueError("Cached hand timestamps do not match captured RGB")
    K = hand.get("source_intrinsics")
    if K is None:
        K = linear_at(
            data["t"],
            data.get("intrinsics_per_frame", np.tile(data["intrinsics"], (len(data["t"]), 1, 1))),
            hand["source_t"],
        )
    from ego_sim.geometry.registration import camera_matrix

    if np.asarray(K).shape != (len(hand["source_t"]), 3, 3):
        raise ValueError("Cached hand intrinsics must match source times")
    for intrinsic in K:
        camera_matrix(intrinsic)
    return dict(t=hand["source_t"], hands_camera=hand["source_joints_camera"], valid=hand["source_valid"], intrinsics=K)


def prepare(request, output):
    """Prepare the contact optimization inputs and coverage report."""
    from PIL import Image, ImageDraw

    from ego_sim.contact.events import source_evidence

    cfg = read_json(request)
    s = cfg["surface_contact"]
    base = Path(cfg["baseline_scene"])
    if s.get("review_existing_run"):
        reuse_for_review(cfg, "surface_contact.prepare", output)
        return
    source_evidence(s["events"], cfg["videos"])
    events = {x["id"]: x for x in read_json(s["events"])["episodes"]}
    checks = check_inputs(cfg)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    write_json(output / "input-check.json", checks)
    if not checks["ready"]:
        raise ValueError("Contact inputs incomplete; see input-check.json")
    for video in cfg["videos"]:
        identity = video["id"]
        if identity not in s["episodes"]:
            continue
        folder = base / identity / "mjlab"
        dest = output / identity
        dest.mkdir()
        data = read_npz(folder / "episode.npz")
        hand = read_npz(folder / "full-hand.npz")
        event = events[identity]
        side = ["left", "right"].index(event["acting_hand"])
        scale = hand_scale(hand, side)
        cached = s.get("hand_evidence") == "cached_full_hand"
        if cached:
            source = cached_hand_source(data, hand)
            inference = dict(hand_order=hand["hand_names"].tolist())
        else:
            source = read_npz(Path(video["hand_decoded"]) / "hands.npz")
            inference = read_json(Path(video["hand_geometry"]) / "inference.json")
            if inference["source_sha256"] != sha256(video["path"]):
                raise ValueError("Wrong source video cache")
        t, task = initial_reference(folder, data, hand, event, video, s)
        cameras = np.tile(np.eye(4), (len(t), 1, 1))
        cameras[:, :3, :3] = rotations_at(data["t"], data["camera"][:, :3, :3], t)
        cameras[:, :3, 3] = linear_at(data["t"], data["camera"][:, :3, 3], t)
        r = np.concatenate([hand["wrist_rotmat"][:, side, None], hand["finger_local_rotmat"][:, side]], 1)
        rotations = rotations_at(hand["t"], r, t)
        # Translate the whole hand while preserving video root-to-palm orientation.
        palm_source = np.full((len(hand["t"]), 3, 3), np.nan)
        palm_valid = np.isfinite(hand["palm_quat_wxyz"][:, side]).all(1)
        palm_source[palm_valid] = Rotation.from_quat(
            hand["palm_quat_wxyz"][palm_valid, side], scalar_first=True
        ).as_matrix()
        palm = rotations_at(hand["t"], palm_source, t)
        task_r = Rotation.from_quat(task["task_quat_wxyz"], scalar_first=True).as_matrix()
        wrist = task["planned_wrist_position"]
        if s.get("orientation_prior", "planned") == "planned":
            rotations[:, 0] = task_r @ palm.swapaxes(-1, -2) @ rotations[:, 0]
        elif s["orientation_prior"] == "video":
            import smplx
            import torch

            from ego_sim.contact.geometry import mano_world

            torch.set_num_threads(s["threads"])
            layer = smplx.MANOLayer(str(Path(s["mano"]).parent), is_rhand=True, use_pca=False).eval()
            with torch.no_grad():
                offsets, _ = mano_world(
                    layer,
                    torch.tensor(rotations, dtype=torch.float32),
                    torch.tensor(np.tile(hand["shape_betas"][side], (len(t), 1)), dtype=torch.float32),
                    torch.zeros((len(t), 3)),
                    scale,
                    side,
                )
            # Derive the wrist-to-grasp offset from the observed articulation.
            wrist = task["task_position"] - offsets[:, s.get("grasp_center_joints", [4, 8])].mean(1).numpy()
        else:
            raise ValueError("orientation_prior must be planned or video")
        from ego_sim.motion.task import event_schedule

        interval = event["contact_certain_interval_s"]
        schedule = event_schedule(event, t)
        contact = schedule["contact_certain"]
        weight = schedule["contact_weight"]
        if s.get("initialize_grasp_region", False):
            bounds = np.asarray(s["joint_fit"]["contact_region_bounds_local"], float)
            if bounds.shape != (2, 3) or np.any(bounds[0] >= bounds[1]):
                raise ValueError("Declare a finite local grasp region")
            center = task["object_position"] + Rotation.from_quat(task["object_quat_wxyz"], scalar_first=True).apply(
                bounds.mean(0)
            )
            wrist += weight[:, None] * (center - task["task_position"])
        obs_t = source["t"]
        obs_camera = source["hands_camera"][:, side]
        p = np.einsum("nkj,nij->nki", obs_camera, source["intrinsics"])
        uv = p[..., :2] / np.maximum(p[..., 2:], 1e-8)
        from ego_sim.geometry.camera_model import projection_intrinsics_at

        projection_K = projection_intrinsics_at(data, source["intrinsics"], obs_t)
        uv_valid = source["valid"][:, side] & np.isfinite(uv).all((1, 2)) & (obs_camera[..., 2] > 0).all(1)
        uv_valid &= (obs_t >= t[0]) & (obs_t <= t[-1])
        cp = []
        images = []
        source_hashes = []
        for i in range(len(obs_t)):
            if cached:
                import cv2

                from ego_sim.perception.texture import source_camera_transform

                path = folder.parent / "capture/images" / f"{i:06d}.jpg"
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                transform = source_camera_transform(
                    rgb.shape[1::-1],
                    data["image_size"],
                    read_json(folder / "scene.json").get("replay", {}).get("source_preprocessing"),
                )
                g = dict(rgb=cv2.warpPerspective(rgb, transform, tuple(map(int, data["image_size"]))))
                cp.append(np.ones(778))
            else:
                path = Path(video["hand_geometry"]) / "frames" / f"{i:06d}.npz"
                g = read_npz(path)
                cp.append(source_contact_probability(g, inference, event["acting_hand"]))
            source_hashes.append(sha256(path))
            if i in np.linspace(0, len(obs_t) - 1, 8).round().astype(int):
                tile = Image.new("RGB", (384, 250), "#18232b")
                tile.paste(Image.fromarray(g["rgb"]).resize((384, 224)))
                ImageDraw.Draw(tile).text((4, 228), f"{identity} t={obs_t[i]:.3f}", fill="white")
                images.append(tile)
        sheet = Image.new("RGB", (384 * 4, 250 * 2), "#18232b")
        for i, image in enumerate(images):
            sheet.paste(image, ((i % 4) * 384, (i // 4) * 250))
        sheet.save(dest / "source.jpg", quality=92)
        # Image targets come from source camera-frame estimates, not fitted world tracks.
        obs_cameras = np.tile(np.eye(4), (len(obs_t), 1, 1))
        obs_cameras[:, :3, :3] = rotations_at(data["t"], data["camera"][:, :3, :3], obs_t)
        obs_cameras[:, :3, 3] = linear_at(data["t"], data["camera"][:, :3, 3], obs_t)
        extra = {}
        target = video.get("contact_target", "object")
        if target != "object":
            extra.update(fixed_target(data, target_actor(read_json(folder / "scene.json"), target)))
        obs_fit = np.arange(len(obs_t)) % s["heldout_every"] != s["heldout_offset"]
        if s.get("joint_fit"):
            from ego_sim.contact.objective import object_evidence

            masks = read_npz(Path(video["object_observations"]) / "masks.npz")
            size = tuple(int(x) for x in g["rgb"].shape[1::-1])
            valid_cp = uv_valid & obs_fit
            if valid_cp.sum() < 2:
                raise ValueError("Insufficient fitted video contact priors")
            extra.update(object_evidence(masks, obs_t, source["intrinsics"], data, size, interval, s))
            extra["contact_probability_time"] = linear_at(obs_t[valid_cp], np.asarray(cp)[valid_cp], t)
        if not np.isfinite(np.r_[wrist.ravel(), task["object_position"].ravel()]).all():
            raise ValueError("Repair interval lacks finite source hand/object support")
        np.savez_compressed(
            dest / "input.npz",
            t=t,
            object_position=task["object_position"],
            object_rotation=Rotation.from_quat(task["object_quat_wxyz"], scalar_first=True).as_matrix(),
            wrist=wrist,
            rotations=rotations,
            betas=hand["shape_betas"][side],
            scale=scale,
            side=side,
            faces=data["hand_faces"][side],
            contact=contact,
            weight=weight,
            cameras=cameras,
            obs_t=obs_t,
            obs_uv=uv,
            obs_valid=uv_valid,
            obs_intrinsics=projection_K,
            obs_camera=obs_cameras,
            obs_fit=obs_fit,
            contact_probability=np.nanmedian(np.asarray(cp)[uv_valid], axis=0),
            source_hand_supported=linear_at(hand["t"], hand["valid"][:, side].astype(float), t) > 0.999,
            playback_time_s=task["playback_time_s"],
            contact_source_hand_index=inference["hand_order"].index(event["acting_hand"]),
            contact_source_hand_order=np.asarray(inference["hand_order"]),
            grasp_center_reference=task["task_position"],
            **extra,
        )
        np.savez_compressed(
            dest / "geometry.npz",
            **native_geometry(folder, s.get("collision_geom_prefixes"), s["dexagent_root"], target),
        )
        rows.append(
            dict(
                id=identity,
                split=video["split"],
                source_hashes=source_hashes,
                hand_evidence_kind=str(hand.get("evidence_kind", "camera_frame_network_prediction")),
                source_image_sha256=sha256(dest / "source.jpg"),
                frames=len(t),
                contact_probability_hand=dict(
                    name=event["acting_hand"],
                    source_index=inference["hand_order"].index(event["acting_hand"]),
                    source_order=inference["hand_order"],
                ),
            )
        )
        print("Prepared " + identity, flush=True)
    write_json(
        output / "evidence.json",
        dict(
            episodes=rows,
            image_evidence="source camera-frame hand evidence; see per-episode hand_evidence_kind",
            contact_prior=s.get("contact_prior", "cached video contact probabilities, not DeepContact predictions"),
            hand_evidence=s.get("hand_evidence", "raw_camera_predictions"),
            original_source_preserved=True,
            contactopt=read_json(s["contactopt_provenance"]),
        ),
    )


def optimize(prepared, settings):
    """Solve for contact corrections under the configured losses."""
    import smplx
    import torch

    from ego_sim.contact.geometry import (
        TriangleSurface,
        anchor_grasp,
        capsule_contact,
        finger_regions,
        mano_world,
        mesh_sdf,
        rotation_matrix,
        scene_penetration,
    )
    from ego_sim.contact.objective import (
        SilhouetteObjective,
        anatomical_patches,
        object_image_observations,
        opposed_anchors,
        project,
        temporal_penalties,
    )
    from ego_sim.motion.playback import collision_samples

    torch.set_num_threads(settings["threads"])
    inp = read_npz(prepared / "input.npz")
    geometry = read_npz(prepared / "geometry.npz")
    playback = np.asarray(inp["playback_time_s"], float)
    if (
        playback.ndim != 1
        or len(playback) < 2
        or playback.shape != inp["t"].shape
        or not np.isfinite(playback).all()
        or np.any(np.diff(playback) <= 0)
    ):
        raise ValueError("Contact playback timestamps must be finite, increasing and aligned with source samples")
    if str(inp.get("target_instance", "object")) != "object" and (
        settings.get("joint_fit") or settings["max_object_shift_m"] != 0
    ):
        raise ValueError("Moving contact target motion must remain fixed")
    surface = TriangleSurface.collision(geometry)
    sdf = surface.grid(settings["sdf_resolution"])
    visual_surface = (
        TriangleSurface(geometry["visual_triangles"]) if settings.get("constrain_visual_surface", False) else None
    )
    visual_sdf = visual_surface.grid(settings["sdf_resolution"]) if visual_surface is not None else None
    device = settings.get("device", "cpu")

    def tensor(x):
        return torch.as_tensor(np.asarray(x).copy(), dtype=torch.float32, device=device)

    layer = smplx.MANOLayer(str(Path(settings["mano"]).parent), is_rhand=True, use_pca=False).to(device).eval()
    t = inp["t"]
    n = len(t)
    side = int(inp["side"])
    controls = np.linspace(t[0], t[-1], int(np.ceil((t[-1] - t[0]) * settings["control_hz"])) + 1)
    basis = tensor(CubicSpline(controls, np.eye(len(controls)), axis=0, bc_type="natural")(t))
    grid = tensor(sdf["sdf"])[None, None]
    low = tensor(sdf["low"])
    high = tensor(sdf["high"])
    if visual_sdf is not None:
        visual_grid = tensor(visual_sdf["sdf"])[None, None]
        visual_low = tensor(visual_sdf["low"])
        visual_high = tensor(visual_sdf["high"])
    planes = [tensor(geometry[k]) for k in geometry if k.startswith("scene_planes_")]
    bounds = tensor(geometry["scene_bounds"])
    from ego_sim.contact.geometry import scene_motion_at

    motion = scene_motion_at(geometry, np.r_[inp["t"], (inp["t"][1:] + inp["t"][:-1]) / 2])
    motion = tensor(motion) if motion is not None else None
    target_path = fixed_target_poses(inp, np.r_[inp["t"], (inp["t"][1:] + inp["t"][:-1]) / 2])
    target_path = tensor(target_path) if target_path is not None else None
    object_vertices = tensor(np.unique(geometry["object_triangles"].reshape(-1, 3), axis=0))
    visual_vertices = tensor(np.unique(geometry["visual_triangles"].reshape(-1, 3), axis=0))
    rot0 = tensor(inp["rotations"])
    wrist0 = tensor(inp["wrist"])
    op0 = tensor(inp["object_position"])
    ort = tensor(inp["object_rotation"])
    betas = tensor(np.broadcast_to(inp["betas"], (n, 10)))
    contact = torch.as_tensor(inp["contact"], device=device)
    phase = tensor(inp["weight"])
    scale = float(inp["scale"])
    dt = tensor(np.diff(playback))
    with torch.no_grad():
        j0, v0 = mano_world(layer, rot0, betas, wrist0, scale, side)
    center_ids = settings.get("grasp_center_joints", [4, 8])
    fixed_center = tensor(inp["grasp_center_reference"]) if settings.get("preserve_grasp_center") else None
    if fixed_center is not None:
        j0, v0, wrist0 = anchor_grasp(j0, v0, wrist0, fixed_center, center_ids)
    if settings.get("contact_prior") == "nearest_surface":
        probability = np.exp(-np.abs(surface.distance(((v0 - op0[:, None]) @ ort).cpu().numpy())) / 0.01)
        inp["contact_probability_time"] = probability
        inp["contact_probability"] = np.mean(probability[inp["contact"]], axis=0)
    anchor = int(np.flatnonzero(inp["contact"])[len(np.flatnonzero(inp["contact"])) // 2])
    thumb, opposing = finger_regions(v0[anchor].cpu().numpy(), j0[anchor].cpu().numpy())
    cp = np.asarray(inp["contact_probability"])
    patch = []
    for region in [thumb, opposing]:
        indices = np.flatnonzero(region)
        patch.append(indices[np.argsort(cp[indices])[-settings["patch_vertices"] :]])
    joint_settings = settings.get("joint_fit")
    if joint_settings:
        from ego_sim.contact.objective import contact_region

        anchor_surface = contact_region(surface, joint_settings.get("contact_region_bounds_local"))
        contact_center = tensor((anchor_surface.vertices.min(0) + anchor_surface.vertices.max(0)) / 2)
        patch, confidence = anatomical_patches(
            layer.lbs_weights.cpu().numpy(), inp["contact_probability_time"], inp["contact"], settings["patch_vertices"]
        )
        confidence = tensor(confidence)
        anchors = tensor(
            opposed_anchors(
                anchor_surface, j0.cpu().numpy(), inp["object_rotation"], joint_settings.get("contact_axis_local")
            )
        )
        object_obs = object_image_observations(inp)
        silhouette = SilhouetteObjective(
            object_obs["mask"],
            object_obs["human"],
            object_obs["valid"],
            object_obs["fit"],
            joint_settings["silhouette_resolution"],
            joint_settings["silhouette_softness_px"],
        )
        object_i = np.clip(np.searchsorted(t, object_obs["t"]), 1, n - 1)
        object_l = object_i - 1
        object_a = tensor((np.clip(object_obs["t"], t[0], t[-1]) - t[object_l]) / (t[object_i] - t[object_l]))[
            :, None, None
        ]
        object_camera = tensor(object_obs["camera"])
        object_K = tensor(object_obs["intrinsics"])
    patch_ids = torch.as_tensor(np.concatenate(patch), device=device)
    # Fix region identities so nearest-point updates cannot switch the grasp.
    x = torch.nn.Parameter(torch.zeros((len(controls), 57 if joint_settings else 54), device=device))
    limits = tensor(
        [settings["max_wrist_shift_m"]] * 3
        + [settings["max_root_angle_rad"]] * 3
        + [settings["max_finger_angle_rad"]] * 45
        + [settings["max_object_shift_m"]] * 3
        + ([joint_settings["max_object_angle_rad"]] * 3 if joint_settings else [])
    )

    def decode():
        delta = (basis @ x).clamp(-1.0, 1.0) * limits
        if fixed_center is not None:
            delta = torch.cat([delta[:, :51] * phase[:, None], delta[:, 51:]], dim=1)
        rot = rotation_matrix(delta[:, 3:51].reshape(n, 16, 3)) @ rot0
        wrist = wrist0 + delta[:, :3]
        obj = op0 + delta[:, 51:54] * phase[:, None]
        object_rotation = rotation_matrix(delta[:, 54:57] * phase[:, None]) @ ort if joint_settings else ort
        joints, vertices = mano_world(layer, rot, betas, wrist, scale, side)
        if fixed_center is not None:
            joints, vertices, wrist = anchor_grasp(joints, vertices, wrist, fixed_center, center_ids)
        local = (vertices - obj[:, None]) @ object_rotation
        return delta, rot, wrist, obj, joints, vertices, local, object_rotation

    opt = torch.optim.Adam([x], lr=settings["learning_rate"])
    records = []
    obs_i = np.clip(np.searchsorted(t, inp["obs_t"]), 1, n - 1)
    obs_l = obs_i - 1
    obs_a = tensor((np.clip(inp["obs_t"], t[0], t[-1]) - t[obs_l]) / (t[obs_i] - t[obs_l]))[:, None, None]
    obs_ok = torch.as_tensor(inp["obs_valid"] & inp["obs_fit"], device=device)
    camera = tensor(inp["obs_camera"])
    K = tensor(inp["obs_intrinsics"])
    uv = tensor(np.nan_to_num(inp["obs_uv"]))
    closest = None
    normals = None
    started = time.monotonic()
    stopped = "iteration_budget"
    best_loss = np.inf
    best_x = None
    best_iteration = None
    for it in range(settings["iterations"]):
        opt.zero_grad()
        delta, rot, wrist, obj, joints, vertices, local, object_rotation = decode()
        # Match playback: linear skin/translation and shortest-arc rotation.
        path_vertices, path_obj, path_rotation = collision_samples(vertices, obj, object_rotation)
        if target_path is not None:
            path_obj, path_rotation = target_path[:, :3, 3], target_path[:, :3, :3]
        path_local = (path_vertices - path_obj[:, None]) @ path_rotation
        path_distance = mesh_sdf(path_local, surface, grid, low, high)
        distance = path_distance[:n]
        skin = local[contact][:, patch_ids]
        if it % settings["correspondence_refresh"] == 0:
            a, b = surface.closest(skin.detach().cpu().numpy())
            closest = tensor(a)
            normals = tensor(b)
        score = capsule_contact(skin, closest, normals)
        # Distance attracts far contacts; DiffContact sharpens near-surface contact.
        gap = distance[contact][:, patch_ids].reshape(-1, len(patch), settings["patch_vertices"])
        contact_loss = (
            ((gap.square() * confidence[contact]).sum(-1) / settings["contact_sigma_m"] ** 2).mean()
            if joint_settings
            else (gap.square().mean(-1) / settings["contact_sigma_m"] ** 2).mean()
        )
        capsule_loss = (1 - score).mean()
        penetration = (-path_distance - settings["penetration_slack_m"]).clamp_min(0)
        if visual_surface is not None:
            visible_distance = mesh_sdf(path_local, visual_surface, visual_grid, visual_low, visual_high)
            penetration = torch.maximum(penetration, (-visible_distance - settings["penetration_slack_m"]).clamp_min(0))
        penetration_loss = (penetration.topk(24, dim=1).values / settings["penetration_sigma_m"]).square().mean()
        hand_scene = scene_penetration(path_vertices, planes, bounds, motion, geometry.get("scene_motion_index"))
        scene_loss = (hand_scene.topk(12, dim=1).values / settings["penetration_sigma_m"]).square().mean()
        object_world = object_vertices[None] @ path_rotation.transpose(1, 2) + path_obj[:, None]
        object_scene = scene_penetration(object_world, planes, bounds, motion, geometry.get("scene_motion_index"))
        scene_loss = scene_loss + (object_scene / settings["penetration_sigma_m"]).square().mean()
        smooth, slip = temporal_penalties(vertices, local[:, patch_ids], contact, dt)
        smooth = smooth / settings["acceleration_sigma_m_s2"] ** 2
        slip = slip / settings["slip_sigma_m_s"] ** 2
        oj = joints[obs_l] * (1 - obs_a) + joints[obs_i] * obs_a
        cam = (oj - camera[:, None, :3, 3]) @ camera[:, :3, :3]
        pix = cam @ K.transpose(1, 2)
        proj = pix[..., :2] / pix[..., 2:].clamp_min(0.02)
        image_error = torch.linalg.vector_norm(proj - uv, dim=-1)
        image_loss = torch.nn.functional.huber_loss(
            image_error[obs_ok] / settings["image_sigma_px"], torch.zeros_like(image_error[obs_ok]), delta=1.0
        )
        prior = (delta[:, 3:51] / settings["angle_prior_rad"]).square().mean() + 0.1 * (
            delta[:, :3] / settings["wrist_prior_m"]
        ).square().mean()
        obj_prior = (delta[:, 51:54] / settings["object_prior_m"]).square().mean()
        loss = (
            contact_loss
            + settings["capsule_weight"] * capsule_loss
            + settings["penetration_weight"] * (penetration_loss + scene_loss)
            + smooth
            + slip
            + settings["image_weight"] * image_loss
            + 0.05 * prior
            + obj_prior
        )
        if joint_settings:
            centers = (local[:, patch] * confidence[..., None]).sum(2)
            attraction = ((centers[contact] - anchors[contact]) / joint_settings["anchor_sigma_m"]).square().mean()
            rays = torch.nn.functional.normalize(centers[contact] - contact_center, dim=-1)
            cosine = (rays[:, :1] * rays[:, 1:]).sum(-1)
            opposition = (cosine + joint_settings["opposition_margin"]).clamp_min(0).square().mean()
            visual_world = visual_vertices[None] @ object_rotation.transpose(1, 2) + obj[:, None]
            ov = visual_world[object_l] * (1 - object_a) + visual_world[object_i] * object_a
            object_image = silhouette(
                project(ov, object_camera, object_K), refresh=it % settings["correspondence_refresh"] == 0
            )
            object_prior_angle = (delta[:, 54:57] / joint_settings["object_angle_prior_rad"]).square().mean()
            loss = (
                loss
                + joint_settings["anchor_weight"] * attraction
                + joint_settings["opposition_weight"] * opposition
                + joint_settings["silhouette_weight"] * object_image
                + joint_settings["pose_prior_weight"] * prior
                + object_prior_angle
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite surface-contact objective")
        # Save the scored iterate, before the next Adam update.
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_x = x.detach().clone()
            best_iteration = it
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x], 10.0)
        opt.step()
        with torch.no_grad():
            x.clamp_(-1.0, 1.0)
        if it % 25 == 0 or it == settings["iterations"] - 1:
            row = dict(
                iteration=it,
                loss=float(loss.detach()),
                contact_gap_rms_m=float(gap.detach().square().mean().sqrt()),
                penetration_max_m=float(penetration.detach().max()),
                image_error_median_px=float(image_error[obs_ok].detach().median()),
            )
            if joint_settings:
                row.update(
                    anchor_rms_m=float((centers[contact] - anchors[contact]).detach().square().mean().sqrt()),
                    object_silhouette_loss=float(object_image.detach()),
                )
            records.append(row)
            print(json.dumps(row), flush=True)
        if time.monotonic() - started >= settings.get("time_budget_s", 180):
            stopped = "wall_time_budget"
            break
    with torch.no_grad():
        x.copy_(best_x)
        delta, rot, wrist, obj, joints, vertices, local, object_rotation = decode()
        final_mesh_distance = surface.distance(local.cpu().numpy())
    out = {
        k: v.detach().cpu().numpy()
        for k, v in dict(
            rotations=rot, wrist=wrist, object_position=obj, joints=joints, vertices=vertices, delta=delta
        ).items()
    }
    out.update(
        t=t,
        object_rotation=object_rotation.cpu().numpy(),
        faces=inp["faces"],
        side=inp["side"],
        grasp_center_joints=np.asarray(center_ids),
        contact=inp["contact"],
        source_hand_supported=inp["source_hand_supported"],
        playback_time_s=inp["playback_time_s"],
        contact_patch_indices=np.stack(patch),
        original_joints=j0.cpu().numpy(),
        original_vertices=v0.cpu().numpy(),
        object_original_position=inp["object_position"],
    )
    if joint_settings:
        out.update(
            contact_patch_weights=confidence.cpu().numpy(),
            contact_surface_anchors=anchors.cpu().numpy(),
            contact_region_names=np.array(["thumb", "index", "middle"]),
            object_original_rotation=inp["object_rotation"],
        )
    if fixed_center is not None:
        out.update(grasp_center_reference=inp["grasp_center_reference"], grasp_center_joints=np.asarray(center_ids))
    if target_path is not None:
        out.update({k: v for k, v in inp.items() if k.startswith("target_")})
        out.update(object_position=inp["object_position"], object_rotation=inp["object_rotation"])
    return out, dict(
        iterations=it + 1,
        stop_reason=stopped,
        elapsed_s=time.monotonic() - started,
        convergence_claim=False,
        records=records,
        selected_iteration=best_iteration,
        selected_training_loss=best_loss,
        temporal_time_basis="playback_time_s",
        selection="lowest evaluated training objective; no held-out metrics used",
        saved_knot_native_penetration_m=float(max(0.0, -final_mesh_distance.min())),
        collision_sampling=(
            "saved knots and linear-skin midpoints with fixed actor/hinge motion"
            if target_path is not None
            else "saved knots and linear-skin/SLERP-object playback midpoints"
        )
        + "; not a continuous proof",
        target_instance=str(inp.get("target_instance", "object")),
        target_motion_fixed=target_path is not None,
        contact_backend=(
            "adapted ContactOpt DiffContact capsules + exact mesh distance near contact; far-field SDF grid"
        ),
        deepcontact_loaded=False,
        silhouette_geometry="visual mesh convex hull",
        grasp_anchors="first mesh intersections along observed thumb/finger direction",
        regional_contact=bool(joint_settings),
        joint_object_se3=bool(joint_settings),
        upstream_cpf_network_loaded=False,
        upstream_homan_renderer_loaded=False,
    )


def fit_binding(request, prepared, identity):
    """Bind a fit to its source files and settings."""
    from ego_sim.scene_workflow import digest

    state = request.parent / "workflow.json"
    return dict(
        request=sha256(request),
        prepared={name: sha256(prepared / identity / name) for name in ["input.npz", "geometry.npz"]},
        code=digest(read_json(state)["code_sha256"]) if state.exists() else None,
    )


def resume_episode(request, prepared, output, identity):
    """Recover an episode only when its saved dependencies agree."""
    binding = fit_binding(request, prepared, identity)
    if binding["code"] is None:
        return False
    for previous in sorted(output.parent.iterdir(), reverse=True):
        if previous == output or not previous.name.isdigit():
            continue
        src = previous / "scene" / identity / "mjlab"
        report = src / "fit-report.json"
        if not report.exists():
            continue
        try:
            row = read_json(report)
        except (ValueError, OSError):
            continue
        if row.get("binding") != binding:
            continue
        if not all(
            (src / name).is_file() and sha256(src / name) == value for name, value in row.get("artifacts", {}).items()
        ):
            continue
        if set(row.get("artifacts", {})) != {"scene.json", "hand-object-trajectory.npz"}:
            continue
        dest = output / "scene" / identity / "mjlab"
        for name in [*row["artifacts"], "fit-report.json"]:
            shutil.copy2(src / name, dest / name)
        print("Resumed " + identity + " from " + str(previous), flush=True)
        return True
    return False


def fit_episode(request, prepared, output, identity):
    """Isolated bounded worker; no shared model or mutable scene between clips."""
    cfg = read_json(request)
    s = cfg["surface_contact"]
    if identity not in s["episodes"]:
        raise ValueError("Episode not selected in frozen request")
    dest = output / "scene" / identity / "mjlab"
    src = Path(cfg["baseline_scene"]) / identity / "mjlab"
    result, report = optimize(prepared / identity, s)
    np.savez_compressed(dest / "hand-object-trajectory.npz", **result)
    model = read_json(dest / "scene.json")
    from ego_sim.motion.reference import bind_reference

    model["episode_id"] = identity
    model["surface_contact"] = dict(
        file="hand-object-trajectory.npz",
        scope="full_hand_surface_reference",
        accepted=False,
        time_interval_s=[float(result["t"][0]), float(result["t"][-1])],
        grasp_center_preserved=bool(s.get("preserve_grasp_center")),
        binding=bind_reference(dest, "surface_contact", identity, result["side"], s.get("grasp_center_joints", [4, 8])),
    )
    model["replay"]["notice"] = "完整手表面接触候选；原始观测保留，未验收动力学。"
    write_json(dest / "scene.json", model)
    write_json_atomic(
        dest / "fit-report.json",
        dict(
            id=identity,
            optimizer=report,
            binding=fit_binding(request, prepared, identity),
            artifacts={name: sha256(dest / name) for name in ["scene.json", "hand-object-trajectory.npz"]},
            source_episode_sha256=sha256(src / "episode.npz"),
            output_sha256=sha256(dest / "hand-object-trajectory.npz"),
        ),
    )


def fit(request, prepared, output):
    """Fit all requested hand and object contact trajectories."""
    from ego_sim.io import clone_episode

    cfg = read_json(request)
    s = cfg["surface_contact"]
    base = Path(cfg["baseline_scene"])
    if s.get("review_existing_run"):
        reuse_for_review(cfg, "surface_contact.fit", output)
        return
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    scene.mkdir()
    params = read_json(base / "parameters.json")
    selected = []
    for entry in params["episodes"]:
        identity = entry["id"]
        src = base / identity
        dest = scene / identity / "mjlab"
        generated = {"hand-object-trajectory.npz", "fit-report.json"} if identity in s["episodes"] else set()
        inherited = (p.name for p in (src / "mjlab").iterdir() if p.name not in generated)
        clone_episode(src / "mjlab", dest, references=inherited)
        if identity in s["episodes"]:
            selected.append(identity)
        entry["scene"] = str((dest / "scene.json").resolve())
    workers = int(s.get("fit_workers", 1))
    if not 1 <= workers <= 4 or (s.get("device", "cpu") != "cpu" and workers != 1):
        raise ValueError("Use 1-4 CPU workers or one GPU worker")
    pending = [identity for identity in selected if not resume_episode(request, prepared, output, identity)]
    if workers == 1:
        for identity in pending:
            print("Optimizing " + identity, flush=True)
            fit_episode(request, prepared, output, identity)
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        def launch(identity):
            with (output / (identity + ".log")).open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "ego_sim.contact.fit",
                        "fit_episode",
                        str(request),
                        str(prepared),
                        str(output),
                        identity,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            print("Fitted " + identity, flush=True)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(launch, pending))
    rows = [read_json(scene / identity / "mjlab/fit-report.json") for identity in selected]
    write_json(scene / "parameters.json", params)
    shutil.copy2(s["events"], scene / "interaction-events.json")
    write_json(
        output / "fit.json",
        dict(
            scene=str(scene.resolve()),
            episodes=rows,
            prepared=str(prepared.resolve()),
            fit_workers=workers,
            original_observations_preserved=True,
            robot_model_loaded=False,
            dynamics_steps=0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, names in [
        ("prepare", ["request", "output"]),
        ("fit", ["request", "prepared", "output"]),
        ("fit_episode", ["request", "prepared", "output", "identity"]),
    ]:
        q = sub.add_parser(action)
        for name in names:
            q.add_argument(name, type=str if name == "identity" else Path)
    a = vars(p.parse_args())
    action = a.pop("action")
    globals()[action](**a)
