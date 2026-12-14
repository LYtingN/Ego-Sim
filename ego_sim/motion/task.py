"""Object-relative grasp-centre paths during contact, observed thumb/index centres otherwise."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from ego_sim.io import read_json, read_npz, sha256, write_json


class PoseCurve:
    """C1 positions and smooth rotations on independently supported intervals."""

    def __init__(self, times, positions, quaternions, valid, max_gap_s, smooth_window=1):
        self.t = np.asarray(times, float)
        p = np.asarray(positions, float)
        q = np.asarray(quaternions, float)
        valid = np.asarray(valid, bool)
        if (
            self.t.ndim != 1
            or p.shape != (len(self.t), 3)
            or q.shape != (len(self.t), 4)
            or valid.shape != self.t.shape
            or not np.isfinite(self.t).all()
            or np.any(np.diff(self.t) <= 0)
            or max_gap_s <= 0
            or not isinstance(smooth_window, int)
            or smooth_window < 1
            or smooth_window % 2 != 1
        ):
            raise ValueError("Synchronized poses, increasing times, positive gap and odd smoothing window required")
        ids = np.flatnonzero(valid & np.isfinite(p).all(1) & np.isfinite(q).all(1))
        self.groups = []
        for group in np.split(ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(self.t[ids]) > max_gap_s)) + 1):
            if not len(group):
                continue
            if np.any(np.linalg.norm(q[group], axis=1) < 1e-8):
                raise ValueError("Zero orientation is invalid")
            xyz = p[group].copy()
            window = min(smooth_window, len(group) if len(group) % 2 else len(group) - 1)
            if window >= 5:
                xyz = savgol_filter(xyz, window, 2, axis=0, mode="interp")
            rot = Rotation.from_quat(q[group], scalar_first=True)
            self.groups.append(
                (
                    self.t[group],
                    xyz,
                    rot,
                    PchipInterpolator(self.t[group], xyz) if len(group) > 1 else None,
                    RotationSpline(self.t[group], rot) if len(group) > 1 else None,
                )
            )

    def sample(self, times):
        times = np.asarray(times, float)
        p = np.full((len(times), 3), np.nan)
        q = np.full((len(times), 4), np.nan)
        for t, xyz, rot, pc, rc in self.groups:
            inside = (times >= t[0] - 1e-10) & (times <= t[-1] + 1e-10)
            if len(t) == 1:
                inside = np.isclose(times, t[0], atol=1e-10, rtol=0.0)
            query = np.clip(times[inside], t[0], t[-1])
            if not len(query):
                continue
            p[inside] = pc(query) if pc else xyz[0]
            q[inside] = rc(query).as_quat(scalar_first=True) if rc else rot.as_quat(scalar_first=True)[0]
        return p, q, np.isfinite(p).all(1) & np.isfinite(q).all(1)


class TaskCurve:
    """Interpolate the hand and object curves across contact phases."""

    def __init__(self, reference, event, settings):
        self.ref = reference
        self.event = event
        self.settings = settings
        t = reference["source_time_s"]
        side = int(reference["acting_side"])
        hand = reference["human_joints"][:, side]
        palm = reference["palm_quat_wxyz"][:, side]
        valid = reference["wrist_valid"][:, side] & reference["palm_valid"][:, side]
        indices = settings["grasp_center_joints"]
        if len(indices) < 2 or len(set(indices)) != len(indices) or any(i < 0 or i >= hand.shape[1] for i in indices):
            raise ValueError("Declare at least two distinct grasp-centre hand joint indices")
        centre = np.mean(hand[:, indices], axis=1)
        use = valid & reference["object_valid"] & reference["contact_certain"]
        if not use.any():
            raise ValueError("No observed hand/object contact support for the task frame")
        local = Rotation.from_quat(reference["object_quat_wxyz"][use], scalar_first=True).inv() * Rotation.from_quat(
            palm[use], scalar_first=True
        )
        self.relative = local.mean()
        object_rotation = Rotation.from_quat(reference["object_quat_wxyz"][use], scalar_first=True)
        self.object_to_task = np.median(object_rotation.inv().apply(centre[use] - reference["object_pos"][use]), axis=0)
        offset = Rotation.from_quat(palm[use], scalar_first=True).inv().apply(centre[use] - hand[use, 0])
        self.wrist_to_task = np.median(offset, axis=0)
        gap = settings["max_gap_s"]
        self.object = PoseCurve(
            t, reference["object_pos"], reference["object_quat_wxyz"], reference["object_valid"], gap
        )
        self.hand = PoseCurve(t, centre, palm, valid, gap, settings["hand_smooth_window"])

    def sample(self, times):
        t = np.asarray(times, float)
        obj, oq, ov = self.object.sample(t)
        point, quat, hv = self.hand.sample(t)
        weight = event_schedule(self.event, t)["contact_weight"]
        need = weight > 0
        # An inferred task frame is separate from observed human wrist data.
        valid = (hv & ~need) | (need & ov)
        inferred = need & ov & ~hv
        use = need & ov
        target = np.full_like(quat, np.nan)
        if use.any():
            target[use] = (Rotation.from_quat(oq[use], scalar_first=True) * self.relative).as_quat(scalar_first=True)
        blend = use & hv
        object_contact = np.full_like(point, np.nan)
        object_contact[use] = obj[use] + Rotation.from_quat(oq[use], scalar_first=True).apply(self.object_to_task)
        point[blend] = (1 - weight[blend, None]) * point[blend] + weight[blend, None] * object_contact[blend]
        if blend.any():
            start = Rotation.from_quat(quat[blend], scalar_first=True)
            delta = (Rotation.from_quat(target[blend], scalar_first=True) * start.inv()).as_rotvec()
            quat[blend] = (Rotation.from_rotvec(delta * weight[blend, None]) * start).as_quat(scalar_first=True)
        point[inferred] = object_contact[inferred]
        quat[inferred] = target[inferred]
        point[~valid] = np.nan
        quat[~valid] = np.nan
        wrist = np.full_like(point, np.nan)
        wrist[valid] = point[valid] - Rotation.from_quat(quat[valid], scalar_first=True).apply(self.wrist_to_task)
        return dict(
            source_time_s=t,
            task_position=point,
            task_quat_wxyz=quat,
            task_valid=valid,
            planned_wrist_position=wrist,
            task_inferred_from_object=inferred,
            source_hand_supported=hv,
            object_position=obj,
            object_quat_wxyz=oq,
            object_valid=ov,
            contact_weight=weight,
            contact_certain=event_schedule(self.event, t)["contact_certain"],
            task_frame=np.array("grasp centre; not hand surface or robot wrist"),
            task_rotation_in_object_wxyz=self.relative.as_quat(scalar_first=True),
            task_position_in_object_m=self.object_to_task,
            wrist_to_task_in_palm_m=self.wrist_to_task,
        )


def retime(bundle, settings):
    """Separate playback time, retaining the source path and missing intervals."""
    t = bundle["source_time_s"]
    dt = np.diff(t)
    required = dt.copy()
    source_rates = {}
    limits = np.array(
        [settings["linear_speed_m_s"], settings["angular_speed_rad_s"], settings.get("sampling_margin", 1.02)]
    )
    if (
        len(dt) < 1
        or not np.isfinite(t).all()
        or np.any(dt <= 0)
        or not np.isfinite(limits).all()
        or np.any(limits[:2] <= 0)
        or limits[2] < 1
    ):
        raise ValueError("Positive finite task speeds, increasing times and margin at least one required")
    tracks = [
        ("task", bundle["task_position"], bundle["task_quat_wxyz"], bundle["task_valid"]),
        ("object", bundle["object_position"], bundle["object_quat_wxyz"], bundle["object_valid"]),
    ]
    if "planned_wrist_position" in bundle:
        tracks.append(("wrist", bundle["planned_wrist_position"], bundle["task_quat_wxyz"], bundle["task_valid"]))
    for name, position, quat, valid in tracks:
        use = valid[:-1] & valid[1:]
        linear = np.zeros(len(dt))
        angular = linear.copy()
        linear[use] = np.linalg.norm(np.diff(position, axis=0)[use], axis=1)
        if use.any():
            angular[use] = (
                Rotation.from_quat(quat[1:][use], scalar_first=True)
                * Rotation.from_quat(quat[:-1][use], scalar_first=True).inv()
            ).magnitude()
        required = np.maximum(required, linear / settings["linear_speed_m_s"])
        required = np.maximum(required, angular / settings["angular_speed_rad_s"])
        source_rates[name] = dict(
            linear_speed_m_s=float(np.max(linear / dt)), angular_speed_rad_s=float(np.max(angular / dt))
        )
    # A single scale retains C1 continuity of the source-time pose curve. Local
    # segment stretching would introduce velocity discontinuities at knots.
    scale = max(1.0, float(np.max(required / dt)) * settings.get("sampling_margin", 1.02))
    return dict(playback_time_s=t[0] + (t - t[0]) * scale, segment_time_scale=np.full(len(dt), scale)), source_rates


def source_files(cfg):
    """Collect event and optional visual evidence for planning."""
    from ego_sim.contact.events import source_evidence

    settings = cfg["task_trajectory"]
    videos = cfg.get("videos", [dict(id=i) for i in settings.get("episodes", [])])
    paths = source_evidence(settings["events"], videos)
    visual = (settings.get("planning") or {}).get("visual_guidance")
    if visual is not None:
        from ego_sim.motion.visual_guidance import evidence_files

        paths.update(evidence_files(cfg, visual))
    return paths


def fit(request, output):
    """Construct and export task trajectories for all requested episodes."""
    from ego_sim.io import clone_episode

    cfg = read_json(request)
    settings = cfg["task_trajectory"]
    base = Path(cfg["baseline_scene"])
    source_files(cfg)
    if not np.isfinite(settings["path_sample_hz"]) or settings["path_sample_hz"] < settings["rate_hz"]:
        raise ValueError("Path samples must be at least as dense as reference knots")
    events = {e["id"]: e for e in read_json(settings["events"])["episodes"]}
    params = read_json(base / "parameters.json")
    ids = [e["id"] for e in params["episodes"]]
    if set(ids) != set(settings["episodes"]):
        raise ValueError("Process every declared scene episode")
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    rows = []
    for identity in ids:
        src = base / identity
        dest = scene / identity
        generated = {"source-reference.npz", "task-trajectory.npz"}
        inherited = (
            p.name for p in (src / "mjlab").iterdir() if p.name not in generated and p.suffix in {".npz", ".csv"}
        )
        scene_cfg = clone_episode(src / "mjlab", dest / "mjlab", references=inherited)
        scene_cfg.update(hand_tracking=False, three_point_tracking=True)
        write_json(dest / "mjlab/scene.json", scene_cfg)
        data = read_npz(src / "mjlab/episode.npz")
        reference = build_reference(data, events[identity], settings)
        curve = TaskCurve(reference, events[identity], settings)
        source_t = reference["source_time_s"]
        t = np.unique(np.r_[np.arange(source_t[0], source_t[-1], 1 / settings["path_sample_hz"]), source_t[-1]])
        planning_report = None
        if settings.get("planning"):
            import mujoco

            from ego_sim.motion.planning import NativeClearance, plan
            from ego_sim.viewer.simulation import RigidEpisode

            demo = RigidEpisode(dest / "mjlab")
            try:
                model = demo.sim.mj_model
                native = mujoco.MjData(model)
                native.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
                native.mocap_pos[:] = demo.sim.data.mocap_pos[0].cpu().numpy()
                native.mocap_quat[:] = demo.sim.data.mocap_quat[0].cpu().numpy()
                geometry = NativeClearance(model, native, events[identity]["acting_hand"], settings)
                evidence = None
                if "visual_guidance" in settings["planning"]:
                    from ego_sim.motion.visual_guidance import load_views

                    evidence = load_views(
                        settings["planning"]["visual_guidance"], identity, src / "mjlab", data, scene_cfg
                    )
                result, planning_report = plan(
                    curve, t, reference, events[identity], settings, geometry, evidence=evidence
                )
            finally:
                demo.env.close()
            write_json(dest / "mjlab/task-planning.json", planning_report)
        else:
            result = curve.sample(t)
        timing, rates = retime(result, settings["timing"])
        result.update(timing)
        result["grasp_center_joints"] = np.asarray(settings["grasp_center_joints"])
        # These are new outputs, never inherited references. Exclusive creation
        # also rejects an unexpected existing file or symlink before writing.
        with (dest / "mjlab/source-reference.npz").open("xb") as stream:
            np.savez_compressed(stream, **reference)
        with (dest / "mjlab/task-trajectory.npz").open("xb") as stream:
            np.savez_compressed(stream, **result)
        from ego_sim.motion.reference import bind_reference

        scene_cfg["episode_id"] = identity
        scene_cfg["task_trajectory"] = dict(
            file="task-trajectory.npz",
            scope="task_space_only",
            planned_object=bool(planning_report),
            binding=bind_reference(
                dest / "mjlab", "task_trajectory", identity, reference["acting_side"], settings["grasp_center_joints"]
            ),
        )
        scene_cfg.setdefault("replay", {}).update(trajectory_only=True, notice="抓握中心与物体参考轨迹；原始人手保留。")
        write_json(dest / "mjlab/scene.json", scene_cfg)
        rows.append(
            dict(
                id=identity,
                frames=len(t),
                source_episode_sha256=sha256(src / "mjlab/episode.npz"),
                exported_episode_sha256=sha256(dest / "mjlab/episode.npz"),
                source_rates=rates,
                task_coverage=float(result["task_valid"].mean()),
                object_coverage=float(result["object_valid"].mean()),
                task_inferred_frames=int(result["task_inferred_from_object"].sum()),
                task_sha256=sha256(dest / "mjlab/task-trajectory.npz"),
            )
        )
        if planning_report:
            rows[-1]["planning"] = planning_report
        print(rows[-1], flush=True)
    write_json(scene / "parameters.json", params)
    shutil.copy2(settings["events"], scene / "interaction-events.json")
    write_json(
        output / "fit.json",
        dict(
            scene=str(scene.resolve()),
            episodes=rows,
            scope="task_space_only",
            source_observations_preserved=True,
            object_knots_unchanged=not bool(settings.get("planning")),
            robot_model_loaded=False,
            dynamics_steps=0,
        ),
    )


def resample_supported(times, values, valid, grid, max_gap_s, quaternion=False):
    """Interpolate inside consecutive valid support only, without extrapolation."""
    times = np.asarray(times, dtype=float)
    grid = np.asarray(grid, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(times) != len(values) or np.any(np.diff(times) <= 0) or max_gap_s <= 0:
        raise ValueError("Strictly increasing times and a positive support gap required")
    finite = np.isfinite(values).reshape(len(times), -1).all(1)
    ids = np.flatnonzero(np.asarray(valid, bool) & finite)
    result = np.full((len(grid), *values.shape[1:]), np.nan)
    for group in np.split(ids, np.flatnonzero((np.diff(ids) > 1) | (np.diff(times[ids]) > max_gap_s)) + 1):
        if not len(group):
            continue
        if len(group) == 1:
            exact = np.isclose(grid, times[group[0]], rtol=0, atol=1e-8)
            result[exact] = values[group[0]]
            continue
        inside = (grid >= times[group[0]]) & (grid <= times[group[-1]])
        if not inside.any():
            continue
        query = grid[inside]
        if quaternion:
            flat = values[group].reshape(len(group), -1, 4)
            if np.any(np.linalg.norm(flat, axis=-1) < 1e-8):
                raise ValueError("Invalid zero quaternion")
            out = np.stack(
                [
                    Slerp(times[group], Rotation.from_quat(flat[:, j], scalar_first=True))(query).as_quat(
                        scalar_first=True
                    )
                    for j in range(flat.shape[1])
                ],
                axis=1,
            )
            result[inside] = out.reshape(len(query), *values.shape[1:])
        else:
            flat = values[group].reshape(len(group), -1)
            result[inside] = np.stack([np.interp(query, times[group], v) for v in flat.T], axis=-1).reshape(
                len(query), *values.shape[1:]
            )
    available = np.isfinite(result).reshape(len(grid), -1).all(1)
    return result, available


def event_schedule(event, grid):
    """Convert event brackets to contact weights and phase flags."""
    grid = np.asarray(grid, float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all():
        raise ValueError("Finite event query times required")
    support = np.asarray(event.get("source_interval_s", [grid.min(), grid.max()]), float)
    if (
        support.shape != (2,)
        or not np.isfinite(support).all()
        or support[0] > support[1]
        or grid.min() < support[0] - 1e-6
        or grid.max() > support[1] + 1e-6
    ):
        raise ValueError("Event query lies outside the source time support")
    if event["acting_hand"] not in ("left", "right"):
        raise ValueError("This single-object trajectory adapter needs a source-reviewed left or right hand")
    intervals = {k: v["time_interval_s"] for k, v in event["events"].items()}
    ongoing = event.get("contact_at_clip_end", False) and intervals.get("release") is None
    required = ("first_contact",) if ongoing else ("first_contact", "release")
    if any(intervals.get(k) is None for k in required):
        raise ValueError(
            "Contact requires observed events for touch and release, or explicit contact continuing at clip end"
        )
    for lo, hi in [span for span in intervals.values() if span is not None]:
        if not np.isfinite([lo, hi]).all() or lo > hi or lo < support[0] - 1e-6 or hi > support[1] + 1e-6:
            raise ValueError("Event bracket lies outside the source time support")

    def ramp(span):
        lo, hi = span
        if hi == lo:
            return (grid >= lo).astype(float)
        x = np.clip((grid - lo) / (hi - lo), 0, 1)
        return x**3 * (10 - 15 * x + 6 * x * x)

    end = event["source_interval_s"][1] if ongoing else intervals["release"][0]
    weight = ramp(intervals["first_contact"]) * (1 if ongoing else 1 - ramp(intervals["release"]))
    certain = (grid >= intervals["first_contact"][1]) & (grid <= end)
    if ongoing:
        weight = weight * (grid <= end)
    airborne = np.zeros(len(grid), bool)
    if intervals.get("lift_off") is not None and intervals.get("set_down") is not None:
        airborne = (grid >= intervals["lift_off"][1]) & (grid <= intervals["set_down"][0])
    return dict(
        acting_side=0 if event["acting_hand"] == "left" else 1,
        contact_weight=weight,
        contact_certain=certain,
        airborne_certain=airborne,
        intervals=intervals,
    )


def build_reference(data, event, settings):
    """Resample source observations while preserving gaps and provenance."""
    times = np.asarray(data["t"], float)
    rate = float(settings["rate_hz"])
    if rate <= 0:
        raise ValueError("Positive trajectory sample rate required")
    # Include the source endpoint without extrapolating it to the next tick.
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / rate)
    if times[-1] - grid[-1] > 1e-8:
        grid = np.r_[grid, times[-1]]
    gap = float(settings["max_gap_s"])
    n = len(times)
    head, head_valid = resample_supported(times, data["head"][:, :3, 3], np.ones(n, bool), grid, gap)
    camera, camera_valid = resample_supported(times, data["camera"][:, :3, 3], np.ones(n, bool), grid, gap)
    forward = data["camera"][:, :2, 2]
    level = np.linalg.norm(forward, axis=1) > 0.2
    yaw = np.full(n, np.nan)
    yaw[level] = np.unwrap(np.arctan2(forward[level, 1], forward[level, 0]))
    heading, heading_valid = resample_supported(times, yaw, level, grid, gap)
    wrists = []
    wrist_valid = []
    palms = []
    palm_valid = []
    joints = []
    fingers = []
    for side in (0, 1):
        seen = data["hand_valid"][:, side]
        j, ok = resample_supported(times, data["hands"][:, side], seen, grid, gap)
        q, qok = resample_supported(times, data["palm_quat_wxyz"][:, side], seen, grid, gap, quaternion=True)
        f, _ = resample_supported(times, data["finger_local_quat_wxyz"][:, side], seen, grid, gap, quaternion=True)
        joints.append(j)
        wrists.append(j[:, 0])
        wrist_valid.append(ok)
        palms.append(q)
        palm_valid.append(qok)
        fingers.append(f)
    object_valid = np.isfinite(data["object"]).all((1, 2))
    xyz, ok = resample_supported(times, data["object"][:, :3, 3], object_valid, grid, gap)
    quat = np.full((n, 4), np.nan)
    quat[object_valid] = Rotation.from_matrix(data["object"][object_valid, :3, :3]).as_quat(scalar_first=True)
    object_quat, qok = resample_supported(times, quat, object_valid, grid, gap, quaternion=True)
    schedule = event_schedule(event, grid)
    return dict(
        t=grid - times[0],
        source_time_s=grid,
        head_pos=head,
        head_valid=head_valid,
        camera_pos=camera,
        camera_valid=camera_valid,
        head_yaw=heading,
        heading_valid=heading_valid,
        human_wrist_pos=np.stack(wrists, 1),
        wrist_valid=np.stack(wrist_valid, 1),
        human_joints=np.stack(joints, 1),
        palm_quat_wxyz=np.stack(palms, 1),
        palm_valid=np.stack(palm_valid, 1),
        finger_local_quat_wxyz=np.stack(fingers, 1),
        object_pos=xyz,
        object_quat_wxyz=object_quat,
        object_valid=ok & qok,
        contact_weight=schedule["contact_weight"],
        contact_certain=schedule["contact_certain"],
        airborne_certain=schedule["airborne_certain"],
        acting_side=np.array(schedule["acting_side"]),
        source_t=times,
        source_object_valid=object_valid,
        source_object_observed=data.get("object_observed", data["object_state"] == "silhouette_fit"),
        observation_flag_origin=np.array(
            "exported" if "object_observed" in data else "legacy silhouette_fit status only"
        ),
        source_object_state=data["object_state"],
        source_hand_valid=data["hand_valid"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit"])
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.request, args.output)
