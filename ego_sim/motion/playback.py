"""Prepare a common-world replay without extending unobserved object motion."""

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ego_sim.motion.task import PoseCurve


def rotations_at(t, rotations, query):
    """Interpolate finite rotation priors; clamp at support endpoints (not observations)."""
    good = np.isfinite(rotations).all(tuple(range(1, rotations.ndim)))
    if not good.any():
        raise ValueError("No finite rotation prior")
    if good.sum() == 1:
        return np.broadcast_to(rotations[good][0], (len(query), *rotations.shape[1:])).copy()
    r = rotations[good].reshape(good.sum(), -1, 3, 3)
    clipped = np.clip(query, t[good][0], t[good][-1])
    return np.stack(
        [Slerp(t[good], Rotation.from_matrix(r[:, j]))(clipped).as_matrix() for j in range(r.shape[1])], 1
    ).reshape(len(query), *rotations.shape[1:])


def linear_at(t, values, query):
    """Interpolate dense priors with NumPy endpoint clamping; preserve missing values."""
    flat = values.reshape(len(t), -1)
    return np.stack([np.interp(query, t, flat[:, j]) for j in range(flat.shape[1])], -1).reshape(
        len(query), *values.shape[1:]
    )


def hand_surface(episode, side):
    """Select the hand surface for one side."""
    name = ("left", "right")[side]
    key = f"visual_{name}_vertices"
    if key in episode:
        if "hand_vertices" in episode and np.isfinite(episode["hand_vertices"][:, side]).any():
            raise ValueError("A visual-only hand must not replace the canonical hand surface")
        return episode[key], episode[f"visual_{name}_faces"]
    if "hand_vertices" in episode:
        return episode["hand_vertices"][:, side], episode["hand_faces"][side]
    return None


def moving_poses(episode, key):
    """Load the transforms for a moving scene instance."""
    if not isinstance(key, str) or not key.startswith("object_pose_") or key not in episode:
        raise ValueError("Moving assets require an object_pose_* trajectory in the episode")
    poses = np.asarray(episode[key])
    n = len(episode["t"])
    if (
        poses.shape != (n, 4, 4)
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1])
        or not np.allclose(poses[:, :3, :3].swapaxes(-1, -2) @ poses[:, :3, :3], np.eye(3), atol=1e-5)
        or np.any(np.linalg.det(poses[:, :3, :3]) < 0)
    ):
        raise ValueError("Moving asset poses must be rigid and cover every source frame")
    return poses


def poses_at(t, poses, query):
    """Sample rigid transforms at playback times."""
    query = np.atleast_1d(query)
    if np.any(query < t[0] - 1e-6) or np.any(query > t[-1] + 1e-6):
        raise ValueError("Object motion must cover the query times")
    out = np.tile(np.eye(4), (len(query), 1, 1))
    out[:, :3, :3] = rotations_at(t, poses[:, :3, :3], query)
    out[:, :3, 3] = linear_at(t, poses[:, :3, 3], query)
    return out


def hinge_poses(hinge, angles):
    """Build transforms for an articulated hinge."""
    angles = np.atleast_1d(angles)
    pivot = np.asarray(hinge["pivot"])
    axis = np.asarray(hinge["axis"])
    out = np.tile(np.eye(4), (len(angles), 1, 1))
    out[:, :3, :3] = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
    out[:, :3, 3] = pivot - np.einsum("nij,j->ni", out[:, :3, :3], pivot)
    return np.asarray(hinge["rest_pose"]) @ out


def actor_poses(episode, actor, query):
    """Evaluate a moving actor on a common timeline."""
    if "hinge" not in actor:
        return poses_at(episode["t"], moving_poses(episode, actor["trajectory"]), query)
    query = np.atleast_1d(query)
    t = episode["t"]
    if np.any(query < t[0] - 1e-6) or np.any(query > t[-1] + 1e-6):
        raise ValueError("Hinge motion must cover query times")
    h = actor["hinge"]
    angles = np.asarray(episode[h["angle_key"]])
    if angles.shape != t.shape or not np.isfinite(angles).all():
        raise ValueError("Hinge angles must cover the episode")
    if np.any(angles < h["range_rad"][0]) or np.any(angles > h["range_rad"][1]):
        raise ValueError("Hinge angles exceed joint limits")
    if not np.allclose(hinge_poses(h, angles), moving_poses(episode, actor["trajectory"]), atol=1e-8, rtol=0):
        raise ValueError("Hinge angles and exported rigid poses disagree")
    return hinge_poses(h, np.interp(query, t, angles))


def target_actor(model, name):
    """Resolve the named target instance."""
    if name == "object":
        return model.get("object", {"shape": "none"})
    actors = [a for a in model.get("physical_scene", {}).get("moving_objects", []) if a["name"] == name]
    if len(actors) != 1:
        raise ValueError("Contact target must identify one moving instance: " + str(name))
    return actors[0]


def fixed_target(episode, actor):
    """Determine whether the target remains fixed."""
    descriptor = {k: actor[k] for k in ["name", "trajectory", "hinge"] if k in actor}
    result = dict(
        target_instance=np.array(actor["name"]),
        target_actor=np.array(json.dumps(descriptor, sort_keys=True)),
        target_motion_t=episode["t"],
        target_motion_poses=moving_poses(episode, actor["trajectory"]),
    )
    if "hinge" in actor:
        result["target_motion_angles"] = episode[actor["hinge"]["angle_key"]]
    return result


def fixed_target_poses(bundle, query):
    """Sample the fixed reference poses."""
    if str(bundle.get("target_instance", "object")) == "object":
        return None
    actor = json.loads(str(bundle["target_actor"]))
    if actor["name"] != str(bundle["target_instance"]):
        raise ValueError("Contact target identity differs from its motion")
    episode = dict(t=bundle["target_motion_t"], **{actor["trajectory"]: bundle["target_motion_poses"]})
    if "hinge" in actor:
        episode[actor["hinge"]["angle_key"]] = bundle["target_motion_angles"]
    return actor_poses(episode, actor, query)


def reference_paths(episode, cfg):
    """Collect the files needed to replay a reference."""
    paths = {"head": episode["head"][:, :3, 3], "left": episode["hands"][:, 0, 0], "right": episode["hands"][:, 1, 0]}
    if cfg.get("object", {}).get("shape", "none") != "none" and cfg.get("object_motion") != "scene_initialization":
        points = episode["object"][:, :3, 3]
        if np.isfinite(points).all(-1).any():
            paths["object"] = points
    return paths


def camera_at_times(times, cameras, query):
    """Sample calibrated camera poses at capture times."""
    if np.any(np.diff(times) <= 0) or query[0] < times[0] - 1e-6 or query[-1] > times[-1] + 1e-6:
        raise ValueError("Camera keyframes must cover the requested replay")
    query = np.clip(query, times[0], times[-1])
    result = np.tile(np.eye(4), (len(query), 1, 1))
    result[:, :3, :3] = Slerp(times, Rotation.from_matrix(cameras[:, :3, :3]))(query).as_matrix()
    for axis in range(3):
        result[:, axis, 3] = np.interp(query, times, cameras[:, axis, 3])
    return result


def extend_tracks(episode, hand, geometry, hand_scale=1.0):
    """Use saved world cameras for the full hand clip; missing box poses stay NaN."""
    times = hand["t"]
    camera = camera_at_times(geometry["t"], geometry["camera_poses"], times)

    def to_world(points):
        return np.einsum("tij,thkj->thki", camera[:, :3, :3], points * hand_scale) + camera[:, None, None, :3, 3]

    valid = hand["valid"].astype(bool)
    hands, vertices = to_world(hand["hands_camera"]), to_world(hand["vertices_camera"])
    hands[~valid], vertices[~valid] = np.nan, np.nan
    objects = np.full((len(times), 4, 4), np.nan)
    # Match timestamps, never copy an observed prop beyond its tracked interval.
    for t, pose in zip(episode["t"], episode["object"], strict=False):
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > 1e-4:
            raise ValueError("Object and hand timestamps do not match")
        objects[i] = pose
    return {
        "t": times,
        "camera": camera,
        "head": camera.copy(),
        "hands": hands,
        "hand_vertices": vertices,
        "hand_valid": valid,
        "hand_faces": hand["faces"],
        "object": objects,
    }


def load_tracks(run, episode):
    """Load the available reference motion tracks."""
    keys = ("t", "camera", "head", "hands", "hand_vertices", "hand_valid", "hand_faces", "object")
    tracks = {key: episode[key] for key in keys if key in episode}
    hand_path, geometry_path = run.parent / "vidihand/hands.npz", run / "gaussian-input.npz"
    cfg = json.loads((run / "scene.json").read_text())
    provenance = cfg.get("provenance", {})
    if hand_path.exists() and geometry_path.exists():
        with np.load(hand_path) as hand, np.load(geometry_path) as geometry:
            if len(hand["t"]) > len(episode["t"]):
                tracks = extend_tracks(episode, hand, geometry, provenance.get("hand_scale_factor", 1.0))
    report = {
        "frames": len(tracks["t"]),
        "duration_s": float(tracks["t"][-1]),
        "object_interval_end_s": float(episode["t"][-1]),
        "object_pose_frames": int(np.isfinite(tracks["object"]).all((1, 2)).sum()),
        "head": provenance.get("head", "saved episode head"),
        "reference_trajectories_used": provenance.get("reference_trajectories_used", True),
        "coordinate_frame": "same mjlab world as the scene",
        "hand_trails": "left and right wrist (OpenPose joint 0); all 21 joints shown at current frame",
    }
    if provenance.get("hands") == "raw MANO translation proxy":
        report["hand_trails"] = "raw MANO translation proxies; no decoded wrist or finger joints"
    if cfg.get("full_hand_tracking"):
        report["hand_trails"] = (
            "video-estimated 21 joints and MANO orientation; saved wrist positions retained; gaps labelled"
        )
    elif cfg.get("three_point_tracking"):
        report["hand_trails"] = (
            "decoded wrist joints with explicit interpolation/smoothing status; no finger reconstruction"
        )
    if cfg.get("object", {}).get("shape") == "none" or cfg.get("object_motion") == "scene_initialization":
        report["object_pose_frames"] = 0
    if cfg.get("object_motion") == "scene_initialization":
        report["object_initialization"] = cfg["object_initialization"]
    return tracks, report


class TaskPlayback:
    """Sample planned task and object poses."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.times = np.asarray(bundle["source_time_s"], float)
        gap = float(np.max(np.diff(self.times))) * 1.01
        self.curves = {
            name: PoseCurve(
                self.times, bundle[name + "_position"], bundle[name + "_quat_wxyz"], bundle[name + "_valid"], gap
            )
            for name in ["task", "object"]
        }

    def sample(self, times):
        query = np.asarray(times, float)
        result = {}
        for name, curve in self.curves.items():
            p, q, valid = curve.sample(query)
            result.update({name + "_position": p, name + "_quat_wxyz": q, name + "_valid": valid})
        right = np.clip(np.searchsorted(self.times, query), 0, len(self.times) - 1)
        left = np.maximum(right - 1, 0)
        exact = np.isclose(self.times[right], query, atol=1e-10, rtol=0.0)
        left[exact] = right[exact]
        result["contact_certain"] = self.bundle["contact_certain"][left] & self.bundle["contact_certain"][right]
        result.update(
            source_time_s=query,
            playback_time_s=np.interp(query, self.times, self.bundle["playback_time_s"]),
            task_rotation_in_object_wxyz=self.bundle["task_rotation_in_object_wxyz"],
            task_position_in_object_m=self.bundle.get("task_position_in_object_m", np.zeros(3)),
        )
        contact = result["contact_certain"] & result["task_valid"] & result["object_valid"]
        if contact.any():
            rotation = Rotation.from_quat(result["object_quat_wxyz"][contact], scalar_first=True)
            result["task_position"][contact] = result["object_position"][contact] + rotation.apply(
                result["task_position_in_object_m"]
            )
            result["task_quat_wxyz"][contact] = (
                rotation * Rotation.from_quat(result["task_rotation_in_object_wxyz"], scalar_first=True)
            ).as_quat(scalar_first=True)
        if "wrist_to_task_in_palm_m" in self.bundle:
            valid = result["task_valid"]
            wrist = np.full_like(result["task_position"], np.nan)
            wrist[valid] = result["task_position"][valid] - Rotation.from_quat(
                result["task_quat_wxyz"][valid], scalar_first=True
            ).apply(self.bundle["wrist_to_task_in_palm_m"])
            result["planned_wrist_position"] = wrist
        return result


def rotation_midpoints(rotations):
    """Shortest-arc midpoints with differentiable quaternion charts; the arc at exactly pi is ambiguous."""
    import torch

    relative = rotations[:-1].transpose(-1, -2) @ rotations[1:]
    a, b, c = relative.unbind(-2)
    d = torch.stack(
        [
            1 + a[..., 0] + b[..., 1] + c[..., 2],
            1 + a[..., 0] - b[..., 1] - c[..., 2],
            1 - a[..., 0] + b[..., 1] - c[..., 2],
            1 - a[..., 0] - b[..., 1] + c[..., 2],
        ],
        -1,
    )
    candidates = torch.stack(
        [
            torch.stack([d[..., 0], c[..., 1] - b[..., 2], a[..., 2] - c[..., 0], b[..., 0] - a[..., 1]], -1),
            torch.stack([c[..., 1] - b[..., 2], d[..., 1], a[..., 1] + b[..., 0], a[..., 2] + c[..., 0]], -1),
            torch.stack([a[..., 2] - c[..., 0], a[..., 1] + b[..., 0], d[..., 2], b[..., 2] + c[..., 1]], -1),
            torch.stack([b[..., 0] - a[..., 1], a[..., 2] + c[..., 0], b[..., 2] + c[..., 1], d[..., 3]], -1),
        ],
        -2,
    )
    candidates = candidates / (2 * d.clamp_min(torch.finfo(d.dtype).eps).sqrt()[..., None])
    index = d.argmax(-1)
    q = candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    q = torch.nn.functional.normalize(q, dim=-1)
    q = torch.where(q[..., :1] < 0, -q, q)
    half = torch.nn.functional.normalize(q + q.new_tensor([1.0, 0.0, 0.0, 0.0]), dim=-1)
    w, x, y, z = half.unbind(-1)
    zero = torch.zeros_like(w)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*w.shape, 3, 3)
    eye = torch.eye(3, dtype=rotations.dtype, device=rotations.device)
    return rotations[:-1] @ (eye + 2 * w[..., None, None] * skew + 2 * (skew @ skew))


def collision_samples(vertices, object_position, object_rotation):
    """Knots followed by their playback midpoints, without adding fitted DOFs."""
    import torch

    v = torch.cat([vertices, (vertices[:-1] + vertices[1:]) / 2])
    p = torch.cat([object_position, (object_position[:-1] + object_position[1:]) / 2])
    r = torch.cat([object_rotation, rotation_midpoints(object_rotation)])
    return v, p, r


class SurfaceContactPlayback:
    """Sample a fitted surface contact reference."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.times = np.asarray(bundle["t"])
        if len(self.times) < 2 or np.any(np.diff(self.times) <= 0):
            raise ValueError("Increasing surface trajectory timestamps required")
        self.rotation = Slerp(self.times, Rotation.from_matrix(bundle["object_rotation"]))
        poses = fixed_target_poses(bundle, self.times)
        if poses is not None and (
            not np.allclose(poses[:, :3, 3], bundle["object_position"], atol=1e-6, rtol=0)
            or not np.allclose(poses[:, :3, :3], bundle["object_rotation"], atol=1e-6, rtol=0)
        ):
            raise ValueError("Fixed contact target motion changed during hand repair")

    def sample(self, times):
        q = np.asarray(times, float)
        if (q < self.times[0] - 1e-7).any() or (q > self.times[-1] + 1e-7).any():
            raise ValueError("No surface trajectory extrapolation")
        q = np.clip(q, self.times[0], self.times[-1])
        right = np.clip(np.searchsorted(self.times, q), 1, len(self.times) - 1)
        left = right - 1
        a = (q - self.times[left]) / (self.times[right] - self.times[left])
        out = {}
        for key in ["joints", "vertices", "wrist", "object_position"]:
            data = self.bundle[key]
            w = a.reshape((len(q),) + (1,) * (data.ndim - 1))
            out[key] = data[left] * (1 - w) + data[right] * w
        contact = self.bundle["contact"][left] & self.bundle["contact"][right]
        exact = np.isclose(q, self.times[right], atol=1e-10, rtol=0.0)
        contact[exact] = self.bundle["contact"][right[exact]]
        out.update(t=q, object_rotation=self.rotation(q).as_matrix(), contact=contact)
        poses = fixed_target_poses(self.bundle, q)
        if poses is not None:
            out.update(object_position=poses[:, :3, 3], object_rotation=poses[:, :3, :3])
        return out


def comparison_states(bundle, times):
    """Return the actual optimizer initialization and result at identical times."""
    result = SurfaceContactPlayback(bundle).sample(times)
    original = dict(bundle)
    for key in ["joints", "vertices"]:
        original[key] = bundle["original_" + key]
    original["wrist"] = original["joints"][:, 0]
    original["object_position"] = bundle["object_original_position"]
    original["object_rotation"] = bundle.get("object_original_rotation", bundle["object_rotation"])
    return SurfaceContactPlayback(original).sample(times), result
