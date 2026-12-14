"""Resolve source, task and contact references identically for playback and retargeting."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.motion.playback import SurfaceContactPlayback, TaskPlayback, fixed_target, linear_at, target_actor

ROLES = {"task_trajectory": "task-trajectory.npz", "surface_contact": "hand-object-trajectory.npz"}
CONVENTION = dict(schema="ego_sim.reference.v1", coordinate_frame="scene_world", units="m", time_axis="source_seconds")


def motion_digest(data):
    """Hash the motion fields that define the source reference."""
    digest = hashlib.sha256()
    for key in sorted(set(data) - {"top_rgb", "static_box_textures"}):
        value = np.ascontiguousarray(data[key])
        digest.update(str((key, value.dtype.str, value.shape)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def bind_reference(folder, role, identity, side, joints):
    """Bind the derived trajectory to its source episode and acting hand."""
    dependencies = ["source-reference.npz"]
    if role == "surface_contact":
        dependencies += ["full-hand.npz", "task-trajectory.npz"]
    result = dict(
        CONVENTION,
        role=role,
        episode_id=identity,
        acting_side=int(side),
        grasp_center_joints=list(joints),
        trajectory_sha256=sha256(folder / ROLES[role]),
        episode_motion_sha256=motion_digest(read_npz(folder / "episode.npz")),
        sources_sha256={name: sha256(folder / name) for name in dependencies if (folder / name).is_file()},
    )
    target = str(read_npz(folder / ROLES[role]).get("target_instance", "object"))
    if target != "object":
        result["target_instance"] = target
    return result


def inherit_extended_motion(source, target, model, identity):
    """Preserve derived references while extending background motion."""
    before = read_npz(source / "episode.npz")
    after = read_npz(target / "episode.npz")
    added = set(after) - set(before) - {"top_rgb", "static_box_textures"}
    if not added:
        return
    if (
        not set(before) <= set(after)
        or motion_digest(before) != motion_digest({k: after[k] for k in before})
        or any(not k.startswith(("object_pose_", "object_angle_")) for k in added)
    ):
        raise ValueError("Scene motion extension must preserve every existing motion array")
    verified = ReferenceState(source)
    for role, binding in verified.bindings.items():
        if sha256(target / ROLES[role]) != binding["trajectory_sha256"]:
            raise ValueError("Inherited reference changed")
        model[role].update(
            accepted=False,
            binding=bind_reference(target, role, identity, binding["acting_side"], binding["grasp_center_joints"]),
        )
    model.setdefault("provenance", {})["reference_inheritance"] = dict(
        source_scene_sha256=sha256(source / "scene.json"),
        added_motion_arrays=sorted(added),
        existing_motion_preserved=True,
        contact_geometry_revalidated=False,
    )


def checked_times(values, name):
    """Validate the source timeline."""
    t = np.asarray(values, float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: finite increasing source timestamps required")
    return t


def palm_frames(joints):
    """Derive palm orientations from joint positions."""
    j = np.asarray(joints)
    x = j[..., 5, :] - j[..., 17, :]
    y = j[..., 9, :] - j[..., 0, :]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    y = y - np.sum(y * x, axis=-1, keepdims=True) * x
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)
    r = np.stack([x, y, np.cross(x, y)], axis=-1)
    safe = np.nan_to_num(r)
    good = (
        np.isfinite(r).all((-2, -1))
        & (np.max(abs(safe @ safe.swapaxes(-1, -2) - np.eye(3)), axis=(-1, -2)) < 1e-3)
        & (abs(np.linalg.det(safe) - 1) < 1e-3)
    )
    r[~good] = np.nan
    return r


class ReferenceState:
    """Select and sample the most specific available episode reference."""

    def __init__(self, folder, episode=None):
        self.folder = Path(folder)
        self.episode = read_npz(self.folder / "episode.npz") if episode is None else episode
        self.times = checked_times(self.episode["t"], "episode")
        self.model = read_json(self.folder / "scene.json") if (self.folder / "scene.json").exists() else {}
        self.task = self.surface = None
        self.target_instance = "object"
        self.paths = {}
        self.bindings = {}
        for role, default in ROLES.items():
            descriptor = self.model.get(role) or {}
            path = self.folder / descriptor.get("file", default)
            if descriptor and not path.is_file():
                raise ValueError(f"Declared {role} reference is missing: {path}")
            if not path.is_file():
                continue
            data = read_npz(path)
            target = str(data.get("target_instance", "object"))
            if target != "object":
                if role != "surface_contact":
                    raise ValueError("Moving contact targets require a source contact reference")
                expected = fixed_target(self.episode, target_actor(self.model, target))
                if any(k not in data or not np.array_equal(v, data[k]) for k, v in expected.items()):
                    raise ValueError("Contact target differs from the scene instance or its motion")
                self.target_instance = target
            t = checked_times(data["t" if role == "surface_contact" else "source_time_s"], role)
            if t[0] < self.times[0] - 1e-6 or t[-1] > self.times[-1] + 1e-6:
                raise ValueError(f"{role}: reference lies outside the episode source timeline")
            if "playback_time_s" in data:
                playback = checked_times(data["playback_time_s"], role + " playback")
                if playback.shape != t.shape:
                    raise ValueError("Playback and source time arrays must have equal length")
            binding = descriptor.get("binding")
            if target != "object" and (not binding or binding.get("target_instance") != target):
                raise ValueError("Moving contact target requires an explicit reference binding")
            if binding:
                if any(binding.get(k) != v for k, v in CONVENTION.items()) or binding.get("role") != role:
                    raise ValueError("Reference coordinate, unit, time or role convention differs")
                if binding["trajectory_sha256"] != sha256(path):
                    raise ValueError("Bound reference trajectory changed")
                if binding["episode_motion_sha256"] != motion_digest(read_npz(self.folder / "episode.npz")):
                    raise ValueError("Reference belongs to different episode motion or cameras")
                for name, digest in binding["sources_sha256"].items():
                    if sha256(self.folder / name) != digest:
                        raise ValueError("Reference upstream changed: " + name)
                if self.model.get("episode_id", binding["episode_id"]) != binding["episode_id"]:
                    raise ValueError("Reference episode identity differs")
                if not np.array_equal(binding["grasp_center_joints"], data.get("grasp_center_joints", [4, 8])):
                    raise ValueError("Reference grasp-centre definition differs")
                if "side" in data and np.asarray(data["side"]).item() != binding["acting_side"]:
                    raise ValueError("Contact reference acting side differs from its binding")
                self.bindings[role] = binding
            self.paths[role] = path
            if role == "task_trajectory":
                self.task = TaskPlayback(data)
            else:
                side = np.asarray(data["side"])
                if side.shape != () or side.item() not in (0, 1):
                    raise ValueError("Contact reference needs a left/right acting side")
                self.side = int(side)
                self.surface = SurfaceContactPlayback(data)
        self.kind = "surface_contact" if self.surface else "task" if self.task else "source"
        if self.task and self.target_instance != "object":
            raise ValueError("Task and contact target instances differ")
        source_path = self.folder / "source-reference.npz"
        self.source = read_npz(source_path) if source_path.is_file() else None
        if self.source is not None and "acting_side" in self.source:
            side = np.asarray(self.source["acting_side"])
            if side.shape != () or side.item() not in (0, 1) or (self.surface and side.item() != self.side):
                raise ValueError("Source and contact reference acting sides differ")
            if any(b["acting_side"] != side.item() for b in self.bindings.values()):
                raise ValueError("Bound reference acting side differs")
        ids = (
            self.surface.bundle.get("grasp_center_joints", [4, 8])
            if self.surface
            else (self.task.bundle.get("grasp_center_joints", [4, 8]) if self.task else [4, 8])
        )
        self.grasp_joints = np.asarray(ids)
        if (
            self.grasp_joints.ndim != 1
            or len(self.grasp_joints) < 2
            or self.grasp_joints.dtype.kind not in "iu"
            or len(set(self.grasp_joints)) != len(self.grasp_joints)
            or np.any((self.grasp_joints < 0) | (self.grasp_joints >= 21))
        ):
            raise ValueError("Distinct grasp-centre joint indices in [0, 21) required")

    def describe(self):
        return dict(
            kind=self.kind,
            priority=["surface_contact", "task", "source"],
            time_axis="source_seconds",
            target_instance=self.target_instance,
            source_reference="source-reference.npz" if self.source is not None else "episode.npz",
            surface_interval_s=self.surface.times[[0, -1]].tolist() if self.surface else None,
            grasp_center_joints=self.grasp_joints.tolist(),
            files_sha256={str(p.relative_to(self.folder)): sha256(p) for p in self.paths.values()},
            bound_roles=sorted(self.bindings),
            legacy_unbound_roles=sorted(set(self.paths) - set(self.bindings)),
        )

    def covered(self, times):
        q = np.asarray(times)
        return (q >= self.surface.times[0]) & (q <= self.surface.times[-1]) if self.surface else np.zeros(q.shape, bool)

    def sample(self, stamp):
        d = self.episode
        i = int(np.argmin(abs(d["t"] - stamp)))
        visual = dict(d, hands=d["hands"][i : i + 1].copy())
        if "hand_vertices" in d:
            visual["hand_vertices"] = d["hand_vertices"][i : i + 1].copy()
        for name in ("left", "right"):
            key = f"visual_{name}_vertices"
            if key in d:
                visual[key] = linear_at(d["t"], d[key], np.array([stamp]))
        pose = d["object"][i].copy()
        if self.task:
            p = self.task.sample([stamp])
            pose = np.full((4, 4), np.nan)
            if p["object_valid"][0]:
                pose = np.eye(4)
                pose[:3, 3] = p["object_position"][0]
                pose[:3, :3] = Rotation.from_quat(p["object_quat_wxyz"][0], scalar_first=True).as_matrix()
        if self.covered([stamp])[0]:
            p = self.surface.sample([stamp])
            if self.target_instance == "object":
                pose = np.eye(4)
                pose[:3, 3], pose[:3, :3] = p["object_position"][0], p["object_rotation"][0]
            visual["hands"][0, self.side] = p["joints"][0]
            if "hand_vertices" in visual:
                visual["hand_vertices"][0, self.side] = p["vertices"][0]
        return i, pose, visual

    def task_sample(self, times):
        q = np.asarray(times, float)
        if not self.task:
            if not self.covered(q).all():
                raise ValueError("No task reference outside the repaired contact interval")
            playback = self.surface.bundle.get("playback_time_s", self.surface.times)
            result = dict(
                source_time_s=q,
                playback_time_s=np.interp(q, self.surface.times, playback),
                contact_certain=np.zeros(len(q), bool),
            )
            for name in ["task", "object"]:
                result.update(
                    {
                        name + "_position": np.full((len(q), 3), np.nan),
                        name + "_quat_wxyz": np.full((len(q), 4), np.nan),
                        name + "_valid": np.zeros(len(q), bool),
                    }
                )
        else:
            result = self.task.sample(q)
        bundle = self.task.bundle if self.task else {}
        for key in [
            "contact_weight",
            "source_hand_supported",
            "source_object_supported",
            "task_inferred_from_object",
            "task_idle_inferred",
        ]:
            if key in bundle:
                values = linear_at(self.task.times, np.asarray(bundle[key], float), q)
                result[key] = (
                    (values >= 1 - 1e-10 if key.startswith("source_") else values > 0)
                    if bundle[key].dtype.kind == "b"
                    else values
                )
        covered = self.covered(q)
        result["reference_kind"] = np.where(covered, "surface_contact", "task")
        if self.target_instance != "object":
            result["target_instance"] = np.array(self.target_instance)
        if covered.any():
            contact = self.surface.sample(q[covered])
            palm = palm_frames(contact["joints"])
            valid = np.isfinite(palm).all((1, 2)) & np.isfinite(contact["joints"]).all((1, 2))
            quat = np.full((covered.sum(), 4), np.nan)
            quat[valid] = Rotation.from_matrix(palm[valid]).as_quat(scalar_first=True)
            result["task_position"][covered] = contact["joints"][:, self.grasp_joints].mean(1)
            result["task_quat_wxyz"][covered] = quat
            result["task_valid"][covered] = valid
            result["object_position"][covered] = contact["object_position"]
            result["object_quat_wxyz"][covered] = Rotation.from_matrix(contact["object_rotation"]).as_quat(
                scalar_first=True
            )
            result["object_valid"][covered] = True
            result["contact_certain"][covered] = contact["contact"]
            result.setdefault("planned_wrist_position", np.full((len(q), 3), np.nan))[covered] = contact["wrist"]
            support = self.surface.bundle.get("source_hand_supported")
            if support is not None:
                result.setdefault("source_hand_supported", np.zeros(len(q), bool))[covered] = (
                    linear_at(self.surface.times, support.astype(float), q[covered]) >= 1 - 1e-10
                )
        return result

    def robot_inputs(self):
        if not self.task and not self.surface:
            raise ValueError("A task or repaired contact reference is required for retargeting")
        source = self.source
        if source is None:
            if self.task:
                raise ValueError("The task source-reference.npz is missing")
            data = self.episode
            joints = data["hands"]
            palm = palm_frames(joints)
            valid = np.isfinite(palm).all((-2, -1))
            valid &= data.get("hand_valid", np.isfinite(joints).all((-2, -1)))
            quat = np.full((*valid.shape, 4), np.nan)
            if valid.any():
                quat[valid] = Rotation.from_matrix(palm[valid]).as_quat(scalar_first=True)
            source = dict(
                source_time_s=self.times,
                acting_side=np.array(self.side),
                human_wrist_pos=joints[:, :, 0],
                wrist_valid=valid,
                palm_quat_wxyz=quat,
                palm_valid=valid,
            )
            if "head" in data and "camera" in data:
                head = data["head"][:, :3, 3]
                forward = data["camera"][:, :2, 2]
                level = np.isfinite(forward).all(1) & (np.linalg.norm(forward, axis=1) > 0.2)
                yaw = np.full(len(self.times), np.nan)
                yaw[level] = np.unwrap(np.arctan2(forward[level, 1], forward[level, 0]))
                source.update(head_pos=head, head_valid=np.isfinite(head).all(1), head_yaw=yaw, heading_valid=level)
        side = np.asarray(source["acting_side"])
        if side.shape != () or side.item() not in (0, 1) or (self.surface and side.item() != self.side):
            raise ValueError("Source and contact reference acting sides differ")
        for role, binding in self.bindings.items():
            if binding["acting_side"] != side.item():
                raise ValueError(f"{role}: bound acting side differs")
        checked_times(source["source_time_s"], "source reference")
        times = np.unique(np.r_[self.task.times if self.task else [], self.surface.times if self.surface else []])
        return source, self.task_sample(times)
