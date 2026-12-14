"""Resample MANO rotations on SO(3) and decode fingers with fixed shape and saved wrist positions."""

import argparse
import csv
from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.playback import camera_at_times
from ego_sim.motion.reference import palm_frames
from ego_sim.motion.rigid import unchanged_arrays
from ego_sim.perception.hand_decoder import MIRROR, OPENPOSE, TIPS, conjugate_left

SIDES = ["left", "right"]


JOINT_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "little_mcp",
    "little_pip",
    "little_dip",
    "little_tip",
]


MANO_NAMES = [
    f"{finger}_{joint}" for finger in ["index", "middle", "little", "ring"] for joint in ["mcp", "pip", "dip"]
] + ["thumb_cmc", "thumb_mcp", "thumb_ip"]


def source_files(cfg):
    """Collect inputs needed for hand reconstruction."""
    paths = {Path(cfg["hand_motion"]["mano"])}
    for video in cfg["videos"]:
        geo, decoded = Path(video["hand_geometry"]), Path(video["hand_decoded"])
        info, hand = read_json(geo / "inference.json"), read_json(decoded / "hands.json")
        if info["status"] != "complete" or hand["status"] != "complete":
            raise ValueError("Complete video inference and MANO decode are required")
        if info["source_sha256"] != sha256(video["path"]):
            raise ValueError("Hand cache belongs to a different video")
        if hand["source_sha256"] != sha256(geo / "inference.json") or hand["hands_sha256"] != sha256(
            decoded / "hands.npz"
        ):
            raise ValueError("Decoded hand cache identity changed")
        if hand["mano_sha256"] != sha256(cfg["hand_motion"]["mano"]):
            raise ValueError("Different MANO asset from original decode")
        paths.update([geo / "inference.json", decoded / "hands.json", decoded / "hands.npz"])
        paths.update((geo / "frames").glob("*.npz"))
        if video.get("hand_registration"):
            registration = Path(video["hand_registration"]) / "registered.npz"
            scale = float(read_npz(registration)["hand_scale"])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(
                    "Hand scale unavailable for "
                    + video["id"]
                    + "; repair depth/scale evidence before full-hand reconstruction"
                )
            paths.add(registration)
        three = Path(cfg["baseline_scene"]) / video["id"] / "mjlab/three-point.npz"
        if three.exists():
            paths.add(three)
    return {str(p.resolve()): sha256(p) for p in sorted(paths)}


def rotation_valid(rotations):
    """Check that the rotation matrices are usable."""
    r = np.asarray(rotations)
    finite = np.isfinite(r).all((-1, -2))
    safe = np.where(finite[..., None, None], r, np.eye(3))
    return (
        finite
        & (np.max(abs(safe @ safe.swapaxes(-1, -2) - np.eye(3)), axis=(-1, -2)) < 1e-3)
        & (abs(np.linalg.det(safe) - 1) < 1e-3)
    )


def resample_rotations(times, rotations, valid, query, max_gap=0.65, sigma=0.06):
    """Gap-bounded SLERP for root + local joints; smoothing never crosses gaps."""
    t, r, q = np.asarray(times), np.asarray(rotations), np.asarray(query)
    if len(t) != len(r) or r.ndim != 4 or r.shape[-2:] != (3, 3) or np.any(np.diff(t) <= 0) or np.any(np.diff(q) <= 0):
        raise ValueError("Expected increasing timestamps and N x J x 3 x 3 rotations")
    if not np.isfinite(t).all() or not np.isfinite(q).all() or max_gap <= 0 or sigma < 0:
        raise ValueError("Invalid rotation interpolation settings")
    valid = np.asarray(valid, bool) & rotation_valid(r).all(1)
    out = np.full((len(q), *r.shape[1:]), np.nan)
    status = np.full(len(q), "missing", dtype="<U24")
    segment = np.full(len(q), -1, int)
    ids = np.flatnonzero(valid)
    for s, group in enumerate(np.split(ids, np.flatnonzero(np.diff(t[ids]) > max_gap) + 1)):
        if not len(group):
            continue
        chosen = np.flatnonzero((q >= t[group[0]] - 1e-9) & (q <= t[group[-1]] + 1e-9))
        if len(group) == 1:
            chosen = chosen[np.isclose(q[chosen], t[group[0]], atol=1e-6, rtol=0)]
        if not len(chosen):
            continue
        if len(group) == 1:
            out[chosen] = r[group[0]]
        else:
            for j in range(r.shape[1]):
                out[chosen, j] = Slerp(t[group], Rotation.from_matrix(r[group, j]))(
                    np.clip(q[chosen], t[group[0]], t[group[-1]])
                ).as_matrix()
        status[chosen] = "interpolated"
        exact = np.min(abs(q[chosen, None] - t[group]), axis=1) < 1e-6
        status[chosen[exact]] = "video_estimate"
        segment[chosen] = s
    raw = out.copy()
    if sigma > 0:
        for s in np.unique(segment[segment >= 0]):
            chosen = np.flatnonzero(segment == s)
            for i in chosen:
                nearby = chosen[abs(q[chosen] - q[i]) <= 3 * sigma]
                if len(nearby) < 2:
                    continue
                weights = np.exp(-0.5 * ((q[nearby] - q[i]) / sigma) ** 2)
                for j in range(r.shape[1]):
                    out[i, j] = Rotation.from_matrix(raw[nearby, j]).mean(weights).as_matrix()
    displacement = np.full((len(q), r.shape[1]), np.nan)
    good = np.isfinite(out).all((1, 2, 3))
    if good.any():
        delta = out[good] @ raw[good].swapaxes(-1, -2)
        displacement[good] = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(-1, r.shape[1])
    return out, raw, status, segment, displacement


def quaternions(rotations):
    """WXYZ, continuous signs within each finite temporal segment."""
    r = np.asarray(rotations)
    flat = r.reshape(len(r), -1, 3, 3)
    q = np.full((*flat.shape[:2], 4), np.nan)
    for j in range(flat.shape[1]):
        good = rotation_valid(flat[:, j])
        ids = np.flatnonzero(good)
        if not len(ids):
            continue
        q[ids, j] = Rotation.from_matrix(flat[ids, j]).as_quat(scalar_first=True)
        previous = None
        for i in range(len(r)):
            if not good[i]:
                previous = None
                continue
            if previous is not None and q[i, j] @ previous < 0:
                q[i, j] *= -1
            previous = q[i, j].copy()
    return q.reshape(*r.shape[:-2], 4)


def decode_rotations(layer, rotations, shapes, wrists, scale=1.0):
    """Forward kinematics in world axes, mirrored-left native convention."""
    import torch

    n = len(rotations)
    joints = np.full((n, 2, 21, 3), np.nan, np.float64)
    vertices = np.full((n, 2, 778, 3), np.nan, np.float32)
    for side in range(2):
        ids = np.flatnonzero(rotation_valid(rotations[:, side]).all(1) & np.isfinite(wrists[:, side]).all(1))
        for chunk in [ids[i : i + 128] for i in range(0, len(ids), 128)]:
            r = rotations[chunk, side]
            if side == 0:
                r = conjugate_left(r)
            with torch.inference_mode():
                r = torch.as_tensor(r.copy(), dtype=torch.float32)
                p = layer(
                    global_orient=r[:, :1],
                    hand_pose=r[:, 1:],
                    betas=torch.as_tensor(np.tile(shapes[side], (len(chunk), 1)), dtype=torch.float32),
                )
            v = p.vertices.numpy().astype(float)
            j = np.concatenate([p.joints.numpy(), v[:, TIPS]], axis=1)[:, OPENPOSE]
            if side == 0:
                v = v @ MIRROR
                j = j @ MIRROR
            root = j[:, :1].copy()
            joints[chunk, side] = (j - root) * scale + wrists[chunk, side, None]
            vertices[chunk, side] = (v - root) * scale + wrists[chunk, side, None]
            joints[chunk, side, 0] = wrists[chunk, side]  # exact baseline wrist preservation
    return joints, vertices


def inherited_scale(episode, hand):
    """Recover only the already-applied uniform scale, never metric calibration."""
    indices = np.abs(episode["t"][:, None] - hand["t"]).argmin(1)
    same = abs(episode["t"] - hand["t"][indices]) < 1e-5
    a = np.linalg.norm(episode["hands"][:, :, 1:] - episode["hands"][:, :, :1], axis=-1)
    b = np.linalg.norm(hand["hands_camera"][indices, :, 1:] - hand["hands_camera"][indices, :, :1], axis=-1)
    ratios = (a / np.maximum(b, 1e-12))[same]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < 20:
        raise ValueError("Provide registration with hand_scale; no full-hand baseline for scale inheritance")
    scale = float(np.median(ratios))
    if np.max(abs(ratios / scale - 1)) > 0.001:
        raise ValueError("Baseline hand is not a uniformly scaled source hand")
    return scale


def reconstruct(request, output):
    """Reconstruct hand joint and orientation tracks."""
    import smplx
    import torch

    cfg = read_json(request)
    settings = cfg["hand_motion"]
    source_files(cfg)
    torch.set_num_threads(settings.get("threads", 4))
    layer = smplx.MANOLayer(str(Path(settings["mano"]).parent), is_rhand=True, use_pca=False).cpu().eval()
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for video in cfg["videos"]:
        identity = video["id"]
        base = Path(cfg["baseline_scene"]) / identity / "mjlab"
        episode = read_npz(base / "episode.npz")
        hand = read_npz(Path(video["hand_decoded"]) / "hands.npz")
        paths = sorted((Path(video["hand_geometry"]) / "frames").glob("*.npz"))
        rotations, betas, times, frames, detector = [], [], [], [], []
        for path in paths:
            with np.load(path) as d:
                rotations.append(d["mano_rotmat"][::-1])
                betas.append(d["mano_shape"][::-1])
                times.append(float(d["t"]))
                frames.append(int(d["source_frame_index"]))
                detector.append(d["hand_mask"][::-1])
        rotations, betas, t = np.array(rotations), np.array(betas), np.array(times)
        if not np.array_equal(t, hand["t"]) or not np.array_equal(frames, hand["source_frame"]):
            raise ValueError("Raw rotations and decoded hands have different timestamps/frames")
        valid = hand["valid"].copy() & rotation_valid(rotations).all(2)
        reasons = np.where(valid, "video_estimate", "missing_or_invalid").astype("<U32")
        for check in read_json(Path(video["hand_decoded"]) / "hands.json")["projection_diagnostics"]:
            if check["joint_fraction_inside_padded_detector_box"] < settings.get("min_projection_fraction", 0.65):
                i, s = check["frame"], SIDES.index(check["side"])
                valid[i, s] = False
                reasons[i, s] = "projection_rejected"
        registered_joints = hand["hands_camera"]
        if video.get("hand_registration"):
            registered = read_npz(Path(video["hand_registration"]) / "registered.npz")
            if not np.array_equal(registered["t"], t):
                raise ValueError("Registration timestamps differ")
            scale = float(registered["hand_scale"])
            valid &= registered["hand_valid"]
            reasons[~registered["hand_valid"]] = "registration_rejected"
            camera_status = registered["camera_status"]
            registered_joints = registered.get("hands_camera", registered_joints)
        else:
            scale = inherited_scale(episode, hand)
            camera_status = np.full(len(t), "inherited_camera_unscored")
        if (base / "three-point.npz").exists():
            three = read_npz(base / "three-point.npz")
            if not np.array_equal(three["source_t"], t):
                raise ValueError("Wrist source timestamps differ")
            rejected = three["rejected_source_samples"]
            valid &= ~rejected
            reasons[rejected] = "wrist_spike_rejected"
        shapes = np.array(
            [
                np.median(betas[hand["valid"][:, s], s], axis=0) if hand["valid"][:, s].any() else np.zeros(10)
                for s in range(2)
            ]
        )
        # A source-space round-trip catches left/right, joint-order and mirror mistakes.
        raw_joints, _ = decode_rotations(layer, rotations, shapes, np.zeros((len(t), 2, 3)))
        expected = hand["hands_camera"] - hand["hands_camera"][:, :, :1]
        error = float(np.nanmax(abs(raw_joints[hand["valid"]] - expected[hand["valid"]])))
        if error > 1e-5:
            raise ValueError(f"MANO source round-trip mismatch: {error}")
        clamped = np.clip(t, episode["t"][0], episode["t"][-1])
        cameras = camera_at_times(episode["t"], episode["camera"], clamped)
        world = rotations.astype(float).copy()
        world[:, :, 0] = cameras[:, None, :3, :3] @ rotations[:, :, 0]
        query = episode["t"]
        dense = []
        unsmoothed = []
        states = []
        segments = []
        displacement = []
        for side in range(2):
            result = resample_rotations(
                t,
                world[:, side],
                valid[:, side],
                query,
                settings.get("max_gap_s", 0.65),
                settings.get("rotation_smoothing_sigma_s", 0.06),
            )
            r, raw, status, segment, delta = result
            wrist_valid = np.isfinite(episode["hands"][:, side, 0]).all(1)
            r[~wrist_valid] = np.nan
            raw[~wrist_valid] = np.nan
            status[~wrist_valid] = "missing"
            segment[~wrist_valid] = -1
            delta[~wrist_valid] = np.nan
            dense.append(r)
            unsmoothed.append(raw)
            states.append(status)
            segments.append(segment)
            displacement.append(delta)
        dense, unsmoothed = np.stack(dense, 1), np.stack(unsmoothed, 1)
        joints, vertices = decode_rotations(layer, dense, shapes, episode["hands"][:, :, 0], scale)
        full_valid = np.isfinite(joints).all((2, 3))
        joints[:, :, 0] = episode["hands"][:, :, 0]
        palm = palm_frames(joints)
        palm_q = quaternions(palm)
        source_world_joints = (
            np.einsum("tij,thkj->thki", cameras[:, :3, :3], registered_joints * scale) + cameras[:, None, None, :3, 3]
        )
        payload = dict(
            t=query,
            hand_names=SIDES,
            joint_names=JOINT_NAMES,
            mano_joint_names=MANO_NAMES,
            joints_world=joints,
            wrist_quat_wxyz=quaternions(dense[:, :, 0]),
            palm_quat_wxyz=palm_q,
            finger_local_quat_wxyz=quaternions(dense[:, :, 1:]),
            wrist_rotmat=dense[:, :, 0],
            finger_local_rotmat=dense[:, :, 1:],
            rotations_unsmoothed=unsmoothed,
            valid=full_valid,
            status=np.stack(states, 1),
            segment=np.stack(segments, 1),
            smoothing_angle_rad=np.stack(displacement, 1),
            source_t=t,
            source_frame=frames,
            source_valid=valid,
            source_status=reasons,
            source_camera_status=camera_status,
            source_camera_endpoint_clamped=t != clamped,
            source_mano_rotmat_camera=rotations,
            source_joints_camera=hand["hands_camera"],
            source_joints_world=source_world_joints,
            source_intrinsics=hand["intrinsics"],
            registered_joints_camera=registered_joints,
            source_detector_valid=detector,
            shape_betas=shapes,
            inherited_scale=scale,
            quaternion_order="wxyz",
            coordinate_frame="shared mjlab world",
            units="metres; calibrated scene, hand scale estimated"
            if bool(episode.get("camera_scale_measured", False))
            else "model metres; metric scale unmeasured",
        )
        dest = output / identity
        dest.mkdir()
        np.savez_compressed(dest / "full-hand.npz", **payload)
        np.savez_compressed(
            dest / "visual-hands.npz", hand_vertices=vertices, hand_faces=np.stack([layer.faces[:, ::-1], layer.faces])
        )
        with (dest / "full-hand.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "t_s",
                    "hand",
                    "valid",
                    "status",
                    *[f"wrist_q{x}" for x in "wxyz"],
                    *[f"palm_q{x}" for x in "wxyz"],
                    *[f"{joint}_{axis}" for joint in JOINT_NAMES for axis in "xyz"],
                    *[f"{joint}_local_q{axis}" for joint in MANO_NAMES for axis in "wxyz"],
                ]
            )
            for i, stamp in enumerate(query):
                for side, name in enumerate(SIDES):
                    writer.writerow(
                        [
                            stamp,
                            name,
                            bool(full_valid[i, side]),
                            payload["status"][i, side],
                            *payload["wrist_quat_wxyz"][i, side],
                            *palm_q[i, side],
                            *joints[i, side].ravel(),
                            *payload["finger_local_quat_wxyz"][i, side].ravel(),
                        ]
                    )
        summary = dict(
            id=identity,
            frames=len(query),
            source_frames=len(t),
            valid_frames_per_hand=full_valid.sum(0).tolist(),
            source_valid_per_hand=valid.sum(0).tolist(),
            source_fk_max_error=error,
            scale=scale,
            wrist_positions_preserved=bool(np.array_equal(joints[:, :, 0], episode["hands"][:, :, 0], equal_nan=True)),
            source=str(Path(video["hand_geometry"]).resolve()),
            sha256=sha256(dest / "full-hand.npz"),
        )
        summaries.append(summary)
        print(summary, flush=True)
    write_json(
        output / "reconstruction.json",
        dict(
            episodes=summaries,
            status="complete",
            settings=settings,
            orientation="video MANO root rotated by the inherited camera; no prop or velocity-derived orientation",
            local_rotations="native MANO order; mirrored-right left model uses M R M for FK and M for output",
            left_model="mirrored MANO_RIGHT, same as original prediction decode",
            metric_ground_truth=False,
        ),
    )


def export(request, reconstructed, output):
    """Write reconstructed hands into a new scene."""
    from ego_sim.io import clone_episode, replace_episode

    cfg = read_json(request)
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    output.mkdir(parents=True, exist_ok=False)
    requested = {v["id"] for v in cfg["videos"]}
    episodes = []
    index = []
    for entry in params["episodes"]:
        identity = entry["id"]
        src = base / identity
        dst = output / identity
        scene = clone_episode(
            src / "mjlab",
            dst / "mjlab",
            references=("three-point.npz", "three-point.csv", "object-motion.npz", "object-motion.csv"),
        )
        if identity in requested:
            hand = read_npz(reconstructed / identity / "full-hand.npz")
            visual = read_npz(reconstructed / identity / "visual-hands.npz")
            old = read_npz(src / "mjlab/episode.npz")
            if not np.array_equal(hand["t"], old["t"]):
                raise ValueError("Full hand and episode timelines differ")
            old.update(
                hands=hand["joints_world"],
                hand_valid=hand["valid"],
                hand_status=hand["status"],
                wrist_quat_wxyz=hand["wrist_quat_wxyz"],
                palm_quat_wxyz=hand["palm_quat_wxyz"],
                finger_local_quat_wxyz=hand["finger_local_quat_wxyz"],
                **visual,
            )
            replace_episode(dst / "mjlab", old)
            scene.update(hand_tracking=True, full_hand_tracking=True)
            scene["provenance"]["hands"] = (
                "video MANO fingers and root orientation; existing wrist positions retained; gaps labelled"
            )
            scene["provenance"]["inherited_component_status"] = cfg.get("inherited_component_status", {})
            scene["replay"]["notice"] = (
                "双手 21 关节和朝向来自视频 MANO "
                "估计；短缺口插值并平滑，长遮挡缺失。物体参考轨迹及其验收状态沿用原版本；未验证动力学抓握。"
            )
            write_json(dst / "mjlab/scene.json", scene)
            for name in ["full-hand.npz", "full-hand.csv"]:
                (dst / "mjlab" / name).symlink_to((reconstructed / identity / name).resolve())
            index.append(
                dict(
                    id=identity,
                    npz=f"{identity}/mjlab/full-hand.npz",
                    csv=f"{identity}/mjlab/full-hand.csv",
                    frames=len(hand["t"]),
                    valid_frames_per_hand=hand["valid"].sum(0).tolist(),
                    sha256=sha256(dst / "mjlab/full-hand.npz"),
                )
            )
        episodes.append(
            dict(
                entry,
                scene=str((dst / "mjlab/scene.json").resolve()),
                trajectory_sha256=sha256(dst / "mjlab/episode.npz"),
            )
        )
    write_json(output / "parameters.json", dict(params, episodes=episodes, full_hand_tracking=True))
    write_json(
        output / "hand-trajectories.json",
        dict(
            schema="ego_sim.full_hand.v1",
            episodes=index,
            quaternion_order="wxyz",
            hands=SIDES,
            joints=JOINT_NAMES,
            mano_joints=MANO_NAMES,
            coordinate_frame="shared mjlab world",
            units="model metres; no metric calibration",
            rotation_convention="active local-to-parent matrices; world wrist = camera rotation times native MANO root",
            left_hand=(
                "mirrored MANO_RIGHT: conjugate each native rotation "
                "with diag(-1,1,1) for MANO_RIGHT FK, then mirror "
                "positions"
            ),
            palm_axes="x little MCP to index MCP; y wrist to middle MCP orthogonalized against x; z cross(x,y)",
            missing="NaN plus valid/status; wrist position can exist when fingers/orientation are missing",
            source_baseline=str(base),
            inherited_component_status=cfg.get("inherited_component_status", {}),
            robot_retargeted=False,
            dynamic_grasp_verified=False,
        ),
    )


def project(points, camera, intrinsics):
    """Project tracked hand points into the camera."""
    p = (points - camera[:3, 3]) @ camera[:3, :3] @ intrinsics.T
    return p[:, :2] / np.maximum(p[:, 2:], 1e-9)


def draw_skeleton(rgb, uv, color):
    """Draw joint connections for visual review."""
    if not np.isfinite(uv).all():
        return
    uv = np.rint(np.clip(uv, -10000, 10000)).astype(int)
    for j in range(1, 21):
        parent = 0 if j % 4 == 1 else j - 1
        cv2.line(rgb, tuple(uv[parent]), tuple(uv[j]), color, 1, cv2.LINE_AA)
    for xy in uv:
        cv2.circle(rgb, tuple(xy), 2, color, -1, cv2.LINE_AA)


def review(request, reconstructed, scene, output):
    """Compare hand tracks with the source predictions."""
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.viewer.rendering import update_camera, update_hand_meshes
    from ego_sim.viewer.scene import PARK, pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    base = Path(cfg["baseline_scene"])
    output.mkdir(parents=True, exist_ok=False)
    summaries = read_json(reconstructed / "reconstruction.json")["episodes"]
    rows = []
    tiles = []
    sections = []
    for video in cfg["videos"]:
        identity = video["id"]
        dest = output / identity
        dest.mkdir()
        d = read_npz(scene / identity / "mjlab/episode.npz")
        old = read_npz(base / identity / "mjlab/episode.npz")
        hand = read_npz(reconstructed / identity / "full-hand.npz")
        summary = next(r for r in summaries if r["id"] == identity)
        preserved = unchanged_arrays(
            old,
            d,
            [
                "hands",
                "hand_vertices",
                "hand_faces",
                "hand_valid",
                "hand_status",
                "wrist_quat_wxyz",
                "palm_quat_wxyz",
                "finger_local_quat_wxyz",
            ],
        )
        wrist_preserved = np.array_equal(d["hands"][:, :, 0], old["hands"][:, :, 0], equal_nan=True)
        before = read_json(base / identity / "mjlab/scene.json")
        after = read_json(scene / identity / "mjlab/scene.json")
        assets = all(before.get(k) == after.get(k) for k in ["object", "physical_scene", "background_asset_npz"])
        valid = hand["valid"]
        rotation_ok = bool(
            rotation_valid(hand["wrist_rotmat"][valid]).all()
            and rotation_valid(hand["finger_local_rotmat"][valid]).all()
        )
        quaternion_ok = all(
            np.allclose(np.linalg.norm(hand[k][valid], axis=-1), 1, atol=1e-6)
            for k in ["wrist_quat_wxyz", "palm_quat_wxyz", "finger_local_quat_wxyz"]
        )
        picks = np.unique(np.linspace(0, len(hand["source_t"]) - 1, 6).round().astype(int))
        sheet = Image.new("RGB", (1152, 250 * len(picks)), "#18222b")
        checks = []
        pixels_per_hand = np.zeros(2, int)
        demo = RigidEpisode(scene / identity / "mjlab")
        renderer = None
        try:
            model = demo.sim.mj_model
            # Native visual MANO mesh, with fingertip collision markers hidden.
            for g in range(model.ngeom):
                if (model.body(int(model.geom_bodyid[g])).name or "").startswith(("left_", "right_")):
                    model.geom_group[g] = 4
            view = replace(
                demo.env.cfg.viewer, width=384, height=224, geom_group=(1, 1, 1, 1, 0, 1), site_group=(0,) * 6
            )
            renderer = OffscreenRenderer(model, view, demo.scene)
            renderer._model.vis.quality.offsamples = 0
            renderer.initialize()
            hand_ids = [
                mujoco.mj_name2id(renderer._model, mujoco.mjtObj.mjOBJ_GEOM, "mano_" + s) for s in ["left", "right"]
            ]
            for j, i in enumerate(picks):
                source = read_npz(Path(video["hand_geometry"]) / f"frames/{i:06d}.npz")
                from ego_sim.geometry.camera_model import projection_intrinsics_at

                projection_K = projection_intrinsics_at(d, source["intrinsics"][None], [hand["source_t"][i]])[0]
                q = int(np.argmin(abs(d["t"] - hand["source_t"][i])))
                demo.set_tracking(q, reference=True)
                demo.set_camera(d["camera"][q])
                obj = d["object"][q]
                demo.set_object(pose_vector(obj) if np.isfinite(obj).all() else np.r_[PARK, 1, 0, 0, 0])
                demo.sim.forward()
                update_hand_meshes(renderer, d, q)
                update_camera(
                    renderer, dict(intrinsics_per_frame=[projection_K], image_size=source["rgb"].shape[1::-1]), 0
                )
                renderer.update(demo.sim.data, camera="head/ego")
                native = renderer.render().copy()
                renderer._renderer.enable_segmentation_rendering()
                labels = renderer.render().copy()
                renderer._renderer.disable_segmentation_rendering()
                counts = [
                    int(((labels[..., 0] == g) & (labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum()) if g >= 0 else 0
                    for g in hand_ids
                ]
                pixels_per_hand += counts
                rgb = source["rgb"].copy()
                overlay = rgb.copy()
                errors = []
                for side, color in enumerate([(30, 155, 255), (255, 155, 30)]):
                    raw = hand["source_joints_camera"][i, side]
                    if np.isfinite(raw).all():
                        p = raw @ source["intrinsics"].T
                        raw_uv = p[:, :2] / p[:, 2:]
                        draw_skeleton(overlay, raw_uv, (180, 180, 180))
                    else:
                        raw_uv = None
                    if valid[q, side]:
                        uv = project(d["hands"][q, side], d["camera"][q], projection_K)
                        draw_skeleton(overlay, uv, color)
                        if raw_uv is not None:
                            errors.extend(np.linalg.norm(uv - raw_uv, axis=1).tolist())
                        # Palm axes demonstrate orientation, not wrist motion direction.
                        from scipy.spatial.transform import Rotation

                        r = Rotation.from_quat(hand["palm_quat_wxyz"][q, side], scalar_first=True).as_matrix()
                        origin = d["hands"][q, side, 0]
                        points = np.r_[origin[None], origin[None] + r.T * 0.045]
                        axes = project(points, d["camera"][q], projection_K).round().astype(int)
                        for endpoint, c in zip(axes[1:], [(255, 50, 50), (50, 230, 70), (70, 100, 255)], strict=False):
                            cv2.line(overlay, tuple(axes[0]), tuple(endpoint), c, 2, cv2.LINE_AA)
                for col, img in enumerate([rgb, native, overlay]):
                    sheet.paste(Image.fromarray(img).resize((384, 224)), (col * 384, j * 250))
                ImageDraw.Draw(sheet).text(
                    (5, j * 250 + 226),
                    (
                        f"{identity} {hand['source_t'][i]:.3f}s | "
                        "source / native MANO / raw gray + exported "
                        "joints & palm axes"
                    ),
                    fill="white",
                )
                checks.append(
                    dict(
                        source_index=int(i),
                        source_time=float(hand["source_t"][i]),
                        output_frame=q,
                        output_time=float(d["t"][q]),
                        full_hand_valid=valid[q].tolist(),
                        native_hand_pixels=counts,
                        median_export_vs_raw_projection_px=float(np.median(errors)) if errors else None,
                    )
                )
            chosen = np.flatnonzero(valid.all(1))
            if not len(chosen):
                chosen = np.flatnonzero(valid.any(1))
            q = int(chosen[len(chosen) // 2]) if len(chosen) else len(valid) // 2
            demo.set_tracking(q, reference=True)
            demo.sim.forward()
            update_hand_meshes(renderer, d, q)
            renderer.update(demo.sim.data)
            Image.fromarray(renderer.render().copy()).save(dest / "native-overview.jpg", quality=94)
        finally:
            if renderer is not None:
                renderer.close()
            demo.env.close()
        sheet.save(dest / "native-comparison.jpg", quality=94)
        summary = dict(summary, comparison_sha256=sha256(dest / "native-comparison.jpg"))
        passed = bool(
            all(preserved.values())
            and wrist_preserved
            and assets
            and rotation_ok
            and quaternion_ok
            and (valid.sum(0) > 0).all()
            and (pixels_per_hand > 0).all()
            and summary["source_fk_max_error"] < 1e-5
        )
        row = dict(
            summary,
            automatic_checks_passed=passed,
            preserved_arrays=preserved,
            wrist_positions_preserved=bool(wrist_preserved),
            assets_preserved=assets,
            rotations_valid=rotation_ok,
            quaternions_valid=quaternion_ok,
            native_hand_pixels=pixels_per_hand.tolist(),
            checks=checks,
            metric_accuracy_verified=False,
            geometric_error_reduction_measured=False,
            dynamic_grasp_verified=False,
        )
        coverage = [sum(c["native_hand_pixels"]) for c in checks]
        thumbnail = int(np.argmax(coverage)) if any(coverage) else len(checks) // 2
        row["comparison_source_index"] = checks[thumbnail]["source_index"]
        rows.append(row)
        tiles.append(sheet.crop((0, 250 * thumbnail, 1152, 250 * (thumbnail + 1))))
        sections.append(
            f"<section><h2>{escape(identity)}</h2><p>有效整手帧（左/右）{valid.sum(0).tolist()} / {len(valid)}；"
            f"手腕与其他轨迹保留：{bool(wrist_preserved and all(preserved.values()))}"
            "。灰色：原始预测；蓝/橙：导出关节；红绿蓝短轴：掌心朝向。</p>"
            f'<img src="{identity}/native-comparison.jpg"><img src="{identity}/native-overview.jpg"></section>'
        )
        print({"id": identity, "passed": passed, "valid": valid.sum(0).tolist()}, flush=True)
    combined = Image.new("RGB", (1152, len(tiles) * 250), "#18222b")
    for i, tile in enumerate(tiles):
        combined.paste(tile, (0, i * 250))
    combined.save(output / "comparison.jpg", quality=94)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.full_hand_review.v1",
            episodes=rows,
            automatic_gates_passed=all(r["automatic_checks_passed"] for r in rows),
            visual_review_required=True,
            scene=str(scene.resolve()),
            scope="full-hand estimated trajectories and export integrity; not pose accuracy or robot grasp",
            inherited_component_status=cfg.get("inherited_component_status", {}),
            limitations=[
                "Source predictions and projections are not independent ground truth.",
                (
                    "Root orientation uses video MANO plus estimated world "
                    "camera; mirrored right MANO supplies the left model."
                ),
                "No measured error reduction, robot retargeting, axial object spin or dynamic grasp claim.",
            ],
        ),
    )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Video full-hand export</title>'
        "<style>body{font:16px/1.7 system-ui;"
        "max-width:1200px;margin:auto;backgrou"
        "nd:#f3f6f8;padding:24px}section{backg"
        "round:white;padding:20px;margin:24px "
        "0}img{max-width:100%}</style>"
        "<h1>视频手指关节与手部朝向</h1><p>真实 mjlab 渲染及源预"
        "测投影。此检查验证导出与保留；没有人工姿态真值，不能宣称误差降低了多少。"
        "头／手腕／物体与场景沿用原版本，继承的组件验收状态保持不变；未验收抓握。</p>" + "".join(sections)
    )


def _main_default():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, args in [("reconstruct", ["request", "output"]), ("export", ["request", "reconstructed", "output"])]:
        p = sub.add_parser(name)
        for arg in args:
            p.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    globals()[action](**args)


def _main_review():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["request", "reconstructed", "scene", "output"]:
        p.add_argument(name, type=Path)
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "review":
        sys.argv.pop(1)
        _main_review()
    else:
        _main_default()
