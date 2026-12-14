"""Scene-independent three-point trajectories: localization, filtering, export."""

import argparse
import csv
import json
from dataclasses import replace
from html import escape
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.geometry.fusion_registration import reference_map
from ego_sim.geometry.registration import RegistrationConfig, depth_scale, match_map, solve_camera
from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.filtering import filter_positions, pose_interpolation
from ego_sim.perception.texture import padded_transform, resize_transform


def video_frames(path, selected, maximum=768):
    """Read the selected source video frames."""
    wanted = set(map(int, selected))
    with av.open(str(path)) as reader:
        for i, frame in enumerate(reader.decode(video=0)):
            if i not in wanted:
                continue
            rgb = np.rot90(frame.to_ndarray(format="rgb24"), round(frame.rotation / 90))
            h, w = rgb.shape[:2]
            scale = min(1.0, maximum / max(w, h))
            yield i, cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def register(request, inference, output):
    """Register head and hand observations in scene coordinates."""
    cfg = read_json(request)
    settings = cfg["motion"]
    summary = read_json(inference / "inference.json")
    if summary["status"] != "complete":
        raise ValueError("Complete motion inference is required")
    if settings.get("temporal_camera_refinement"):
        if any(v.get("calibrated_capture") for v in cfg["videos"]):
            raise ValueError("Calibrated cameras cannot be changed by temporal fitting")
        from ego_sim.geometry.camera_consistency import register as refine_cameras

        return refine_cameras(cfg, inference, output)
    output.mkdir(parents=True, exist_ok=False)
    reg = RegistrationConfig(**cfg.get("registration", {}))
    fmap, evidence = reference_map(cfg, reg)
    W = np.array(read_json(Path(cfg["baseline_scene"]) / "parameters.json")["world_from_photo"])
    report = dict(schema="ego_sim.motion_registration.v1", reference=evidence, episodes=[], status="running")
    for video in cfg["videos"]:
        entry = next(x for x in summary["episodes"] if x["id"] == video["id"])
        folder = inference / video["id"]
        if sha256(video["path"]) != entry["source_sha256"]:
            raise ValueError("Motion source video changed")
        for name, digest in entry["artifacts_sha256"].items():
            if sha256(folder / name) != digest:
                raise ValueError("Motion prediction changed")
        trajectory = read_npz(folder / "geometry/trajectory.npz")
        hands = read_npz(folder / "hands/hands.npz")
        t = trajectory["t"]
        n = len(t)
        anchors = np.full((n, 4, 4), np.nan)
        poses = anchors.copy()
        scales = np.full(n, np.nan)
        checks = []
        capture = output / video["id"] / "capture/images"
        capture.mkdir(parents=True)
        calibrated = None
        intrinsics = np.full((n, 3, 3), np.nan)
        extra = {}
        if video.get("calibrated_capture"):
            from ego_sim.perception.calibrated import capture_track

            if settings.get("static_surface_registration", {}).get("enabled"):
                raise ValueError("Calibrated cameras cannot be changed by support fitting")
            calibrated = capture_track(cfg, video, trajectory["source_frame_index"], t)
            write_json(
                output / video["id"] / "calibration.json",
                {k: v for k, v in calibrated.items() if k not in ["camera", "intrinsics"]},
            )
        for j, (index, rgb) in enumerate(video_frames(video["path"], trajectory["source_frame_index"])):
            frame = read_npz(folder / f"geometry/frames/{j:06d}.npz")
            if index != int(frame["source_frame_index"]):
                raise ValueError("Source frame ordering changed")
            intrinsics[j] = frame["intrinsics"]
            A = padded_transform(rgb.shape[1::-1], frame["rgb"].shape[1::-1])
            inverse = np.linalg.inv(A)
            K = inverse @ frame["intrinsics"]
            exclude = np.zeros(rgb.shape[:2], np.uint8)
            if calibrated:
                K = resize_transform(calibrated["image_size"], rgb.shape[1::-1]) @ calibrated["intrinsics"][j]
                intrinsics[j] = A @ K
            for polygon in settings.get("registration_exclude_polygons", {}).get(video["id"], []):
                cv2.fillPoly(exclude, [np.rint(polygon).astype("int32")], 1)
            for box, visible in zip(frame["bbox"], frame["hand_mask"], strict=False):
                if visible:
                    corners = np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ inverse.T
                    xy = corners[:, :2].round().astype(int)
                    cv2.rectangle(exclude, tuple(xy[0]), tuple(xy[1]), 1, -1)
            points, pixels, refs, evaluated, meta = match_map(rgb, K, fmap, reg, exclude.astype(bool))
            if calibrated:
                C = calibrated["camera"][j]
                quality = dict(reason="calibrated_observation", estimated=False)
            else:
                C, quality = solve_camera(points, pixels, evaluated, refs, meta["evaluation_size"], reg)
            if C is not None:
                poses[j] = C
                to_model = A @ np.linalg.inv(meta["pixel_transform"])
                model_pixels = (np.column_stack([pixels, np.ones(len(pixels))]) @ to_model.T)[:, :2]
                scale, depth_check = depth_scale(
                    points,
                    model_pixels,
                    C,
                    intrinsics[j],
                    frame["pts3d_camera"][..., 2],
                    frame["confidence"] > 1.01,
                    minimum=12,
                )
                quality["depth_check"] = depth_check
                if scale is not None:
                    anchors[j] = C
                    scales[j] = scale
            Image.fromarray(rgb).save(capture / f"{j:06d}.jpg", quality=93)
            checks.append(
                dict(
                    index=j,
                    source_frame=index,
                    t=float(t[j]),
                    camera_accepted=C is not None,
                    accepted=bool(np.isfinite(scales[j])),
                    check=quality,
                )
            )
        good = np.flatnonzero(np.isfinite(scales))
        scale_anchors = len(good)
        camera_good = np.flatnonzero(np.isfinite(poses).all((1, 2)))
        scale_available = len(good) >= 3
        np.savez_compressed(
            output / video["id"] / "camera-observations.npz",
            t=t,
            camera=W @ poses,
            camera_valid=np.isfinite(poses).all((1, 2)),
            depth_scale=scales,
            source_frame=trajectory["source_frame_index"],
        )
        if not scale_available and (len(camera_good) < 3 or camera_good[0] != 0 or camera_good[-1] != n - 1):
            report["episodes"].append(
                dict(
                    id=video["id"],
                    status="unregistered",
                    anchors=len(good),
                    camera_anchors=len(camera_good),
                    depth_scale_anchors=scale_anchors,
                    hand_scale_available=False,
                    diagnostics=checks,
                    reason="insufficient_photo_anchors"
                    if len(camera_good) < 3
                    else "camera_endpoints_missing_without_depth_scale",
                    coordinate_frame=None,
                    remedy="More static overlap or calibrated camera observations required.",
                )
            )
            write_json(output / "registration.json", report)
            continue
        camera_hands = hands["hands_camera"]
        if not calibrated:
            intrinsics = hands["intrinsics"]
        if calibrated:
            from ego_sim.geometry.camera_model import preserve_wrist_projection

            good = camera_good
            anchors = poses
            base = poses.copy()
            camera = W @ poses
            errors = None
            scale = float(np.median(scales[np.isfinite(scales)])) if scale_available else float("nan")
            camera_status = np.full(n, "calibrated_observation", dtype="<U32")
            camera_hands = preserve_wrist_projection(camera_hands, hands["intrinsics"], intrinsics)
            extra = dict(
                intrinsics_refined=True,
                intrinsics_measured=True,
                camera_scale_measured=True,
                source_intrinsics=hands["intrinsics"],
                source_hands_camera=hands["hands_camera"],
            )
        elif scale_available:
            scale = float(np.median(scales[good]))
            local = trajectory["camera_to_world"].astype(float)
            R = Rotation.from_matrix(anchors[good, :3, :3] @ local[good, :3, :3].transpose(0, 2, 1)).mean().as_matrix()
            tr = np.median(anchors[good, :3, 3] - scale * local[good, :3, 3] @ R.T, axis=0)
            base = local.copy()
            base[:, :3, :3] = R @ local[:, :3, :3]
            base[:, :3, 3] = scale * local[:, :3, 3] @ R.T + tr
            good = camera_good
            anchors = poses
            errors = np.linalg.norm(base[good, :3, 3] - anchors[good, :3, 3], axis=1)
            delta = anchors[good] @ np.linalg.inv(base[good])
            q = np.clip(t, t[good[0]], t[good[-1]])
            corrections = pose_interpolation(t[good], delta, q)
            camera = W @ (corrections @ base)
            nearest = np.min(np.abs(t[:, None] - t[good]), axis=1)
            camera_status = np.where(
                nearest > settings.get("max_anchor_distance_s", 3.0), "unverified_dead_reckoning", "anchor_corrected"
            )
        else:
            good = camera_good
            anchors = poses
            scale = float("nan")
            errors = None
            base = pose_interpolation(t[good], anchors[good], t)
            camera = W @ base
            camera_status = np.full(n, "unverified_interpolation", dtype="<U32")
        if not calibrated:
            camera_status[good] = "photo_anchor"
        anchor_valid = np.isfinite(anchors).all((1, 2))
        static_checks = None
        static_profile = settings.get("static_surface_registration", {})
        if static_profile.get("enabled"):
            from ego_sim.geometry.support_registration import overlap, register_sequence, table_evidence

            params = read_json(Path(cfg["baseline_scene"]) / "parameters.json")
            frames = [read_npz(folder / f"geometry/frames/{i:06d}.npz") for i in range(n)]
            held = np.arange(2, n - 1, 5)
            train = np.setdiff1d(np.arange(n), held)
            registered, details, _, polygons = register_sequence(
                camera[train],
                [frames[i] for i in train],
                t[train],
                params["assets"],
                static_profile,
                protected=anchor_valid[train],
            )
            correction = registered @ np.linalg.inv(camera[train])
            refined = pose_interpolation(t[train], correction, t) @ camera
            # Include photo anchors that were held out from the tabletop fit.
            # The held-out role remains independent for outline validation.
            refined[good] = camera[good]
            static_checks = []
            fit_details = {int(i): detail for i, detail in zip(train, details, strict=False)}
            for i in range(n):
                e = table_evidence(frames[i]["rgb"], frames[i]["pts3d_camera"], static_profile)
                score = overlap(polygons, refined[i], frames[i]["intrinsics"], e)
                detail = fit_details.get(i)
                static_checks.append(
                    dict(
                        index=i,
                        held_out=bool(i in held),
                        iou=score,
                        fit=detail,
                        photo_anchor_preserved=bool(anchor_valid[i]),
                    )
                )
                if anchor_valid[i]:
                    camera_status[i] = "photo_anchor"
                elif score >= static_profile.get("min_static_iou", 0.90):
                    camera_status[i] = (
                        "support_held_out"
                        if i in held
                        else "support_outline"
                        if detail["accepted"]
                        else "support_inferred"
                    )
                else:
                    camera_status[i] = "weak_support_correction"
            camera = refined
        world_hands = (
            np.einsum("tij,thkj->thki", camera[:, :3, :3], camera_hands * scale) + camera[:, None, None, :3, 3]
        )
        accepted = hands["valid"].copy() & scale_available
        decode = read_json(folder / "hands/hands.json")
        for row in decode["projection_diagnostics"]:
            side = 0 if row["side"] == "left" else 1
            if row["joint_fraction_inside_padded_detector_box"] < settings.get("min_hand_projection_fraction", 0.65):
                accepted[row["frame"], side] = False
        world_hands[~accepted] = np.nan
        np.savez_compressed(
            output / video["id"] / "registered.npz",
            t=t,
            source_frame=trajectory["source_frame_index"],
            camera=camera,
            camera_uncorrected=W @ base,
            photo_anchors=W @ anchors,
            anchor_valid=anchor_valid,
            camera_status=camera_status,
            hands_raw=world_hands,
            hand_valid=accepted,
            hand_scale=scale,
            depth_scale_valid=np.isfinite(scales),
            hands_camera=camera_hands,
            intrinsics=intrinsics,
            image_size=frame["rgb"].shape[1::-1],
            **extra,
        )
        row = dict(
            id=video["id"],
            status="registered" if scale_available else "camera_only",
            coordinate_frame="shared mjlab scene",
            frames=n,
            anchors=len(good),
            anchor_times=t[good].tolist(),
            camera_anchors=len(camera_good),
            depth_scale_anchors=scale_anchors,
            hand_scale_available=scale_available,
            scale=scale if scale_available else None,
            raw_anchor_position_error_median=float(np.median(errors)) if errors is not None else None,
            raw_anchor_position_error_max=float(errors.max()) if errors is not None else None,
            unverified_camera_frames=int(
                np.isin(
                    camera_status, ["unverified_dead_reckoning", "weak_support_correction", "unverified_interpolation"]
                ).sum()
            ),
            direct_valid_hand_samples=accepted.sum(0).tolist(),
            camera_scale_measured=bool(calibrated),
            source=str(folder.resolve()),
            diagnostics=checks,
            static_checks=static_checks,
        )
        report["episodes"].append(row)
        write_json(output / "registration.json", report)
        print(json.dumps({k: v for k, v in row.items() if k not in ["diagnostics", "anchor_times"]}), flush=True)
    report["status"] = "complete" if all(r.get("status") == "registered" for r in report["episodes"]) else "partial"
    write_json(output / "registration.json", report)


def registered_videos(cfg, registration):
    """Quality failures are episode data; missing/corrupt stage artifacts are errors."""
    rows = {r["id"]: r for r in read_json(registration / "registration.json")["episodes"]}
    available = []
    unavailable = []
    for video in cfg["videos"]:
        row = rows[video["id"]]
        if row.get("status", "registered") in {"registered", "camera_only"}:
            if not (registration / video["id"] / "registered.npz").is_file():
                raise FileNotFoundError(f"Missing registered trajectory: {video['id']}")
            available.append(video)
        else:
            unavailable.append(
                dict(
                    id=video["id"],
                    split=video["split"],
                    status="unregistered",
                    reason=row.get("reason", "registration_failed"),
                    automatic_checks_passed=False,
                )
            )
    return available, unavailable


def smooth(request, registration, output):
    """Smooth supported three-point trajectories."""
    cfg = read_json(request)
    settings = cfg["motion"]
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    videos, unavailable = registered_videos(cfg, registration)
    for video in videos:
        src = registration / video["id"]
        d = read_npz(src / "registered.npz")
        t = d["t"]
        fps = settings.get("output_fps", 30)
        query = np.arange(np.ceil(t[0] * fps), np.floor(t[-1] * fps) + 1) / fps
        camera = pose_interpolation(t, d["camera"], query)
        head_filter = filter_positions(
            t, d["camera"][:, :3, 3], query, max_gap=settings.get("max_camera_gap_s", 1), sigma=0.06, max_speed=20
        )
        # Camera rays must retain the registered poses used for image fitting.
        # Smooth the head proxy separately instead of moving the render camera.
        wrist_raw = d["hands_raw"][:, :, 0]
        wrists = []
        unsmoothed = []
        labels = []
        displacements = []
        rejected = []
        for side in range(2):
            result = filter_positions(
                t,
                wrist_raw[:, side],
                query,
                settings.get("max_hand_gap_s", 0.65),
                settings.get("smoothing_sigma_s", 0.1),
                settings.get("max_wrist_speed", 6.0),
            )
            wrists.append(result["values"])
            unsmoothed.append(result["unsmoothed"])
            labels.append(result["status"])
            displacements.append(result["smoothing_displacement"])
            rejected.append(result["source_rejected"])
        xyz = np.stack([head_filter["values"], *wrists], axis=1)
        dest = output / video["id"]
        dest.mkdir()
        np.savez_compressed(
            dest / "three-point.npz",
            t=query,
            xyz=xyz,
            point_names=["head_camera_proxy", "left_wrist", "right_wrist"],
            camera=camera,
            head_smoothing_displacement=head_filter["smoothing_displacement"],
            source_t=t,
            source_frame=d["source_frame"],
            raw_xyz=np.concatenate([d["camera"][:, :3, 3][:, None], wrist_raw], axis=1),
            interpolated_wrists=np.stack(unsmoothed, axis=1),
            hand_status=np.stack(labels, axis=1),
            smoothing_displacement=np.stack(displacements, axis=1),
            rejected_source_samples=np.stack(rejected, axis=1),
            camera_source_status=d["camera_status"],
            coordinate_frame="shared mjlab scene",
            units="metres; calibrated camera, hand scale estimated separately"
            if bool(d.get("camera_scale_measured", False))
            else "model-scale metres, unmeasured",
        )
        with (dest / "three-point.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "t_s",
                    *[f"{p}_{a}" for p in ["head_camera_proxy", "left_wrist", "right_wrist"] for a in "xyz"],
                    "left_status",
                    "right_status",
                ]
            )
            for i, stamp in enumerate(query):
                writer.writerow(
                    [
                        float(stamp),
                        *[float(v) if np.isfinite(v) else "" for v in xyz[i].ravel()],
                        labels[0][i],
                        labels[1][i],
                    ]
                )
        rows.append(
            dict(
                id=video["id"],
                source_frames=len(t),
                output_frames=len(query),
                start_s=float(query[0]),
                end_s=float(query[-1]),
                observed_hand_samples=np.isfinite(wrist_raw).all(-1).sum(0).tolist(),
                valid_output_samples=np.isfinite(xyz).all(-1).sum(0).tolist(),
                interpolated_output_samples=[int((x == "interpolated").sum()) for x in labels],
                rejected_source_spikes=[int(x.sum()) for x in rejected],
                max_smoothing_displacement=[
                    float(np.nanmax(x)) if np.isfinite(x).any() else None for x in displacements
                ],
            )
        )
    write_json(
        output / "smoothing.json",
        dict(
            schema="ego_sim.three_point.v1",
            episodes=rows,
            unavailable_episodes=unavailable,
            settings=settings,
            head="camera optical center proxy; camera-to-head offset uncalibrated",
            hands="decoded MANO wrist joints; bounded linear interpolation then per-segment Gaussian smoothing",
            no_endpoint_extrapolation=True,
            long_occlusions_remain_missing=True,
            metric_ground_truth=False,
        ),
    )


def initial_object_asset(baseline, episodes, settings):
    """Retain an asset and a labelled scene initialization, never an old motion."""
    mode = settings.get("object_mode", "scene_initialization")
    if mode not in {"scene_initialization", "omit"}:
        raise ValueError("Unknown motion object_mode")
    if mode == "omit":
        return None
    requested = settings.get("object_asset_episode")
    for episode in episodes:
        if requested and episode["id"] != requested:
            continue
        source = baseline / episode["id"] / "mjlab"
        asset = read_json(source / "scene.json")["object"]
        if asset.get("shape", "none") == "none":
            continue
        data = read_npz(source / "episode.npz")
        valid = np.flatnonzero(np.isfinite(data["object"]).all((1, 2)))
        if not len(valid):
            raise ValueError("Interactive asset requires an explicit valid initialization pose")
        i = int(valid[0])
        if "asset_npz" in asset:
            asset["asset_npz"] = str((source / asset["asset_npz"]).resolve())
        return dict(
            asset=asset,
            pose=data["object"][i],
            top_rgb=data["top_rgb"],
            source=dict(
                episode=episode["id"],
                scene=str((source / "scene.json").resolve()),
                frame=i,
                time_s=float(data["t"][i]),
                kind="inherited_scene_initialization",
                observed_in_this_video=False,
            ),
        )
    if requested:
        raise ValueError("Requested object_asset_episode has no interactive object")
    return None


def export(request, registration, filtered, output):
    """Write head and wrist motion to a new scene."""
    cfg = read_json(request)
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    videos, unavailable = registered_videos(cfg, registration)
    if not videos:
        raise ValueError("No localized episode to export; registration diagnostics retain every requested video")
    source = base / params["episodes"][0]["id"] / "mjlab"
    old = read_npz(source / "episode.npz")
    initial = initial_object_asset(base, params["episodes"], cfg.get("motion", {}))
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    from ego_sim.io import clone_episode

    new_ids = {v["id"] for v in cfg["videos"]}
    for existing in params["episodes"]:
        if existing["id"] in new_ids:
            continue
        src = base / existing["id"]
        dst = output / existing["id"]
        clone_episode(src / "mjlab", dst / "mjlab", references=())
        episodes.append(dict(existing, retained_existing_episode=True))
    for video in videos:
        d = read_npz(filtered / video["id"] / "three-point.npz")
        raw = read_npz(registration / video["id"] / "registered.npz")
        dest = output / video["id"] / "mjlab"
        dest.mkdir(parents=True)
        scene = read_json(source / "scene.json")
        for obj in scene["physical_scene"]["static_objects"]:
            if "asset_npz" in obj:
                obj["asset_npz"] = str((source / obj["asset_npz"]).resolve())
        scene["background_asset_npz"] = str((source / scene["background_asset_npz"]).resolve())
        scene.pop("object_initialization", None)
        scene.pop("object_motion", None)
        scene["object"] = dict(shape="none", size_m=[0, 0, 0], mass_kg=1, friction=0)
        if initial:
            scene["object"] = dict(initial["asset"])
            scene["object_initialization"] = initial["source"]
            scene["object_motion"] = "scene_initialization"
        scene["hand_tracking"] = False
        scene["three_point_tracking"] = True
        scene.pop("hand_marker_kind", None)
        scene["replay"]["comparison_panels"] = False
        scene["replay"]["source_preprocessing"] = "resize_pad"
        scene["replay"]["notice"] = "头部为相机中心代理；左右手腕含有标记的短间隔插值与平滑。物体轨迹和抓握尚未验证。"
        if initial:
            scene["replay"]["notice"] = (
                "头手为本视频的三点估计。物体使用已有场景的初始摆放，可切换自由物理；本视频的物体运动轨迹尚未恢复。"
            )
        scene["provenance"]["trajectories"] = (
            "RGB inferred three points in shared scene; no object tracking or dynamic grasp claim"
        )
        scene["provenance"].update(
            head="camera optical center proxy; uncalibrated head extrinsic",
            hands="decoded MANO wrist joints, bounded interpolation then smoothing",
            camera="photo anchors and optional configured support-outline correction; per-frame evidence retained",
            object_placement="not reconstructed for this video",
            background=f"inherited baseline: {base}",
            object_motion="not reconstructed for this video",
            source_video=video.get("path"),
            reference_trajectories_used=True,
            scale_measured=False,
        )
        if "hand_scale" in raw and not np.isfinite(raw["hand_scale"]):
            scene["replay"]["notice"] = "仅相机候选；非锚点相机为未验证插值。手部尺度缺失，未生成世界手部或接触参考。"
            scene["provenance"].update(
                hands="unavailable: source-to-scene hand scale failed",
                camera="photo anchors with unverified interpolation; no camera endpoint extrapolation",
            )
        n = len(d["t"])
        objects = np.tile(np.eye(4), (n, 1, 1))
        objects[:, :3, 3] = [0, 0, 10]
        extra = {}
        if initial:
            objects[:] = initial["pose"]
            extra = dict(object_state=np.full(n, "scene_initialization"), object_observed=np.zeros(n, bool))
            scene["provenance"]["object_placement"] = "inherited scene initialization; not a video observation"
        if bool(raw.get("intrinsics_refined", False)):
            extra.update(
                intrinsics_refined=True, calibration_source_t=raw["t"], calibration_intrinsics=raw["intrinsics"]
            )
            scene["provenance"]["intrinsics"] = (
                "Estimated shared focal/crop model; source intrinsic "
                "matrices and hand observations retained in "
                "registration; not measured calibration"
            )
        if bool(raw.get("camera_scale_measured", False)):
            extra.update(camera_scale_measured=True, intrinsics_measured=True)
            scene["provenance"].update(
                camera="Publisher calibrated poses; interpolation between source samples",
                intrinsics="Publisher calibrated pinhole intrinsics with recorded resize/padding",
                scale_measured=True,
                hands="Estimated hand depth scale and rigid wrist-ray translation; no hand accuracy certification",
            )
            scene["replay"]["notice"] = (
                "相机来自公开标定；手部仍需检测、尺度及投影检查。缺失手部保留为空，尚无接触或抓握验证。"
            )
        hands = np.full((n, 2, 21, 3), np.nan)
        hands[:, :, 0] = d["xyz"][:, 1:]
        K = np.median(raw["intrinsics"], axis=0)
        per_frame_K = np.array(
            [np.interp(d["t"], raw["t"], raw["intrinsics"][:, i, j]) for i in range(3) for j in range(3)]
        ).T.reshape(n, 3, 3)
        nearest = np.abs(d["t"][:, None] - raw["t"]).argmin(axis=1)
        head = d["camera"].copy()
        head[:, :3, 3] = d["xyz"][:, 0]
        np.savez_compressed(
            dest / "episode.npz",
            t=d["t"],
            camera=d["camera"],
            head=head,
            hands=hands,
            object=objects,
            intrinsics=K,
            intrinsics_per_frame=per_frame_K,
            image_size=raw["image_size"],
            top_rgb=initial["top_rgb"] if initial else old["top_rgb"],
            static_box_textures=old["static_box_textures"],
            wrist_status=d["hand_status"],
            three_point_xyz=d["xyz"],
            source_capture_index=nearest,
            source_capture_t=raw["t"][nearest],
            **extra,
        )
        write_json(dest / "scene.json", scene)
        (dest / "three-point.npz").symlink_to((filtered / video["id"] / "three-point.npz").resolve())
        (dest / "three-point.csv").symlink_to((filtered / video["id"] / "three-point.csv").resolve())
        capture = registration / video["id"] / "capture"
        if capture.exists():
            (dest.parent / "capture").symlink_to(capture.resolve(), target_is_directory=True)
        episodes.append(
            dict(
                id=video["id"],
                scene=str((dest / "scene.json").resolve()),
                frames=n,
                trajectory_sha256=sha256(dest / "episode.npz"),
            )
        )
    write_json(
        output / "parameters.json",
        dict(
            params,
            episodes=episodes,
            three_point_only=initial is None,
            requested_episodes=[v["id"] for v in cfg["videos"]],
            unavailable_episodes=unavailable,
        ),
    )
    write_json(
        output / "export.json",
        dict(
            episodes=episodes,
            source_baseline=str(base),
            dynamic_grasp=False,
            object_motion=False,
            interactive_object_asset=initial is not None,
            unavailable_episodes=unavailable,
            object_initialization=initial["source"] if initial else None,
        ),
    )


COLORS = [(110, 235, 145), (65, 160, 255), (255, 166, 65)]


def review(request, registration, filtered, scene, output):
    """Compare native playback with the source tracking observations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.viewer.scene import pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    sections = []
    reg = read_json(registration / "registration.json")
    camera_tiles = []
    smoothing = read_json(filtered / "smoothing.json")
    videos, unavailable = registered_videos(cfg, registration)
    rows.extend(unavailable)
    for video in videos:
        identity = video["id"]
        d = read_npz(filtered / identity / "three-point.npz")
        raw = read_npz(registration / identity / "registered.npz")
        summary = next(x for x in smoothing["episodes"] if x["id"] == identity)
        regrow = next(x for x in reg["episodes"] if x["id"] == identity)
        dest = output / identity
        dest.mkdir()
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        weak = np.isin(
            raw["camera_status"],
            [
                "weak_support_correction",
                "unverified_dead_reckoning",
                "unverified_temporal_candidate",
                "unverified_interpolation",
            ],
        )
        weak_ids = np.flatnonzero(weak)
        half_step = np.median(np.diff(raw["t"])) / 2
        for axis, ax in enumerate(axes):
            for point, (name, color) in enumerate(
                zip(["head camera proxy", "left wrist", "right wrist"], COLORS, strict=False)
            ):
                color = np.array(color) / 255
                ax.plot(d["t"], d["xyz"][:, point, axis], color=color, label=name)
                ax.scatter(d["source_t"], d["raw_xyz"][:, point, axis], s=4, color=color, alpha=0.35)
            for j, i in enumerate(weak_ids):
                ax.axvspan(
                    max(raw["t"][0], raw["t"][i] - half_step),
                    min(raw["t"][-1], raw["t"][i] + half_step),
                    color="gray",
                    alpha=0.13,
                    label="weak camera constraint" if j == 0 else None,
                )
            ax.set_ylabel("XYZ"[axis] + " (model m)")
            ax.grid(alpha=0.2)
        axes[0].legend(ncol=3, fontsize=8)
        axes[-1].set_xlabel("original video time (s)")
        fig.suptitle(identity + " | line: interpolated/smoothed; dots: raw | gaps remain missing")
        fig.tight_layout()
        fig.savefig(dest / "trajectory.png", dpi=110)
        plt.close(fig)
        # Original RGB with raw wrist dots and smoothed wrist rings.
        picks = np.unique(np.linspace(0, len(raw["t"]) - 1, 6).round().astype(int))
        sheet = Image.new("RGB", (768, 240 * len(picks)), "#18222b")
        for j, i in enumerate(picks):
            rgb = np.array(Image.open(registration / identity / f"capture/images/{i:06d}.jpg"))
            out = rgb.copy()
            q = int(np.argmin(abs(d["t"] - raw["t"][i])))
            A = padded_transform(rgb.shape[1::-1], raw["image_size"])
            K = np.linalg.inv(A) @ raw["intrinsics"][i]
            for side in range(2):
                for xyz, ring in [(d["raw_xyz"][i, side + 1], False), (d["xyz"][q, side + 1], True)]:
                    if not np.isfinite(xyz).all():
                        continue
                    C = d["camera"][q] if ring else raw["camera"][i]
                    p = (xyz - C[:3, 3]) @ C[:3, :3] @ K.T
                    if p[2] <= 0:
                        continue
                    uv = np.rint(p[:2] / p[2]).astype(int)
                    cv2.circle(out, tuple(uv), 9 if ring else 3, COLORS[side + 1], 2 if ring else -1, cv2.LINE_AA)
            sheet.paste(Image.fromarray(rgb).resize((384, 216)), (0, j * 240))
            sheet.paste(Image.fromarray(out).resize((384, 216)), (384, j * 240))
            ImageDraw.Draw(sheet).text(
                (5, j * 240 + 219), f"{raw['t'][i]:.3f}s | source / raw dots + smoothed rings", fill="white"
            )
        sheet.save(dest / "overlay.jpg", quality=93)
        camera_check = None
        temporal = cfg.get("motion", {}).get("temporal_camera_refinement")
        if temporal and identity in temporal["episodes"]:
            from ego_sim.geometry.camera_consistency import review_episode

            camera_check = review_episode(registration, identity, temporal, cfg)
        demo = RigidEpisode(scene / identity / "mjlab")
        renderer = None
        has_object = demo.cfg["object"]["shape"] != "none"
        object_pixels = 0
        physics = None
        try:
            chosen = np.flatnonzero(np.isfinite(d["xyz"][:, 1:]).all((1, 2)))
            index = int(chosen[len(chosen) // 2]) if len(chosen) else len(d["t"]) // 2
            demo.set_tracking(index, reference=True)
            demo.sim.forward()
            view = replace(
                demo.env.cfg.viewer, width=768, height=512, geom_group=(1, 1, 1, 0, 0, 1), site_group=(0,) * 6
            )
            renderer = OffscreenRenderer(demo.sim.mj_model, view, demo.scene)
            renderer.initialize()
            renderer.update(demo.sim.data)
            scn = renderer._renderer.scene
            for point, color in enumerate(COLORS):
                positions = d["xyz"][:, point]
                valid = np.flatnonzero(np.isfinite(positions).all(1))
                if len(valid) > 90:
                    valid = valid[np.linspace(0, len(valid) - 1, 90).astype(int)]
                for i in valid:
                    if scn.ngeom >= scn.maxgeom:
                        break
                    mujoco.mjv_initGeom(
                        scn.geoms[scn.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.008, 0.008, 0.008]),
                        positions[i],
                        np.eye(3).ravel(),
                        np.r_[np.array(color) / 255, 1.0],
                    )
                    # Custom display markers have no model segmentation ID.
                    # mjv_initGeom does not initialize these fields.
                    scn.geoms[scn.ngeom].segid = -1
                    scn.geoms[scn.ngeom].objid = -1
                    scn.ngeom += 1
            pixels = renderer.render().copy()
            Image.fromarray(pixels).save(dest / "native-overview.jpg", quality=94)
            if has_object:
                model = demo.sim.mj_model
                object_ids = [
                    i for i in range(model.ngeom) if (model.body(model.geom_bodyid[i]).name or "").startswith("object/")
                ]
                renderer._renderer.enable_segmentation_rendering()
                segmentation = renderer.render().copy()
                renderer._renderer.disable_segmentation_rendering()
                object_pixels = int(
                    (
                        (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(segmentation[..., 0], object_ids)
                    ).sum()
                )
                # Basic interaction check, separate from video reference playback.
                # Do not force a reference pose while stepping physics.
                pose = pose_vector(demo.episode["object"][0])
                pose[2] += 0.05
                demo.set_object(pose)
                demo.sim.forward()
                before = demo.observation()
                demo.prop.write_root_link_velocity_to_sim(demo.tensor([0.2, 0, 0, 0, 0, 0]))
                for _ in range(15):
                    demo.step()
                demo.sim.forward()
                after = demo.observation()
                colliders = int(np.count_nonzero(model.geom_contype[object_ids]))
                responded = bool(
                    np.isfinite(after).all() and np.linalg.norm(after[:2] - before[:2]) > 1e-4 and colliders > 0
                )
                physics = dict(
                    passed=responded,
                    colliders=colliders,
                    before=before.tolist(),
                    after=after.tolist(),
                    horizontal_displacement=float(np.linalg.norm(after[:2] - before[:2])),
                    scope="free rigid-body impulse response; not a grasp test",
                    reference_pose_forcing=False,
                )
            tiles.append((identity, pixels))
            if camera_check is not None:
                from ego_sim.geometry.camera_consistency import render_comparison

                camera_tiles.append(render_comparison(demo, registration, identity, dest / "camera-comparison.jpg"))
        finally:
            if renderer is not None:
                renderer.close()
            demo.env.close()
        valid = np.isfinite(d["xyz"]).all(-1)
        endpoint_ok = bool(d["t"][0] >= d["source_t"][0] - 1e-8 and d["t"][-1] <= d["source_t"][-1] + 1e-8)
        passed = bool(
            np.diff(d["t"]).min() > 0
            and valid[:, 0].all()
            and (valid[:, 1:].sum(0) > 0).all()
            and endpoint_ok
            and (not has_object or (object_pixels > 0 and physics["passed"]))
        )
        if camera_check is not None:
            passed = passed and camera_check["automatic_checks_passed"]
        held = [x["iou"] for x in (regrow.get("static_checks") or []) if x["held_out"]]
        rows.append(
            dict(
                summary,
                automatic_checks_passed=passed,
                endpoint_extrapolation=False,
                temporal_camera_check=camera_check,
                hand_scale_available=regrow.get("hand_scale_available", True),
                interactive_object_asset=has_object,
                object_visible_pixels=object_pixels,
                object_physics_check=physics,
                object_initialization_only=demo.cfg.get("object_motion") == "scene_initialization",
                head_proxy=True,
                metric_accuracy_verified=False,
                photo_anchors=regrow["anchors"],
                unverified_camera_samples=regrow["unverified_camera_frames"],
                held_out_support_iou_median=float(np.median(held)) if held else None,
                held_out_support_iou_min=float(np.min(held)) if held else None,
                trajectory_sha256=sha256(filtered / identity / "three-point.npz"),
            )
        )
        sections.append(
            f"<section><h2>{escape(identity)}</h2><p>有效输出帧（头/左/右）：{valid.sum(0).tolist()}；"
            f"相机约束较弱的源采样：{int(weak.sum())}/{len(weak)}（图中灰色区间）；长遮挡保留缺失。"
            f"交互物体：{'已有场景初始摆放，非本视频轨迹' if has_object else '未导出'}。</p>"
            f'<img src="{identity}/native-overview.'
            f'jpg"><img src="{identity}/trajectory.'
            'png"><details><summary>原图投影对照</summar'
            f'y><img src="{identity}/overlay.jpg">'
            "</details></section>"
        )
    canvas = Image.new("RGB", (768 * 2, 540 * ((len(tiles) + 1) // 2)), "#18222b")
    for i, (name, pixels) in enumerate(tiles):
        x, y = i % 2 * 768, i // 2 * 540
        canvas.paste(Image.fromarray(pixels), (x, y))
        ImageDraw.Draw(canvas).text((x + 5, y + 516), name, fill="white")
    if camera_tiles:
        camera_height = sum(round(im.height * canvas.width / im.width) for im in camera_tiles)
        joined = Image.new("RGB", (canvas.width, canvas.height + camera_height), "#18222b")
        joined.paste(canvas)
        offset = canvas.height
        for im in camera_tiles:
            im = im.resize((canvas.width, round(im.height * canvas.width / im.width)))
            joined.paste(im, (0, offset))
            offset += im.height
        canvas = joined
    canvas.save(output / "comparison.jpg", quality=94)
    report = dict(
        schema="ego_sim.motion_review.v1",
        episodes=rows,
        automatic_gates_passed=bool(videos) and all(x["automatic_checks_passed"] for x in rows),
        unavailable_episodes=unavailable,
        issues=[
            dict(
                code="hand_scale_unavailable",
                episode=r["id"],
                evidence=str(registration / "registration.json"),
                evidence_sha256=sha256(registration / "registration.json"),
                action=(
                    "Camera-only candidate retained; recover "
                    "source-to-scene hand scale before hand/contact "
                    "reconstruction."
                ),
            )
            for r in reg["episodes"]
            if r.get("status") == "camera_only"
        ],
        visual_review_required=True,
        scene=str(scene.resolve()),
        scope="three-point estimated trajectories and replay integrity; not ground-truth pose or grasp",
        delivery_claims=dict(
            three_point_trajectories=not unavailable
            and bool(videos)
            and all(min(r["valid_output_samples"]) > 0 for r in rows),
            metric_scale=False,
            dynamic_grasp=False,
        ),
        limitations=[
            "Head is the camera optical center proxy.",
            "Long hand occlusions remain NaN.",
            "Surface registration has ambiguous or weak intervals; per-frame evidence is retained.",
        ],
    )
    write_json(output / "review.json", report)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>三点轨迹重建</title>'
        "<style>body{font:16px/1.7 system-ui;"
        "max-width:1100px;margin:30px auto;"
        "background:#f3f6f8;color:#193046;"
        "padding:20px}section{background:white"
        ";padding:20px;margin:25px 0}img{max-w"
        "idth:100%}</style>"
        "<h1>新增视频 · 三点估计轨迹</h1><p>绿：头部相机代理；"
        "蓝：左手腕；橙：右手腕。原始 PTS，短缺口插值后平滑。轨迹光滑不表示几何"
        "准确；未见的手和未经约束的相机区间均保留状态。</p>"
        + "".join(
            f"<p>{escape(r['id'])}: 未配准，未生成共享坐标轨迹（{escape(r['reason'])}）。</p>" for r in unavailable
        )
        + "".join(sections)
    )
    print({"episodes": len(rows), "automatic_gates_passed": report["automatic_gates_passed"]}, flush=True)


def _main_default():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    for action, args in [
        ("register", ["request", "inference", "output"]),
        ("smooth", ["request", "registration", "output"]),
        ("export", ["request", "registration", "filtered", "output"]),
    ]:
        q = s.add_parser(action)
        for key in args:
            q.add_argument(key, type=Path)
    args = vars(p.parse_args())
    action = args.pop("action")
    globals()[action](**args)


def _main_review():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["request", "registration", "filtered", "scene", "output"]:
        p.add_argument(name, type=Path)
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "review":
        sys.argv.pop(1)
        _main_review()
    else:
        _main_default()
