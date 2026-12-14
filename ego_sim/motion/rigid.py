"""Known-shape motion from silhouettes and fixed cameras; cylinders do not constrain axial spin."""

import argparse
import csv
from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, scene_assets, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.filtering import filter_positions, pose_interpolation
from ego_sim.motion.playback import camera_at_times
from ego_sim.perception.texture import padded_transform


def cached_observations(request, output):
    """Reuse a verified observation cache."""
    from ego_sim.motion.observations import (
        SEED_SETTINGS,
        observe,
        source_files,
        verify_image_observation_reuse,
        verify_segmentation_settings,
    )

    cfg = read_json(request)
    cached = cfg["rigid_motion"].get("cached_observations")
    if not cached:
        root = output / ("raw" if cfg["rigid_motion"].get("occlusion_refinement") else "data")
        observe(request, root)
        if cfg["rigid_motion"].get("occlusion_refinement"):
            from ego_sim.motion.occlusion import refine

            refine(request, root, output / "data")
        return
    root = Path(cached)
    report = read_json(root / "observations.json")
    if report["status"] != "complete":
        raise ValueError("Cached observation inputs are incomplete")
    for part, expected in report.get("parts", {}).items():
        if sha256(Path(part) / "observations.json") != expected:
            raise ValueError("Cached observation part changed")
    original_path = Path(cfg["rigid_motion"].get("observation_request", root / "request.json"))
    if sha256(original_path) != report["request_sha256"]:
        raise ValueError("Cached request identity differs")
    original = read_json(original_path)
    verify_segmentation_settings(cfg, original)
    reuse_contract = None
    if report["source_sha256"] != source_files(cfg):
        reuse_contract = verify_image_observation_reuse(cfg, original, report)
    keys = [*SEED_SETTINGS, "checkpoint"]
    if any(original["rigid_motion"].get(k) != cfg["rigid_motion"].get(k) for k in keys):
        raise ValueError("Cached segmentation configuration differs")
    expected = {v["id"] for v in cfg["videos"]}
    if expected != {r["id"] for r in report["episodes"]}:
        raise ValueError("Cached episode set differs")
    for row in report["episodes"]:
        if sha256(root / row["id"] / "masks.npz") != row["masks_sha256"]:
            raise ValueError("Cached masks changed")
        for name, expected_hash in row.get("rgb_sha256", {}).items():
            if sha256(root / row["id"] / "images" / name) != expected_hash:
                raise ValueError("Cached source RGB changed")
    output.mkdir(parents=True, exist_ok=False)
    if reuse_contract:
        write_json(output / "image-input-reuse.json", reuse_contract)
    if cfg["rigid_motion"].get("occlusion_refinement"):
        from ego_sim.motion.occlusion import refine

        refine(request, root, output / "data")
    else:
        (output / "data").symlink_to(root.resolve(), target_is_directory=True)
    write_json(
        output / "reuse.json",
        dict(
            source=str(root.resolve()),
            sha256=sha256(root / "observations.json"),
            verified=True,
            target_masks_reused=True,
            occlusion_refined=bool(cfg["rigid_motion"].get("occlusion_refinement")),
            image_input_contract_sha256=sha256(output / "image-input-reuse.json") if reuse_contract else None,
        ),
    )


def silhouette_row(mask, human, C, K):
    """Build contour and visibility features from one mask."""
    y, x = np.nonzero(mask)
    extent = max(np.ptp(x), np.ptp(y))
    dist = cv2.distanceTransform((~human).astype("uint8"), cv2.DIST_L2, 5)
    contour = mask_contour(mask)
    allow = cv2.dilate((mask | human).astype("uint8"), np.ones((3, 3), np.uint8))
    cropped = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    interior = (
        (contour[:, 0] > 2)
        & (contour[:, 0] < mask.shape[1] - 3)
        & (contour[:, 1] > 2)
        & (contour[:, 1] < mask.shape[0] - 3)
    )
    return dict(
        camera=C,
        K=K,
        mask=mask,
        human=human,
        distance=cv2.distanceTransform(1 - allow, cv2.DIST_L2, 5),
        contour=contour.astype(float),
        contour_unoccluded=(dist[contour[:, 1], contour[:, 0]] > 3) & interior,
        extent=float(extent),
        outside_image_penalty=0 if cropped else 60,
        cropped=cropped,
        gap=float(np.quantile(dist[mask], 0.1)) / max(extent, 1),
    )


def observation_rows(cfg, identity, observations):
    """Associate silhouettes with their calibrated cameras."""
    from ego_sim.motion import frozen_sources

    settings = cfg["rigid_motion"]
    folder = frozen_sources.image_folder(cfg, identity, observations)
    raw = frozen_sources.samples(cfg, identity)
    masks = read_npz(observations / identity / "masks.npz")
    episode = read_npz(Path(cfg["baseline_scene"]) / identity / "mjlab/episode.npz")
    cameras = camera_at_times(episode["t"], episode["camera"], np.clip(raw["t"], episode["t"][0], episode["t"][-1]))
    rows = []
    for i, (mask, human, C) in enumerate(zip(masks["masks"], masks["human"], cameras, strict=False)):
        if mask.sum() < 20:
            continue
        A = padded_transform(mask.shape[::-1], raw["image_size"])
        K = np.linalg.inv(A) @ raw["intrinsics"][i]
        if settings.get("pose_fitter") == "foundationpose" or frozen_sources.enabled(cfg):
            from ego_sim.perception.texture import source_camera_transform

            scene = read_json(Path(cfg["baseline_scene"]) / identity / "mjlab/scene.json")
            A = source_camera_transform(
                mask.shape[::-1], tuple(episode["image_size"]), scene.get("replay", {}).get("source_preprocessing")
            )
            Ks = episode.get("intrinsics_per_frame", np.broadcast_to(episode["intrinsics"], (len(episode["t"]), 3, 3)))
            K = np.linalg.solve(
                A,
                np.array(
                    [np.interp(raw["t"][i], episode["t"], Ks[:, r, c]) for r in range(3) for c in range(3)]
                ).reshape(3, 3),
            )
        rows.append(
            dict(
                silhouette_row(mask, human, C, K),
                index=i,
                time=float(raw["t"][i]),
                image=str(folder / f"{i:06d}.jpg"),
                camera_status=str(raw["camera_status"][i]),
                held_out=bool(raw["held_out"][i]),
            )
        )
    return rows, raw, episode


def minimum_silhouette_iou(settings):
    """Validate the configured silhouette threshold."""
    value = float(settings.get("min_silhouette_iou", 0.72))
    if not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError("Invalid min_silhouette_iou")
    return value


def fit_cylinder(row, radius, height, previous=None):
    """Fit an upright cylinder to a visible contour."""
    base = cylinder(radius, height)
    C, K = row["camera"], row["K"]
    y, x = np.nonzero(row["mask"])
    uv = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, 1.0])
    ray = np.linalg.solve(K, uv)
    unit = C[:3, 3] + C[:3, :3] @ ray
    poly = silhouette(base + unit, C, K)
    depth = max(np.ptp(poly, axis=0)) / row["extent"]
    center = C[:3, 3] + C[:3, :3] @ ray * depth

    # Upright pose is an initialization/weak axis prior, not a support snap.
    def vertices(v):
        return base @ Rotation.from_rotvec([v[3], v[4], 0]).as_matrix().T + v[:3]

    def residual(v):
        p = (v[:3] - C[:3, 3]) @ C[:3, :3]
        return np.r_[residual_shape(row, vertices(v)), v[3:] * 0.12, max(0.0, 0.05 - p[2]) * 100]

    upright = least_squares(lambda p: residual(np.r_[p, 0.0, 0.0]), center, loss="soft_l1", diff_step=1e-4, max_nfev=70)
    initial = np.r_[upright.x, 0.0, 0.0]
    opt = least_squares(
        residual,
        initial,
        loss="soft_l1",
        diff_step=1e-4,
        max_nfev=100,
        bounds=(np.r_[initial[:3] - 0.8, -1.5, -1.5], np.r_[initial[:3] + 0.8, 1.5, 1.5]),
    )
    options = [initial, opt.x]
    if previous is not None:
        r = np.clip(Rotation.from_matrix(previous[:3, :3]).as_rotvec()[:2], -1.49, 1.49)
        # Foreshortened far silhouettes can have a bad size-based depth start.
        # A previous visual fit supplies a second initialization, not a tether.
        for position in [upright.x, previous[:3, 3]]:
            seed = np.r_[position, r]
            trial = least_squares(
                residual,
                seed,
                loss="soft_l1",
                diff_step=1e-4,
                max_nfev=80,
                bounds=(np.r_[position - 0.8, -1.5, -1.5], np.r_[position + 0.8, 1.5, 1.5]),
            )
            options.append(trial.x)
    values = []
    for v in options:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec([v[3], v[4], 0]).as_matrix()
        pose[:3, 3] = v[:3]
        values.append((mask_iou(row, pose, radius, height), pose))
    iou, pose = max(values, key=lambda x: x[0])
    return pose, iou


def absolute_jacobian(function, point, steps):
    """Use central differences: relative steps at zero disappear in float32 image geometry."""
    columns = []
    for i, step in enumerate(steps):
        delta = np.zeros(len(point))
        delta[i] = step
        columns.append((function(point + delta) - function(point - delta)) / (2 * step))
    return np.stack(columns, axis=1)


def cylinder_axis_seeds(row, original):
    """Image major axis supplies hypotheses, never a recovered depth direction."""
    seeds = [original]
    y, x = np.nonzero(row["mask"])
    pixels = np.c_[x, y]
    _, vectors = np.linalg.eigh(np.cov(pixels.T))
    major = vectors[:, -1]
    # Three camera-depth hypotheses, both image-axis signs are equivalent for a
    # cylinder. Canonical positive world-z avoids an unnecessary pi rotation.
    for depth in [-0.8, 0.0, 0.8]:
        axis = row["camera"][:3, :3] @ np.r_[major * np.sqrt(1 - depth**2), depth]
        if axis[2] < 0:
            axis = -axis
        cross = np.cross([0.0, 0.0, 1.0], axis)
        norm = np.linalg.norm(cross)
        r = cross / max(norm, 1e-12) * np.arctan2(norm, axis[2])
        seed = original.copy()
        seed[3:] = r[:2]
        seeds.append(seed)
    return seeds


def fit_cylinder_multistart(row, radius, height, previous=None, settings=None):
    """Occlusion-aware image fit with absolute Jacobians and axis hypotheses."""
    settings = settings or {}
    pose, score = fit_cylinder(row, radius, height, previous)
    if score >= settings.get("refine_below_iou", 0.90):
        return pose, score
    base = cylinder(radius, height)
    C = row["camera"]
    initial = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_rotvec()[:2]]

    def residual(v):
        points = base @ Rotation.from_rotvec([v[3], v[4], 0]).as_matrix().T + v[:3]
        depth = ((v[:3] - C[:3, 3]) @ C[:3, :3])[2]
        return np.r_[residual_shape(row, points), v[3:] * 0.12, max(0.0, 0.05 - depth) * 100]

    steps = np.array([settings.get("translation_step_m", 0.0001)] * 3 + [settings.get("angle_step_rad", 0.002)] * 2)
    bounds = (np.r_[initial[:3] - 0.8, -np.pi, -np.pi], np.r_[initial[:3] + 0.8, np.pi, np.pi])
    for seed in cylinder_axis_seeds(row, initial):
        result = least_squares(
            residual,
            seed,
            jac=lambda x: absolute_jacobian(residual, x, steps),
            loss="soft_l1",
            bounds=bounds,
            max_nfev=settings.get("max_nfev", 100),
        )
        candidate = np.eye(4)
        candidate[:3, 3] = result.x[:3]
        candidate[:3, :3] = Rotation.from_rotvec([*result.x[3:], 0]).as_matrix()
        value = mask_iou(row, candidate, radius, height)
        if value > score:
            pose, score = candidate, value
    return pose, score


def fit_stationary_groups(rows, radius, height, assets, minimum_iou):
    """Fit fixed support poses from training silhouettes and the actual containing support."""
    groups = []
    group = []
    for i, row in enumerate(rows):
        eligible = not row["held_out"] and row["gap"] > 0.2
        if eligible:
            if group and row["time"] - rows[group[-1]]["time"] > 1.1:
                groups.append(group)
                group = []
            group.append(i)
        elif not row["held_out"] and group:
            groups.append(group)
            group = []
    if group:
        groups.append(group)
    reports = []
    tables = [a for a in assets if a.get("kind") == "training_table"]
    for ids in groups:
        if len(ids) < 3:
            continue
        anchors = [i for i in ids if rows[i].get("accepted", False)]
        if len(anchors) < 3:
            continue
        start, end = rows[ids[0]]["time"], rows[ids[-1]]["time"]
        checks = [r for r in rows if r["held_out"] and start <= r["time"] <= end and r["gap"] > 0.2]
        if not checks:
            continue
        center = np.median([rows[i]["pose"][:3, 3] for i in anchors], axis=0)
        table_id, _ = containing_table(center, radius, tables)
        if table_id is None:
            continue
        table = next(a for a in tables if a["id"] == table_id)
        z = table["position"][2] + height / 2
        if abs(center[2] - z) > 0.12:
            continue
        fit = least_squares(
            lambda xy, ids=ids, z=z: np.concatenate(
                [residual_shape(rows[i], cylinder(radius, height) + [*xy, z]) for i in ids]
            ),
            center[:2],
            loss="soft_l1",
            diff_step=1e-4,
            max_nfev=100,
        )
        pose = np.eye(4)
        pose[:3, 3] = [*fit.x, z]
        # At tiny silhouettes the dilated boundary objective has local minima.
        # Select a bounded coarse/fine XY hypothesis using TRAINING IoU only;
        # held-out frames are evaluated once, after the position is fixed.
        best = float(np.mean([mask_iou(rows[i], pose, radius, height) for i in ids]))
        for origin, span, steps in [(center[:2], 2 * radius, 9), (None, radius / 2, 5)]:
            origin = pose[:2, 3].copy() if origin is None else origin
            for dx in np.linspace(-span, span, steps):
                for dy in np.linspace(-span, span, steps):
                    candidate = np.eye(4)
                    candidate[:3, 3] = [*(origin + [dx, dy]), z]
                    if containing_table(candidate[:3, 3], radius, tables)[0] != table_id:
                        continue
                    score = float(np.mean([mask_iou(rows[i], candidate, radius, height) for i in ids]))
                    if score > best:
                        best = score
                        pose = candidate
        training = [mask_iou(rows[i], pose, radius, height) for i in ids]
        validation = [mask_iou(r, pose, radius, height) for r in checks]
        inside, _ = containing_table(pose[:3, 3], radius, tables)
        accepted = inside == table_id and np.median(training) >= minimum_iou and min(validation) >= 0.65
        reports.append(
            dict(
                start=start,
                end=end,
                fit_indices=[rows[i]["index"] for i in ids],
                validation_indices=[r["index"] for r in checks],
                training_iou=training,
                validation_iou=validation,
                accepted=bool(accepted),
                support=table_id,
                pose=pose.tolist(),
            )
        )
        if accepted:
            for i in ids:
                iou = mask_iou(rows[i], pose, radius, height)
                rows[i].update(
                    pose=pose.copy(),
                    accepted=True,
                    state="stationary_multiview_fit" if iou >= minimum_iou else "inferred_stationary_gap",
                    iou=iou,
                )
    return reports


def interpolate_objects(times, poses, query, max_gap=0.65, sigma=0.06):
    """Resample supported object estimates and mark missing intervals."""
    valid = np.isfinite(poses).all((1, 2))
    ids = np.flatnonzero(valid)
    result = np.full((len(query), 4, 4), np.nan)
    states = np.full(len(query), "missing", dtype="<U32")
    filt = filter_positions(times, poses[:, :3, 3], query, max_gap=max_gap, sigma=sigma, max_speed=3.0)
    ids = np.flatnonzero(filt["source_valid"])
    for group in np.split(ids, np.flatnonzero(np.diff(times[ids]) > max_gap) + 1):
        if not len(group):
            continue
        chosen = np.flatnonzero((query >= times[group[0]] - 1e-8) & (query <= times[group[-1]] + 1e-8))
        if len(group) == 1:
            chosen = chosen[np.isclose(query[chosen], times[group[0]], atol=1e-6, rtol=0)]
        if not len(chosen):
            continue
        if len(group) == 1:
            result[chosen] = poses[group[0]]
        else:
            result[chosen] = pose_interpolation(times[group], poses[group], query[chosen])
        result[chosen, :3, 3] = filt["values"][chosen]
        states[chosen] = "interpolated"
        exact = np.min(abs(query[chosen, None] - times[group]), axis=1) < 1e-6
        states[chosen[exact]] = "silhouette_fit"
    return result, states, filt


def persist_stationary_out_of_view(track, states, episode, stationary, rows, radius, height):
    """Extend stationary poses only outside visibility; never fill missing visible evidence."""
    phases = [p for p in stationary if p["accepted"]]
    if not phases:
        return 0
    filled = 0
    w, h = episode["image_size"]
    Ks = episode.get("intrinsics_per_frame", np.tile(episode["intrinsics"], (len(track), 1, 1)))
    for initial, phase in [
        (True, min(phases, key=lambda p: p.get("start", p["end"]))),
        (False, max(phases, key=lambda p: p["end"])),
    ]:
        pose = np.asarray(phase["pose"])
        center = pose[:3, 3]
        boundary = phase.get("start", phase["end"]) if initial else phase["end"]

        def beyond(t, boundary=boundary, initial=initial):
            return t < boundary if initial else t > boundary

        evidence = [r for r in rows if beyond(r["time"])]
        if any(r["gap"] < 0.15 for r in evidence):
            continue
        if any(r["accepted"] and np.linalg.norm(r["pose"][:3, 3] - center) > radius for r in evidence):
            continue
        points = cylinder(radius, height) @ pose[:3, :3].T + center
        for i in np.flatnonzero(beyond(episode["t"]) & ~np.isfinite(track).all((1, 2))):
            C = episode["camera"][i]
            local = (points - C[:3, 3]) @ C[:3, :3]
            uvz = local @ Ks[i].T
            uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-8)
            outside = (
                (local[:, 2] <= 0).all()
                or (uv[:, 0] < 0).all()
                or (uv[:, 0] >= w).all()
                or (uv[:, 1] < 0).all()
                or (uv[:, 1] >= h).all()
            )
            if outside:
                track[i] = pose
                states[i] = "inferred_stationary_head" if initial else "inferred_stationary_tail"
                filled += 1
    return filled


def fit(request, observations, output, initializations=None):
    """Fit rigid poses from the available silhouettes."""
    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    if settings.get("pose_fitter") == "foundationpose" and (
        settings.get("shape_backend") != "mesh" or initializations is None
    ):
        raise ValueError("FoundationPose fitting requires a mesh and bound pose initializations")
    if initializations is not None and settings.get("pose_fitter") != "foundationpose":
        raise ValueError("Declare pose_fitter=foundationpose when using these initializations")
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for video in cfg["videos"]:
        identity = video["id"]
        scene = read_json(base / identity / "mjlab/scene.json")
        size = scene["object"]["size_m"]
        mesh_backend = settings.get("shape_backend", "cylinder") == "mesh"
        mesh = read_npz(base / identity / "mjlab" / scene["object"]["asset_npz"]) if mesh_backend else None
        if not mesh_backend and (
            settings.get("shape_backend", "cylinder") != "cylinder" or not np.isclose(size[0], size[1])
        ):
            raise ValueError("This backend requires a known cylindrical asset; add a backend for other shapes")
        radius, height = size[0] / 2, size[2]
        rows, raw, episode = observation_rows(cfg, identity, observations)
        camera_seeds = None
        if initializations is not None:
            from ego_sim.motion.pose_initialization import load_initializations, world_pose

            camera_seeds = load_initializations(
                Path(initializations),
                request,
                observations,
                identity,
                raw,
                base / identity / "mjlab/episode.npz",
                base / identity / "mjlab" / scene["object"]["asset_npz"],
            )
        minimum = minimum_silhouette_iou(settings)
        previous = None
        for row in rows:
            row.update(accepted=False, state="missing")
            if row["held_out"]:
                continue
            backend = settings.get("pose_fitter", "legacy")
            if mesh_backend:
                seed = episode["object"][int(np.argmin(abs(episode["t"] - row["time"])))]
                extra = []
                if camera_seeds is not None and np.isfinite(camera_seeds[row["index"]]).all():
                    extra = [world_pose(row["camera"], camera_seeds[row["index"]])]
                pose, iou = fit_mesh(row, mesh, seed, previous, settings.get("pose_solver", {}), extra_seeds=extra)
            elif backend == "absolute_multistart":
                pose, iou = fit_cylinder_multistart(row, radius, height, previous, settings.get("pose_solver"))
            elif backend == "legacy":
                pose, iou = fit_cylinder(row, radius, height, previous)
            else:
                raise ValueError("Unknown cylinder pose fitter")
            accepted = iou >= minimum and np.isfinite(pose).all()
            row.update(
                pose=pose,
                iou=float(iou),
                accepted=bool(accepted),
                state="silhouette_fit" if accepted else "rejected_silhouette",
            )
            if accepted:
                previous = pose
            print(f"{identity} {row['index']}: IoU {iou:.3f} accepted={accepted}", flush=True)
        stationary = (
            [] if mesh_backend else fit_stationary_groups(rows, radius, height, params.get("assets", []), minimum)
        )
        poses = np.full((len(raw["t"]), 4, 4), np.nan)
        quality = np.zeros(len(raw["t"]))
        source_states = np.full(len(raw["t"]), "missing", dtype="<U32")
        for row in rows:
            if row["accepted"]:
                poses[row["index"]] = row["pose"]
                quality[row["index"]] = row["iou"]
                source_states[row["index"]] = row["state"]
        track, states, filtered = interpolate_objects(
            raw["t"], poses, episode["t"], settings.get("max_gap_s", 0.65), settings.get("smoothing_sigma_s", 0.06)
        )
        for phase in stationary:
            if not phase["accepted"]:
                continue
            inside = (episode["t"] >= phase["start"]) & (episode["t"] <= phase["end"])
            track[inside] = np.asarray(phase["pose"])
            states[inside] = "stationary_multiview_fit"
            nearest = np.abs(episode["t"][:, None] - raw["t"]).argmin(1)
            states[inside & (source_states[nearest] == "inferred_stationary_gap")] = "inferred_stationary_gap"
        persisted = persist_stationary_out_of_view(track, states, episode, stationary, rows, radius, height)
        validation_track, _, _ = interpolate_objects(raw["t"], poses, raw["t"], settings.get("max_gap_s", 0.65), 0)
        for row in rows:
            if row["held_out"]:
                pose = validation_track[row["index"]]
                valid = np.isfinite(pose).all()
                iou = (
                    (mesh_iou(row, pose, mesh) if mesh_backend else mask_iou(row, pose, radius, height))
                    if valid
                    else 0.0
                )
                row.update(pose=pose, iou=iou, state="held_out_interpolation", accepted=False)
        dest = output / identity
        dest.mkdir()
        np.savez_compressed(
            dest / "object-motion.npz",
            t=episode["t"],
            object=track,
            object_state=states,
            object_observed=states == "silhouette_fit",
            source_t=raw["t"],
            source_pose=poses,
            source_iou=quality,
            source_state=source_states,
            source_rejected=filtered["source_rejected"],
            source_camera_status=raw["camera_status"],
        )
        serial = [
            {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in row.items()
                if k
                in [
                    "index",
                    "time",
                    "pose",
                    "iou",
                    "accepted",
                    "state",
                    "camera_status",
                    "held_out",
                    "image",
                    "gap",
                    "cropped",
                ]
            }
            for row in rows
        ]
        write_json(
            dest / "fits.json",
            dict(
                rows=serial,
                stationary=stationary,
                radius=radius,
                height=height,
                shape="inherited visual mesh"
                if mesh_backend
                else "inherited closed cylinder mesh; no metric recalibration",
                axial_yaw="silhouette-constrained rotation around a bounded seed; ambiguous for symmetric geometry"
                if mesh_backend
                else "unobserved; canonical zero twist",
                camera="source camera trajectory fixed; no object-based camera adjustment",
            ),
        )
        finite = np.isfinite(track).all((1, 2))
        held = [r["iou"] for r in rows if r["held_out"]]
        accepted = [r["iou"] for r in rows if r["accepted"]]
        summary = dict(
            id=identity,
            frames=len(track),
            valid_frames=int(finite.sum()),
            coverage=float(finite.mean()),
            fitted_source_frames=int((quality > 0).sum()),
            held_out_frames=len(held),
            held_out_iou_median=float(np.median(held)) if held else 0.0,
            fitted_iou_median=float(np.median(accepted)) if accepted else 0.0,
            stationary_phases=sum(r["accepted"] for r in stationary),
            inferred_stationary_out_of_view_frames=persisted,
            motion_extent_m=np.ptp(track[finite, :3, 3], axis=0).tolist() if finite.any() else [0, 0, 0],
            dynamic_grasp_verified=False,
            metric_scale_measured=False,
        )
        reports.append(summary)
        write_json(output / "fitting.json", dict(episodes=reports, status="running"))
        # Full-size crops keep far-away cans inspectable in the contact sheet.
        picks = np.unique(np.linspace(0, len(rows) - 1, 12).round().astype(int))
        sheet = Image.new("RGB", (1280, 268 * 3), "#18222b")
        for cell, j in enumerate(picks):
            row = rows[j]
            rgb = np.array(Image.open(row["image"]))
            y, x = np.nonzero(row["mask"])
            if np.isfinite(row["pose"]).all():
                points = mesh["vertices"] if mesh_backend else cylinder(radius, height)
                poly = silhouette(points @ row["pose"][:3, :3].T + row["pose"][:3, 3], row["camera"], row["K"])
                cv2.polylines(
                    rgb, [np.rint(poly).astype(int)], True, (0, 245, 80) if row["accepted"] else (255, 180, 20), 2
                )
            left, t = max(0, x.min() - 60), max(0, y.min() - 60)
            r, b = min(rgb.shape[1], x.max() + 61), min(rgb.shape[0], y.max() + 61)
            tile = Image.fromarray(rgb[t:b, left:r])
            tile.thumbnail((320, 240))
            cx, cy = cell % 4 * 320, cell // 4 * 268
            sheet.paste(tile, (cx, cy))
            ImageDraw.Draw(sheet).text(
                (cx + 4, cy + 242),
                f"{identity} {row['time']:.2f}s {row['iou']:.2f} " + ("CHECK" if row["held_out"] else "FIT"),
                fill="white",
            )
        sheet.save(dest / "comparison.jpg", quality=94)
    write_json(
        output / "fitting.json", dict(episodes=reports, status="complete", observations=str(observations.resolve()))
    )


def export(request, fitted, output):
    """Write estimated object motion into a new scene."""
    import shutil

    from ego_sim.io import clone_episode, replace_episode

    cfg = read_json(request)
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    output.mkdir(parents=True, exist_ok=False)
    new = {v["id"] for v in cfg["videos"]}
    episodes = []
    for ep in params["episodes"]:
        identity = ep["id"]
        src = base / identity
        dst = output / identity
        scene = clone_episode(
            src / "mjlab",
            dst / "mjlab",
            references=("three-point.npz", "three-point.csv", "full-hand.npz", "full-hand.csv"),
        )
        if identity in new:
            motion = read_npz(fitted / identity / "object-motion.npz")
            old = read_npz(src / "mjlab/episode.npz")
            if not np.array_equal(old["t"], motion["t"]):
                raise ValueError("Object and accepted head/hand timeline differ")
            if not np.isfinite(motion["object"]).all((1, 2)).any():
                raise ValueError(f"{identity}: no recovered object poses")
            old.update({k: motion[k] for k in ["object", "object_state", "object_observed"]})
            replace_episode(dst / "mjlab", old)
            (dst / "mjlab/object-motion.npz").symlink_to((fitted / identity / "object-motion.npz").resolve())
            with (dst / "mjlab/object-motion.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time_s", "x", "y", "z", "qx", "qy", "qz", "qw", "state"])
                for t, pose, state in zip(motion["t"], motion["object"], motion["object_state"], strict=False):
                    quat = (
                        Rotation.from_matrix(pose[:3, :3]).as_quat() if np.isfinite(pose).all() else np.full(4, np.nan)
                    )
                    writer.writerow([t, *pose[:3, 3], *quat, state])
            scene.pop("object_initialization", None)
            scene["object_motion"] = "video_silhouette_estimate"
            scene["replay"]["notice"] = (
                "本视频 can 轮廓拟合与短缺口插值；轴向自转未恢复。头手轨迹保留，长遮挡为空；抓握动力学尚未验证。"
            )
            scene["provenance"].update(
                object_motion="per-video silhouettes, fixed accepted cameras, bounded interpolation",
                trajectories="accepted head/wrist estimates plus video-specific rigid-object motion estimates",
                object_placement="video-specific estimate; no old trajectory or wrist attachment",
                dynamic_grasp=False,
            )
            write_json(dst / "mjlab/scene.json", scene)
        episodes.append(
            dict(
                ep, scene=str((dst / "mjlab/scene.json").resolve()), trajectory_sha256=sha256(dst / "mjlab/episode.npz")
            )
        )
    write_json(output / "parameters.json", dict(params, episodes=episodes, rigid_motion=True))
    if (base / "hand-trajectories.json").exists():
        shutil.copy2(base / "hand-trajectories.json", output / "hand-trajectories.json")
    write_json(
        output / "export.json",
        dict(baseline=str(base), fitting=str(fitted.resolve()), episodes=sorted(new), dynamic_grasp=False),
    )


def cylinder(radius, height):
    """Sample points on a cylindrical surface."""
    a = np.arange(64) * 2 * np.pi / 64
    ring = np.column_stack([radius * np.cos(a), radius * np.sin(a)])
    return np.concatenate([np.column_stack([ring, np.full(64, z)]) for z in [-height / 2, height / 2]])


def silhouette(vertices, camera, K, samples=80):
    """Project a convex silhouette into image coordinates."""
    local = (vertices - camera[:3, 3]) @ camera[:3, :3]
    uvz = local @ K.T
    uv = (uvz[:, :2] / np.maximum(uvz[:, 2:3], 0.01)).astype("float32")
    hull = cv2.convexHull(uv)[:, 0].astype(float)
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    query = np.linspace(0, cumulative[-1], samples, endpoint=False)
    ids = np.minimum(np.searchsorted(cumulative, query, side="right") - 1, len(hull) - 1)
    return hull[ids] + edges[ids] * ((query - cumulative[ids]) / np.maximum(lengths[ids], 1e-9))[:, None]


def mask_contour(mask):
    """Extract the mask boundary."""
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0]
    return contour[np.linspace(0, len(contour) - 1, 80).astype(int)]


def residual_shape(row, vertices):
    """Evaluate shape residuals outside occlusions."""
    contour = silhouette(vertices, row["camera"], row["K"], 96)
    outside = map_coordinates(
        row["distance"],
        [contour[:, 1], contour[:, 0]],
        order=1,
        mode="constant",
        cval=row.get("outside_image_penalty", 60),
    )
    # Fixed-size residual for finite differencing; only visible, non-hand boundaries constrain the reverse direction.
    back = cKDTree(contour).query(row["contour"])[0] * row["contour_unoccluded"]
    return np.r_[outside, back] / max(row["extent"] * 0.04, 1.0)


def mask_iou(row, pose, radius, height):
    """Score cylinder mask overlap."""
    points = cylinder(radius, height) @ pose[:3, :3].T + pose[:3, 3]
    poly = silhouette(points, row["camera"], row["K"], 96)
    mask = np.zeros_like(row["mask"], np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype("int32")], 1)
    visible = ~row["human"]
    a = mask.astype(bool)
    b = row["mask"]
    return float(((a & b) & visible).sum() / max(((a | b) & visible).sum(), 1))


def mesh_mask(row, pose, mesh):
    """Rasterize actual triangles; a mug handle opening is not a convex hull."""
    vertices = mesh["vertices"] @ pose[:3, :3].T + pose[:3, 3]
    local = (vertices - row["camera"][:3, 3]) @ row["camera"][:3, :3]
    projected = local @ row["K"].T
    faces = mesh["faces"][(local[mesh["faces"], 2] > 0.01).all(1)]
    pixels = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 0.01)).clip(-100000, 100000).astype("int32")
    triangles = pixels[faces]
    if len(triangles) > 5000:
        # Dense generated surfaces often project to the same integer triangle.
        # Deduplicate exact ordered triples, retaining OpenCV's edge rounding
        # and degenerate triangles. This changes neither geometry nor pixels.
        low = triangles.min(axis=(0, 1))
        width = int(triangles[:, :, 0].max()) - int(low[0]) + 1
        linear = (triangles[:, :, 1].astype("int64") - low[1]) * width + triangles[:, :, 0] - low[0]
        bits = max(1, int(linear.max()).bit_length())
        if bits * 3 <= 63:
            keys = (linear[:, 0] << (2 * bits)) | (linear[:, 1] << bits) | linear[:, 2]
            _, indices = np.unique(keys, return_index=True)
            triangles = triangles[indices]
        else:
            triangles = np.unique(triangles, axis=0)
    mask = np.zeros_like(row["mask"], dtype=np.uint8)
    # Fill separately: fillPoly on a list of overlapping triangles applies the
    # even-odd rule and incorrectly erases shared/interior regions.
    for triangle in triangles:
        cv2.fillConvexPoly(mask, triangle, 1)
    return mask.astype(bool)


def mesh_iou(row, pose, mesh):
    """Score the visible projected triangle mask."""
    predicted = mesh_mask(row, pose, mesh)
    visible = ~row["human"]
    target = row["mask"]
    return float(((predicted & target) & visible).sum() / max(((predicted | target) & visible).sum(), 1))


def fitting_vertices(mesh):
    """Cache a hull for the fitter's existing convex silhouette objective.

    Actual triangle masks and IoU always use the complete visual mesh.
    """
    if "_fitting_vertices" not in mesh:
        from scipy.spatial import ConvexHull, QhullError

        vertices = np.unique(mesh["vertices"], axis=0).astype(float)
        hull = vertices
        if len(vertices) > 5000:
            try:
                hull = vertices[np.sort(ConvexHull(vertices).vertices)]
            except QhullError:
                pass  # Flat/degenerate inputs retain the original path.
        mesh["_fitting_vertices"] = (vertices, hull)
    return mesh["_fitting_vertices"]


def projected_shape_vertices(row, pose, vertices, hull):
    """Project hull extremes only when the existing depth clamp is inactive."""
    points = hull @ pose[:3, :3].T + pose[:3, 3]
    camera = (points - row["camera"][:3, 3]) @ row["camera"][:3, :3]
    depth = camera @ row["K"][2]
    # Perspective projection preserves convexity in this half-space. With the
    # denominator clamp active, an interior vertex can become an extreme point.
    if np.all(depth >= 0.01):
        return points
    return vertices @ pose[:3, :3].T + pose[:3, 3]


def image_pose_seed(row, vertices, rotation, hull_vertices=None):
    """Initialize translation from observed pixels and known shape extent, without using hands."""
    y, x = np.nonzero(row["mask"])
    C, K = row["camera"], row["K"]
    ray = np.linalg.solve(K, [(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, 1.0])
    center = (vertices.min(0) + vertices.max(0)) / 2
    depth = max(1.0, 4 * np.linalg.norm(np.ptp(vertices, axis=0)))
    T = np.eye(4)
    T[:3, :3] = rotation
    for _ in range(3):
        T[:3, 3] = C[:3, 3] + C[:3, :3] @ ray * depth - rotation @ center
        points = (
            vertices @ rotation.T + T[:3, 3]
            if hull_vertices is None
            else projected_shape_vertices(row, T, vertices, hull_vertices)
        )
        hull = silhouette(points, C, K)
        depth *= max(np.ptp(hull, axis=0)) / row["extent"]
    T[:3, 3] = C[:3, 3] + C[:3, :3] @ ray * depth - rotation @ center
    return T


def fit_mesh(row, mesh, seed, previous=None, settings=None, extra_seeds=()):
    """Fit SE(3) from images; a declared/reference pose only initializes search."""
    settings = settings or {}
    vertices, hull_vertices = fitting_vertices(mesh)
    from ego_sim.motion.pose_initialization import rigid_matrix

    extras = [rigid_matrix(p) for p in extra_seeds]
    if not np.isfinite(seed).all():
        if not extras:
            raise ValueError("Mesh fitting requires a finite declared pose initialization")
        seed = extras[0]
    bound = settings.get("translation_bound_m", 0.25)
    angle = settings.get("rotation_bound_rad", 0.65)
    choices = []
    initializations = [seed] + ([previous] if previous is not None else []) + extras
    initializations.append(
        image_pose_seed(row, vertices, (previous if previous is not None else seed)[:3, :3], hull_vertices)
    )
    _, size, degrees = cv2.minAreaRect(row["contour"].astype("float32"))
    angle_image = np.deg2rad(degrees + (90 if size[0] < size[1] else 0))
    image_rotation = row["camera"][:3, :3] @ Rotation.from_euler("z", angle_image).as_matrix()
    initializations.append(image_pose_seed(row, vertices, image_rotation, hull_vertices))
    for initial in initializations:

        def pose(x, *, initial=initial):
            T = np.eye(4)
            T[:3, :3] = Rotation.from_rotvec(x[3:]).as_matrix() @ initial[:3, :3]
            T[:3, 3] = initial[:3, 3] + x[:3]
            return T

        def residual(x):
            T = pose(x)
            points = projected_shape_vertices(row, T, vertices, hull_vertices)
            z = ((T[:3, 3] - row["camera"][:3, 3]) @ row["camera"][:3, :3])[2]
            return np.r_[residual_shape(row, points), x[3:] * 0.12, max(0.0, 0.05 - z) * 100]

        fit = least_squares(
            residual,
            np.zeros(6),
            jac=lambda x: absolute_jacobian(residual, x, [0.0002] * 3 + [0.001] * 3),
            bounds=([-bound] * 3 + [-angle] * 3, [bound] * 3 + [angle] * 3),
            loss="soft_l1",
            max_nfev=settings.get("max_evaluations", 90),
        )
        for T in [initial, pose(fit.x)]:
            choices.append((mesh_iou(row, T, mesh), T))
    iou, T = max(choices, key=lambda x: x[0])
    return T, iou


def containing_table(position, radius, assets):
    """Find the support containing a candidate object center."""
    for a in assets:
        if a["kind"] != "training_table":
            continue
        local = (np.asarray(position) - a["position"]) @ Rotation.from_euler("z", a["yaw"]).as_matrix()
        p = a["parameters"]
        margins = np.array([p["length"] / 2, p["depth"] / 2]) - np.abs(local[:2]) - radius
        if np.all(margins > 0):
            return a["id"], float(margins.min())
    return None, None


def unchanged_arrays(before, after, excluding=()):
    """Check preservation of all non-excluded observation arrays."""
    result = {}
    for key, value in before.items():
        if key in excluding:
            continue
        result[key] = key in after and np.array_equal(value, after[key], equal_nan=value.dtype.kind in "fc")
    return result


def review(request, observations, fitted, scene, output):
    """Compare estimated object motion against native rendering and held masks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.perception.texture import padded_transform
    from ego_sim.viewer.rendering import update_camera
    from ego_sim.viewer.scene import pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    base = Path(cfg["baseline_scene"])
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    tiles = []
    sections = []
    reports = read_json(fitted / "fitting.json")["episodes"]
    for video in cfg["videos"]:
        identity = video["id"]
        dest = output / identity
        dest.mkdir()
        d = read_npz(scene / identity / "mjlab/episode.npz")
        before = read_npz(base / identity / "mjlab/episode.npz")
        motion = read_npz(fitted / identity / "object-motion.npz")
        fits = read_json(fitted / identity / "fits.json")
        masks = read_npz(observations / identity / "masks.npz")
        summary = next(r for r in reports if r["id"] == identity)
        preservation = unchanged_arrays(before, d, ["object", "object_observed", "object_state"])
        oldcfg = read_json(base / identity / "mjlab/scene.json")
        newcfg = read_json(scene / identity / "mjlab/scene.json")

        def asset_identity(model, folder):
            import copy

            model = copy.deepcopy(model)
            for obj in scene_assets(model):
                if obj.get("asset_npz"):
                    obj["asset_npz"] = sha256(folder / obj["asset_npz"])
            if model.get("background_asset_npz"):
                model["background_asset_npz"] = sha256(folder / model["background_asset_npz"])
            return {k: model.get(k) for k in ["object", "physical_scene", "background_asset_npz"]}

        assets_preserved = asset_identity(oldcfg, base / identity / "mjlab") == asset_identity(
            newcfg, scene / identity / "mjlab"
        )
        # Hold-out source samples were never fitted by the motion optimizer.
        held = [r for r in fits["rows"] if r["held_out"]]
        picks = np.unique(np.linspace(0, len(held) - 1, min(8, len(held))).round().astype(int)) if held else []
        checks = [held[i] for i in picks]
        if not checks:
            raise ValueError("Require independent temporal validation frames")
        demo = RigidEpisode(scene / identity / "mjlab")
        renderer = None
        checks_out = []
        sheet = Image.new("RGB", (1152, 250 * len(checks)), "#18222b")
        try:
            model = demo.sim.mj_model
            for g in range(model.ngeom):
                if (model.body(int(model.geom_bodyid[g])).name or "").startswith(("left_", "right_")):
                    model.geom_group[g] = 4
            w, h = map(int, d["image_size"])
            view = replace(
                demo.env.cfg.viewer,
                width=w,
                height=h,
                geom_group=(1, 1, int(demo.cfg.get("render_background_mesh", True)), 0, 0, 1),
                site_group=(0,) * 6,
            )
            renderer = OffscreenRenderer(model, view, demo.scene)
            renderer._model.vis.quality.offsamples = 0
            renderer.initialize()
            object_ids = [
                g
                for g in range(model.ngeom)
                if (model.body(int(model.geom_bodyid[g])).name or "").startswith("object/")
            ]
            for j, row in enumerate(checks):
                i = row["index"]
                q = int(np.argmin(abs(d["t"] - row["time"])))
                valid = np.isfinite(d["object"][q]).all()
                demo.set_tracking(q, reference=True)
                demo.set_camera(d["camera"][q])
                if valid:
                    demo.set_object(pose_vector(d["object"][q]))
                else:
                    demo.set_object(np.array([0, 0, 10, 1, 0, 0, 0]))
                demo.sim.forward()
                update_camera(renderer, d, q)
                renderer.update(demo.sim.data, camera="head/ego")
                pixels = renderer.render().copy()
                renderer._renderer.enable_segmentation_rendering()
                labels = renderer.render().copy()
                renderer._renderer.disable_segmentation_rendering()
                predicted = (labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(labels[..., 0], object_ids)
                source = np.array(Image.open(row["image"]))
                A = padded_transform(source.shape[1::-1], [w, h])
                source = cv2.warpPerspective(source, A, (w, h))
                target = cv2.warpPerspective(masks["masks"][i].astype("uint8"), A, (w, h), flags=cv2.INTER_NEAREST) > 0
                human = cv2.warpPerspective(masks["human"][i].astype("uint8"), A, (w, h), flags=cv2.INTER_NEAREST) > 0
                union = ((predicted | target) & ~human).sum()
                iou = float(((predicted & target) & ~human).sum() / max(union, 1))
                overlay = source.copy()
                overlay[predicted] = (overlay[predicted] * 0.45 + np.array([20, 245, 90]) * 0.55).astype("uint8")
                for x, rgb in enumerate([source, pixels, overlay]):
                    sheet.paste(Image.fromarray(rgb).resize((384, 224)), (x * 384, j * 250))
                ImageDraw.Draw(sheet).text(
                    (5, j * 250 + 226),
                    (
                        f"{identity} {row['time']:.3f}s | source / "
                        f"native / overlay | held-out IoU {iou:.3f} "
                        f"| valid {valid}"
                    ),
                    fill="white",
                )
                checks_out.append(
                    dict(
                        source_index=i,
                        source_time=row["time"],
                        output_frame=q,
                        output_time=float(d["t"][q]),
                        native_iou=iou,
                        pose_valid=bool(valid),
                        object_pixels=int(predicted.sum()),
                        camera_status=row["camera_status"],
                    )
                )
            valid_ids = np.flatnonzero(np.isfinite(d["object"]).all((1, 2)))
            middle = int(valid_ids[len(valid_ids) // 2])
            demo.set_tracking(middle, reference=True)
            demo.set_object(pose_vector(d["object"][middle]))
            demo.sim.forward()
            renderer.update(demo.sim.data)
            scn = renderer._renderer.scene
            for k in valid_ids[np.linspace(0, len(valid_ids) - 1, min(120, len(valid_ids))).round().astype(int)]:
                if scn.ngeom >= scn.maxgeom:
                    break
                mujoco.mjv_initGeom(
                    scn.geoms[scn.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.006),
                    d["object"][k, :3, 3],
                    np.eye(3).ravel(),
                    np.array([0.92, 0.39, 0.78, 1.0]),
                )
                scn.geoms[scn.ngeom].segid = -1
                scn.geoms[scn.ngeom].objid = -1
                scn.ngeom += 1
            overview = renderer.render().copy()
            Image.fromarray(overview).save(dest / "native-overview.jpg", quality=94)
            # Separate free-physics smoke check; no reference forcing after kick.
            i = int(np.flatnonzero(np.isfinite(d["object"]).all((1, 2)))[0])
            demo.set_tracking(i, reference=True)
            demo.set_object(pose_vector(d["object"][i]))
            demo.sim.forward()
            before_physics = demo.observation()
            demo.prop.write_root_link_velocity_to_sim(demo.tensor([0.2, 0, 0, 0, 0, 0]))
            for _ in range(15):
                demo.step()
            demo.sim.forward()
            after_physics = demo.observation()
            distance = float(np.linalg.norm(after_physics[:2] - before_physics[:2]))
            colliders = int(np.count_nonzero(model.geom_contype[object_ids]))
            physics = dict(
                free_motion_response=bool(distance > 1e-5 and np.isfinite(after_physics).all() and colliders > 0),
                horizontal_displacement=distance,
                before=before_physics.tolist(),
                after=after_physics.tolist(),
                colliders=colliders,
                grasp_verified=False,
                reference_pose_forcing=False,
            )
        finally:
            if renderer is not None:
                renderer.close()
            demo.env.close()
        sheet.save(dest / "native-comparison.jpg", quality=94)
        fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        for k in range(3):
            ax[k].plot(d["t"], d["object"][:, k, 3], label="reference interpolation", color="#198d60")
            ax[k].scatter(
                motion["source_t"], motion["source_pose"][:, k, 3], s=7, label="fitted samples", color="#e89032"
            )
            ax[k].set_ylabel("XYZ"[k] + " (model m)")
            ax[k].grid(alpha=0.2)
        ax[0].legend()
        ax[-1].set_xlabel("source video seconds")
        fig.suptitle(identity + " | missing intervals remain empty")
        fig.tight_layout()
        fig.savefig(dest / "trajectory.png", dpi=120)
        plt.close(fig)
        median = float(np.median([r["native_iou"] for r in checks_out]))
        passed = (
            all(preservation.values())
            and assets_preserved
            and summary["coverage"] >= settings.get("min_coverage", 0.65)
            and summary["held_out_iou_median"] >= settings.get("min_validation_iou", 0.65)
            and median >= settings.get("min_native_iou", 0.60)
            and physics["free_motion_response"]
        )
        row = dict(
            summary,
            automatic_checks_passed=bool(passed),
            preserved_arrays=preservation,
            assets_preserved=assets_preserved,
            native_checks=checks_out,
            native_iou_median=median,
            physics=physics,
        )
        summaries.append(row)
        tile = sheet.crop((0, 0, 1152, 250))
        tile.paste(Image.fromarray(overview).resize((384, 224)), (384, 0))
        tiles.append((identity, tile))
        sections.append(
            f"<section><h2>{escape(identity)}</h2>"
            f"<p>覆盖 {summary['coverage']:.1%}；"
            f"时间留出原生 IoU 中位数 {median:.3f}；"
            "未测真实尺度，未验证抓握，轴向自转未观测。缺失区间保持空值。"
            f'</p><img src="{identity}/native-overv'
            f'iew.jpg"><img src="{identity}/native-'
            'comparison.jpg">'
            f'<img src="{identity}/trajectory.png"></section>'
        )
    new = {v["id"] for v in cfg["videos"]}
    retained = {}
    for ep in read_json(base / "parameters.json")["episodes"]:
        if ep["id"] not in new:
            retained[ep["id"]] = sha256(base / ep["id"] / "mjlab/episode.npz") == sha256(
                scene / ep["id"] / "mjlab/episode.npz"
            )
    canvas = Image.new("RGB", (1152, 250 * len(tiles)), "#18222b")
    for j, (_, tile) in enumerate(tiles):
        canvas.paste(tile, (0, j * 250))
    canvas.save(output / "comparison.jpg", quality=94)
    report = dict(
        schema="ego_sim.rigid_review.v1",
        episodes=summaries,
        retained_episodes=retained,
        automatic_gates_passed=all(r["automatic_checks_passed"] for r in summaries) and all(retained.values()),
        scene=str(scene.resolve()),
        visual_review_required=True,
        scope="video-specific known-shape motion estimates, not metric ground truth or dynamic grasp",
        limitations=[
            "Silhouette segmentation is estimated, not human-labelled ground truth.",
            (
                "Temporal holdouts validate interpolation; videos "
                "remain independently reconstructed, not blind "
                "generalization."
            ),
            "Monocular scale, weak camera intervals and axial spin remain uncertain.",
        ],
    )
    write_json(output / "review.json", report)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Can motion reconstruction</title>'
        "<style>body{font:16px/1.7 system-ui;"
        "max-width:1200px;margin:auto;backgrou"
        "nd:#f3f6f8;padding:24px}section{backg"
        "round:white;padding:20px;margin:24px "
        "0}img{max-width:100%}</style>"
        "<h1>新视频 · can 三维运动重建</h1><p>原图、原生 mjl"
        "ab、投影覆盖和 XYZ 轨迹。绿色是渲染物体；时间留出帧不参与位姿拟合。"
        "头手、背景及交互网格保持原版本。</p>" + "".join(sections)
    )
    print({"automatic_gates_passed": report["automatic_gates_passed"], "episodes": len(summaries)}, flush=True)


def _main_default():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    for action, args in [
        ("cached_observations", ["request", "output"]),
        ("fit", ["request", "observations", "output"]),
        ("export", ["request", "fitted", "output"]),
    ]:
        q = s.add_parser(action)
        for name in args:
            q.add_argument(name, type=Path)
        if action == "fit":
            q.add_argument("--initializations", type=Path)
    args = vars(p.parse_args())
    action = args.pop("action")
    globals()[action](**args)


def _main_review():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["request", "observations", "fitted", "scene", "output"]:
        p.add_argument(name, type=Path)
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "review":
        sys.argv.pop(1)
        _main_review()
    else:
        _main_default()
