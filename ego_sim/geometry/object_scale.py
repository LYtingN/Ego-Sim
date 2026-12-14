"""Fit one mesh scale from independent stationary silhouettes on a support plane."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ego_sim.geometry.generation import bound_file, geometry_digest, scale_binding
from ego_sim.geometry.support_plane import basis, regions
from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.frozen_sources import held_out_frames
from ego_sim.motion.playback import camera_at_times
from ego_sim.motion.rigid import mask_contour, mesh_iou, mesh_mask, minimum_silhouette_iou
from ego_sim.perception.texture import source_camera_transform


def support_pose(vertices, scale, upright, plane, xy, yaw):
    """Original mesh coordinates to world; lowest vertex lies on the plane."""
    origin, axes = basis(plane)
    local = vertices @ upright.T
    center = np.r_[(local.min(0)[:2] + local.max(0)[:2]) / 2, local[:, 2].min()]
    spin = Rotation.from_euler("z", yaw).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = axes @ spin @ upright
    pose[:3, 3] = origin + axes[:, :2] @ xy - axes @ spin @ center * scale
    return pose


def centroid_start(row, plane, height):
    """Estimate an initial position from image centroids."""
    origin, axes = basis(plane)
    y, x = np.nonzero(row["mask"] & ~row["human"])
    ray = row["camera"][:3, :3] @ np.linalg.solve(row["K"], [x.mean(), y.mean(), 1.0])
    denom = ray @ axes[:, 2]
    if abs(denom) < 1e-8:
        raise ValueError("Object centroid ray is parallel to support")
    distance = ((origin - row["camera"][:3, 3]) @ axes[:, 2] + height / 2) / denom
    if distance <= 0:
        raise ValueError("Object centroid ray does not meet forward support")
    point = row["camera"][:3, 3] + ray * distance
    return (point - origin) @ axes[:, :2]


def fit_uniform_scale(mesh, rows, plane, initial_size, upright, options=None):
    """One-dimensional log-scale search with per-recording in-plane pose fits."""
    options = options or {}
    vertices = np.asarray(mesh["vertices"], float)
    upright = np.asarray(upright, float)
    if (
        upright.shape != (3, 3)
        or not np.isfinite(upright).all()
        or not np.allclose(upright.T @ upright, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(upright), 1)
    ):
        raise ValueError("Declare a proper raw-mesh to upright rotation")
    size = np.ptp(vertices @ upright.T, axis=0)
    initial_size = np.asarray(initial_size, float)
    if (
        initial_size.shape != (3,)
        or not np.isfinite(initial_size).all()
        or np.any(initial_size <= 0)
        or np.any(size <= 0)
    ):
        raise ValueError("Scale initialization requires finite positive mesh and baseline extents")
    initial = float(np.median(initial_size / size))
    factors = options.get("scale_bounds_factors", [0.5, 2.0])
    if len(factors) != 2 or not 0 < factors[0] < 1 < factors[1]:
        raise ValueError("Scale bounds must bracket the baseline initialization")
    grid_count = int(options.get("scale_grid_points", 9))
    maxiter = int(options.get("pose_maxiter", 40))
    if grid_count < 3 or maxiter < 1:
        raise ValueError("Insufficient scale or pose search budget")
    groups = {}
    for row in rows:
        groups.setdefault((row["episode"], row["stationary_group"]), []).append(row)
    unit = float(max(initial_size))
    cache = {}
    trials = []

    def evaluate(log_scale):
        key = float(log_scale)
        if key in cache:
            return cache[key]
        scale = float(np.exp(key))
        scaled = dict(mesh, vertices=vertices * scale)
        fits = []
        for group in groups.values():
            start = np.mean([centroid_start(r, plane, scale * size[2]) for r in group], axis=0)

            def evaluate_pose(x, *, group=group, start=start):
                xy = start + unit * x[:2]
                pose = support_pose(vertices, scale, upright, plane, xy, x[2])
                origin, axes = basis(plane)
                scores = []
                for row in group:
                    polygons = row.get("support_polygons", [])
                    supported = not polygons or any(
                        cv2.pointPolygonTest(((p - origin) @ axes[:, :2]).astype("float32"), tuple(xy), False) >= 0
                        for p in polygons
                    )
                    scores.append(mesh_iou(row, pose, scaled) if supported else 0.0)
                return float(np.mean(scores)), pose, scores

            best = None
            for yaw in options.get("yaw_starts_rad", [0.0, np.pi / 2, np.pi, -np.pi / 2]):
                seed = np.array([0.0, 0.0, float(yaw)])
                # IoU is rasterized: Powell avoids finite-difference gradients that
                # vanish within a pixel. Keep the unoptimized seed as a candidate.
                opt = minimize(
                    lambda x: 1 - evaluate_pose(x)[0],
                    seed,
                    method="Powell",
                    options=dict(maxiter=maxiter, xtol=0.002, ftol=1e-5),
                    bounds=[(-2, 2), (-2, 2), (-2 * np.pi, 2 * np.pi)],
                )
                for x in [seed, opt.x]:
                    value = evaluate_pose(x)
                    if best is None or value[0] > best[0]:
                        best = value
            fits.extend((row, best[1], score) for row, score in zip(group, best[2], strict=False))
        score = float(np.mean([item[2] for item in fits]))
        cache[key] = (score, scale, fits)
        trials.append(dict(metres_per_unit=scale, mean_iou=score))
        return cache[key]

    limits = np.log(initial * np.asarray(factors))
    grid = np.linspace(*limits, grid_count)
    # A coarse scalar scan brackets the best region despite pixel plateaus.
    values = [evaluate(x)[0] for x in grid]
    best_index = int(np.argmax(values))
    lo, hi = grid[max(0, best_index - 1)], grid[min(grid_count - 1, best_index + 1)]
    minimize_scalar(
        lambda x: 1 - evaluate(x)[0], bounds=(lo, hi), method="bounded", options=dict(xatol=0.002, maxiter=32)
    )
    evaluate(np.log(initial))
    score, scale, fits = max(cache.values(), key=lambda x: x[0])
    results = []
    for row, pose, iou in fits:
        if iou <= 0:
            raise ValueError("Scale fit has no supported silhouette overlap; inspect source evidence")
        scaled = dict(mesh, vertices=vertices * scale)
        predicted = mesh_mask(row, pose, scaled) & ~row["human"]
        target = row["mask"] & ~row["human"]
        a, b = mask_contour(predicted), mask_contour(target)
        if not len(a) or not len(b):
            raise ValueError("Scale fit has no visible silhouette overlap; inspect source evidence")
        residual_px = float((cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2)
        center = (vertices.min(0) + vertices.max(0)) / 2 * scale
        camera_center = (pose[:3, :3] @ center + pose[:3, 3] - row["camera"][:3, 3]) @ row["camera"][:3, :3]
        metric_pixel = float(camera_center[2] / np.sqrt(row["K"][0, 0] * row["K"][1, 1]))
        points = vertices * scale @ pose[:3, :3].T + pose[:3, 3]
        origin, axes = basis(plane)
        results.append(
            dict(
                episode=row["episode"],
                source_frame=row["source_frame"],
                time=row["time"],
                stationary_group=row["stationary_group"],
                held_out=False,
                stationary_on_support=True,
                silhouette_iou=iou,
                contour_residual_px=residual_px,
                residual_m=residual_px * metric_pixel,
                support_gap_m=float(np.min((points - origin) @ axes[:, 2])),
                object_to_world=pose.tolist(),
            )
        )
    return dict(
        metres_per_unit=scale,
        initial_metres_per_unit=initial,
        initial_size_m=initial_size.tolist(),
        fitted_size_m=(size * scale).tolist(),
        mean_iou=score,
        observations=results,
        trials=trials,
        scale_bounds=(initial * np.asarray(factors)).tolist(),
        scale_at_bound=bool(
            np.isclose(scale, initial * factors[0], rtol=0.005) or np.isclose(scale, initial * factors[1], rtol=0.005)
        ),
        residual_definition=(
            "Symmetric silhouette boundary distance; metres approximate via fitted centre depth / focal length"
        ),
        upright_rotation=upright.tolist(),
        metric_scale_measured=False,
    )


def prepare_rows(cfg, base):
    """Prepare eligible image observations for metric fitting."""
    baseline = (base / cfg["baseline_scene"]).resolve()
    settings = cfg["scale_fit"]
    videos = {v["id"]: v for v in cfg["videos"]}
    if len(videos) != len(cfg["videos"]):
        raise ValueError("Duplicate scale-fitting video IDs")
    rows = []
    bindings = {}
    sequences = set()
    video_hashes = set()
    seen = set()
    initial_size = None
    baseline_splits = {}
    if (baseline / "parameters.json").exists():
        parameters = baseline / "parameters.json"
        bindings[str(parameters)] = sha256(parameters)
        baseline_splits = {e["id"]: e.get("split") for e in read_json(parameters)["episodes"]}
    for item in settings["observations"]:
        identity = item["episode"]
        video = videos[identity]
        if (
            video["split"] != "fit"
            or item.get("held_out") is not False
            or item.get("stationary_on_support") is not True
        ):
            raise ValueError("Scale fitting requires explicitly stationary, non-held-out fit frames")
        if baseline_splits.get(identity) not in {None, "fit"}:
            raise ValueError("Frozen validation recording cannot be relabeled for scale fitting")
        video_path = bound_file(video, base)
        bindings[str(video_path)] = sha256(video_path)
        sequences.add(video.get("source_sequence", video["sha256"]))
        video_hashes.add(video["sha256"])
        folder = baseline / identity / "mjlab"
        ep = read_npz(folder / "episode.npz")
        hands = read_npz(folder / "full-hand.npz")
        scene = read_json(folder / "scene.json")
        for path in [folder / "episode.npz", folder / "full-hand.npz", folder / "scene.json"]:
            bindings[str(path)] = sha256(path)
        selected = np.flatnonzero(hands["source_frame"] == item["source_frame"])
        if len(selected) != 1:
            raise ValueError("Scale frame must identify a frozen original source sample")
        index = int(selected[0])
        time = float(hands["source_t"][index])
        split_settings = dict(settings, **cfg.get("rigid_motion", {}))
        for key in ["validation_stride", "evaluation_source_frames", "evaluation_indices", "source_sample_indices"]:
            if key in settings and key in cfg.get("rigid_motion", {}) and settings[key] != cfg["rigid_motion"][key]:
                raise ValueError("Scale and rigid fitting split settings differ")
        if item["source_frame"] in held_out_frames(split_settings, identity, hands["source_frame"]):
            raise ValueError("Held-out samples cannot constrain mesh scale")
        if item["time"] != time or not ep["t"][0] <= time <= ep["t"][-1]:
            raise ValueError("Scale time differs from frozen camera support")
        if (identity, index) in seen:
            raise ValueError("Duplicate scale-fitting observation")
        seen.add((identity, index))
        paths = {k: bound_file(item[k], base) for k in ["image", "mask"]}
        if item.get("ignore_mask"):
            paths["ignore_mask"] = bound_file(item["ignore_mask"], base)
        for path in paths.values():
            bindings[str(path)] = sha256(path)
        with Image.open(paths["image"]) as image:
            image_size = image.size
        mask = np.asarray(Image.open(paths["mask"]).convert("L"))
        human = (
            np.asarray(Image.open(paths["ignore_mask"]).convert("L")) if "ignore_mask" in paths else np.zeros_like(mask)
        )
        if (
            mask.shape != image_size[::-1]
            or human.shape != mask.shape
            or any(not np.isin(m, [0, 1, 255]).all() for m in [mask, human])
            or not (mask.astype(bool) & ~human.astype(bool)).any()
        ):
            raise ValueError("Scale silhouettes must be nonempty binary source-pixel masks")
        A = source_camera_transform(image_size, ep["image_size"], scene.get("replay", {}).get("source_preprocessing"))
        Ks = ep.get("intrinsics_per_frame", np.broadcast_to(ep["intrinsics"], (len(ep["t"]), 3, 3)))
        K = np.linalg.solve(A, np.array([[np.interp(time, ep["t"], Ks[:, r, c]) for c in range(3)] for r in range(3)]))
        polygons, support_bindings = regions(settings["support_plane"], scene, folder)
        bindings.update(support_bindings)
        rows.append(
            dict(
                item,
                index=index,
                time=time,
                mask=mask > 0,
                human=human > 0,
                K=K,
                support_polygons=polygons,
                camera=camera_at_times(ep["t"], ep["camera"], np.array([time]))[0],
            )
        )
        if initial_size is None:
            initial_size = scene["object"]["size_m"]
    if len(sequences) < 2 or len(video_hashes) < 2:
        raise ValueError("Scale fit needs two independent fitting recordings")
    return rows, bindings, settings.get("initial_size_m", initial_size)


def canonical_asset_frame(vertices, report):
    """Bake scale/upright/centering and convert poses to the metric asset frame."""
    scale = report["metres_per_unit"]
    rotation = np.asarray(report["upright_rotation"], float)
    upright = vertices @ rotation.T
    center = (upright.min(0) + upright.max(0)) / 2
    translation = -scale * center
    similarity = np.eye(4)
    similarity[:3, :3] = scale * rotation
    similarity[:3, 3] = translation
    # Existing fitted poses map scaled raw coordinates to world. Undo just
    # rotation/centering for a metric asset; scale is already in its vertices.
    asset_to_scaled_raw = np.eye(4)
    asset_to_scaled_raw[:3, :3] = rotation.T
    asset_to_scaled_raw[:3, 3] = -rotation.T @ translation
    for row in report["observations"]:
        row["object_to_world"] = (np.asarray(row["object_to_world"]) @ asset_to_scaled_raw).tolist()
    report["raw_to_asset"] = dict(
        scale=scale, rotation=rotation.tolist(), translation_m=translation.tolist(), matrix=similarity.tolist()
    )
    report["object_pose_frame"] = "metric asset coordinates to world"
    report["asset_frame"] = "z-up, bounding-box centered, metres"
    return similarity


def scale_mesh(request, output):
    """Transform the generated mesh using a verified scale receipt."""
    import trimesh

    request = Path(request).resolve()
    output = Path(output).resolve()
    cfg = read_json(request)
    base = request.parent
    if cfg["schema"] != "ego_sim.object_scale.v1":
        raise ValueError("Expected ego_sim.object_scale.v1")
    source = bound_file(cfg["raw_mesh"], base)
    receipt_path = bound_file(cfg["raw_generation"], base)
    original = read_json(receipt_path)
    if (
        original.get("status") != "complete"
        or original.get("units") != "model_units"
        or original.get("mesh_sha256") != sha256(source)
    ):
        raise ValueError("Scale fitting needs a completed raw generation and its exact mesh")
    if original.get("provenance") != "completion_prior":
        raise ValueError("Generated scale input must remain completion_prior")
    rows, bindings, initial_size = prepare_rows(cfg, base)
    bindings.update({str(p): sha256(p) for p in [request, source, receipt_path]})
    if any(Path(p).is_relative_to(output) for p in bindings):
        raise ValueError("Scale output must be separate from frozen inputs")
    mesh = trimesh.load(source, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Invalid raw scale mesh")
    identity = original["id"]
    if not isinstance(identity, str) or Path(identity).name != identity or identity in {"", ".", ".."}:
        raise ValueError("Invalid generated asset ID")
    output.mkdir(parents=True, exist_ok=False)
    settings = cfg["scale_fit"]
    report = dict(
        schema="ego_sim.object_scale_fit.v1",
        status="running",
        source_sha256=bindings,
        raw_geometry_sha256=original["raw_geometry_sha256"],
        raw_mesh_sha256=sha256(source),
        serialized_geometry_sha256=geometry_digest(mesh.vertices, mesh.faces),
        provenance="completion_prior",
    )
    scale_path = output / f"{identity}.scale.json"
    write_json(scale_path, report)
    try:
        report.update(
            fit_uniform_scale(
                dict(vertices=mesh.vertices, faces=mesh.faces),
                rows,
                settings["support_plane"],
                initial_size,
                settings["upright_rotation"],
                settings.get("optimizer"),
            )
        )
        minimum = minimum_silhouette_iou(cfg.get("rigid_motion", {}))
        report["min_silhouette_iou"] = minimum
        reasons = []
        if report["scale_at_bound"]:
            reasons.append("scale_at_search_bound")
        if any(
            not np.isfinite(row["silhouette_iou"]) or row["silhouette_iou"] < minimum for row in report["observations"]
        ):
            reasons.append("observation_below_min_silhouette_iou")
        if reasons:
            report["rejection_reasons"] = reasons
            raise ValueError("Scale fit rejected: " + ", ".join(reasons))
        transform = canonical_asset_frame(np.asarray(mesh.vertices), report)
        if any(sha256(p) != h for p, h in bindings.items()):
            raise ValueError("Scale source evidence changed during optimization")
        report["status"] = "complete"
        write_json(scale_path, report)
        evidence = scale_binding(dict(scale_fit=dict(path=str(scale_path), sha256=sha256(scale_path))), cfg, base)
        mesh.apply_transform(transform)
        target = output / f"{identity}.glb"
        mesh.export(target)
        result = dict(
            original,
            status="complete",
            units="metres",
            mesh=target.name,
            mesh_sha256=sha256(target),
            scale_fit=evidence,
            size=np.ptp(mesh.vertices, axis=0).tolist(),
            source_sha256=bindings,
            generation_source=dict(path=str(receipt_path), sha256=sha256(receipt_path)),
            reconstruction_accepted=False,
            raw_to_asset=report["raw_to_asset"],
            coordinate_frame=report["asset_frame"],
        )
        write_json(output / f"{identity}.generation.json", result)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(scale_path, report)
        raise
    return result
