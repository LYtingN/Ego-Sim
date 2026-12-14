"""Optional screen-space evidence for support and carry planning of convex objects."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.motion.frozen_sources import held_out_frames
from ego_sim.motion.playback import camera_at_times
from ego_sim.perception.texture import source_camera_transform


def evidence_files(cfg, settings):
    """Bind previously reviewed masks, their timeline, and the original video identity."""
    root = Path(settings["observations"])
    report = root / "observations.json"
    manifest = read_json(report)
    rgb = root / "source-rgb/images.json"
    if (
        manifest["status"] != "complete"
        or sha256(report) != settings["observations_sha256"]
        or sha256(rgb) != manifest["source_rgb_sha256"]
    ):
        raise ValueError("Changed or incomplete visual guidance evidence")
    paths = {report, rgb}
    episodes = {e["id"]: e for e in manifest["episodes"]}
    sources = manifest["source_sha256"]
    for video in cfg["videos"]:
        name = video["id"]
        base = Path(cfg["baseline_scene"]) / name / "mjlab"
        masks = root / name / "masks.npz"
        if sha256(masks) != episodes[name]["masks_sha256"] or sha256(video["path"]) not in sources.values():
            raise ValueError("Visual guidance video or masks differ for " + name)
        paths.add(masks)
        for file in ("episode.npz", "full-hand.npz"):
            digests = {h for p, h in sources.items() if p.endswith(f"/{name}/mjlab/{file}")}
            if digests != {sha256(base / file)}:
                raise ValueError("Visual guidance source motion differs for " + name)
            paths.add(base / file)
    return paths


def training_indices(settings, identity, hand, frames, times):
    """Exclude immutable holdouts before selecting training observations."""
    source = hand["source_frame"]
    if (
        frames.ndim != 1
        or not len(frames)
        or not np.issubdtype(frames.dtype, np.integer)
        or times.shape != frames.shape
        or np.any(np.diff(frames) <= 0)
        or np.any(np.diff(source) <= 0)
        or frames[0] < source[0]
        or frames[-1] > source[-1]
        or not np.array_equal(times, np.interp(frames, source, hand["source_t"]))
    ):
        raise ValueError("Visual guidance requires the original frame and time mapping")
    excluded = held_out_frames(settings, identity, source)
    return [i for i, f in enumerate(frames) if int(f) not in excluded]


def load_views(settings, identity, folder, data, scene):
    """Read masks only for fitting ordinals. Never index a subset by holdout stride."""
    import cv2

    base = Path(settings["observations"])
    hand = read_npz(folder / "full-hand.npz")
    masks = read_npz(base / identity / "masks.npz")
    frames, times = masks["source_frame"], masks["t"]
    ids = training_indices(settings, identity, hand, frames, times)
    manifest = [r for r in read_json(base / "source-rgb/images.json")["rows"] if r["episode"] == identity]
    if (
        not np.array_equal(frames, [r["source_frame"] for r in manifest])
        or not np.array_equal(times, [r["time"] for r in manifest])
        or masks["masks"].shape != masks["human"].shape
        or len(times) != len(masks["masks"])
    ):
        raise ValueError("Visual guidance masks are not time aligned")
    size = tuple(map(int, data["image_size"]))
    transform = source_camera_transform(masks["masks"].shape[1:][::-1], size, settings["source_preprocessing"])
    cameras = camera_at_times(data["t"], data["camera"], times)
    ks = data.get("intrinsics_per_frame", np.broadcast_to(data["intrinsics"], (len(data["t"]), 3, 3)))
    viewport = cv2.warpPerspective(
        np.ones(masks["masks"].shape[1:], np.uint8), transform, size, flags=cv2.INTER_NEAREST
    ).astype(bool)
    views = []
    for i in ids:
        target, ignore = [
            cv2.warpPerspective(masks[k][i].astype("uint8"), transform, size, flags=cv2.INTER_NEAREST).astype(bool)
            for k in ("masks", "human")
        ]
        valid = viewport & ~ignore
        if not (target & valid).any():
            continue
        K = np.array([np.interp(times[i], data["t"], ks[:, r, c]) for r in range(3) for c in range(3)]).reshape(3, 3)
        views.append(
            dict(time=float(times[i]), frame=int(frames[i]), camera=cameras[i], K=K, target=target & valid, valid=valid)
        )
    vertices = read_npz(Path(scene["object"]["asset_npz"]))["vertices"]
    return dict(
        views=views,
        vertices=vertices[ConvexHull(vertices).vertices].astype(float),
        eligible=len(ids),
        excluded=len(times) - len(ids),
        minimum=settings["min_silhouette_iou"],
    )


def pixel_counts(view, points):
    """Convex visual envelope approximation for planning only. Native scoring is independent."""
    import cv2

    cam = view["camera"]
    xyz = (points - cam[:3, 3]) @ cam[:3, :3]
    if np.any(xyz[:, 2] <= 0):
        return 0, np.count_nonzero(view["target"])
    pixels = xyz @ view["K"].T
    hull = cv2.convexHull(np.rint(pixels[:, :2] / pixels[:, 2:]).clip(-1e6, 1e6).astype(np.int32))
    mask = np.zeros(view["valid"].shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    predicted = mask.astype(bool) & view["valid"]
    return np.count_nonzero(predicted & view["target"]), np.count_nonzero(predicted | view["target"])


def visible_iou(view, points):
    """Measure projected overlap outside the occlusion mask."""
    intersection, union = pixel_counts(view, points)
    return intersection / max(1, union)


def static_interval_fit(evidence, span, centre, quat, geometry, support, axis, clearance):
    """Fit a single supported pose to the union of training pixels over the full interval."""
    views = [v for v in evidence["views"] if span[0] <= v["time"] <= span[1]]
    report = dict(
        interval_s=list(map(float, span)),
        frames=[v["frame"] for v in views],
        objective="sum_intersection_over_sum_union",
        supported=False,
    )
    if len(views) < 2:
        return centre, quat, dict(report, reason="insufficient_static_views")
    base = Rotation.from_quat(quat, scalar_first=True)
    vertices = evidence["vertices"]

    def trial(offset):
        pos = centre + geometry.horizontal @ offset[:2]
        rot = Rotation.from_rotvec(geometry.up * offset[2]) * base
        pos, q = geometry.rest(pos, rot.as_quat(scalar_first=True), support, axis, clearance)
        points = Rotation.from_quat(q, scalar_first=True).apply(vertices) + pos
        counts = np.asarray([pixel_counts(v, points) for v in views])
        inter, union = counts.sum(axis=0)
        return inter / max(union, 1), counts[:, 0] / np.maximum(counts[:, 1], 1), pos, q

    best = np.zeros(3)
    value, scores, xyz, rotation = trial(best)
    report.update(before=scores.tolist(), initial_iou=float(value))
    radius = float(np.ptp(vertices, axis=0).max())
    for scale in (1.0, 0.25, 0.0625):
        # Alternate yaw and planar translation, preserving the original on ties.
        for yaw in (False, True):
            origin = best.copy()
            grid = np.linspace(-radius * scale, radius * scale, 9)
            steps = (
                ((0, 0, z) for z in np.linspace(-np.pi * scale, np.pi * scale, 17))
                if yaw
                else ((x, y, 0) for x in grid for y in grid)
            )
            for delta in steps:
                candidate = origin + delta
                score, values, pos, q = trial(candidate)
                if score > value:
                    best, value, scores, xyz, rotation = candidate, score, values, pos, q
    supported = bool(np.median(scores) >= evidence["minimum"])
    report.update(
        proposed=scores.tolist(),
        proposed_iou=float(value),
        supported=supported,
        proposed_shift_m=(xyz - centre).tolist(),
        proposed_yaw_rad=float(best[2]),
    )
    if not supported:
        return centre, quat, dict(report, reason="silhouette_gate")
    return xyz, rotation, report


def refine_translation(views, vertices, position, basis, minimum):
    """Search just two translation axes, retaining the input if evidence is weak."""

    def scores(x):
        return np.array([visible_iou(v, vertices + x) for v in views])

    start = scores(position)
    best, values = position, start
    # Coarse-to-fine search in units of the object's own extent.
    span = float(np.max(np.ptp(vertices, axis=0)))
    for scale in (1.0, 0.25, 0.0625):
        origin = best
        for x in np.linspace(-span * scale, span * scale, 9):
            for y in np.linspace(-span * scale, span * scale, 9):
                if x == 0 and y == 0:
                    continue
                trial = origin + basis @ [x, y]
                candidate = scores(trial)
                if candidate.mean() > values.mean():
                    best, values = trial, candidate
    supported = bool(np.median(values) >= minimum)
    return (best if supported else position), dict(
        frames=[v["frame"] for v in views],
        before=start.tolist(),
        proposed=values.tolist(),
        supported=supported,
        proposed_shift_m=(best - position).tolist(),
    )


def support_prior(evidence, span, centre, quat, geometry):
    """Estimate a support position using the untouched interval."""
    views = [v for v in evidence["views"] if span[0] <= v["time"] <= span[1]]
    if len(views) < 2:
        return centre, dict(supported=False, reason="insufficient_untouched_views")
    points = Rotation.from_quat(quat, scalar_first=True).apply(evidence["vertices"])
    before = [visible_iou(v, points + centre) for v in views]
    if np.median(before) >= evidence["minimum"]:
        return centre, dict(
            supported=True, reason="existing_support_matches", frames=[v["frame"] for v in views], before=before
        )
    return refine_translation(views, points, centre, geometry.horizontal, evidence["minimum"])


def carry_prior(evidence, poses, times, moving, max_gap):
    """Estimate transverse residuals without estimating depth or extrapolating through gaps."""
    from ego_sim.motion.task import resample_supported

    views = [v for v in evidence["views"] if np.interp(v["time"], times, moving) > 0]
    shifts = np.zeros((len(times), 3))
    report = dict(samples=[], corrected_knots=0)
    if not views:
        return shifts, report
    t = np.array([v["time"] for v in views])
    p, q, valid = poses.sample(t)
    offsets = np.zeros_like(p)
    for i in np.flatnonzero(valid):
        view = views[i]
        points = Rotation.from_quat(q[i], scalar_first=True).apply(evidence["vertices"])
        point, row = refine_translation([view], points, p[i], view["camera"][:3, :2], evidence["minimum"])
        offsets[i] = point - p[i]
        report["samples"].append(row)
    # Unsupported proposals retain zero correction. Taper runs to zero on
    # their end intervals to avoid creating jumps in the planned velocities.
    for group in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > max_gap) + 1):
        if len(group) < 2:
            continue
        offsets[group[[0, -1]]] = 0.0
    delta, ok = resample_supported(t, offsets, valid, times, max_gap)
    shifts[ok] = delta[ok] * moving[ok, None]
    report["corrected_knots"] = int(np.count_nonzero(np.linalg.norm(shifts, axis=1)))
    return shifts, report
