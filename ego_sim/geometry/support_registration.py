"""Register cameras from fixed support outlines; object tracks never enter the fit."""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def rectangle_corners(p):
    """Compute the corners of a rectangular support."""
    x, y, length, depth, angle = p
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, depth / 2] @ R.T + [x, y]


def support_outline(assets, grid=0.002, bridge=0.018):
    """Extract a support boundary from its geometry."""
    rectangles = []
    for a in assets:
        if a["kind"] != "training_table":
            continue
        p = a["parameters"]
        if abs(a["position"][2]) > 1e-5:
            raise ValueError("This registration profile requires a common z=0 tabletop plane")
        rectangles.append(rectangle_corners([*a["position"][:2], p["length"], p["depth"], a["yaw"]]))
    if not rectangles:
        raise ValueError("No planar support assets")
    points = np.concatenate(rectangles)
    lo = points.min(0) - bridge * 2
    hi = points.max(0) + bridge * 2
    size = np.ceil((hi - lo) / grid).astype(int)
    mask = np.zeros(size[::-1], np.uint8)
    for p in rectangles:
        cv2.fillConvexPoly(mask, np.rint((p - lo) / grid).astype("int32"), 1)
    kernel = max(1, round(bridge / grid)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = [cv2.approxPolyDP(c, 2.0, True)[:, 0] * grid + lo for c in contours]
    return [np.c_[p, np.zeros(len(p))] for p in polygons]


def clip_near(poly, near=0.02):
    """Clip geometry at the camera near plane."""
    result = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=False):
        if a[2] >= near:
            result.append(a)
        if (a[2] >= near) != (b[2] >= near):
            result.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.asarray(result)


def projected(polygons, camera, K):
    """Project support points into the image."""
    result = []
    for p in polygons:
        q = clip_near((p - camera[:3, 3]) @ camera[:3, :3])
        if len(q) < 3:
            continue
        uvz = q @ K.T
        result.append(uvz[:, :2] / uvz[:, 2:])
    return result


def raster(polygons, camera, K, shape):
    """Rasterize the projected support."""
    mask = np.zeros(shape, np.uint8)
    for uv in projected(polygons, camera, K):
        cv2.fillPoly(mask, [np.rint(np.clip(uv, -10000, 10000)).astype("int32")], 1)
    return mask.astype(bool)


def _component(mask):
    mask = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError("No static surface candidate")
    j = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    if stats[j, cv2.CC_STAT_AREA] < 250:
        raise ValueError("Static surface candidate too small")
    return binary_fill_holes(labels == j)


def table_evidence(rgb, pointmap=None, profile=None):
    """Read the observations of the support surface."""
    profile = profile or {}
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = (hsv[:, :, 1] < profile.get("max_saturation", 55)) & (hsv[:, :, 2] > profile.get("min_value", 165))
    white[:5] = False
    white[-5:] = False
    mask = _component(white)
    depth_filter = False
    if pointmap is not None:
        good = white & np.isfinite(pointmap).all(-1)
        points = pointmap[good]
        pts = points[:: max(1, len(points) // 4000)]
        rng = np.random.default_rng(0)
        best = None
        score = 0
        if len(pts) >= 100:
            for _ in range(150):
                a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
                normal = np.cross(b - a, c - a)
                length = np.linalg.norm(normal)
                if length < 1e-9:
                    continue
                normal /= length
                count = (abs((pts - a) @ normal) < 0.025).sum()
                if count > score:
                    score = count
                    best = (a, normal)
        if best is not None:
            a, normal = best
            plane = abs(np.einsum("...j,j->...", pointmap - a, normal)) < 0.04
            plane = cv2.dilate(plane.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
            try:
                candidate = _component(white & plane)
                # Reject depth-derived masks that delete a large RGB tabletop.
                if (candidate & mask).sum() / mask.sum() >= profile.get("min_depth_mask_retention", 0.90):
                    mask = candidate
                    depth_filter = True
            except ValueError:
                pass
    skin = ((hsv[:, :, 0] < 28) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 50)).astype("uint8")
    skin = cv2.dilate(skin, np.ones((9, 9), np.uint8)).astype(bool)
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = max(contours, key=cv2.contourArea)[:, 0]
    keep = (
        (boundary[:, 0] > 3)
        & (boundary[:, 0] < w - 4)
        & (boundary[:, 1] > 8)
        & (boundary[:, 1] < h - 9)
        & ~skin[boundary[:, 1], boundary[:, 0]]
    )
    points = boundary[keep]
    if len(points) < 60:
        raise ValueError("Insufficient unoccluded static boundary")
    points = points[np.linspace(0, len(points) - 1, 160).astype(int)].astype(float)
    edge = np.ones((h, w), np.uint8)
    edge[boundary[:, 1], boundary[:, 0]] = 0
    distance = cv2.distanceTransform(edge, cv2.DIST_L2, 3)
    return dict(mask=mask, occlusion=skin, points=points, distance=distance, depth_filter_applied=depth_filter)


def outline_samples(polygons, n=250):
    """Sample points along the projected boundary."""
    output = []
    for p in polygons:
        edge = np.roll(p, -1, axis=0) - p
        length = np.linalg.norm(edge, axis=1)
        cum = np.r_[0, np.cumsum(length)]
        t = np.linspace(0, cum[-1], n, endpoint=False)
        j = np.searchsorted(cum, t, side="right") - 1
        output.extend(p[j] + edge[j] * ((t - cum[j]) / length[j])[:, None])
    return np.asarray(output)


def overlap(polygons, C, K, evidence):
    """Compute visible support overlap."""
    target = evidence["mask"]
    mask = raster(polygons, C, K, target.shape)
    valid = ~evidence["occlusion"]
    return float(((target & mask) & valid).sum() / max(((target | mask) & valid).sum(), 1))


def static_residual(polygons, C, K, evidence, dense=None, fixed_visibility=None):
    """Evaluate static support reprojection residuals."""
    h, w = evidence["mask"].shape
    points = evidence["points"]
    if dense is None:
        dense = outline_samples(polygons)
    polys = projected(polygons, C, K)
    if not polys:
        return np.full(len(dense) + len(points), 100.0)
    a = np.concatenate(polys)
    b = np.concatenate([np.roll(p, -1, axis=0) for p in polys])
    ab = b - a
    delta = points[:, None] - a
    alpha = np.clip(np.sum(delta * ab, axis=-1) / np.maximum(np.sum(ab * ab, axis=-1), 1e-9), 0, 1)
    reverse = np.min(np.linalg.norm(delta - alpha[:, :, None] * ab, axis=-1), axis=1)
    xyz = (dense - C[:3, 3]) @ C[:3, :3]
    uvz = xyz @ K.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 0.001)
    valid = (xyz[:, 2] > 0.02) & (uv[:, 0] > 3) & (uv[:, 0] < w - 4) & (uv[:, 1] > 8) & (uv[:, 1] < h - 9)
    xy = np.clip(np.rint(uv).astype(int), [0, 0], [w - 1, h - 1])
    valid &= ~evidence["occlusion"][xy[:, 1], xy[:, 0]]
    if fixed_visibility is not None:
        # Differentiating a rounded visibility/occlusion decision can produce an
        # arbitrarily large finite-difference Jacobian at a pixel boundary.
        # The temporal solver freezes this support from its seed. Continuous
        # out-of-view penalties prevent selected points escaping the image.
        valid = np.asarray(fixed_visibility, bool)
        if valid.shape != (len(dense),):
            raise ValueError("Visibility must match outline samples")
        distance = map_coordinates(evidence["distance"].astype(float), uv[:, ::-1].T, order=1, mode="nearest")
        outside = np.maximum(-uv, 0) + np.maximum(uv - [w - 1, h - 1], 0)
        forward = np.sqrt(distance**2 + (outside**2).sum(-1)) * valid
    else:
        forward = map_coordinates(evidence["distance"], uv[:, ::-1].T, order=1, mode="nearest") * valid
    return np.r_[forward, reverse]


def fit_camera(polygons, seed, K, evidence, rotation_prior=0.08, translation_prior=0.18):
    """Fit one camera to the support observations."""
    dense = outline_samples(polygons)

    def camera(x):
        C = seed.copy()
        C[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ seed[:3, :3]
        C[:3, 3] += x[3:]
        return C

    def residual(x):
        return np.r_[
            static_residual(polygons, camera(x), K, evidence, dense), x[:3] / rotation_prior, x[3:] / translation_prior
        ]

    bound = np.array([0.6, 0.6, 0.6, 0.9, 0.9, 0.9])
    opt = least_squares(
        residual, np.zeros(6), bounds=(-bound, bound), loss="soft_l1", f_scale=2.0, diff_step=1e-4, max_nfev=100
    )
    C = camera(opt.x)
    return C, dict(
        iou=overlap(polygons, C, K, evidence),
        evaluations=opt.nfev,
        boundary_error_median_px=float(np.median(residual(opt.x)[len(dense) : -6])),
    )


def register_sequence(cameras, frames, times, assets, profile=None, protected=None):
    """Register a camera sequence using the static surfaces."""
    profile = profile or {}
    polygons = support_outline(assets)
    result = cameras.copy()
    records = []
    evidence = []
    last = None
    protected = np.zeros(len(cameras), bool) if protected is None else np.asarray(protected, bool)
    if protected.shape != (len(cameras),):
        raise ValueError("Photo-anchor mask must match the camera sequence")
    for i, (C, frame) in enumerate(zip(cameras, frames, strict=False)):
        e = table_evidence(frame["rgb"], frame.get("pts3d_camera"), profile)
        evidence.append(e)
        K = frame["intrinsics"]
        if protected[i]:
            # A silhouette prior cannot silently replace a camera already
            # localized against independent photo correspondences. Its zero
            # correction also anchors interpolation through nearby weak views.
            score = overlap(polygons, C, K, e)
            records.append(
                dict(
                    frame=i,
                    time=float(times[i]),
                    iou=score,
                    before_iou=score,
                    accepted=False,
                    photo_anchor_preserved=True,
                    camera_shift=0.0,
                    camera_rotation_radians=0.0,
                    evaluations=0,
                    depth_filter_applied=e["depth_filter_applied"],
                )
            )
            last = i
            continue
        seeds = [C]
        if last is not None:
            seeds.append(result[last] @ np.linalg.inv(cameras[last]) @ C)
        choices = [fit_camera(polygons, seed, K, e) for seed in seeds]
        # Prefer continuity when two solutions explain the outline equally well.
        best = max(range(len(choices)), key=lambda j: choices[j][1]["iou"] + (0.005 if j == 1 else 0))
        candidate, report = choices[best]
        shift = np.linalg.norm(candidate[:3, 3] - C[:3, 3])
        angle = Rotation.from_matrix(candidate[:3, :3] @ C[:3, :3].T).magnitude()
        accepted = report["iou"] >= profile.get("min_static_iou", 0.90) and shift < 0.9 and angle < 0.7
        report.update(
            frame=i,
            time=float(times[i]),
            before_iou=overlap(polygons, C, K, e),
            accepted=bool(accepted),
            camera_shift=float(shift),
            camera_rotation_radians=float(angle),
            depth_filter_applied=e["depth_filter_applied"],
        )
        if accepted:
            result[i] = candidate
            last = i
        records.append(report)
    valid = np.array([r["accepted"] for r in records]) | protected
    good = np.flatnonzero(valid)
    if len(good) < 3:
        raise ValueError("Insufficient independently registered static views")
    # Fill only rejected samples with a smoothly varying registration correction;
    # retain their inferred status and evaluate their actual static overlap.
    corrections = result[good] @ np.linalg.inv(cameras[good])
    rotation = Slerp(times[good], Rotation.from_matrix(corrections[:, :3, :3]))
    for i in np.flatnonzero(~valid):
        correction = np.eye(4)
        correction[:3, :3] = rotation(np.clip(times[i], times[good[0]], times[good[-1]])).as_matrix()
        correction[:3, 3] = [np.interp(times[i], times[good], corrections[:, k, 3]) for k in range(3)]
        result[i] = correction @ cameras[i]
        records[i]["inferred_registration"] = True
        records[i]["iou"] = overlap(polygons, result[i], frames[i]["intrinsics"], evidence[i])
    return result, records, evidence, polygons
