"""RGB relocalization against a photo point map, without assuming metric scale.

SIFT supplies correspondences; RANSAC estimates camera pose. A disjoint set of
matches checks reprojection. Rejected frames retain no fabricated trajectory.
All poses use OpenCV camera-to-world coordinates.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RegistrationConfig:
    """Configure map construction and camera localization."""

    matcher: str = "sift"
    features_per_view: int = 3000
    ratio: float = 0.72
    min_matches: int = 30
    min_inliers: int = 18
    min_reference_views: int = 2
    reprojection_px: float = 6.0
    validation_px: float = 10.0
    min_validation_fraction: float = 0.6
    min_image_coverage: float = 0.04
    max_image_size: int = 960

    def validate(self):
        if self.matcher not in {"sift", "flow"}:
            raise ValueError("Matcher must be sift or flow")
        if (
            self.features_per_view < 32
            or self.min_matches < 12
            or self.min_inliers < 6
            or self.min_reference_views < 1
            or self.max_image_size < 32
            or not 0 < self.ratio < 1
            or self.reprojection_px <= 0
            or self.validation_px <= 0
            or not 0 < self.min_validation_fraction <= 1
            or not 0 < self.min_image_coverage <= 1
        ):
            raise ValueError("Invalid registration configuration")
        return asdict(self)


def depth_scale(points, pixels, pose, K, depth, valid, minimum=18, max_relative_mad=0.2):
    """Align predicted depth to geometrically matched static landmarks."""
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    proj = local @ K.T
    xy = np.rint(pixels).astype(int)
    h, w = depth.shape
    good = (local[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    good &= np.linalg.norm(proj[:, :2] / np.maximum(proj[:, 2:3], 1e-9) - pixels, axis=1) <= 6.0
    ids = np.flatnonzero(good)
    x, y = xy[ids].T
    ids = ids[valid[y, x] & (depth[y, x] > 0)]
    if len(ids) < minimum:
        return None, {"accepted": False, "reason": "insufficient_static_depth_anchors", "points": len(ids)}
    x, y = xy[ids].T
    ratios = local[ids, 2] / depth[y, x]
    scale = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - scale)) / scale)
    accepted = bool(np.isfinite(scale) and scale > 0 and mad <= max_relative_mad)
    return (scale if accepted else None), {
        "accepted": accepted,
        "points": len(ids),
        "scale": scale,
        "relative_mad": mad,
        "reason": "depth_consistent" if accepted else "inconsistent_depth_scale",
    }


def camera_matrix(K):
    """Validate a pinhole intrinsic matrix."""
    K = np.asarray(K, dtype=float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or abs(K[0, 1]) > 1e-8
    ):
        raise ValueError("Expected finite pinhole camera intrinsics with positive focal lengths")
    return K


def resize_camera(rgb, K, maximum):
    """Adjust intrinsics for image resizing."""
    from ego_sim.perception.texture import resize_transform

    h, w = rgb.shape[:2]
    factor = min(1.0, maximum / max(h, w))
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    A = resize_transform((w, h), size)
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), A @ camera_matrix(K), A


def build_map(prediction, excluded=None, config=None, source_images=None):
    """Construct a map of reference feature observations."""
    config = config or RegistrationConfig()
    config.validate()
    rgb = np.clip(prediction["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    valid = prediction["mask"][..., 0].astype(bool).copy()
    valid &= np.isfinite(prediction["pts3d"]).all(-1) & (prediction["depth_z"][..., 0] > 0)
    if excluded is not None:
        if excluded.shape != valid.shape:
            raise ValueError("Reference exclusions must use prediction pixel coordinates")
        valid &= ~excluded
    if source_images is not None:
        if len(source_images) != len(rgb) or "source_to_prediction_pixels" not in prediction:
            raise ValueError("Original RGB needs one explicit pixel transform per prediction view")
    sift = cv2.SIFT_create(nfeatures=config.features_per_view)
    points, descriptors, views, pixels = [], [], [], []
    images = {}
    for i, image in enumerate(rgb):
        point_grid = prediction["pts3d"][i]
        valid_grid = cv2.erode(valid[i].astype(np.uint8), np.ones((3, 3), np.uint8))
        if source_images is not None:
            image, _, A = resize_camera(source_images[i], np.eye(3), config.max_image_size)
            # Geometry stays on its prediction grid. Only appearance comes from
            # the higher resolution original, with the exact crop/resize map.
            B = prediction["source_to_prediction_pixels"][i] @ np.linalg.inv(A)
            yy, xx = np.indices(image.shape[:2], dtype=np.float32)
            xy = np.stack([xx, yy, np.ones_like(xx)], -1) @ B.T
            mx, my = (xy[..., 0] / xy[..., 2]).astype(np.float32), (xy[..., 1] / xy[..., 2]).astype(np.float32)
            point_grid = cv2.remap(
                point_grid.astype(np.float32),
                mx,
                my,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            )
            valid_grid = cv2.remap(valid_grid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_grid &= np.isfinite(point_grid).all(-1).astype(np.uint8)
        mask = valid_grid * 255
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if config.matcher == "flow":
            corners = cv2.goodFeaturesToTrack(gray, config.features_per_view, 0.005, 5, mask=mask)
            if corners is None:
                continue
            uv = corners[:, 0]
            desc = None
            images[f"image_{i}"] = gray
        else:
            keypoints, desc = sift.detectAndCompute(gray, mask)
            if desc is None:
                continue
            uv = np.asarray([k.pt for k in keypoints])
        xy = np.rint(uv).astype(int)
        xy[:, 0] = np.clip(xy[:, 0], 0, image.shape[1] - 1)
        xy[:, 1] = np.clip(xy[:, 1], 0, image.shape[0] - 1)
        good = valid_grid[xy[:, 1], xy[:, 0]].astype(bool)
        points.append(point_grid[xy[good, 1], xy[good, 0]])
        if desc is not None:
            descriptors.append(desc[good])
        pixels.append(uv[good])
        views.append(np.full(good.sum(), i, dtype=np.int32))
    if not points or sum(map(len, points)) < config.min_matches:
        raise ValueError("Insufficient map features after geometric and dynamic-mask filtering")
    return {
        "points": np.concatenate(points),
        "descriptors": np.concatenate(descriptors) if descriptors else np.empty((0, 128)),
        "view_ids": np.concatenate(views),
        "pixels": np.concatenate(pixels),
        **images,
    }


def solve_camera(points, pixels, K, reference_views, image_size, config=None):
    """Estimate a camera pose from image correspondences."""
    config = config or RegistrationConfig()
    config.validate()
    points, pixels = np.asarray(points, float), np.asarray(pixels, float)
    reference_views = np.asarray(reference_views)
    K = camera_matrix(K)
    if points.shape != (len(pixels), 3) or pixels.shape != (len(points), 2) or reference_views.shape != (len(points),):
        raise ValueError("Correspondence shapes disagree")
    report = {"accepted": False, "matches": len(points), "reason": "insufficient_matches"}
    if not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError("Non-finite camera correspondences")
    if len(points) < config.min_matches:
        return None, report
    # Stable split; verification points never participate in pose estimation.
    held = np.arange(len(points)) % 5 == 0
    train = ~held
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        points[train],
        pixels[train],
        K,
        np.zeros(5),
        iterationsCount=1500,
        reprojectionError=config.reprojection_px,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < config.min_inliers:
        report["reason"] = "insufficient_pnp_inliers"
        return None, report
    ids = np.flatnonzero(train)[inliers.ravel()]
    rvec, tvec = cv2.solvePnPRefineLM(points[ids], pixels[ids], K, np.zeros(5), rvec, tvec)

    def fit_error(r, t):
        if not np.isfinite(np.r_[r.ravel(), t.ravel()]).all():
            return float("inf")
        if np.any((points[ids] @ cv2.Rodrigues(r)[0].T + t.ravel())[:, 2] <= 0):
            return float("inf")
        uv = cv2.projectPoints(points[ids], r, t, K, np.zeros(5))[0][:, 0]
        return float(np.mean(np.sum((uv - pixels[ids]) ** 2, axis=1)))

    original = fit_error(rvec, tvec)
    alternative = float("inf")
    method = "epnp_lm"
    refit_error = None
    try:
        ok, r, t = cv2.solvePnP(points[ids], pixels[ids], K, np.zeros(5), flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            r, t = cv2.solvePnPRefineLM(points[ids], pixels[ids], K, np.zeros(5), r, t)
            alternative = fit_error(r, t)
            if alternative < original:
                rvec, tvec, method = r, t, "sqpnp_lm"
    except cv2.error as exc:
        refit_error = str(exc)
    report["pose_refit"] = dict(
        method=method,
        epnp_rms_px=float(np.sqrt(original)) if np.isfinite(original) else None,
        sqpnp_rms_px=float(np.sqrt(alternative)) if np.isfinite(alternative) else None,
        error=refit_error,
        selection="RANSAC training inliers only; held-out pixels excluded",
    )
    if not min(original, alternative) < float("inf"):
        report["reason"] = "no_visible_finite_pose"
        return None, report
    R = cv2.Rodrigues(rvec)[0]
    local = points @ R.T + tvec.ravel()
    projected = cv2.projectPoints(points, rvec, tvec, K, np.zeros(5))[0][:, 0]
    residual = np.linalg.norm(projected - pixels, axis=1)
    validation_good = (residual[held] <= config.validation_px) & (local[held, 2] > 0)
    width, height = image_size
    hull = cv2.convexHull(pixels[ids].astype(np.float32))
    coverage = float(cv2.contourArea(hull) / (width * height))
    refs = np.unique(reference_views[ids]).tolist()
    report.update(
        inliers=len(ids),
        reference_views=refs,
        image_coverage=coverage,
        train_median_px=float(np.median(residual[ids])),
        validation_matches=int(held.sum()),
        validation_median_px=float(np.median(residual[held])),
        validation_fraction=float(validation_good.mean()),
    )
    failures = []
    if len(refs) < config.min_reference_views:
        failures.append("insufficient_reference_views")
    if coverage < config.min_image_coverage:
        failures.append("spatially_concentrated_matches")
    if not (local[ids, 2] > 0).all():
        failures.append("points_behind_camera")
    if validation_good.mean() < config.min_validation_fraction:
        failures.append("held_out_reprojection")
    if np.median(residual[ids]) > config.reprojection_px:
        failures.append("training_reprojection")
    if failures:
        report["reason"] = ",".join(failures)
        return None, report
    pose = np.eye(4)
    pose[:3, :3] = R.T
    pose[:3, 3] = -R.T @ tvec.ravel()
    report.update(accepted=True, reason="geometric_consistency_passed")
    return pose, report


def match_map(rgb, K, feature_map, config=None, excluded=None, exclude_reference_views=()):
    """Return correspondences independently of camera fitting for calibration."""
    config = config or RegistrationConfig()
    config.validate()
    original_size = rgb.shape[1::-1]
    rgb, K, A = resize_camera(rgb, K, config.max_image_size)
    mask = None
    if excluded is not None:
        if excluded.shape != original_size[::-1]:
            raise ValueError("Query exclusion mask dimensions differ from RGB")
        mask = cv2.warpPerspective((~excluded).astype(np.uint8) * 255, A, rgb.shape[1::-1], flags=cv2.INTER_NEAREST)
    if config.matcher == "flow":
        points, pixels, views = flow_matches(rgb, feature_map, mask, exclude_reference_views)
        return (
            points,
            pixels,
            views,
            K,
            dict(
                original_size=list(original_size),
                evaluation_size=list(rgb.shape[1::-1]),
                pixel_transform=A.tolist(),
                excluded_reference_views=list(exclude_reference_views),
                matcher="bidirectional_DIS_with_patch_validation",
            ),
        )
    keypoints, desc = cv2.SIFT_create(nfeatures=config.features_per_view).detectAndCompute(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask
    )
    if desc is None:
        return (
            np.empty((0, 3)),
            np.empty((0, 2)),
            np.empty(0, int),
            K,
            {
                "original_size": list(original_size),
                "evaluation_size": list(rgb.shape[1::-1]),
                "pixel_transform": A.tolist(),
                "excluded_reference_views": list(exclude_reference_views),
            },
        )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    best = {}
    for view in np.unique(feature_map["view_ids"]):
        if view in exclude_reference_views:
            continue
        ids = np.flatnonzero(feature_map["view_ids"] == view)
        if len(ids) < 2:
            continue
        matches = matcher.knnMatch(desc, feature_map["descriptors"][ids].astype(np.float32), k=2)
        reverse = matcher.match(feature_map["descriptors"][ids].astype(np.float32), desc)
        good_matches = []
        for pair in matches:
            if len(pair) != 2:
                continue
            a, b = pair
            if a.distance >= config.ratio * b.distance or reverse[a.trainIdx].trainIdx != a.queryIdx:
                continue
            good_matches.append(a)
        # Remove repeated-texture matches using image geometry before 3D fitting.
        # The pose validator below still uses disjoint 3D/2D correspondences.
        if len(good_matches) >= 12:
            reference_pixels = np.asarray([feature_map["pixels"][ids[a.trainIdx]] for a in good_matches])
            query_pixels = np.asarray([keypoints[a.queryIdx].pt for a in good_matches])
            cv2.setRNGSeed(0)
            _, geometric = cv2.findFundamentalMat(reference_pixels, query_pixels, cv2.FM_RANSAC, 2.0, 0.999)
            if geometric is not None:
                good_matches = [m for m, keep in zip(good_matches, geometric.ravel(), strict=False) if keep]
        for a in good_matches:
            if a.queryIdx not in best or a.distance < best[a.queryIdx][0]:
                best[a.queryIdx] = (a.distance, ids[a.trainIdx])
    # Each image point votes once, even if observed in several map views.
    query_ids = sorted(best)
    map_ids = [best[i][1] for i in query_ids]
    pixels = np.asarray([keypoints[i].pt for i in query_ids], float).reshape(-1, 2)
    return (
        feature_map["points"][map_ids],
        pixels,
        feature_map["view_ids"][map_ids],
        K,
        {
            "original_size": list(original_size),
            "evaluation_size": list(rgb.shape[1::-1]),
            "pixel_transform": A.tolist(),
            "excluded_reference_views": list(exclude_reference_views),
        },
    )


def flow_matches(rgb, feature_map, allowed=None, excluded_views=()):
    """Close-view static matching with forward/backward and texture checks.

    This supplies correspondences only. PnP, held-out reprojection, coverage and
    depth-scale gates remain the same as SIFT. Textureless patches cannot vote.
    """
    query = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = query.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    best = {}

    def mean(a):
        return cv2.boxFilter(a, cv2.CV_32F, (9, 9), normalize=True)

    for view in np.unique(feature_map["view_ids"]):
        if view in excluded_views:
            continue
        original = feature_map[f"image_{view}"]
        ref = cv2.resize(original, (w, h))
        ref = np.ascontiguousarray(ref)
        ids = np.flatnonzero(feature_map["view_ids"] == view)
        uv = feature_map["pixels"][ids] * [w / original.shape[1], h / original.shape[0]]
        engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        forward = engine.calc(ref, query, None)
        backward = engine.calc(query, ref, None)

        def sample(array, xy):
            return cv2.remap(
                array,
                xy[:, 0:1].astype("float32"),
                xy[:, 1:2].astype("float32"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ).reshape(len(xy), -1)

        target = uv + sample(forward, uv)
        back = sample(backward, target)
        fb = np.linalg.norm(target + back - uv, axis=1)
        warped = cv2.remap(query, xx + forward[..., 0], yy + forward[..., 1], cv2.INTER_LINEAR).astype("float32")
        a = ref.astype("float32")
        ma, mb = mean(a), mean(warped)
        va = np.maximum(mean(a * a) - ma * ma, 0)
        vb = np.maximum(mean(warped * warped) - mb * mb, 0)
        corr = (mean(a * warped) - ma * mb) / np.maximum(np.sqrt(va * vb), 1e-5)
        score = sample(corr, uv)[:, 0]
        texture = sample(va, uv)[:, 0]
        good = (
            (fb < 0.75)
            & (score > 0.85)
            & (texture > 16)
            & (target[:, 0] >= 5)
            & (target[:, 0] < w - 5)
            & (target[:, 1] >= 5)
            & (target[:, 1] < h - 5)
        )
        if allowed is not None:
            good &= sample(allowed, target)[:, 0] > 254
        for j in np.flatnonzero(good):
            cell = tuple(np.rint(target[j] / 4).astype(int))
            quality = score[j] - 0.05 * fb[j]
            if cell not in best or quality > best[cell][0]:
                best[cell] = (quality, ids[j], target[j])
    records = [best[k] for k in sorted(best)]
    ids = [r[1] for r in records]
    return feature_map["points"][ids], np.asarray([r[2] for r in records]).reshape(-1, 2), feature_map["view_ids"][ids]


def localize(rgb, K, feature_map, config=None, excluded=None, exclude_reference_views=()):
    """Localize a query image in the reference map."""
    points, pixels, views, K, metadata = match_map(rgb, K, feature_map, config, excluded, exclude_reference_views)
    pose, report = solve_camera(points, pixels, K, views, metadata["evaluation_size"], config)
    if not len(points):
        report["reason"] = "no_query_features_or_matches"
    report.update(metadata)
    return pose, report
