"""Fit pinhole intrinsics to learned XYZ maps while retaining the source calibration."""

import numpy as np


def native_intrinsics(camera, image_size):
    """Resolve intrinsics at native image resolution."""
    K = np.asarray(camera, float)
    width, height = image_size
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1], width, height) <= 0
        or abs(K[0, 1]) > 1e-6
    ):
        raise ValueError("Expected finite positive focal lengths and a rectified camera")
    return np.array([K[0, 0], K[1, 1], width / 2 - K[0, 2], height / 2 - K[1, 2]])


def calibrate(points, valid, original, robust_iterations=5, huber_pixels=3.0, minimum_points=100):
    """Fit the camera projection model."""
    height, width = points.shape[:2]
    y, x = np.indices((height, width))
    good = valid & np.isfinite(points).all(-1) & (points[..., 2] > 0.05)
    if good.sum() < minimum_points:
        return original.copy(), points.copy(), {"accepted": False, "reason": "insufficient camera correspondences"}
    normalized = points[good, :2] / points[good, 2:3]
    pixels = np.stack([x[good], y[good]], -1)
    K = np.eye(3)
    for axis in range(2):
        design = np.column_stack([normalized[:, axis], np.ones(good.sum())])
        weights = np.ones(good.sum())
        for _ in range(robust_iterations):
            root = np.sqrt(weights)
            fit = np.linalg.lstsq(design * root[:, None], pixels[:, axis] * root, rcond=None)[0]
            error = np.abs(design @ fit - pixels[:, axis])
            weights = np.minimum(1.0, huber_pixels / np.maximum(error, 1e-6))
        K[axis, axis], K[axis, 2] = fit
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera calibration from predicted pointmap")

    def errors(camera):
        projected = normalized * [camera[0, 0], camera[1, 1]] + camera[:2, 2]
        return np.linalg.norm(projected - pixels, axis=-1)

    before, after = errors(original), errors(K)
    if np.median(after) > np.median(before):
        return (
            original.copy(),
            points.copy(),
            {"accepted": False, "reason": "camera fit did not improve ray consistency"},
        )
    rays = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1)
    rectified = rays * points[..., 2:3]
    return (
        K,
        rectified,
        {
            "accepted": True,
            "points": int(good.sum()),
            "before_median_px": float(np.median(before)),
            "after_median_px": float(np.median(after)),
            "ray_displacement_median_m": float(np.median(np.linalg.norm(rectified[good] - points[good], axis=-1))),
        },
    )


def shared_intrinsics(original, focal):
    """Recover intrinsics common to the selected views."""
    K = np.asarray(original, float).copy()
    if not np.isfinite(K).all() or np.any(K[:, 0, 0] <= 0) or np.any(K[:, 1, 1] <= 0):
        raise ValueError("Invalid source intrinsics")
    ratio = np.median(K[:, 1, 1] / K[:, 0, 0])
    K[:, 0, 0] = focal
    K[:, 1, 1] = focal * ratio
    return K


def observation_intrinsics(observation_K, source_model_K, target_model_K):
    """Preserve resize and padding transforms of each observation grid."""
    return observation_K @ np.linalg.inv(source_model_K) @ target_model_K


def preserve_wrist_projection(hands, source_K, target_K):
    """Rigidly shift each hand to preserve its observed wrist pixel and depth."""
    result = np.asarray(hands, float).copy()
    wrists = result[:, :, 0]
    uvz = np.einsum("tij,thj->thi", source_K, wrists)
    new = np.einsum("tij,thj->thi", np.linalg.inv(target_K), uvz)
    result += (new - wrists)[:, :, None, :]
    return result


def projection_intrinsics_at(episode, original, times):
    """Use corrected projection K while keeping original observation pixels fixed."""
    if not bool(episode.get("intrinsics_refined", False)):
        return np.asarray(original)
    source_t = np.asarray(episode["calibration_source_t"])
    values = np.asarray(episode["calibration_intrinsics"])
    times = np.asarray(times)
    if not np.isfinite(times).all() or times.min() < source_t[0] - 1e-8 or times.max() > source_t[-1] + 1e-8:
        raise ValueError("Projection timestamps exceed calibrated source support")
    if values.shape != (len(source_t), 3, 3) or np.any(np.diff(source_t) <= 0):
        raise ValueError("Invalid calibration timeline")
    return np.array([np.interp(times, source_t, values[:, i, j]) for i in range(3) for j in range(3)]).T.reshape(
        len(times), 3, 3
    )


def feasible_pose_scale(seed, candidate, pairs, minimum):
    """Backtrack camera translations to feasible baselines before independent image review."""
    edges = []
    invalid = False
    for p in pairs:
        a, b = p["ia"], p["ib"]
        d = seed[a, :3, 3] - seed[b, :3, 3]
        length = np.linalg.norm(d)
        if length < 1e-8:
            continue
        final = candidate[a, :3, 3] - candidate[b, :3, 3]
        change = final - d
        edges.append((d, change, length))
        invalid |= np.linalg.norm(final) < minimum * length
    if not invalid:
        return 1.0
    scale = 1.0
    for d, change, length in edges:
        aa = change @ change
        bb = 2 * d @ change
        cc = length**2 * (1 - minimum**2)
        if aa < 1e-24:
            continue
        discriminant = bb * bb - 4 * aa * cc
        if discriminant <= 0:
            continue
        first = (-bb - np.sqrt(discriminant)) / (2 * aa)
        if 0 < first < scale:
            scale = first
    return max(0.0, scale * (1 - 1e-6))
