"""Make learned XYZ maps and pinhole depth fusion use the same camera rays.

The upstream centered, equal-focal camera approximation is preserved separately.
We estimate fx, fy, cx, cy from image/XYZ correspondences using one fixed robust
linear estimator. This is calibration, not a per-video parameter search.
"""

import numpy as np


def calibrate(points, valid, original, robust_iterations=5, huber_pixels=3., minimum_points=100):
    height, width = points.shape[:2]
    y, x = np.indices((height, width))
    good = valid & np.isfinite(points).all(-1) & (points[..., 2] > .05)
    if good.sum() < minimum_points:
        return original.copy(), points.copy(), {'accepted': False, 'reason': 'insufficient camera correspondences'}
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
            weights = np.minimum(1., huber_pixels / np.maximum(error, 1e-6))
        K[axis, axis], K[axis, 2] = fit
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Invalid camera calibration from predicted pointmap')

    def errors(camera):
        projected = normalized * [camera[0, 0], camera[1, 1]] + camera[:2, 2]
        return np.linalg.norm(projected - pixels, axis=-1)

    before, after = errors(original), errors(K)
    if np.median(after) > np.median(before):
        return original.copy(), points.copy(), {'accepted': False, 'reason': 'camera fit did not improve ray consistency'}
    rays = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1)
    rectified = rays * points[..., 2:3]
    return K, rectified, {'accepted': True, 'points': int(good.sum()),
                          'before_median_px': float(np.median(before)), 'after_median_px': float(np.median(after)),
                          'ray_displacement_median_m': float(np.median(np.linalg.norm(rectified[good] - points[good], axis=-1)))}
