"""Backend-independent checks for photo reconstruction interchange files."""

import numpy as np


def validate_predictions(pred, expected_views=None):
    required = ('pts3d', 'depth_z', 'intrinsics', 'camera_poses', 'mask', 'img_no_norm')
    missing = [name for name in required if name not in pred]
    if missing:
        raise ValueError(f'Missing prediction fields: {missing}')
    depth = pred['depth_z']
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError('depth_z must have shape [views, height, width, 1]')
    n, h, w = depth.shape[:3]
    if n < 2 or min(h, w) < 2 or (expected_views is not None and n != expected_views):
        raise ValueError('Invalid image dimensions or input/prediction view count mismatch')
    for name, shape in {'pts3d': (n, h, w, 3), 'mask': depth.shape,
                        'img_no_norm': (n, h, w, 3), 'intrinsics': (n, 3, 3),
                        'camera_poses': (n, 4, 4)}.items():
        if pred[name].shape != shape:
            raise ValueError(f'{name} must have shape {shape}')
    for name in ('camera_poses', 'intrinsics', 'img_no_norm'):
        if not np.isfinite(pred[name]).all():
            raise ValueError(f'{name} contains non-finite values')
    if pred['img_no_norm'].min() < 0 or pred['img_no_norm'].max() > 1.001:
        raise ValueError('RGB values must be in [0, 1]')
    poses, K = pred['camera_poses'], pred['intrinsics']
    rotation = poses[:, :3, :3]
    if not (np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-3)
            and np.allclose(np.linalg.det(rotation), 1., atol=1e-3)
            and np.allclose(poses[:, 3], [0., 0., 0., 1.])):
        raise ValueError('Camera poses must be rigid OpenCV camera-to-world transforms')
    if not (np.all(K[:, 0, 0] > 0) and np.all(K[:, 1, 1] > 0)
            and np.allclose(K[:, 2], [0., 0., 1.])):
        raise ValueError('Invalid pinhole intrinsics')
    if not np.isin(pred['mask'], [0, 1]).all():
        raise ValueError('Validity mask must be binary')
    rows = []
    for i in range(n):
        good = pred['mask'][i, ..., 0].astype(bool)
        if not good.any():
            raise ValueError(f'View {i} has no valid observations')
        points, z = pred['pts3d'][i][good], depth[i, ..., 0][good]
        if not np.isfinite(points).all() or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError(f'View {i} has invalid geometry inside its validity mask')
        local = (points - poses[i, :3, 3]) @ poses[i, :3, :3]
        if not np.allclose(local[:, 2], z, atol=1e-4, rtol=1e-3):
            raise ValueError(f'View {i}: depth and world points use inconsistent coordinates')
        # Bounded sampling keeps this audit usable on larger collections.
        step = max(1, len(points) // 10000)
        projected = local[::step] @ K[i].T
        pixels = np.stack(np.where(good)[::-1], axis=-1)[::step]
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:3] - pixels, axis=-1)
        p95 = float(np.percentile(error, 95))
        rows.append({'view': i, 'valid_pixels': int(good.sum()), 'reprojection_p95_px': p95,
                     'pointmap_matches_pinhole_within_2px_p95': p95 <= 2.})
    return {'status': 'passed', 'views': rows, 'image_size': [w, h],
            'scope': 'File and rigid-coordinate validity; pointmap/pinhole residuals reported separately, not ground-truth accuracy'}
