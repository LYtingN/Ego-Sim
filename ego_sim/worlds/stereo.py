"""Calibrated RGB pair rectification and multi-baseline agreement in the anchor image."""

import cv2
import numpy as np


def neighbors(c, r, i, count=4):
    offset = (c - c[i]) @ r[i]
    length = np.linalg.norm(offset, axis=1)
    facing = r[:, :, 2] @ r[i, :, 2]
    radial = abs(offset[:, 2]) / np.maximum(length, 1e-8)
    cost = np.abs(length - 0.23) + 1.4 * (1 - facing) + 0.21 * radial
    valid = (length > 0.055) & (length < 0.72) & (facing > 0.70) & (radial < 0.8)
    result = []
    for j in np.argsort(cost):
        if valid[j] and all(np.linalg.norm(c[j] - c[k]) > 0.045 for k in result):
            result.append(int(j))
            if len(result) >= count:
                break
    return result


def pair(a, b, centers, rotations, k, i, j, stride=3):
    """Rectify into a common frame with X parallel to baseline. Return anchor Z in world units."""
    diff = centers[j] - centers[i]
    length = np.linalg.norm(diff)
    x = diff / length
    y = np.cross(rotations[i, :, 2] + rotations[j, :, 2], x)
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("epipole near principal point")
    y /= np.linalg.norm(y)
    basis = np.stack((x, y, np.cross(x, y)), axis=1)
    h, w = a.shape[:2]
    kr = np.array([[430, 0, 448], [0, 430, 304], [0, 0, 1.0]])
    shape = (896, 608)
    left, right = [kr @ basis.T @ rotations[q] @ np.linalg.inv(k) for q in (i, j)]
    p, q = [cv2.warpPerspective(img, mat, shape) for img, mat in [(a, left), (b, right)]]
    nd = int(np.clip(np.ceil(length * 430 / 0.64 / 16) * 16, 64, 208))
    matcher = cv2.StereoSGBM_create(
        0,
        nd,
        5,
        P1=8 * 25,
        P2=32 * 25,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=10,
        speckleWindowSize=60,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = matcher.compute(p, q).astype("f") / 16
    v, u = np.mgrid[:h:stride, :w:stride]
    ray = np.stack((u, v, np.ones_like(u)), axis=-1) @ left.T
    px = np.rint(ray[:, :, :2] / np.maximum(ray[:, :, 2:], 1e-7)).astype(int)
    ix, iy = px[:, :, 0], px[:, :, 1]
    valid = (ix >= nd + 4) & (ix < shape[0] - 4) & (iy >= 4) & (iy < shape[1] - 4) & (ray[:, :, 2] > 0.25)
    ix, iy = ix.clip(0, shape[0] - 1), iy.clip(0, shape[1] - 1)
    parallax = disp[iy, ix]
    z = kr[0, 0] * length / np.maximum(parallax * ray[:, :, 2], 1e-5)
    patch = cv2.dilate(p, np.ones((7, 7), np.uint8)) - cv2.erode(p, np.ones((7, 7), np.uint8))
    shift = np.rint(ix - parallax).astype(int).clip(0, shape[0] - 1)
    matched = q[iy, shift]
    valid &= (parallax > 5) & (z < 10) & (z > 0.27) & (patch[iy, ix] >= 9) & (matched > 2)
    valid &= abs(p[iy, ix].astype(int) - matched) < 24
    return np.where(valid, z, 0).astype("f")


def consensus(planes):
    """Pick the largest mutually supported depth neighborhood, never count a missing pair."""
    votes = np.asarray(planes)
    best = np.zeros_like(votes[0])
    count = np.zeros_like(best, dtype=np.uint8)
    for z in votes:
        agree = (abs(votes - z) < (0.012 + 0.016 * z)) & (votes > 0) & (z > 0)
        n = agree.sum(axis=0)
        take = (n > count) & (n >= 2)
        best[take] = (votes * agree).sum(axis=0)[take] / n[take]
        count[take] = n[take]
    return best, count
