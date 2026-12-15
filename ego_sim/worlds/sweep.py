"""Plane sweep with view selection and geometric cross-checks. Input poses are camera-to-world."""

import cv2
import numpy as np


def sources(c, r, i):
    dist = np.linalg.norm(c - c[i], axis=1)
    facing = r[:, :, 2] @ r[i, :, 2]
    p = c[i] + r[i, :, 2] * 2
    direction = (p - c) / np.maximum(1e-6, np.linalg.norm(p - c, axis=1))[:, None]
    quality = (direction * r[:, :, 2]).sum(1) + 0.25 * facing - 0.38 * abs(dist - 0.28)
    valid = (dist > 0.04) & (dist < 1.6) & (facing > 0.25)
    return [int(j) for j in np.argsort(-quality) if valid[j]][:5]


def plane_homography(c, r, k, i, j):
    # H(z) maps anchor pixels to the second view for planes parallel to the sensor.
    a = k @ r[j].T
    return a @ r[i] @ np.linalg.inv(k), a @ (c[i] - c[j])


def sweep(images, c, r, k, i, ids, steps=112):
    a = images[i]
    h, w = a.shape
    if len(ids) < 2:
        return np.zeros((h, w), "f")
    transforms = [plane_homography(c, r, k, i, j) for j in ids]
    planes = np.linspace(0.1, 2.35, steps, dtype="f")
    volume = np.empty((steps, h, w), "f")
    for index, inv in enumerate(planes):
        best = np.full((h, w), 255, np.uint8)
        second = best.copy()
        for j, (rot, offset) in zip(ids, transforms, strict=True):
            mat = rot.copy()
            mat[:, 2] += inv * offset
            b = cv2.warpPerspective(images[j], mat, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            cost = cv2.absdiff(a, b)
            cost[b == 0] = 255
            cost = cv2.blur(cost, (5, 5))
            second = cv2.min(second, cv2.max(best, cost))
            best = cv2.min(best, cost)
        volume[index] = best.astype("f") + second
    # Suppress textureless ties and require a distinct minimum, allowing a broad local trough.
    idx = volume.argmin(axis=0)
    y, x = np.indices(a.shape)
    cost = volume[idx, y, x]
    before = volume[np.maximum(idx - 1, 0), y, x]
    after = volume[np.minimum(idx + 1, steps - 1), y, x]
    delta = 0.5 * (before - after) / np.maximum(before + after - 2 * cost, 0.5)
    for d in range(-3, 4):
        volume[(idx + d).clip(0, steps - 1), y, x] = 512
    valid = (cost < 36) & (idx > 0) & (idx < steps - 1) & (volume.min(axis=0) > cost * 1.08 + 2)
    return np.where(valid, 1 / (planes[idx] + delta * (planes[1] - planes[0])), 0).astype("f")


def filter_views(depth, c, r, k, i, ids):
    z = depth[i]
    y, x = np.indices(z.shape, dtype="f")
    pix = np.stack((x, y, np.ones_like(x)), axis=-1)
    count = np.zeros_like(z, dtype=np.uint8)
    for j in ids:
        rot, t = plane_homography(c, r, k, i, j)
        pred = (pix @ rot.T) * z[..., None] + t
        uv = pred[:, :, :2] / np.maximum(0.01, pred[:, :, 2:])
        b = cv2.remap(depth[j], uv.astype("f"), None, cv2.INTER_NEAREST)
        count += (z > 0) & (b > 0) & (abs(pred[:, :, 2] - b) < 0.016 + 0.023 * b)
    return count
