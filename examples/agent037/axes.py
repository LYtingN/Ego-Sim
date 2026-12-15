"""Estimate gravity and Manhattan frame with multi-camera vanishing lines, no calibration files."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap as p
from scipy.spatial.transform import Rotation


def estimate(fit, model, output):
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    m = p.Reconstruction(model)
    images = sorted(m.images.values(), key=lambda i: i.name)
    R = np.array([im.cam_from_world().rotation.matrix().T for im in images])
    C = np.array([im.projection_center() for im in images])
    ids = np.array([int(im.name[:-4]) for im in images])
    K = m.cameras[1].calibration_matrix()
    lsd = cv2.createLineSegmentDetector()
    lines = []
    for im, r in zip(images, R, strict=True):
        pix = cv2.imread(str(fit / im.name), 0)
        segments = lsd.detect(pix)[0]
        if segments is None:
            continue
        xy = segments.reshape(-1, 2, 2)
        lengths = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
        xy = xy[lengths > 35]
        rays = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], axis=-1) @ np.linalg.inv(K).T @ r.T
        normals = np.cross(rays[:, 0], rays[:, 1])
        lines.append(normals / np.linalg.norm(normals, axis=1, keepdims=True))
    L = np.vstack(lines)
    u = np.linalg.eigh(R[:, :, 0].T @ R[:, :, 0])[1][:, 0]
    if u @ R[:, :, 1].mean(axis=0) > 0:
        u = -u
    right = R[0, :, 0]

    def frame(z):
        y = np.cross(z, right)
        y = y / np.linalg.norm(y)
        return np.array([np.cross(y, z), y, z]).T

    for tol in [0.18, 0.10, 0.05, 0.025, 0.012, 0.006] * 2:
        a = L[np.abs(L @ u) < tol]
        v = np.linalg.eigh(a.T @ a)[1][:, 0]
        u = v * np.sign(v @ u)
    Q = frame(u)
    trials = Q @ Rotation.from_euler("z", np.linspace(-45, 45, 721)[:, None], degrees=True).as_matrix()
    scores = np.stack([np.sum(np.minimum(np.abs(L @ q[:, 0]), np.abs(L @ q[:, 1])) < 0.006) for q in trials])
    Q = trials[scores.argmax()]
    points = [pt for pt in m.points3D.values() if pt.track.length() >= 3 and pt.error < 1.2]
    X = np.stack([pt.xyz for pt in points])
    rgb = np.stack([pt.color for pt in points])
    print("axes", Q, "inliers", np.mean(np.min(abs(L @ Q), axis=1) < 0.007), "views", len(C))
    np.savez(output, C=(C - C[0]) @ Q, R=Q.T @ R, X=(X - C[0]) @ Q, rgb=rgb, K=K, ids=ids)


if __name__ == "__main__":
    estimate(*map(Path, sys.argv[1:]))
