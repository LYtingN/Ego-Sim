"""RGB-derived camera alignment and an editable program for the lab."""

import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ego_sim.worlds.builder import vec
from ego_sim.worlds.cli import digest

from . import room
from .finish import floor_finish


def author(w, root, out, *, decorators=()):
    p = root / "refine.npz"
    d = np.load(p)
    ids, K, C, R, X = [d[k] for k in ("ids", "K", "C", "R", "X")]
    expected = [i for i in range(564) if i % 5 in (0, 2)]
    if not np.array_equal(ids, expected) or not all(np.isfinite(v).all() for v in (C, R, X, K)):
        raise ValueError("RGB registration incomplete. Inspect component splits before authoring.")
    # Fix the scale ambiguity using a nominal 1.804 m initial head-camera height.
    # The origin and axes are tied to the first camera and room vanishing lines.
    height = X[X[:, 2] < 0, 2]
    hist, edges = np.histogram(height, bins=320, range=(np.percentile(height, 0.5), 0))
    peak = edges[hist.argmax()]
    floor = np.median(height[np.abs(height - peak) < 0.015 * abs(peak)])
    scale = -1.804 / floor
    C = C * scale + [0, 0, 1.804]
    X = X * scale + [0, 0, 1.804]
    np.savez_compressed(out / "observed.npz", xyz=X, rgb=d["rgb"], camera_centers=C, rotations=R, frames=ids, K=K)
    # Rectified 0.9 m wood sample from the clear aisle at 27 seconds.
    i = ids.tolist().index(135)
    a = np.array(
        [[-1.60 + dx, 2.60 + dy, 0] for dx, dy in [(-0.45, 0.45), (0.45, 0.45), (0.45, -0.45), (-0.45, -0.45)]]
    )
    u = (a - C[i]) @ R[i] @ K.T
    uv = (u[:, :2] / u[:, 2:]).astype("f")
    mat = cv2.getPerspectiveTransform(uv, np.float32([[0, 0], [256, 0], [256, 256], [0, 256]]))
    tile = cv2.warpPerspective(cv2.imread(str(root / "fit/00135.png")), mat, (256, 256))
    doubled = np.concatenate([tile, tile[:, ::-1]], axis=1)
    cv2.imwrite(str(out / "oak.png"), np.concatenate([doubled, doubled[::-1]], axis=0))
    fovy = np.degrees(2 * np.arctan(216 / K[1, 1]))
    cams = {}
    rot = Slerp(ids, Rotation.from_matrix(R @ np.diag([1, -1, -1])))
    for n in range(int(ids[0]), int(ids[-1]) + 1):
        pos = [float(np.interp(n, ids, x)) for x in C.T]
        quat = np.roll(rot(n).as_quat(), 1).tolist()
        # Image-space inspection guess for reference rendering only.
        angle = float(np.interp(n, [85, 90, 95, 100, 110, 119, 125], [0, 0.59, 1.01, 1.48, 1.57, 1.47, 0]))
        cams[f"{n:05d}.png"] = dict(
            pos=pos, quat=quat, fovy=fovy, door=angle, source="sfm" if n in ids else "interpolated"
        )
    (out / "cameras.json").write_text(json.dumps(cams, indent=2))
    ET.SubElement(w.node, "camera", name="ego", pos=vec(C[0]), quat=vec(cams["00000.png"]["quat"]), fovy=str(fovy))
    room.shell(w)
    room.kitchen(w)
    room.lounge(w)
    room.workstations(w)
    room.details(w)
    for decorate in decorators:
        decorate(w, out)
    floor_finish(w, out)
    return dict(
        observations={
            "sparse_points": len(X),
            "registered": len(ids),
            "map_sha256": digest(p),
            "appearance": "oak.png rectified from fit frame 135. Tiled with inferred contact shading.",
            "kitchen": [10, 45, 80, 90, 100, 110, 120],
            "lounge": [145, 155, 160, 240, 250, 310, 335],
            "office": [0, 385, 390, 400, 410, 420, 425, 435, 505, 520],
        },
        priors={
            "geometry": "All MJCF solids are inferred, including furniture, walls and occlusions.",
            "scale": "Assumed camera height 1.804 m, consistent with nominal 74 cm table. No surveyed scale.",
            "dynamics": "Inferred joints, hidden shelves, drawer travel, mass, friction and collision.",
            "motion": "Interpolated camera gaps and door motion. No avatar trajectory.",
        },
        excluded=["observed avatar", "cloth dynamics", "paper markings", "robot policy", "independent validation"],
    )
