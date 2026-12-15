"""Constrain the illustrative garment keyframes by RGB bounding boxes.

Visibility is estimated from the plum color, not object labels. The coarse
shirt extent and table height are priors. A changing width and length stand
in for draping and folding. This estimates visual transforms only.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_sim.worlds.cli import check_split, digest, verify

from .motion import motion

# The torso panel plus the two sleeves, in the collar frame.
OUTLINE = np.array(
    [
        [-0.206, 0, -0.04],
        [0.206, 0, -0.04],
        [-0.195, 0, -0.69],
        [0.195, 0, -0.69],
        [0, 0, -0.06],
        [0, 0, -0.703],
        [-0.222, 0, -0.36],
        [0.222, 0, -0.36],
    ]
)


def mask(image):
    b, g, r = cv2.split(image.astype(np.int16))
    purple = ((r > g * 1.31) & (b > 1.17 * g) & (r > 68) & (r > b + 5)).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(purple, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    )
    if count < 2:
        return None
    best = stats[1:, 4].argmax() + 1
    return (labels == best) if stats[best, 4] > 4500 else None


def projection(camera, p, R, s):
    Q = Rotation.from_quat(np.roll(camera["quat"], -1)).as_matrix()
    v = ((OUTLINE * s) @ R.T + p - camera["pos"]) @ Q
    focal = 216 / np.tan(np.radians(camera["fovy"] * 0.5))
    return v[:, :2] * [focal, -focal] / np.maximum(0.12, -v[:, 2:]) + [384, 216]


def estimate(image, camera, prior, index):
    observed = mask(image)
    if observed is None:
        return None
    y, x = np.nonzero(observed)
    box = np.array([x.min(), y.min(), x.max(), y.max()])
    rot = Rotation.from_quat(prior[3:7]).as_matrix()
    initial = np.r_[prior[:3], prior[7], prior[9]]

    def residual(state):
        p = state[:3]
        s = [state[3], 1.0, state[4]]
        uv = projection(camera, p, rot, s)
        err = np.r_[uv.min(0), uv.max(0)] - box
        for i, b in enumerate([0, 0, 767, 431]):
            if box[i] == b:
                err[i] = max(0, err[i]) if not b else min(0, err[i])
        low = (OUTLINE * s @ rot.T + p)[:, 2].min()
        return np.r_[
            err / 20,
            (state - initial) / [0.124, 0.144, 0.14, 0.27, 0.17],
            min(low - 0.74, 0) / 0.016,
            (low - 0.755) / 0.018 if 199 <= index <= 202 or index >= 223 else 0.0,
        ]

    params = least_squares(
        residual, initial, bounds=([-5.47, 2.18, 0.74, 0.52, 0.18], [-4.42, 3.57, 1.73, 1.66, 1.14]), loss="soft_l1"
    ).x
    return params.tolist()


def fit(world, root, dest):
    binding = verify(world)
    split = check_split(root)
    if split != json.loads((world / "provenance.json").read_text())["split_sha256"]:
        raise ValueError("unexpected input split")
    poses = json.loads((world / "cameras.json").read_text())
    views = [poses[f"{i:05d}.png"] for i in range(len(poses))]
    prior = motion(views, initial_origins(world))["henley"]
    fits = {}
    for i in range(189, 233):
        file = root / "fit" / f"{i:05d}.png"
        if not file.is_file():
            continue
        value = estimate(cv2.imread(str(file)), views[i], prior[i], i)
        if value:
            fits[i] = value
    if check_split(root) != split or len(fits) < 3:
        raise ValueError("incomplete observations")
    with dest.open("x") as f:
        json.dump(
            dict(
                scene=binding["scene.xml"],
                cameras=binding["cameras.json"],
                split=split,
                source=digest(Path(__file__)),
                method="visual shirt proxy from fit RGB",
                fits=fits,
            ),
            f,
            indent=2,
        )


def initial_origins(world):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(world / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return {s: d.body(s).xpos.copy() for s in ("henley", "rolls", "fridge_bottle", "fridge_door")}


def load_fits(world, file):
    values = json.loads(file.read_bytes())
    binding = verify(world)
    if values["scene"] != binding["scene.xml"] or values["cameras"] != binding["cameras.json"]:
        raise ValueError("motion and room do not match")
    return sorted((int(i), p) for i, p in values["fits"].items())


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
