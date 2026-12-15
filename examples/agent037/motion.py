"""Illustrative IK for the viewer, independent of evaluation and free dynamics.

The only moving viewpoint measurement is an RGB SfM camera. Action timing and
endpoints are hand estimates from fit frames. Locomotion, joints, hidden limbs,
grasps and textile compression are priors. Never use as contact or robot labels.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def pose(p, rot=None, scale=None):
    n = len(p)
    q = np.tile([0, 0, 0, 1], (n, 1)) if rot is None else Rotation.from_matrix(rot).as_quat()
    if scale is None:
        scale = np.ones((n, 3))
    return np.column_stack([p, q, scale]).round(6).tolist()


def track(n, pairs):
    times, values = zip(*pairs, strict=True)
    a = np.asarray(values)
    return np.column_stack([np.interp(np.arange(n), times, x) for x in a.T])


def between(a, b):
    z = unit(b - a)
    x = unit(np.cross(z, np.where(abs(z[:, 2:]) > 0.96, [0, 1, 0], [0, 0, 1])))
    return pose(
        (a + b) * 0.5,
        np.stack((x, np.cross(z, x), z), axis=-1),
        np.column_stack([np.ones((len(a), 2)), np.linalg.norm(a - b, axis=1)]),
    )


def bend(a, b, guide, length):
    ab = unit(b - a)
    lateral = unit(guide - ab * np.sum(guide * ab, axis=-1, keepdims=True))
    h = np.sqrt(np.maximum(0.0004, length**2 - 0.25 * np.sum((b - a) ** 2, axis=-1, keepdims=True)))
    return 0.5 * (a + b) + h * lateral


def motion(views, origins, fits=None, *, planner=None):
    n = len(views)
    t = np.arange(n)
    c = np.array([v["pos"] for v in views])
    R = Rotation.from_quat(np.roll([v["quat"] for v in views], -1, axis=1)).as_matrix()
    side = R[:, :, 0].copy()
    side[:, 2] = 0
    side = unit(gaussian_filter1d(side, 1.8, axis=0))
    up = np.tile([0.0, 0.0, 1.0], (n, 1))
    f = np.cross(up, side)
    root = np.stack([side, f, up], axis=-1)
    torso = c - 0.13 * f - 0.32 * up
    yaw = Rotation.from_euler("z", [[v["door"]] for v in views]).as_matrix()
    hinge = origins["fridge_door"]

    def moved(p):
        return (yaw @ (p - hinge)) + hinge

    bottle = moved(origins["fridge_bottle"])
    pick = track(
        n,
        [
            (110, bottle[110]),
            (112, [1.16, 3.43, 0.899]),
            (115, [1.52, 3.64, 1.18]),
            (117, [1.48, 3.81, 1.21]),
            (122, [1.45, 4.19, 1.045]),
        ],
    )
    bottle[110:] = pick[110:]
    shirt = track(
        n,
        [
            (172, origins["henley"]),
            (178, [-5.1, 1.91, 1.48]),
            (185, [-4.72, 2.61, 1.18]),
            (190, [-4.93, 2.69, 1.51]),
            (196, [-4.97, 3.09, 1.22]),
            (200, [-4.96, 3.32, 0.764]),
            (206, [-4.95, 3.02, 1.31]),
            (211, [-4.96, 3.14, 1.27]),
            (216, [-4.94, 3.12, 0.872]),
            (224, [-4.94, 3.075, 0.839]),
            (230, [-4.94, 3.026, 0.767]),
        ],
    )
    angles = track(
        n,
        [
            (172, [1.704, 0]),
            (182, [0.83, -0.44]),
            (190, [0.068, -0.32]),
            (195, [0.04, -0.96]),
            (200, [0.04, -1.57]),
            (206, [0.04, -0.63]),
            (211, [0.04, -0.84]),
            (217, [0.04, -1.47]),
            (230, [0.04, -1.57]),
        ],
    )
    textile = Rotation.from_euler("ZX", angles).as_matrix()
    shrink = track(
        n,
        [
            (177, [1, 1, 1]),
            (190, [1.38, 1, 0.74]),
            (200, [1.1, 1, 0.60]),
            (211, [1.32, 1, 0.50]),
            (230, [1.14, 1, 0.32]),
        ],
    )
    if fits:
        estimates = track(n, fits)
        start = fits[0][0]
        shirt[start:] = estimates[start:, :3]
        shrink[start:, 0] = estimates[start:, 3]
        shrink[start:, 2] = estimates[start:, 4]
    rolls = track(
        n,
        [(284, origins["rolls"]), (290, [-8.13, 1.96, 1.293]), (295, [-8.136, 1.83, 1.22]), (302, [-8.24, 0.52, 0.56])],
    )
    poses = {
        "cam": pose(c, R),
        "helmet": pose(c - 0.084 * f, R),
        "trunk": pose(torso, root),
        "fridge_door": pose(np.tile(hinge, (n, 1)), yaw),
        "fridge_bottle": pose(bottle),
        "henley": pose(shirt, textile, shrink),
        "rolls": pose(rolls, Rotation.from_euler("z", np.full((n, 1), 1.67)).as_matrix()),
    }
    dist = np.cumsum(
        np.linalg.norm(np.diff(gaussian_filter1d(c[:, :2], 1.4, axis=0), axis=0, prepend=c[:1, :2]), axis=1)
    )
    stride = np.clip(np.gradient(dist) / 0.14, 0, 1)
    hip = torso - 0.535 * up - 0.095 * f
    if planner:
        hip[:, :2] = planner(hip)
        hip[:, 2] = np.clip(hip[:, 2] + 0.15, 0.878, 0.985)
        torso[:, :2] = 0.73 * torso[:, :2] + 0.27 * hip[:, :2]
        poses["trunk"] = pose(torso, root)
    poses["pelvis"] = pose(hip, root)
    poses["spine"] = between(hip, torso)
    handle = moved(np.array([1.286, 3.538, 0.808]))
    angle = 2 * np.pi * np.clip((t - 449) / 13, 0, 1) * 1.45
    radius = 0.016 + 0.031 * np.clip((t - 449) / 13, 0, 1)
    pen = np.stack([-0.706 + radius * np.cos(angle), 6.551 + radius * np.sin(angle), np.full(n, 0.635)], axis=-1)
    light = track(
        n,
        [
            (433, [-0.608, 6.562, 0.64]),
            (439, [-0.634, 6.56, 0.81]),
            (449, pen[449]),
            (462, pen[462]),
            (470, [-0.85, 6.59, 0.785]),
            (476, [-0.798, 6.786, 0.637]),
        ],
    )
    light[449:463] = pen[449:463]
    poses["redpen"] = between(
        light,
        light
        + track(n, [(433, [0, 0.123, 0]), (438, [-0.071, 0, 0.10]), (469, [-0.071, 0, 0.10]), (476, [0, 0.123, 0])]),
    )
    for j in (-1, 1):
        suffix = str(j)
        shoulder = torso + j * 0.216 * side + 0.092 * up
        palm = torso + j * 0.29 * side + 0.138 * f - 0.452 * up
        anchors = []
        if j > 0:
            anchors.extend(
                [
                    (60, [1.615, 4.17, 1.02]),
                    (66, [1.748, 4.245, 1.062]),
                    (70, [1.856, 4.154, 1.436]),
                    (75, [1.61, 4.20, 1.064]),
                    (82, handle[82]),
                ]
            )
            anchors.extend((i, handle[i]) for i in range(85, 117))
            anchors.extend([(168, shirt[168] + [0, 0, -0.15]), (257, [-6.86, 0.24, 1.03]), (263, [-7.1, 0.51, 0.86])])
            anchors.extend((i, rolls[i] + [0.02, 0, 0.167]) for i in range(280, 302))
            anchors.extend((i, light[i] + [-0.04, 0, 0.074]) for i in range(435, 474))
            anchors.extend([(476, [-0.69, 6.469, 0.72]), (482, [-0.711, 6.593, 0.711]), (490, [-0.685, 6.537, 0.722])])
        else:
            anchors.extend((i, bottle[i] + [-0.019, 0.012, 0.119]) for i in range(105, 126))
            anchors.extend(
                [
                    (172, [-5.254, 1.643, 1.55]),
                    (176, [-5.254, 1.641, 1.58]),
                    (295, rolls[295] - [0, 0, 0.13]),
                    (480, [-0.812, 6.716, 0.69]),
                    (490, [-0.81, 6.72, 0.674]),
                ]
            )
        for i in range(179, 232):
            if 198 <= i <= 202:
                continue
            anchors.append((i, shirt[i] + textile[i] @ [j * 0.174 * shrink[i, 0], -0.025, -0.05]))
        anchors.sort(key=lambda pair: pair[0])
        for i, p in anchors:
            palm[i] = p
        for (i, p), (k, q) in zip(anchors, anchors[1:], strict=False):
            if k - i <= 9:
                palm[i : k + 1] = np.linspace(p, q, k - i + 1)
        for i, p in anchors:
            for k in (i - 1, i + 1):
                if not any(u == k for u, _ in anchors):
                    palm[k] = 0.65 * np.asarray(p) + 0.35 * palm[k]
        palm = gaussian_filter1d(palm, 0.67, axis=0)
        elbow = bend(shoulder, palm, j * 0.8 * side - 0.83 * up - 0.25 * f, 0.354)
        axis = unit(palm - elbow)
        cross = unit(np.cross(axis, side))
        poses["hand" + suffix] = pose(palm, np.stack((np.cross(cross, axis), cross, axis), axis=-1))
        poses["upper" + suffix] = between(shoulder, elbow)
        poses["lower" + suffix] = between(elbow, palm - axis * 0.056)
        phase = dist * 2 * np.pi / 1.14
        ankle = hip + j * 0.127 * side + f * (0.015 + j * 0.195 * np.sin(phase) * stride)[:, None]
        ankle[:, 2] = 0.089 + 0.08 * stride * np.maximum(0, j * np.cos(phase))
        if planner:
            from .stride import steps

            ankle = steps(hip, side, j)
        guide = unit(f + j * 0.27 * side) if planner else f
        knee = bend(hip + j * 0.104 * side, ankle, guide, 0.459)
        poses["thigh" + suffix] = between(hip + j * 0.104 * side, knee)
        poses["shin" + suffix] = between(knee, ankle)
        poses["foot" + suffix] = pose(ankle, root)
    return poses
