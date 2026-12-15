"""Lower-body planning and geometric audit for the illustrative route.

The camera never moves. Search possible pelvis offsets on a common lattice
and penalize abrupt transitions. The static obstacle mask is conservative;
the independent audit samples actual 3-D collision primitives, including
the moving door. There is no claim of balance, joint limits or dynamics.
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation, Slerp

from ego_sim.worlds.cli import digest, verify

from .motion import between, motion
from .textile import initial_origins, load_fits


def path(world, desired, radius=0.335):
    m = mj.MjModel.from_xml_path(str(world / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    mask = np.ones((1200, 1400), np.uint8)
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1

    def pixel(xy):
        return np.rint((xy + [11, 1.5]) * 100).astype(np.int32)

    for i in np.flatnonzero(m.geom_group == 3):
        orientation = d.geom_xmat[i].reshape(3, 3)
        points = (m.geom_aabb[i, :3] + m.geom_aabb[i, 3:] * corners) @ orientation.T + d.geom_xpos[i]
        if points[:, 2].min() > 0.99 or points[:, 2].max() < 0.024:
            continue
        cv2.fillConvexPoly(mask, cv2.convexHull(pixel(points[:, :2])), 0)
    field = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * 0.01
    offsets = np.indices((23, 23)).reshape(2, -1).T * 0.06 - 0.66
    candidates = desired[:, None, :2] + offsets
    u, v = pixel(candidates).transpose(2, 0, 1)
    clearance = field[v.clip(0, len(field) - 1), u.clip(0, field.shape[1] - 1)]
    penalty = 510 * np.maximum(0, radius - clearance) ** 2 + np.sum(offsets**2, axis=-1)
    # Avoid shortening an unobstructed start or finish during smoothing.
    penalty[[0, -1]] += 3 * np.sum(offsets**2, axis=-1)
    # Penalize both change in offset and large absolute steps.
    cost = penalty[0]
    parent = []
    delta = cdist(offsets, offsets, "sqeuclidean")
    for k in range(1, len(desired)):
        travel = cdist(candidates[k - 1], candidates[k], "sqeuclidean")
        graph = cost[:, None] + 1.2 * delta + 2.5 * travel + 150 * np.maximum(0, np.sqrt(travel) - 0.30) ** 2
        parent.append(graph.argmin(0))
        cost = graph.min(0) + penalty[k]
    index = [int(cost.argmin())]
    for p in reversed(parent):
        index.append(p[index[-1]])
    waypoints = candidates[np.arange(len(desired)), index[::-1]]
    return gaussian_filter1d(waypoints, 0.78, axis=0)


def steps(hip, side, sign):
    """Alternate planted and swing phases along the actual travel direction."""
    centre = hip + sign * 0.095 * side
    displacement = np.linalg.norm(np.diff(hip[:, :2], axis=0), axis=1)
    turning = np.linalg.norm(np.diff(side, axis=0), axis=1)
    phase = np.r_[0, np.cumsum(displacement + 0.135 * turning)] / 0.59
    stance = np.arange(-1, phase[-1] + 1.51) + 0.25 * sign
    marks = np.column_stack([np.interp(stance, phase, x) for x in centre.T])
    k = np.searchsorted(stance, phase) - 1
    u = np.clip((phase - stance[k] - 0.25) / 0.5, 0, 1)
    blend = (u**2 * (3 - 2 * u))[:, None]
    ankle = marks[k] * (1 - blend) + marks[k + 1] * blend
    along = np.sum((ankle - hip) * side, axis=1) * sign
    ankle += np.maximum(0.083 - along, 0)[:, None] * side * sign
    ankle[:, 2] = 0.089 + 0.069 * np.sin(np.pi * u) ** 2
    return ankle


def proxy(world):
    # Free joints are only a convenient way to test each frame for collisions.
    # Forward kinematics only. Deliberately no steps or actuators in this audit.
    tree = ET.parse(world / "scene.xml").getroot()
    for asset in tree.findall("asset/*[@file]"):
        asset.set("file", str((world / asset.get("file")).resolve()))
    parts = {"pelvis": ("ellipsoid", ".166 .116 .113"), "trunk": ("ellipsoid", ".207 .135 .203")}
    for side in ("1", "-1"):
        for tag, radius in [("thigh", ".082"), ("shin", ".068")]:
            parts[tag + side] = ("capsule", radius + " .19")
        parts["foot" + side] = ("box", ".065 .135 .039")
    for key, (kind, size) in parts.items():
        body = ET.SubElement(tree.find("worldbody"), "body", name="check_" + key)
        ET.SubElement(body, "freejoint", name="check_" + key)
        ET.SubElement(
            body,
            "geom",
            name="check_" + key,
            type=kind,
            size=size,
            contype="2",
            conaffinity="1",
            pos="0 .05 -.048" if key.startswith("foot") else "0 0 0",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    return m, parts


def place(d, parts, poses, i, v):
    d.joint("fridge_hinge").qpos[0] = v["door"]
    for key in (*parts, "fridge_bottle"):
        joint = "fridge_bottle_free" if key == "fridge_bottle" else "check_" + key
        item = poses[key][i]
        d.joint(joint).qpos[:] = [*item[:3], item[6], *item[3:6]]


def clear_path(world, views, origins, fits):
    """Look for small planar translations of the entire stance at narrow passages."""
    poses = motion(views, origins, fits, planner=lambda hip: path(world, hip))
    m, parts = proxy(world)
    d = mj.MjData(m)
    moving = [k for k in parts if k != "trunk"]
    indices = np.array([m.joint("check_" + k).qposadr[0] for k in moving])
    idx = indices[:, None] + [0, 1]
    is_leg = np.array([m.geom(i).name.startswith("check_") for i in range(m.ngeom)])
    offsets = np.indices((23, 23)).reshape(2, -1).T * 0.018 - 0.198
    correction = np.zeros((len(views), 2))
    # Prefer the previous correction over abrupt changes; let it decay away.
    for i, v in enumerate(views):
        place(d, parts, poses, i, v)
        start = d.qpos[idx].copy()
        prior = correction[i - 1] * 0.57
        scores = np.linalg.norm(offsets - prior, axis=1)
        best = np.inf
        for j in scores.argsort():
            if scores[j] >= best:
                break
            d.qpos[idx] = start + offsets[j]
            mj.mj_fwdPosition(m, d)
            worst = max([0.0] + [-c.dist for c in d.contact if is_leg[c.geom[0]] != is_leg[c.geom[1]]])
            cost = scores[j] + 30 * worst
            if cost < best:
                best = cost
                correction[i] = offsets[j]
    for key in moving:
        value = np.array(poses[key])
        value[:, :2] += correction
        poses[key] = value.tolist()
    poses["spine"] = between(np.array(poses["pelvis"])[:, :3], np.array(poses["trunk"])[:, :3])
    return poses


def sample(poses, views, rate):
    """Use the same linear position interpolation and quaternion SLERP as WebGL."""
    k = np.arange(len(views))
    t = np.arange((len(views) - 1) * rate + 1) / rate
    dense = {}
    for key, values in poses.items():
        a = np.asarray(values)
        b = np.column_stack([np.interp(t, k, x) for x in a.T])
        b[:, 3:7] = Slerp(k, Rotation.from_quat(a[:, 3:7]))(t).as_quat()
        dense[key] = b.tolist()
    return dense, [{"door": angle} for angle in np.interp(t, k, [v["door"] for v in views])]


def turn(dense, frames, moving, m, parts, windows):
    """Try a limited pelvis turn before a narrow gap, with a smooth lead-in.

    Candidate turns preserve limb lengths. Search jointly with a small
    horizontal offset at the tightest points, using rigid-body contacts.
    """
    d = mj.MjData(m)
    leg = np.array([m.geom(i).name.removeprefix("check_") in moving for i in range(m.ngeom)])
    centre = np.array(dense["pelvis"])[:, :3]
    index = np.array([m.joint("check_" + k).qposadr[0] for k in moving])[:, None] + np.arange(7)
    grid = (np.indices((5, 5)).reshape(2, -1).T - 2) * 0.048
    for first, last in windows:
        lo, hi = max(0, first - 6), min(len(frames), last + 7)
        t = np.arange(lo, hi)
        fade = np.minimum(1, np.minimum(t - lo, hi - 1 - t) / 14)
        best = (np.inf, None)
        for theta in np.radians([0, -25, 25, -50, 50, -75, 75]):
            rot = Rotation.from_euler("z", (theta * fade)[:, None])
            values = []
            for key in moving:
                a = np.array(dense[key][lo:hi])
                a[:, :3] = centre[lo:hi] + rot.apply(a[:, :3] - centre[lo:hi])
                a[:, 3:7] = (rot * Rotation.from_quat(a[:, 3:7])).as_quat()
                values.append(a)
            targets = np.stack(values, axis=1)
            cost = 0.0006 * theta**2
            for h, i in enumerate(t):
                place(d, parts, dense, i, frames[i])
                here = targets[h][:, [0, 1, 2, 6, 3, 4, 5]].copy()
                optimum = np.inf
                for shift in grid:
                    d.qpos[index] = here
                    d.qpos[index[:, :2]] += shift
                    mj.mj_fwdPosition(m, d)
                    worst = max([0.0] + [-c.dist for c in d.contact if leg[c.geom[0]] != leg[c.geom[1]]])
                    optimum = min(optimum, worst**2 + 0.01 * (shift @ shift))
                cost += optimum
                if cost >= best[0]:
                    break
            if cost < best[0]:
                best = cost, targets
        for j, key in enumerate(moving):
            dense[key][lo:hi] = best[1][:, j].tolist()


def sweep(world, poses, views):
    """Search a connected offset path through each problematic time window.

    These extra controls affect only the render proxy, never the camera or
    scene. Penalize horizontal motion, avoid >5 cm correction jumps between
    consecutive 40 ms samples, and preserve all collision-free key poses as
    constraints on clearance. Return the remaining overlaps for inspection.
    """
    dense, frames = sample(poses, views, 5)
    m, parts = proxy(world)
    moving = [k for k in parts if k != "trunk"]
    idx = np.array([m.joint("check_" + k).qposadr[0] for k in moving])[:, None] + [0, 1]
    d = mj.MjData(m)
    leg = np.array([m.geom(i).name.removeprefix("check_") in moving for i in range(m.ngeom)])
    base = audit(world, dense, frames)
    windows = []
    for i in sorted({c[0] for c in base["contacts"]}):
        if windows and windows[-1][1] >= i - 10:
            windows[-1][1] = i + 10
        else:
            windows.append([i - 10, i + 10])
    turn(dense, frames, moving, m, parts, windows)
    offset = np.zeros((len(frames), 2))
    grid = (np.indices((15, 15)).reshape(2, -1).T - 7) * 0.033
    norm = np.linalg.norm(grid, axis=1)
    grid = grid[norm <= 0.235]
    distance = cdist(grid, grid)
    jump = np.where(distance <= 0.05, 8 * distance**2, np.inf)
    zero = np.linalg.norm(grid, axis=1).argmin()
    for first, last in windows:
        first = max(1, first)
        last = min(len(frames) - 2, last)
        costs = np.full(len(grid), np.inf)
        costs[zero] = 0
        parents = []
        for i in range(first, last + 1):
            place(d, parts, dense, i, frames[i])
            start = d.qpos[idx].copy()
            graph = costs[:, None] + jump
            parents.append(graph.argmin(axis=0))
            costs = graph.min(axis=0) + np.sum(grid**2, axis=1)
            for j in np.flatnonzero(np.isfinite(costs)):
                d.qpos[idx] = start + grid[j]
                mj.mj_fwdPosition(m, d)
                depth = max([0.0] + [-c.dist for c in d.contact if leg[c.geom[0]] != leg[c.geom[1]]])
                if depth > 0.005 and i % 5 == 0 and j != zero:
                    costs[j] = np.inf
                else:
                    costs[j] += 5e4 * depth**2
        j = zero
        for i in range(last, first - 1, -1):
            offset[i] = grid[j]
            j = parents[i - first][j]
    for key in moving:
        values = np.array(dense[key])
        values[:, :2] += offset
        dense[key] = values.tolist()
    dense["spine"] = between(np.array(dense["pelvis"])[:, :3], np.array(dense["trunk"])[:, :3])
    return dense, frames, offset


def audit(world, poses, views):
    m, parts = proxy(world)
    d = mj.MjData(m)
    collisions = []
    for i, v in enumerate(views):
        place(d, parts, poses, i, v)
        mj.mj_forward(m, d)
        for contact in d.contact:
            if contact.dist >= -0.01:
                continue
            a, b = sorted(m.geom(g).name for g in contact.geom)
            if a.startswith("check_") != b.startswith("check_"):
                collisions.append([i, a, b, -float(contact.dist)])
    slip = []
    for key in ("foot-1", "foot1"):
        p = np.array(poses[key])
        ground = p[:, 2] < 0.092
        slip.extend(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=-1)[ground[1:] & ground[:-1]])
    return dict(
        frames=len(views),
        overlap_frames=len({x[0] for x in collisions}),
        grounded_pairs=len(slip),
        mean_slide_m=float(np.mean(slip)),
        contacts=collisions,
    )


def compare(world, cloth, out):
    binding = verify(world)
    cams = json.loads((world / "cameras.json").read_text())
    views = [cams[f"{i:05d}.png"] for i in range(len(cams))]
    origins = initial_origins(world)
    fits = load_fits(world, cloth)
    report = dict(
        scene=binding["scene.xml"],
        cloth=digest(cloth),
        scope="Hip, torso, feet and leg proxies vs room. 5 Hz and 25 Hz, overlap >10 mm. No balance or arm test.",
    )
    coarse = clear_path(world, views, origins, fits)
    dense, frames, correction = sweep(world, coarse, views)
    report["max_shift_m"] = float(np.linalg.norm(correction, axis=1).max())
    report["max_increment_m"] = float(np.linalg.norm(np.diff(correction, axis=0), axis=1).max())
    for key, poses, cameras in [
        ("before", motion(views, origins, fits), views),
        ("after", {k: v[::5] for k, v in dense.items()}, views),
        ("interpolated_25hz", dense, frames),
    ]:
        entry = report[key] = audit(world, poses, cameras)
        print(key, {k: v for k, v in entry.items() if k != "contacts"}, flush=True)
    with out.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
