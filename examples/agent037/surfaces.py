"""Fit explicit supports from multi-view depth, keeping the RGB estimates separately exportable."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ego_sim.worlds import sweep as planes
from ego_sim.worlds.builder import vec
from ego_sim.worlds.cli import check_split, digest
from ego_sim.worlds.palette import calibrate

from . import revision, sweep, trim
from .finish import floor_finish


def points(out, root):
    source = out.parent / "cross"
    record = json.loads((source / "pairs.json").read_text())
    if (
        digest(source / "depth.npz") != record["depth"]
        or digest(out / "observed.npz") != record["observed"]
        or check_split(root) != record["split"]
        or digest(Path(planes.__file__)) != record["algorithm"]
        or digest(Path(sweep.__file__)) != record["source"]
    ):
        raise ValueError("Mismatch between sparse map, depth and fit images")
    p = np.load(out / "observed.npz")
    d = np.load(source / "depth.npz")
    if not np.array_equal(p["frames"], d["frames"]):
        raise ValueError("Mismatched frame order")
    z = d["depth"]
    i, y, x = np.where(z > 0)
    y *= int(d["stride"])
    x *= int(d["stride"])
    rays = np.column_stack((x, y, np.ones_like(y))) @ np.linalg.inv(p["K"]).T
    rays *= z[z > 0, None]
    xyz = np.empty_like(rays, dtype="f")
    color = np.empty_like(rays, dtype="uint8")
    for j, frame in enumerate(p["frames"]):
        s = slice(*i.searchsorted([j, j + 1]))
        xyz[s] = rays[s] @ p["rotations"][j].T + p["camera_centers"][j]
        color[s] = cv2.imread(str(root / "fit" / f"{frame:05d}.png"))[y[s], x[s], ::-1]
    return xyz, color, p["frames"][i], record


def surface(xyz, frames, axis, lo, hi):
    """Select the strongest mode in a bounded region, robustly refit using equal weight per view."""
    mask = np.all((xyz > lo) & (xyz < hi), axis=1)
    value = xyz[mask, axis]
    t = frames[mask]
    bins = round((hi[axis] - lo[axis]) * 100)
    count, edges = np.histogram(value, bins, range=(lo[axis], hi[axis]))
    peak = edges[gaussian_filter1d(count.astype(float), 1.3).argmax()] + 0.005
    near = abs(value - peak) < 0.025
    views = {}
    for j in np.unique(t[near]):
        samples = value[near & (t == j)]
        if len(samples) >= 12:
            views[int(j)] = float(np.median(samples))
    if len(views) < 4:
        raise ValueError("Too few views for a stable plane")
    med = float(np.median(list(views.values())))
    return dict(axis=axis, lo=lo, hi=hi, estimate=med, views=views, inliers=int(near.sum()))


def revise(w, xyz, ids):
    fits = {}

    def plane(name, axis, lo, hi, initial):
        record = surface(xyz, ids, axis, lo, hi)
        record["initial"] = initial
        fits[name] = record
        return record["estimate"] - initial

    def change(e, key, axis, dx):
        p = np.fromstring(e.get(key), sep=" ")
        p[axis] += dx
        e.set(key, vec(p))

    def body(name):
        return w.node.find(f"body[@name='{name}']")

    def shift(names, axis, dx):
        for e in w.node.findall("geom"):
            if e.get("name").removesuffix("__collision") in names:
                change(e, "pos", axis, dx)

    # Shift each assembly including its collision proxy. Anchor cushions on the lowered seat.
    dx = plane("ivory_back", 0, [-8.78, 1, 0.55], [-8.3, 2.18, 0.95], -8.575)
    dz = plane("ivory_seat", 2, [-8.63, 1.1, 0.29], [-8.07, 2.07, 0.53], 0.430)
    change(body("pearl"), "pos", 0, dx)
    for key in ("bag", "rolls"):
        change(body(key), "pos", 2, dz)
    for e in body("pearl").findall("geom"):
        if "_seat" in e.get("name"):
            change(e, "pos", 2, dz / 2)
            if e.get("type") == "mesh":
                mesh = w.asset.find(f"mesh[@name='{e.get('mesh')}']")
                v = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
                v[:, 2] *= 1 + dz / 0.16
                mesh.set("vertex", vec(v.ravel()))
            else:
                change(e, "size", 2, dz / 2)
        elif "_edge" in e.get("name"):
            change(e, "pos", 2, dz)
    dy = plane("grey_back", 1, [-7.84, -0.23, 0.56], [-6.22, 0.55, 0.98], 0.102)
    change(body("slate"), "pos", 1, dy)
    # Low table and attached lamp. Extend legs down to the floor.
    dz = plane("low_top", 2, [-9.23, 2.89, 0.37], [-8.37, 3.30, 0.59], 0.455)
    change(body("green_arm"), "pos", 2, dz)
    for e in body("low").findall("geom"):
        if e.get("name").startswith("leg"):
            change(e, "pos", 2, dz / 2)
            change(e, "size", 2, dz / 2)
        else:
            change(e, "pos", 2, dz)
    dy = plane("carton", 1, [-4.06, 0.75, 0.10], [-3.5, 1.48, 0.65], 1.0945)
    shift(["return_card"], 1, dy)
    # Face of the cabinet. Preserve its clearance from the partition and keep the oven supported.
    dy = plane("rear_case", 1, [-9.6, 4.9, 0.28], [-8.52, 5.83, 1.19], 5.125)
    for e in w.node.findall("geom"):
        if e.get("name").startswith("rear_case"):
            change(e, "pos", 1, dy / 2 + 0.059)
            change(e, "size", 1, 0.059 - dy / 2)
        if e.get("name").startswith(("tea_toaster", "tea_glass")):
            change(e, "pos", 1, dy / 2 + 0.059)
            change(e, "size", 1, -0.056 if e.get("name").startswith("tea_toaster") else 0.0)
            if e.get("name").startswith("tea_glass"):
                change(e, "pos", 1, 0.056)
    # Fit the dark side table independently of the blue drawer unit behind it (262, 265).
    lift = plane("side_table", 2, [-8.56, 0.23, 0.04], [-8.08, 0.61, 1], 0.48)
    for e in body("sofa_side").findall("geom"):
        key = e.get("name")
        if "_foot" in key:
            continue
        if "_inner" in key:
            change(e, "pos", 2, lift / 2)
            change(e, "size", 2, lift / 2)
        else:
            change(e, "pos", 2, lift)
    height = plane("drawer", 2, [-9.11, -0.28, 0.68], [-8.66, 0.13, 0.87], 0)
    for e in list(w.node):
        if e.get("name", "").startswith("cushion_stack"):
            w.node.remove(e)
    trim.drawers(w, height)
    return fits


def author(w, root, out):
    report = revision.author(w, root, out)
    xyz, rgb, ids, record = points(out, root)
    fits = revise(w, xyz, ids)
    trim.props(w)
    floor_finish(w, out)
    np.savez_compressed(out / "dense.npz", xyz=xyz, rgb=rgb, frames=ids.astype(np.int16))
    (out / "planes.json").write_text(json.dumps(fits, indent=2))
    (out / "depth-source.json").write_text(json.dumps(record, indent=2))
    report["observations"].update(
        dense_samples=len(ids),
        fit_planes=list(fits),
        details=[65, 72, 105, 112, 171, 191, 225, 262, 286, 292, 330, 432, 442, 460, 485],
    )
    report["observations"]["appearance_fitted"] = calibrate(w, root / "fit", out)
    report["priors"].update(
        dense="Multiview estimates, includes transient objects and mismatches. Axis-aligned supports.",
        trim="Decorative profiles, package print motifs and stitching inferred. Contact proxies remain simple.",
        diffuse="Bounded multi-view RGB corrections.",
    )
    return report
