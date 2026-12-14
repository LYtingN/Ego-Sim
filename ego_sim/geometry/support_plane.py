"""Bounded support surfaces in frozen world coordinates, without a renderer."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz, sha256


def basis(plane):
    """Build an orthogonal basis for a support plane."""
    n = np.asarray(plane["normal_world"], float)
    offset = float(plane["offset_m"])
    if n.shape != (3,) or not np.isfinite(n).all() or not np.isclose(np.linalg.norm(n), 1) or not np.isfinite(offset):
        raise ValueError("Support plane requires a unit world normal and finite offset")
    axis = np.eye(3)[np.argmin(abs(n))]
    u = np.cross(axis, n)
    u /= np.linalg.norm(u)
    return -offset * n, np.column_stack([u, np.cross(n, u), n])


def regions(plane, scene=None, folder=None):
    """Use declared bounds or coplanar triangles from named frozen scene assets."""
    origin, axes = basis(plane)
    polygons = []
    bindings = {}
    if plane.get("polygon_world") is not None:
        polygons.append(np.asarray(plane["polygon_world"], float))
    names = plane.get("asset_names", [])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate support asset names")
    if names and polygons:
        raise ValueError("Choose explicit bounds or fitted support assets")
    for name in names:
        matches = [o for o in (scene or {}).get("physical_scene", {}).get("static_objects", []) if o["name"] == name]
        if len(matches) != 1:
            raise ValueError("Support must name one frozen static asset: " + name)
        obj = matches[0]
        R = Rotation.from_quat(obj.get("quaternion", [1, 0, 0, 0]), scalar_first=True).as_matrix()
        if obj.get("shape") != "mesh":
            raise ValueError("Fitted support assets require an explicit mesh")
        path = (Path(folder) / obj["asset_npz"]).resolve()
        data = read_npz(path)
        bindings[str(path)] = sha256(path)
        world = data["vertices"] @ R.T + np.asarray(obj["position"])
        triangles = world[data["faces"]]
        coplanar = np.all(abs((triangles - origin) @ axes[:, 2]) <= 1e-5, axis=1)
        selected = triangles[coplanar]
        if not len(selected):
            raise ValueError("No mesh faces lie on the declared support plane: " + name)
        polygons.extend(selected)
    valid = []
    for polygon in polygons:
        if (
            polygon.ndim != 2
            or polygon.shape[1] != 3
            or len(polygon) < 3
            or not np.isfinite(polygon).all()
            or np.max(abs((polygon - origin) @ axes[:, 2])) > 1e-5
        ):
            raise ValueError("Support bounds must be finite and coplanar")
        xy = (polygon - origin) @ axes[:, :2]
        area = abs(cv2.contourArea(xy.astype("float32")))
        if area < 1e-12:
            if names:
                continue
            raise ValueError("Support polygon has no area")
        if not cv2.isContourConvex(xy.astype("float32")):
            raise ValueError("Support bounds must be a convex polygon")
        valid.append(polygon)
    return valid, bindings


def project(shape, K, camera, plane, polygons):
    """Ray/plane intersection inside bounded faces; handles near-plane crossings."""
    if not polygons:
        return np.zeros(shape, bool)
    from ego_sim.motion.pose_initialization import plane_depth

    depth = plane_depth(shape, K, camera, plane)
    origin, axes = basis(plane)
    y, x = np.indices(shape)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
    world = rays @ camera[:3, :3].T * depth[..., None] + camera[:3, 3]
    uv = (world - origin) @ axes[:, :2]
    mask = np.zeros(shape, bool)
    for polygon in polygons:
        points = (polygon - origin) @ axes[:, :2]
        inside = np.ones(shape, bool)
        # Orient every convex edge so its interior has nonnegative cross product.
        winding = np.sign(np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1)))
        for a, b in zip(points, np.roll(points, -1, axis=0), strict=False):
            edge = b - a
            inside &= winding * (edge[0] * (uv[..., 1] - a[1]) - edge[1] * (uv[..., 0] - a[0])) >= -1e-10
        mask |= inside
    return mask & np.isfinite(depth)
