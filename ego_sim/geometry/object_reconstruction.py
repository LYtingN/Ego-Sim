"""Fit a bounded visual hull and observed texture in a shared object frame."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.validation.assembly import ignore_masks, mask_paths, source_image


def resolve_inputs(asset, resolve):
    """Resolve asset observations relative to the scene request."""
    settings = asset.get("reconstruction", {})
    if settings.get("evidence"):
        settings["evidence"] = resolve(settings["evidence"])
    for row in settings.get("observations", []):
        row["mask"] = resolve(row["mask"])
        if row.get("ignore_mask"):
            row["ignore_mask"] = [resolve(str(p)) for p in mask_paths(row["ignore_mask"])]


def source_files(cfg, asset):
    """Collect the images and measurement inputs for reconstruction."""
    from ego_sim.motion.reference import ReferenceState

    paths = set()
    for row in asset["reconstruction"]["observations"]:
        folder = Path(cfg["baseline_scene"]) / row["episode"] / "mjlab"
        paths.update([source_image(folder, row["frame"]), Path(row["mask"]), *mask_paths(row.get("ignore_mask"))])
        if folder / "episode.npz" not in paths:
            paths.update([folder / "scene.json", folder / "episode.npz"])
            paths.update(ReferenceState(folder).paths.values())
    if asset["reconstruction"].get("evidence"):
        paths.add(Path(asset["reconstruction"]["evidence"]))
    return paths


def load_views(cfg, asset):
    """Load masked camera views for visual hull reconstruction."""
    from ego_sim.motion.playback import actor_poses
    from ego_sim.motion.reference import ReferenceState
    from ego_sim.perception.texture import source_camera_transform
    from ego_sim.validation.assembly import validate_observations

    splits = {v["id"]: v["split"] for v in cfg["videos"]}
    views = []
    cache = {}
    seen = set()
    for row in asset["reconstruction"]["observations"]:
        identity, frame = row["episode"], row["frame"]
        instance = row.get("instance", "object")
        if splits.get(identity) != "fit":
            raise ValueError("Object reconstruction only consumes fitting episodes")
        key = (identity, frame)
        if key in seen:
            raise ValueError("Duplicate object reconstruction view")
        seen.add(key)
        if identity not in cache:
            folder = Path(cfg["baseline_scene"]) / identity / "mjlab"
            cache[identity] = (folder, read_json(folder / "scene.json"), ReferenceState(folder))
        folder, model, reference = cache[identity]
        data = reference.episode
        image = source_image(folder, frame)
        rgb = np.asarray(Image.open(image).convert("RGB"))
        mask = np.asarray(Image.open(row["mask"]).convert("L")) > 0
        if mask.shape != rgb.shape[:2]:
            raise ValueError("Object mask must use source-image pixels")
        valid = ~ignore_masks(mask_paths(row.get("ignore_mask")), mask.shape)
        A = source_camera_transform(
            rgb.shape[1::-1], tuple(data["image_size"]), model.get("replay", {}).get("source_preprocessing")
        )
        K = np.linalg.solve(
            A, data["intrinsics_per_frame"][frame] if "intrinsics_per_frame" in data else data["intrinsics"]
        )
        if instance == "object":
            T = reference.sample(data["t"][frame])[1]
        else:
            scene = model.get("physical_scene", {})
            matches = [
                a for a in scene.get("static_objects", []) + scene.get("moving_objects", []) if a["name"] == instance
            ]
            if len(matches) != 1:
                raise ValueError("Unknown reconstruction instance: " + instance)
            actor = matches[0]
            if actor.get("trajectory"):
                T = actor_poses(data, actor, [data["t"][frame]])[0]
            else:
                T = np.eye(4)
                T[:3, 3] = actor["position"]
                T[:3, :3] = Rotation.from_quat(actor.get("quaternion", [1, 0, 0, 0]), scalar_first=True).as_matrix()
        C = np.linalg.inv(T) @ data["camera"][frame]
        validate_observations(
            dict(
                masks=mask[None],
                valid=valid[None],
                intrinsics=K[None],
                camera_to_world=C[None],
                object_to_world=np.eye(4)[None],
            )
        )
        views.append(
            dict(
                rgb=rgb,
                mask=mask,
                valid=valid,
                K=K,
                C=C,
                episode=identity,
                frame=frame,
                instance=instance,
                image=str(image.resolve()),
                image_sha256=sha256(image),
            )
        )
    if len(views) < 2:
        raise ValueError("Object reconstruction requires at least two fitting views")
    return views


def project(points, view):
    """Project sample points into a calibrated view."""
    camera = (points - view["C"][:3, 3]) @ view["C"][:3, :3]
    q = camera @ view["K"].T
    uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
    return uv, camera[:, 2]


def carve(bounds, views, resolution=48):
    """Remove voxels inconsistent with observed silhouettes."""
    bounds = np.asarray(bounds, float)
    if (
        bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or np.any(bounds[1] <= bounds[0])
        or type(resolution) is not int
        or not 16 <= resolution <= 96
    ):
        raise ValueError("Finite ordered local bounds and resolution in [16,96] required")
    pitch = float(np.max(bounds[1] - bounds[0]) / resolution)
    shape = np.maximum(2, np.ceil((bounds[1] - bounds[0]) / pitch).astype(int))
    indices = np.indices(shape).reshape(3, -1).T
    points = bounds[0] + (indices + 0.5) * pitch
    support = np.zeros(len(points), int)
    outside = np.zeros(len(points), bool)
    for v in views:
        uv, z = project(points, v)
        h, w = v["mask"].shape
        xy = np.rint(uv).astype(int)
        visible = (z > 1e-6) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        ids = np.flatnonzero(visible)
        x, y = xy[ids].T
        ids = ids[v["valid"][y, x]]
        x, y = xy[ids].T
        expanded = cv2.dilate(v["mask"].astype("uint8"), np.ones((3, 3), np.uint8)) > 0
        inside = expanded[y, x]
        support[ids] += inside
        outside[ids] |= ~inside
    occupied = ((support >= 2) & ~outside).reshape(tuple(shape))
    if occupied.sum() < 8:
        raise ValueError("Inconsistent object silhouettes/poses: no supported visual hull")
    return occupied, pitch


def hull_mesh(occupied, origin, pitch):
    """Extract the surface of the retained volume."""
    import open3d as o3d

    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    quads = [[0, 4, 7, 3], [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2], [0, 3, 2, 1], [4, 5, 6, 7]]
    faces = []
    padded = np.pad(occupied, 1)
    for direction, quad in enumerate(quads):
        axis = direction // 2
        delta = -1 if direction % 2 == 0 else 1
        slices = [slice(1, -1)] * 3
        slices[axis] = slice(0, -2) if delta < 0 else slice(2, None)
        cells = np.argwhere(occupied & ~padded[tuple(slices)])
        faces.append(cells[:, None, :] + corners[quad][None])
    quads_xyz = np.concatenate(faces)
    vertices, inverse = np.unique(quads_xyz.reshape(-1, 3), axis=0, return_inverse=True)
    quads_idx = inverse.reshape(-1, 4)
    triangles = np.concatenate([quads_idx[:, [0, 1, 2]], quads_idx[:, [0, 2, 3]]])
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices * pitch + origin), o3d.utility.Vector3iVector(triangles)
    )
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
    mesh = mesh.simplify_vertex_clustering(voxel_size=pitch * 1.5)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def texture_mesh(vertices, faces, views, pitch):
    """Sample texture colors from eligible views."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype("float32")), o3d.core.Tensor(faces.astype("uint32")))
    triangles = vertices[faces]
    centers = triangles.mean(1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    chosen = np.full(len(faces), -1, int)
    best = np.zeros(len(faces))

    def visible(points, v):
        uv, z = project(points, v)
        h, w = v["mask"].shape
        xy = np.rint(uv).astype(int)
        good = (z > 1e-6) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        ids = np.flatnonzero(good)
        x, y = xy[ids].T
        good[ids] &= v["mask"][y, x] & v["valid"][y, x]
        rays = np.column_stack([np.broadcast_to(v["C"][:3, 3], points.shape), points - v["C"][:3, 3]]).astype("float32")
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        good &= np.abs(hit - 1) * np.linalg.norm(rays[:, 3:], axis=1) < max(pitch * 0.75, 1e-5)
        return uv, good

    for i, v in enumerate(views):
        _, good = visible(centers, v)
        direction = v["C"][:3, 3] - centers
        distance = np.linalg.norm(direction, axis=1)
        score = (normals * direction / np.maximum(distance[:, None], 1e-8)).sum(1) / np.maximum(distance**2, 1e-8)
        update = good & (score > best)
        best[update] = score[update]
        chosen[update] = i
    tile = 10
    columns = int(np.ceil(np.sqrt(len(faces))))
    rows = int(np.ceil(len(faces) / columns))
    texture = np.full((rows * tile, columns * tile, 3), 160, np.uint8)
    observed = np.zeros(texture.shape[:2], bool)
    yy, xx = np.mgrid[1:9, 1:9]
    b = np.column_stack([(xx.ravel() - 1) / 7, (yy.ravel() - 1) / 7])
    inside = b.sum(1) <= 1
    b = b[inside]
    xx, yy = xx.ravel()[inside], yy.ravel()[inside]
    for i, v in enumerate(views):
        ids = np.flatnonzero(chosen == i)
        if not len(ids):
            continue
        tri = triangles[ids]
        points = (
            tri[:, 0, None]
            + b[None, :, 0, None] * (tri[:, 1, None] - tri[:, 0, None])
            + b[None, :, 1, None] * (tri[:, 2, None] - tri[:, 0, None])
        )
        uv, good = visible(points.reshape(-1, 3), v)
        xy = np.rint(uv[good]).astype(int)
        sampled = v["rgb"][xy[:, 1], xy[:, 0]]
        tx = (ids[:, None] % columns) * tile + xx
        ty = (ids[:, None] // columns) * tile + yy
        tx, ty = tx.ravel(), ty.ravel()
        texture[ty[good], tx[good]] = sampled
        observed[ty[good], tx[good]] = True
    from scipy.ndimage import distance_transform_edt

    gy, gx = np.mgrid[:tile, :tile]
    gutter = (gx < 1) | (gy < 1) | (gx + gy > 9)
    for face in np.flatnonzero(chosen >= 0):
        x0, y0 = (face % columns) * tile, (face // columns) * tile
        pixels = texture[y0 : y0 + tile, x0 : x0 + tile]
        known = observed[y0 : y0 + tile, x0 : x0 + tile]
        if known.any():
            nearest = distance_transform_edt(~known, return_distances=False, return_indices=True)
            pixels[gutter] = pixels[nearest[0][gutter], nearest[1][gutter]]
    ids = np.arange(len(faces))
    origins = np.column_stack([ids % columns, ids // columns]) * tile
    uv = (origins[:, None, :] + np.array([[1.5, 1.5], [8.5, 1.5], [1.5, 8.5]])) / np.array(texture.shape[1::-1])
    uv[..., 1] = 1 - uv[..., 1]
    return dict(
        vertices=triangles.reshape(-1, 3).astype("float32"),
        faces=np.arange(len(faces) * 3).reshape(-1, 3).astype("int32"),
        uv=uv.reshape(-1, 2).astype("float32"),
        texture=texture,
        texture_observed=observed,
        texture_source_view=chosen,
    )


def reconstruct(cfg, asset, target):
    """Reconstruct an object from the declared calibrated masks."""
    settings = asset["reconstruction"]
    prior = read_npz(asset["source"])
    views = load_views(cfg, asset)
    vertices = prior["vertices"]
    center = (vertices.min(0) + vertices.max(0)) / 2
    extent = np.ptp(vertices, axis=0)
    bounds = np.asarray(settings.get("bounds_local", [center - extent * 0.75, center + extent * 0.75]), float)
    occupied, pitch = carve(bounds, views, settings.get("resolution", 48))
    vertices, faces = hull_mesh(occupied, bounds[0], pitch)
    result = texture_mesh(vertices, faces, views, pitch)
    result.update({k: v for k, v in prior.items() if k.startswith("collision_")})
    np.savez_compressed(target, **result)
    report = dict(
        method="object-frame multiview visual hull with visibility-tested source texture",
        bounds_local=bounds.tolist(),
        voxel_pitch=pitch,
        occupied_voxels=int(occupied.sum()),
        bounds_touched=any(np.take(occupied, i, axis=a).any() for a in range(3) for i in [0, -1]),
        textured_face_fraction=float((result["texture_source_view"] >= 0).mean()),
        observed_texture_texels=int(result["texture_observed"].sum()),
        source_sha256=sha256(asset["source"]),
        collision_geometry_changed=False,
        reference_trajectories_changed=False,
        concavities_observed=False,
        unseen_geometry="bounded visual-hull completion prior",
        unobserved_texture="neutral gray; texture_observed records supported texels",
        views=[{k: v[k] for k in ["episode", "frame", "instance", "image", "image_sha256"]} for v in views],
        sources_sha256={str(p.resolve()): sha256(p) for p in source_files(cfg, asset)},
    )
    write_json(target.with_suffix(".fit.json"), report)
    return dict(backend="object_reconstruction", reconstruction=report)
