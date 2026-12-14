"""Build textured observed surfaces; unseen geometry and collision completion remain separate."""

from collections import Counter, defaultdict

import numpy as np


def observation_counts(points, depths, cameras, intrinsics, valid, abs_tol=0.035, rel_tol=0.035):
    """Count views whose depth agrees with each world point (including its source)."""
    original_shape = points.shape[:-1]
    points = points.reshape(-1, 3)
    counts = np.zeros(len(points), np.uint32)
    h, w = depths.shape[1:3]
    for depth, pose, K, mask in zip(depths, cameras, intrinsics, valid, strict=False):
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        projection = local @ K.T
        finite = np.isfinite(projection).all(axis=1) & (projection[:, 2] > 0.05)
        uv = np.zeros((len(points), 2), dtype=int)
        uv[finite] = np.rint(projection[finite, :2] / projection[finite, 2:3]).astype(int)
        inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ids = np.flatnonzero(inside)
        x, y = uv[ids].T
        observed = depth[y, x]
        agree = mask[y, x] & (np.abs(local[ids, 2] - observed) < abs_tol + rel_tol * observed)
        counts[ids[agree]] += 1
    return counts.reshape(original_shape)


def grid_triangles(xyz, valid, max_edge=0.075):
    """Triangulate neighboring pixels without bridging masks or depth edges."""
    h, w = valid.shape
    a = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()
    faces = np.concatenate([np.stack([a, a + w, a + 1], axis=1), np.stack([a + 1, a + w, a + w + 1], axis=1)])
    good = valid.ravel()[faces].all(axis=1)
    tri = xyz.reshape(-1, 3)[faces]
    lengths = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=-1)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    good &= np.isfinite(tri).all(axis=(1, 2)) & (lengths.max(axis=1) < max_edge) & (area2 > 1e-9)
    return faces[good]


def make_dense_mesh(
    predictions,
    min_views=2,
    voxel_m=0.008,
    truncation_m=0.04,
    depth_tolerance=(0.035, 0.035),
    texture_tolerance=(0.05, 0.05),
):
    """Fuse static depth with Open3D TSDF, then project observed image textures."""
    import open3d as o3d

    if (
        not np.isfinite([voxel_m, truncation_m, *depth_tolerance, *texture_tolerance]).all()
        or voxel_m <= 0
        or truncation_m < voxel_m
        or min(*depth_tolerance, *texture_tolerance) < 0
    ):
        raise ValueError("Finite positive fusion resolution and nonnegative depth tolerances required")
    xyz = predictions["pts3d"]
    depth = predictions["depth_z"][..., 0]
    n, h, w = depth.shape
    valid = predictions["mask"][..., 0].astype(bool)
    valid &= np.isfinite(xyz).all(axis=-1) & (depth > 0.1) & (depth < 5)
    colors = np.clip(predictions["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_m, sdf_trunc=truncation_m, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"], strict=False)):
        depth_image = np.where(valid[i], depth[i], 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(colors[i]),
            o3d.geometry.Image(depth_image),
            depth_scale=1.0,
            depth_trunc=5.0,
            convert_rgb_to_intensity=False,
        )
        intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        volume.integrate(rgbd, intrinsics, np.linalg.inv(pose))
    mesh = volume.extract_triangle_mesh()
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
    mesh = mesh.simplify_quadric_decimation(60000)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    if len(triangles) < 100:
        raise ValueError("Insufficient TSDF surface")
    counts = observation_counts(
        vertices, depth, predictions["camera_poses"], predictions["intrinsics"], valid, *depth_tolerance
    )
    triangles = triangles[(counts[triangles] >= min_views).all(axis=1)]
    if not len(triangles):
        raise ValueError("No TSDF triangles pass multi-view consistency")
    tri = vertices[triangles]
    centers = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    best = np.full(len(tri), -np.inf)
    texture_view = np.full(len(tri), -1, dtype=np.int32)
    uv = np.zeros((len(tri), 3, 2))
    cols, rows = 4, (n + 3) // 4
    atlas = np.zeros((rows * h, cols * w, 3), np.uint8)
    texture_valid = valid & predictions.get("texture_mask", valid)
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"], strict=False)):
        atlas[(i // cols) * h : (i // cols + 1) * h, (i % cols) * w : (i % cols + 1) * w] = colors[i]
        local = (tri - pose[:3, 3]) @ pose[:3, :3]
        proj = local @ K.T
        pixels = proj[..., :2] / np.maximum(proj[..., 2:3], 0.001)
        nearest = np.rint(pixels).astype(int)
        inside = (
            (nearest[..., 0] >= 0)
            & (nearest[..., 0] < w)
            & (nearest[..., 1] >= 0)
            & (nearest[..., 1] < h)
            & (local[..., 2] > 0.05)
        ).all(axis=1)
        ids = np.flatnonzero(inside)
        x, y = nearest[ids, :, 0], nearest[ids, :, 1]
        observed = depth[i, y, x]
        good = (
            texture_valid[i, y, x]
            & (np.abs(local[ids, :, 2] - observed) < texture_tolerance[0] + texture_tolerance[1] * observed)
        ).all(axis=1)
        ids = ids[good]
        direction = pose[:3, 3] - centers[ids]
        distance = np.linalg.norm(direction, axis=1)
        score = np.abs(np.sum(normals[ids] * direction, axis=1)) / np.maximum(distance**3, 1e-6)
        better = score > best[ids]
        ids, score = ids[better], score[better]
        best[ids] = score
        texture_view[ids] = i
        uv[ids, :, 0] = (pixels[ids, :, 0] + (i % cols) * w + 0.5) / (cols * w)
        uv[ids, :, 1] = 1 - (pixels[ids, :, 1] + (i // cols) * h + 0.5) / (rows * h)
    keep = np.isfinite(best)
    if not keep.any():
        raise ValueError("No observed texture source for the fused surface")
    # Duplicate vertices at texture seams so every triangle retains its source UV.
    points = tri[keep].reshape(-1, 3)
    report = {
        "source_views": n,
        "valid_static_depth_pixels": int(valid.sum()),
        "multi_view_vertices": int((counts >= min_views).sum()),
        "surface_vertices": len(points),
        "surface_triangles": int(keep.sum()),
        "minimum_agreeing_views": min_views,
        "depth_agreement_tolerance": f"{depth_tolerance[0]:g} m + {100 * depth_tolerance[1]:g}% of depth",
        "surface_type": "Open3D TSDF fusion + projected image textures",
        "tsdf_voxel_m": voxel_m,
        "tsdf_truncation_m": truncation_m,
        "unobserved_regions": "left open; no generative hole filling",
    }
    return {
        "bg_xyz": points,
        "bg_tri": np.arange(len(points)).reshape(-1, 3),
        "bg_uv": uv[keep].reshape(-1, 2),
        "bg_rgb": atlas,
        "bg_texture_view": texture_view[keep],
    }, report


def boundary_loops(faces):
    """Trace connected loops of open mesh edges."""
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owners = np.tile(np.arange(len(faces)), 3)
    _, first, counts = np.unique(np.sort(directed, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = first[counts == 1]
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for edge in boundary:
        a, b = map(int, directed[edge])
        outgoing[a].append((b, int(owners[edge])))
        incoming[b].append(a)
    visited = set()
    for start in outgoing:
        if start in visited:
            continue
        loop, adjacent, current = [], [], start
        while current not in visited and len(outgoing.get(current, ())) == 1 and len(incoming.get(current, ())) == 1:
            visited.add(current)
            loop.append(current)
            current, owner = outgoing[current][0]
            adjacent.append(owner)
        if current == start and len(loop) >= 3:
            yield np.asarray(loop), np.asarray(adjacent)


def cross2(a, b):
    """Compute the signed cross product of two planar vectors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def triangulate_polygon(points):
    """Ear clipping for a simple concave polygon; preserve input winding."""
    signed = float(cross2(points, np.roll(points, -1, axis=0)).sum())
    if abs(signed) < 1e-12:
        return None
    sign = np.sign(signed)
    remaining, result = list(range(len(points))), []
    while len(remaining) > 3:
        for j in range(len(remaining)):
            a, b, c = remaining[j - 1], remaining[j], remaining[(j + 1) % len(remaining)]
            A, B, C = points[[a, b, c]]
            if sign * cross2(B - A, C - A) <= 1e-12:
                continue
            others = [i for i in remaining if i not in (a, b, c)]
            P = points[others]
            inside = (
                (sign * cross2(B - A, P - A) >= -1e-12)
                & (sign * cross2(C - B, P - B) >= -1e-12)
                & (sign * cross2(A - C, P - C) >= -1e-12)
            )
            if inside.any():
                continue
            result.append([a, b, c])
            remaining.pop(j)
            break
        else:
            return None
    result.append(remaining)
    return np.asarray(result, dtype=np.int64)


def fill_local_holes(vertices, faces, inspect, max_diameter=0.15, max_edges=64, planarity_ratio=0.05):
    """Fill inner loops of oriented meshes; exclude sheet borders and observed free space."""
    report = Counter()
    added = []
    if max_diameter == 0:
        return np.empty((0, 3), dtype=np.int64), {"disabled": True}
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for loop, adjacent in boundary_loops(faces):
        report["closed_boundary_loops"] += 1
        if len(loop) > max_edges:
            report["too_many_edges"] += 1
            continue
        points = vertices[loop]
        diameter = np.linalg.norm(points[:, None] - points[None, :], axis=-1).max()
        if diameter > max_diameter or diameter < 1e-8:
            report["size_rejected"] += 1
            continue
        center = points.mean(0)
        relative = points - center
        _, _, basis = np.linalg.svd(relative, full_matrices=False)
        deviation = np.max(np.abs(relative @ basis[2]))
        if deviation > planarity_ratio * diameter:
            report["nonplanar"] += 1
            continue
        area_vector = np.cross(relative, np.roll(relative, -1, axis=0)).sum(0)
        normal = normals[adjacent].sum(0)
        if np.dot(area_vector, normal) >= -1e-14:
            report["external_or_ambiguous_boundary"] += 1
            continue
        # Reversing the directed hole boundary produces manifold face winding.
        loop = loop[::-1]
        projected = (vertices[loop] - center) @ basis[:2].T
        indices = triangulate_polygon(projected)
        if indices is None:
            report["triangulation_rejected"] += 1
            continue
        candidate = loop[indices]
        xyz = vertices[candidate]
        samples = np.concatenate([xyz.mean(1)[:, None], (xyz + np.roll(xyz, 1, axis=1)) * 0.5], axis=1)
        evidence = inspect(samples)
        # Even a single valid ray into free space contradicts an inferred cap.
        if np.any(evidence["conflict"] > 0) or np.any(evidence["in_image"] == 0):
            report["depth_or_visibility_rejected"] += 1
            continue
        added.append(candidate)
        report["filled_loops"] += 1
        report["inferred_triangles"] += len(candidate)
    return (np.concatenate(added) if added else np.empty((0, 3), dtype=np.int64)), dict(report)
