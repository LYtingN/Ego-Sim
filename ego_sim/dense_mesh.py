"""Build a masked, multi-view checked textured surface from dense predictions.

Only observed surfaces are represented. This does not fill unseen backs of
objects or manufacture watertight collision geometry from RGB predictions.
"""

import cv2
import numpy as np


def observation_counts(points, depths, cameras, intrinsics, valid, abs_tol=0.035, rel_tol=0.035):
    """Count views whose depth agrees with each world point (including its source)."""
    original_shape = points.shape[:-1]
    points = points.reshape(-1, 3)
    counts = np.zeros(len(points), np.uint32)
    h, w = depths.shape[1:3]
    for depth, pose, K, mask in zip(depths, cameras, intrinsics, valid):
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
    faces = np.concatenate([np.stack([a, a + w, a + 1], axis=1),
                            np.stack([a + 1, a + w, a + w + 1], axis=1)])
    good = valid.ravel()[faces].all(axis=1)
    tri = xyz.reshape(-1, 3)[faces]
    lengths = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=-1)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    good &= np.isfinite(tri).all(axis=(1, 2)) & (lengths.max(axis=1) < max_edge) & (area2 > 1e-9)
    return faces[good]


def make_dense_mesh(predictions, dynamic_masks, stride=2, min_views=2):
    """Fuse static depth with Open3D TSDF, then project observed image textures."""
    import open3d as o3d

    xyz = predictions["pts3d"]
    depth = predictions["depth_z"][..., 0]
    n, h, w = depth.shape
    transforms = predictions.get("image_transforms", predictions["intrinsics"] @ np.linalg.inv(predictions["source_intrinsics"]))
    dynamic = np.stack([cv2.warpPerspective(m.astype(np.uint8), A, (w, h),
                        flags=cv2.INTER_NEAREST, borderValue=1).astype(bool)
                        for m, A in zip(dynamic_masks, transforms)])
    valid = predictions["mask"][..., 0].astype(bool) & ~dynamic
    valid &= np.isfinite(xyz).all(axis=-1) & (depth > .1) & (depth < 5)
    colors = np.clip(predictions["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=.008, sdf_trunc=.04,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"])):
        depth_image = np.where(valid[i], depth[i], 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(colors[i]), o3d.geometry.Image(depth_image),
            depth_scale=1., depth_trunc=5., convert_rgb_to_intensity=False)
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
    counts = observation_counts(vertices, depth, predictions["camera_poses"], predictions["intrinsics"], valid)
    triangles = triangles[(counts[triangles] >= min_views).all(axis=1)]
    if not len(triangles):
        raise ValueError('No TSDF triangles pass multi-view consistency')
    tri = vertices[triangles]
    centers = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    best = np.full(len(tri), -np.inf)
    texture_view = np.full(len(tri), -1, dtype=np.int32)
    uv = np.zeros((len(tri), 3, 2))
    cols, rows = 4, (n + 3) // 4
    atlas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"])):
        atlas[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = colors[i]
        local = (tri - pose[:3, 3]) @ pose[:3, :3]
        proj = local @ K.T
        pixels = proj[..., :2] / np.maximum(proj[..., 2:3], .001)
        nearest = np.rint(pixels).astype(int)
        inside = ((nearest[..., 0] >= 0) & (nearest[..., 0] < w)
                  & (nearest[..., 1] >= 0) & (nearest[..., 1] < h) & (local[..., 2] > .05)).all(axis=1)
        ids = np.flatnonzero(inside)
        x, y = nearest[ids, :, 0], nearest[ids, :, 1]
        observed = depth[i, y, x]
        good = (valid[i, y, x] & (np.abs(local[ids, :, 2] - observed) < .05 + .05 * observed)).all(axis=1)
        ids = ids[good]
        direction = pose[:3, 3] - centers[ids]
        distance = np.linalg.norm(direction, axis=1)
        score = np.abs(np.sum(normals[ids] * direction, axis=1)) / np.maximum(distance ** 3, 1e-6)
        better = score > best[ids]
        ids, score = ids[better], score[better]
        best[ids] = score
        texture_view[ids] = i
        uv[ids, :, 0] = (pixels[ids, :, 0] + (i % cols) * w + .5) / (cols * w)
        uv[ids, :, 1] = 1 - (pixels[ids, :, 1] + (i // cols) * h + .5) / (rows * h)
    keep = np.isfinite(best)
    if not keep.any():
        raise ValueError('No observed texture source for the fused surface')
    # Duplicate vertices at texture seams so every triangle retains its source UV.
    points = tri[keep].reshape(-1, 3)
    report = {"source_views": n, "valid_static_depth_pixels": int(valid.sum()),
              "multi_view_vertices": int((counts >= min_views).sum()),
              "surface_vertices": len(points), "surface_triangles": int(keep.sum()),
              "minimum_agreeing_views": min_views,
              "depth_agreement_tolerance": "0.035 m + 3.5% of depth",
              "surface_type": "Open3D TSDF fusion + projected image textures",
              "tsdf_voxel_m": .008, "tsdf_truncation_m": .04,
              "unobserved_regions": "left open; no generative hole filling"}
    return {"bg_xyz": points, "bg_tri": np.arange(len(points)).reshape(-1, 3),
            "bg_uv": uv[keep].reshape(-1, 2), "bg_rgb": atlas,
            "bg_texture_view": texture_view[keep]}, report
