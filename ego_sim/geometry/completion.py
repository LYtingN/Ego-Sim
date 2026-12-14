"""Recover observed surfaces and fill bounded local holes without object priors.

This backend consumes the common RGB/depth/camera interface. Occlusion is not a
contradiction: only a surface in front of an observed depth violates free space.
Every exported face records multi-view support, single-view support, or inferred
local completion. Unseen backs and whole objects are not generated.
"""

from dataclasses import asdict, dataclass

import numpy as np

from ego_sim.geometry.mesh import fill_local_holes


@dataclass(frozen=True)
class CompletionConfig:
    """Configure which unsupported surface gaps may be filled."""

    voxel_size: float = 0.008
    truncation: float = 0.04
    depth_min: float = 0.1
    depth_max: float = 5.0
    target_triangles: int = 240000
    agreement_absolute: float = 0.035
    agreement_relative: float = 0.035
    maximum_conflict_fraction: float = 0.34
    hole_max_diameter: float = 0.15
    hole_max_edges: int = 64
    hole_planarity_ratio: float = 0.05

    def validate(self):
        values = asdict(self)
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("Completion settings must be finite")
        if not 0 < self.voxel_size < self.truncation or not 0 < self.depth_min < self.depth_max:
            raise ValueError("Invalid voxel, truncation or depth interval")
        if self.target_triangles < 100 or not isinstance(self.target_triangles, int):
            raise ValueError("target_triangles must be an integer >= 100")
        if self.agreement_absolute <= 0 or self.agreement_relative < 0:
            raise ValueError("Invalid depth agreement tolerance")
        if not 0 <= self.maximum_conflict_fraction < 0.5:
            raise ValueError("maximum_conflict_fraction must be in [0, .5)")
        if self.hole_max_diameter < 0 or not 0 < self.hole_planarity_ratio < 0.5:
            raise ValueError("Invalid bounded-hole configuration")
        if not isinstance(self.hole_max_edges, int) or self.hole_max_edges < 3:
            raise ValueError("hole_max_edges must be an integer >= 3")
        return self


def depth_evidence(points, predictions, valid, config):
    """Count support, free-space violations, occlusion and image visibility."""
    shape = points.shape[:-1]
    flat = np.asarray(points).reshape(-1, 3)
    result = {name: np.zeros(len(flat), np.uint32) for name in ("support", "conflict", "occluded", "in_image")}
    depths = predictions["depth_z"][..., 0]
    h, w = depths.shape[1:]
    for depth, pose, K, mask in zip(
        depths, predictions["camera_poses"], predictions["intrinsics"], valid, strict=False
    ):
        for start in range(0, len(flat), 100000):
            local = (flat[start : start + 100000] - pose[:3, 3]) @ pose[:3, :3]
            projected = local @ K.T
            finite = np.isfinite(projected).all(-1) & (local[:, 2] > config.depth_min)
            uv = np.zeros((len(local), 2), dtype=np.int64)
            uv[finite] = np.rint(projected[finite, :2] / projected[finite, 2:3]).astype(np.int64)
            inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            ids = np.flatnonzero(inside)
            result["in_image"][start + ids] += 1
            x, y = uv[ids].T
            ids = ids[mask[y, x]]
            x, y = uv[ids].T
            observed = depth[y, x]
            difference = local[ids, 2] - observed
            tolerance = config.agreement_absolute + config.agreement_relative * observed
            result["support"][start + ids[np.abs(difference) <= tolerance]] += 1
            result["conflict"][start + ids[difference < -tolerance]] += 1
            result["occluded"][start + ids[difference > tolerance]] += 1
    return {name: values.reshape(shape) for name, values in result.items()}


def acceptable(evidence, config):
    """Check a proposed patch against the completion limits."""
    support, conflict = evidence["support"], evidence["conflict"]
    return (support >= 1) & (conflict / np.maximum(support + conflict, 1) <= config.maximum_conflict_fraction)


def project_texture(vertices, faces, kinds, predictions, valid, config):
    """Select one depth-compatible photo per triangle, retaining its provenance."""
    n, h, w = valid.shape
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    best = np.full(len(faces), -np.inf)
    source = np.full(len(faces), -1, np.int32)
    uv = np.zeros((len(faces), 3, 2))
    columns, rows = 4, (n + 3) // 4
    atlas = np.zeros((rows * h, columns * w, 3), np.uint8)
    colors = np.clip(predictions["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"], strict=False)):
        atlas[(i // columns) * h : (i // columns + 1) * h, (i % columns) * w : (i % columns + 1) * w] = colors[i]
        local = (triangles - pose[:3, 3]) @ pose[:3, :3]
        projected = local @ K.T
        pixels = projected[..., :2] / np.maximum(projected[..., 2:3], 1e-8)
        nearest = np.rint(pixels).astype(np.int64)
        inside = (
            (local[..., 2] > config.depth_min)
            & (nearest[..., 0] >= 0)
            & (nearest[..., 0] < w)
            & (nearest[..., 1] >= 0)
            & (nearest[..., 1] < h)
        ).all(1)
        ids = np.flatnonzero(inside)
        x, y = nearest[ids, :, 0], nearest[ids, :, 1]
        depth = predictions["depth_z"][i, y, x, 0]
        tolerance = config.agreement_absolute + config.agreement_relative * depth
        delta = local[ids, :, 2] - depth
        supported = valid[i, y, x] & (np.abs(delta) <= tolerance)
        conflict = valid[i, y, x] & (delta < -tolerance)
        good = supported.all(1) | ((kinds[ids] == 2) & supported.any(1) & ~conflict.any(1))
        ids = ids[good]
        direction = pose[:3, 3] - centers[ids]
        distance = np.linalg.norm(direction, axis=1)
        score = np.abs(np.sum(normals[ids] * direction, axis=1)) / np.maximum(distance**3, 1e-8)
        better = score > best[ids]
        ids, score = ids[better], score[better]
        best[ids], source[ids] = score, i
        uv[ids, :, 0] = (pixels[ids, :, 0] + (i % columns) * w + 0.5) / (columns * w)
        uv[ids, :, 1] = 1 - (pixels[ids, :, 1] + (i // columns) * h + 0.5) / (rows * h)
    keep = np.isfinite(best)
    if not keep.any():
        raise ValueError("No depth-compatible source photos for recovered mesh")
    points = triangles[keep].reshape(-1, 3)
    return {
        "bg_xyz": points,
        "bg_tri": np.arange(len(points)).reshape(-1, 3),
        "bg_uv": uv[keep].reshape(-1, 2),
        "bg_rgb": atlas,
        "bg_texture_view": source[keep],
        "bg_face_kind": kinds[keep],
    }, keep


def evidence_surface(surface):
    """Color the exact same triangles by their origin, including inferred patches."""
    palette = np.array([[[50, 190, 130], [245, 170, 45], [195, 80, 220]]], np.uint8)
    triangles = surface["bg_xyz"][surface["bg_tri"]]
    kinds = surface["bg_face_kind"]
    uv = np.stack([(kinds + 0.5) / 3, np.full(len(kinds), 0.5)], axis=-1)
    return dict(
        surface,
        bg_xyz=triangles.reshape(-1, 3),
        bg_tri=np.arange(triangles.size // 3).reshape(-1, 3),
        bg_uv=np.repeat(uv, 3, axis=0),
        bg_rgb=palette,
    )


def complete_surface(predictions, config=None):
    """Fill eligible gaps while retaining observed geometry separately."""
    import open3d as o3d

    cfg = (config or CompletionConfig()).validate()
    depth = predictions["depth_z"][..., 0]
    valid = predictions["mask"][..., 0].astype(bool) & np.isfinite(depth)
    valid &= (depth > cfg.depth_min) & (depth < cfg.depth_max)
    colors = np.clip(predictions["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    n, h, w = depth.shape
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cfg.voxel_size,
        sdf_trunc=cfg.truncation,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for i, (K, pose) in enumerate(zip(predictions["intrinsics"], predictions["camera_poses"], strict=False)):
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(colors[i]),
            o3d.geometry.Image(np.where(valid[i], depth[i], 0).astype(np.float32)),
            depth_scale=1.0,
            depth_trunc=cfg.depth_max,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(
            rgbd, o3d.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2]), np.linalg.inv(pose)
        )
    mesh = volume.extract_triangle_mesh()
    raw_count = len(mesh.triangles)
    if raw_count < 100:
        raise ValueError("Insufficient observed TSDF surface")
    # No global smoothing: narrow rods and depth boundaries should not be erased.
    if raw_count > cfg.target_triangles:
        mesh = mesh.simplify_quadric_decimation(cfg.target_triangles)
    mesh.remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    decimated_count = len(faces)
    vertex_evidence = depth_evidence(vertices, predictions, valid, cfg)
    center_evidence = depth_evidence(vertices[faces].mean(1), predictions, valid, cfg)
    keep = acceptable(vertex_evidence, cfg)[faces].all(1) & acceptable(center_evidence, cfg)
    support = np.minimum(vertex_evidence["support"][faces].min(1), center_evidence["support"])[keep]
    faces = faces[keep]
    if not len(faces):
        raise ValueError("All fused geometry conflicts with depth observations")
    kinds = np.where(support >= 2, 0, 1).astype(np.uint8)
    observed_count = len(faces)

    def inspect(points):
        return depth_evidence(points, predictions, valid, cfg)

    additions, holes = fill_local_holes(
        vertices, faces, inspect, cfg.hole_max_diameter, cfg.hole_max_edges, cfg.hole_planarity_ratio
    )
    faces = np.concatenate([faces, additions])
    kinds = np.concatenate([kinds, np.full(len(additions), 2, np.uint8)])
    arrays, textured = project_texture(vertices, faces, kinds, predictions, valid, cfg)
    triangles = arrays["bg_xyz"][arrays["bg_tri"]]
    evidence = inspect(triangles.mean(1))
    arrays["bg_support_views"] = evidence["support"]
    arrays["bg_conflict_views"] = evidence["conflict"]
    area = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    labels = {0: "multi_view_observed", 1: "single_view_observed", 2: "inferred_local_patch"}
    report = {
        "method": "occlusion-aware observed surface recovery with bounded planar hole completion",
        "configuration": asdict(cfg),
        "distance_units": "predicted scene units; metric scale is not measured",
        "source_views": n,
        "stages": {
            "tsdf": raw_count,
            "decimated": decimated_count,
            "observed_after_visibility_checks": observed_count,
            "local_fill_candidates_accepted": len(additions),
            "textured_final": len(triangles),
            "no_texture_source": int((~textured).sum()),
        },
        "face_evidence": {
            label: {
                "triangles": int((arrays["bg_face_kind"] == kind).sum()),
                "area_model_units_squared": float(area[arrays["bg_face_kind"] == kind].sum()),
            }
            for kind, label in labels.items()
        },
        "hole_completion": holes,
        "global_smoothing": False,
        "object_categories_used": [],
        "manual_corrections": False,
        "shape_completion": bool(np.any(arrays["bg_face_kind"] == 2)),
        "unobserved_regions": (
            "Only bounded local planar holes may be inferred; no whole-object or hidden-back completion"
        ),
        "training_ready": False,
        "collision_ready": False,
    }
    return arrays, report
