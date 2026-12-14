"""Register an independently scanned visual world to observed recording points."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ego_sim.io import clone_episode, read_json, read_npz, sha256, validate_video_splits, write_json


def rigid(pose):
    """Check a rigid coordinate transform."""
    pose = np.asarray(pose, float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Scan registration must be rigid; scaling is not allowed")
    return pose


def alignment_metrics(points, target, transform, maximum):
    """Measure geometric alignment of the registered scan."""
    transform = rigid(transform)
    distances = cKDTree(target).query(points @ transform[:3, :3].T + transform[:3, 3])[0]
    good = distances <= maximum
    return dict(
        points=len(points),
        inlier_fraction=float(good.mean()),
        median_m=float(np.median(distances)),
        p90_m=float(np.percentile(distances, 90)),
        inlier_rmse_m=float(np.sqrt(np.mean(distances[good] ** 2))) if good.any() else None,
    )


def colored_surface(vertices, faces, colors):
    """Extract a colored surface from scan evidence."""
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or colors.shape != vertices.shape
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
        or not np.isfinite(vertices).all()
        or not np.isfinite(colors).all()
        or np.any((colors < 0) | (colors > 1))
    ):
        raise ValueError("Finite triangle geometry and RGB colors in [0,1] required")
    n = len(faces)
    side = int(np.ceil(np.sqrt(n)))
    texture = np.zeros((side * 2, side * 2, 3), np.uint8)
    y, x = np.divmod(np.arange(n), side)
    rgb = np.rint(colors[faces].mean(1) * 255).astype(np.uint8)
    for dy in range(2):
        for dx in range(2):
            texture[y * 2 + dy, x * 2 + dx] = rgb
    uv = np.column_stack([(x * 2 + 1) / (side * 2), 1 - (y * 2 + 1) / (side * 2)])
    return dict(
        bg_xyz=vertices[faces].reshape(-1, 3).astype("float32"),
        bg_tri=np.arange(n * 3, dtype="int32").reshape(-1, 3),
        bg_uv=np.repeat(uv, 3, axis=0).astype("float32"),
        bg_rgb=texture,
    )


def gaussian_asset(path, transform):
    """Prepare the Gaussian appearance asset."""
    from plyfile import PlyData
    from scipy.special import expit

    from ego_sim.viewer.splats import validate_asset

    v = PlyData.read(str(path))["vertex"]
    transform = rigid(transform)

    def column(names):
        return np.column_stack([v[name] for name in names])

    if any(k.startswith("f_rest_") for k in v.data.dtype.names):
        raise ValueError("View-dependent scan SH import is not implemented")
    q = column([f"rot_{i}" for i in range(4)])
    if np.any(np.linalg.norm(q, axis=1) < 1e-8):
        raise ValueError("Invalid scan Gaussian rotation")
    rotations = transform[:3, :3] @ Rotation.from_quat(q, scalar_first=True).as_matrix()
    result = dict(
        means=column(["x", "y", "z"]) @ transform[:3, :3].T + transform[:3, 3],
        quats=Rotation.from_matrix(rotations).as_quat(scalar_first=True),
        scales=np.exp(column([f"scale_{i}" for i in range(3)])),
        colors=np.clip(0.5 + 0.28209479177387814 * column([f"f_dc_{i}" for i in range(3)]), 0, 1),
        opacities=expit(v["opacity"]),
    )
    result = {k: v.astype("float32") for k, v in result.items()}
    validate_asset(result)
    return result


def register(request, output):
    """Transform a scan into the requested world frame."""
    import open3d as o3d

    cfg = read_json(request)
    s = cfg["scan_registration"]
    voxel = float(s.get("voxel_m", 0.1))
    maximum = float(s["max_distance_m"])
    if not 0 < voxel <= 1 or not 0 < maximum <= 1:
        raise ValueError("Positive metric registration distances required")
    if not 0 < s["min_inlier_fraction"] <= 1 or not 0 < s["max_rmse_m"] <= maximum:
        raise ValueError("Invalid scan registration gates")
    mesh = o3d.io.read_triangle_mesh(s["mesh"])
    observed = o3d.io.read_point_cloud(s["point_cloud"])
    if not mesh.has_triangles() or not mesh.has_vertex_colors() or len(observed.points) < 100:
        raise ValueError("Colored scan surface and observed recording points required")
    if len(np.unique(np.asarray(mesh.triangles))) != len(mesh.vertices):
        raise ValueError("Mixed mesh/point-cloud input cannot establish a scanned surface")
    scan = o3d.geometry.PointCloud(mesh.vertices)
    scan.colors = mesh.vertex_colors
    points = np.asarray(observed.points)
    if not np.isfinite(points).all() or not np.isfinite(np.asarray(scan.points)).all():
        raise ValueError("Finite scan and recording geometry required")
    cells = np.floor(points / (2 * voxel)).astype(np.int64)
    held = (cells @ np.array([73856093, 19349663, 83492791]) % 5) == 0
    if min(held.sum(), (~held).sum()) < 100:
        raise ValueError("Insufficient spatially held-out registration points")
    source = observed.select_by_index(np.flatnonzero(~held)).voxel_down_sample(voxel)
    target = scan.voxel_down_sample(voxel)
    registration = o3d.pipelines.registration
    o3d.utility.random.seed(int(s.get("seed", 0)))

    def features(cloud):
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2, max_nn=30))
        return registration.compute_fpfh_feature(
            cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=100)
        )

    a, b = features(source), features(target)
    coarse = registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        a,
        b,
        True,
        voxel * 1.5,
        registration.TransformationEstimationPointToPoint(False),
        3,
        [
            registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            registration.CorrespondenceCheckerBasedOnDistance(voxel * 1.5),
        ],
        registration.RANSACConvergenceCriteria(100000, 0.999),
    )
    transform = coarse.transformation
    for distance in [voxel * 3, voxel * 1.5, maximum]:
        result = registration.registration_icp(
            source,
            target,
            distance,
            transform,
            registration.TransformationEstimationPointToPlane(registration.TukeyLoss(distance)),
            registration.ICPConvergenceCriteria(max_iteration=80),
        )
        transform = result.transformation
    transform = rigid(transform)
    world_from_scan = np.linalg.inv(transform)
    target_points = np.asarray(scan.voxel_down_sample(voxel / 4).points)
    metrics = {
        key: alignment_metrics(points[mask], target_points, transform, maximum)
        for key, mask in [("fit", ~held), ("heldout", held)]
    }
    passed = all(
        row["inlier_fraction"] >= s["min_inlier_fraction"]
        and row["inlier_rmse_m"] is not None
        and row["inlier_rmse_m"] <= s["max_rmse_m"]
        for row in metrics.values()
    )
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    assets = scene / "assets"
    assets.mkdir(parents=True)
    original_faces = len(mesh.triangles)
    limit = int(s.get("max_visual_triangles", 200000))
    if limit < 1000:
        raise ValueError("At least 1000 visual triangles required")
    if original_faces > limit:
        mesh = mesh.simplify_quadric_decimation(limit)
    mesh.transform(world_from_scan)
    surface = colored_surface(np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors))
    np.savez_compressed(assets / "background.npz", **surface)
    if s.get("gaussians"):
        np.savez_compressed(assets / "gaussians.npz", **gaussian_asset(s["gaussians"], world_from_scan))
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    episodes = []
    from ego_sim.workflow.bootstrap import inspection_view

    for row in params["episodes"]:
        identity = row["id"]
        src = base / identity / "mjlab"
        dest = scene / identity / "mjlab"
        model = clone_episode(src, dest)
        model["background_asset_npz"] = "../../assets/background.npz"
        model.pop("gaussian_asset_npz", None)
        model["render_background_mesh"] = True
        if s.get("gaussians"):
            model["gaussian_asset_npz"] = "../../assets/gaussians.npz"
        model["viewer"] = inspection_view(surface["bg_xyz"], read_npz(src / "episode.npz")["camera"][0])
        model.setdefault("provenance", {})["registered_scan"] = dict(
            world_from_scan=world_from_scan.tolist(),
            observed_scan=True,
            collision_geometry_changed=False,
            reference_trajectories_changed=False,
            geometry_checks_passed=passed,
        )
        write_json(dest / "scene.json", model)
        episodes.append(dict(row, scene=str((dest / "scene.json").resolve())))
    write_json(
        scene / "parameters.json",
        dict(
            params,
            episodes=episodes,
            geometry_available=True,
            scope=(
                "Rigidly registered scan appearance and supplied "
                "camera/hand observations; no object or contact "
                "reconstruction"
            ),
        ),
    )
    report = dict(
        scene=str(scene.resolve()),
        world_from_scan=world_from_scan.tolist(),
        metrics=metrics,
        geometry_checks_passed=passed,
        coarse_fitness=coarse.fitness,
        scan_faces=original_faces,
        visual_faces=len(mesh.triangles),
        source_points=len(points),
        fit_downsampled_points=len(source.points),
        scan_downsampled_points=len(target.points),
        scale_optimized=False,
        reference_trajectories_changed=False,
        collision_geometry_changed=False,
        source_sha256={s[k]: sha256(s[k]) for k in ["mesh", "point_cloud", "gaussians"] if s.get(k)},
        scope=(
            "Rigid geometric alignment; spatial holdout is not an "
            "independent recording; decimated visual mesh is not "
            "collision geometry"
        ),
    )
    write_json(output / "registration.json", report)
    print(metrics, flush=True)


def review(request, registered, output):
    """Render and check the registered scene."""
    from ego_sim.viewer import gallery

    cfg = read_json(request)
    result = read_json(registered / "registration.json")
    output.mkdir(parents=True, exist_ok=False)
    req = output / "preview-request.json"
    preview = output / "preview"
    write_json(
        req,
        dict(
            schema="ego_sim.reference_gallery.v1",
            scene=result["scene"],
            episodes=[v["id"] for v in cfg["videos"]],
            render=cfg["scan_registration"].get("render", {}),
        ),
    )
    gallery.prepare(req, preview)
    index = read_json(preview / "gallery.json")
    images = []
    episodes = []
    for row in index["episodes"]:
        gallery.render_episode(row, index["render"], preview)
        with Image.open(preview / "movies" / f"{row['id']}.jpg") as im:
            images.append(im.copy())
        episodes.append(
            dict(
                id=row["id"],
                automatic_checks_passed=result["geometry_checks_passed"],
                trajectory_sha256=sha256(Path(result["scene"]) / row["id"] / "mjlab/episode.npz"),
            )
        )
    gallery.write_page(preview)
    canvas = Image.new("RGB", (max(im.width for im in images), sum(im.height for im in images)))
    y = 0
    for im in images:
        canvas.paste(im, (0, y))
        y += im.height
    canvas.save(output / "comparison.jpg", quality=94)
    validation = validate_video_splits(cfg["videos"])
    independent = validation["independent_validation"]
    issues = []
    for split, row in result["metrics"].items():
        for metric, bound, comparison in [
            ("inlier_fraction", "min_inlier_fraction", "minimum"),
            ("inlier_rmse_m", "max_rmse_m", "maximum"),
        ]:
            value = row[metric]
            limit = cfg["scan_registration"][bound]
            if value is None or (value < limit if comparison == "minimum" else value > limit):
                issues.append(
                    dict(
                        code="scan_alignment",
                        split=split,
                        metric=metric,
                        value=value,
                        bound=limit,
                        action=(
                            "Inspect geometric overlap and source-camera "
                            "comparisons; do not relax limits to hide mismatch."
                        ),
                    )
                )
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.scan_review.v1",
            **result,
            automatic_gates_passed=result["geometry_checks_passed"]
            and independent
            and gallery.status(preview)["complete"],
            episodes=episodes,
            validation=validation,
            issues=issues,
            visual_review_required=True,
            delivery_claims=dict(scan_registration=True, metric_scale=False, dynamic_grasp=False),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, args in [("register", ["request", "output"]), ("review", ["request", "registered", "output"])]:
        q = sub.add_parser(name)
        for arg in args:
            q.add_argument(arg, type=Path)
    values = vars(p.parse_args())
    action = values.pop("action")
    globals()[action](**values)
