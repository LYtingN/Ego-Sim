"""Optional metric depth and FoundationPose initializations for rigid fitting."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.playback import camera_at_times
from ego_sim.perception.texture import source_camera_transform


def rigid_matrix(value):
    """Validate a rigid pose matrix."""
    value = np.asarray(value, float)
    if (
        value.shape != (4, 4)
        or not np.isfinite(value).all()
        or not np.allclose(value[3], [0, 0, 0, 1])
        or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(value[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Expected a finite rigid 4x4 transform")
    return value


def world_pose(camera_to_world, object_to_camera):
    """Transform the camera estimate into world coordinates."""
    return rigid_matrix(camera_to_world) @ rigid_matrix(object_to_camera)


def plane_depth(shape, intrinsics, camera, plane):
    """OpenCV optical-axis depth from a world plane n.X + offset = 0."""
    camera = rigid_matrix(camera)
    K = np.asarray(intrinsics, float)
    n = np.asarray(plane["normal_world"], float)
    offset = float(plane["offset_m"])
    if n.shape != (3,) or not np.isfinite(n).all() or not np.isclose(np.linalg.norm(n), 1) or not np.isfinite(offset):
        raise ValueError("Support plane requires a unit world normal and finite offset")
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Expected finite OpenCV pixel intrinsics")
    y, x = np.indices(shape)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
    denominator = (rays @ camera[:3, :3].T) @ n
    depth = np.full(shape, np.nan)
    np.divide(-(camera[:3, 3] @ n + offset), denominator, out=depth, where=abs(denominator) > 1e-10)
    depth[depth <= 0] = np.nan
    return depth


def align_depth(depth, valid, K, camera, plane, support_mask, excluded, min_pixels):
    """Align monocular depth using support observations."""
    depth = np.asarray(depth, float)
    valid = np.asarray(valid, bool)
    support_mask = np.asarray(support_mask, bool)
    excluded = np.asarray(excluded, bool)
    if depth.ndim != 2 or any(a.shape != depth.shape for a in [valid, support_mask, excluded]):
        raise ValueError("Depth and support/exclusion masks must share original pixels")
    if not isinstance(min_pixels, int) or isinstance(min_pixels, bool) or min_pixels < 3:
        raise ValueError("Declare at least three support pixels")
    analytic = plane_depth(depth.shape, K, camera, plane)
    usable = valid & support_mask & ~excluded & np.isfinite(depth) & (depth > 0) & np.isfinite(analytic)
    count = int(usable.sum())
    report = dict(
        support_pixels=count,
        available=count >= min_pixels,
        scale_measured=False,
        alignment="median plane-depth / MoGe-depth on visible support pixels",
    )
    if count < min_pixels:
        report["reason"] = "insufficient_visible_support_pixels"
        return np.zeros(depth.shape, np.float32), np.zeros(depth.shape, bool), report
    scale = float(np.median(analytic[usable] / depth[usable]))
    residual = abs(scale * depth[usable] - analytic[usable])
    report.update(
        scale=scale, residual_median_m=float(np.median(residual)), residual_p90_m=float(np.quantile(residual, 0.9))
    )
    good = valid & np.isfinite(depth) & (depth > 0)
    return np.where(good, scale * depth, 0).astype("float32"), good, report


def load_initializations(folder, request, observations, identity, raw, episode, mesh_path):
    """Verify and load the pose initialization results."""
    report = read_json(folder / "poses.json")
    if (
        report.get("status") != "complete"
        or report.get("request_sha256") != sha256(request)
        or report.get("observations_sha256") != sha256(observations / "observations.json")
    ):
        raise ValueError("Pose initializations belong to different fitting inputs")
    row = next(r for r in report["episodes"] if r["id"] == identity)
    observation = next(r for r in read_json(observations / "observations.json")["episodes"] if r["id"] == identity)
    if sha256(observations / identity / "masks.npz") != observation["masks_sha256"]:
        raise ValueError("Pose observation masks changed")
    path = folder / identity / "poses.npz"
    if (
        sha256(path) != row["poses_sha256"]
        or sha256(episode) != row["episode_sha256"]
        or sha256(mesh_path) != row["mesh_sha256"]
    ):
        raise ValueError("Pose, mesh or frozen camera evidence changed")
    data = read_npz(path)
    poses = data["object_to_camera"]
    n = len(raw["t"])
    if (
        poses.shape != (n, 4, 4)
        or not np.array_equal(data["index"], np.arange(n))
        or any(not np.array_equal(raw[k], data[k]) for k in ["t", "source_frame"])
    ):
        raise ValueError("Pose initialization timeline differs from observations")
    for pose in poses:
        if np.isnan(pose).all():
            continue
        rigid_matrix(pose)
    return poses


def support_files(cfg):
    """Collect support evidence for depth alignment."""
    return [
        Path(row["mask"])
        for rows in cfg["rigid_motion"].get("depth", {}).get("support_masks", {}).values()
        for row in rows
    ]


def source_frames(path, indices):
    """Locate observations by original frame identifier."""
    import av

    wanted = set(map(int, indices))
    seen = set()
    if not wanted:
        return
    with av.open(str(path)) as reader:
        for index, frame in enumerate(reader.decode(video=0)):
            if index not in wanted:
                continue
            if frame.time is None:
                raise ValueError("Source frame lacks a presentation timestamp")
            rgb = np.rot90(frame.to_ndarray(format="rgb24"), round(frame.rotation / 90))
            yield index, rgb, float(frame.time)
            seen.add(index)
            if seen == wanted:
                break
    if seen != wanted:
        raise ValueError("Requested source frames are absent from the video")


def depth(request, observations, output):
    """Reuse MoGe-3 inference; align each frame independently, without rendering."""
    from ego_sim.geometry.support_plane import project, regions
    from ego_sim.motion import frozen_sources
    from ego_sim.perception.depth import infer

    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    options = settings["depth"]
    base = Path(cfg["baseline_scene"])
    if settings.get("pose_fitter") != "foundationpose" or settings.get("shape_backend") != "mesh":
        raise ValueError("Rigid depth initialization requires foundationpose and a mesh")
    output.mkdir(parents=True, exist_ok=False)
    images = output / "inputs/images"
    images.mkdir(parents=True)
    rows = []
    bindings = {str(Path(request).resolve()): sha256(request)}
    observation_report = read_json(observations / "observations.json")
    if observation_report["status"] != "complete":
        raise ValueError("Complete masks are required for depth alignment")
    bindings[str((observations / "observations.json").resolve())] = sha256(observations / "observations.json")
    for video in cfg["videos"]:
        identity = video["id"]
        folder = base / identity / "mjlab"
        ep = read_npz(folder / "episode.npz")
        raw = frozen_sources.samples(cfg, identity)
        source_paths = (
            frozen_sources.source_paths(cfg, identity)
            if frozen_sources.enabled(cfg)
            else [Path(settings["registration"]) / identity / "registered.npz"]
        )
        masks_path = observations / identity / "masks.npz"
        masks = read_npz(masks_path)
        expected = next(r for r in observation_report["episodes"] if r["id"] == identity)
        if sha256(masks_path) != expected["masks_sha256"]:
            raise ValueError("Observation masks changed")
        if any(not np.array_equal(masks[k], raw[k]) for k in ["t", "source_frame"]):
            raise ValueError("Masks and source frame timeline differ")
        if (
            np.any(raw["t"] < ep["t"][0])
            or np.any(raw["t"] > ep["t"][-1])
            or len(set(raw["source_frame"].tolist())) != len(raw["t"])
        ):
            raise ValueError("Source samples must be unique and inside frozen camera support")
        cameras = camera_at_times(ep["t"], ep["camera"], raw["t"])
        for path in [folder / "episode.npz", folder / "scene.json", *source_paths, masks_path, Path(video["path"])]:
            bindings[str(path.resolve())] = sha256(path)
        if video.get("sha256") and bindings[str(Path(video["path"]).resolve())] != video["sha256"]:
            raise ValueError("Source video changed")
        lookup = {int(f): i for i, f in enumerate(raw["source_frame"])}
        support_rows = options.get("support_masks", {}).get(identity, [])
        if len({r["index"] for r in support_rows}) != len(support_rows):
            raise ValueError("Duplicate support-mask frame")
        supports = {r["index"]: r for r in support_rows}
        if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(raw["t"]) for i in supports):
            raise ValueError("Support-mask index is outside source samples")
        model = read_json(folder / "scene.json")
        support_regions, support_bindings = regions(options["support_plane"], model, folder)
        bindings.update(support_bindings)
        for f, rgb, pts in source_frames(video["path"], raw["source_frame"]):
            i = lookup[f]
            index = len(rows)
            image = images / f"{index:06d}.png"
            Image.fromarray(rgb).save(image)
            h, w = rgb.shape[:2]
            old_shape = masks["masks"][i].shape
            model = read_json(folder / "scene.json")
            A = source_camera_transform(
                (w, h), tuple(ep["image_size"]), model.get("replay", {}).get("source_preprocessing")
            )
            # Both the silhouette fitter and this stage use the frozen episode camera.
            Ks = ep.get("intrinsics_per_frame", np.broadcast_to(ep["intrinsics"], (len(ep["t"]), 3, 3)))
            K = np.array([np.interp(raw["t"][i], ep["t"], Ks[:, r, c]) for r in range(3) for c in range(3)]).reshape(
                3, 3
            )
            K = np.linalg.solve(A, K)
            mask_transform = source_camera_transform(old_shape[::-1], (w, h))

            def warp(m, h=h, mask_transform=mask_transform, w=w):
                return cv2.warpPerspective(m.astype("uint8"), mask_transform, (w, h), flags=cv2.INTER_NEAREST) > 0

            target, human = warp(masks["masks"][i]), warp(masks["human"][i])
            support = project((h, w), K, cameras[i], options["support_plane"], support_regions)
            support_source = (
                "fitted_scene_projection"
                if options["support_plane"].get("asset_names")
                else "declared_bounds_projection"
            )
            if i in supports:
                source = supports[i]
                path = Path(source["mask"])
                if sha256(path) != source["sha256"]:
                    raise ValueError("Support mask changed")
                pixels = np.asarray(Image.open(path).convert("L"))
                if pixels.shape != (h, w) or not np.isin(pixels, [0, 1, 255]).all():
                    raise ValueError("Support masks require original source pixels")
                support = pixels > 0
                bindings[str(path.resolve())] = sha256(path)
                support_source = "manual_override"
            metadata = output / "inputs" / f"{index:06d}.npz"
            np.savez_compressed(metadata, K=K, camera=cameras[i], target=target, human=human, support=support)
            rows.append(
                dict(
                    sample_index=index,
                    episode=identity,
                    index=i,
                    source_frame=f,
                    time=float(raw["t"][i]),
                    decoded_pts_s=pts,
                    held_out=bool(raw["held_out"][i]),
                    support_source=support_source,
                    image="images/" + image.name,
                    sha256=sha256(image),
                    metadata=metadata.name,
                    metadata_sha256=sha256(metadata),
                )
            )
    write_json(output / "inputs/sampling.json", dict(rows=rows))
    infer(
        output / "inputs",
        output / "moge",
        Path(options["checkpoint"]),
        device=options.get("device", "cuda"),
        resolution_level=options.get("resolution_level", 0),
        refine_steps=options.get("refine_steps", 0),
        threads=settings.get("threads", 4),
    )
    inferred = read_json(output / "moge/depth.json")
    results = []
    if inferred["status"] != "complete":
        raise ValueError("MoGe depth inference is incomplete")
    for row, entry in zip(rows, inferred["rows"], strict=True):
        if row["sample_index"] != entry["sample_index"]:
            raise ValueError("MoGe output sample ordering differs")
        path = output / "moge" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("MoGe depth output changed")
        metadata = output / "inputs" / row["metadata"]
        if sha256(metadata) != row["metadata_sha256"]:
            raise ValueError("Depth camera metadata changed")
        raw = read_npz(path)
        meta = read_npz(metadata)
        aligned, valid, report = align_depth(
            raw["depth"],
            raw["valid"],
            meta["K"],
            meta["camera"],
            options["support_plane"],
            meta["support"],
            meta["target"] | meta["human"],
            options["min_support_pixels"],
        )
        dest = output / row["episode"]
        dest.mkdir(exist_ok=True)
        target = dest / f"{row['index']:06d}.npz"
        np.savez_compressed(
            target, depth=aligned, valid=valid, K=meta["K"], camera=meta["camera"], mask=meta["target"] & ~meta["human"]
        )
        results.append(
            dict(row, **report, file=str(target.relative_to(output)), image_sha256=row["sha256"], sha256=sha256(target))
        )
    if any(sha256(p) != h for p, h in bindings.items()):
        raise ValueError("Depth source inputs changed")
    report = dict(
        schema="ego_sim.rigid_depth.v1",
        status="complete",
        rows=results,
        source_sha256=bindings,
        moge_report_sha256=sha256(output / "moge/depth.json"),
        observations_sha256=sha256(observations / "observations.json"),
        camera_refitted=False,
        metric_scale_measured=False,
    )
    write_json(output / "depth.json", report)
    return report


def foundationpose_binding(options):
    """Bind the pose estimator to its model files."""
    repo = Path(options["repo"])
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if options["revision"] != revision:
        raise ValueError("FoundationPose checkout revision differs")
    weights = sorted(p for p in (repo / "weights").rglob("*") if p.is_file())
    if not weights:
        raise ValueError("FoundationPose weights must be installed before the job")
    import hashlib

    diff = subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD", "--binary"])
    patch_hash = hashlib.sha256(diff).hexdigest()
    if diff and options.get("patch_sha256") != patch_hash:
        raise ValueError("Declare the FoundationPose local patch SHA256")
    tracked = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"]).decode().split("\0")
    code = [
        repo / p
        for p in tracked
        if p and (repo / p).is_file() and Path(p).suffix in {".py", ".yaml", ".yml", ".cpp", ".cu", ".h"}
    ]
    return dict(
        revision=revision,
        patch_sha256=patch_hash,
        files_sha256={str(p.resolve()): sha256(p) for p in [*code, *weights]},
    )


def make_estimator(options, mesh, output):
    """Construct the optional FoundationPose estimator."""
    if options.get("noncommercial_research_confirmed") is not True:
        raise ValueError("Confirm FoundationPose non-commercial research use before model execution")
    from ego_sim.geometry.collision import visual_mesh

    repo = str(Path(options["repo"]).resolve())
    sys.path.insert(0, repo)
    module = importlib.import_module("estimater")
    if Path(module.__file__).resolve() != Path(repo) / "estimater.py":
        raise ValueError("Wrong FoundationPose module loaded")
    visual = visual_mesh(mesh)
    return module.FoundationPose(
        model_pts=visual.vertices,
        model_normals=visual.vertex_normals,
        mesh=visual,
        scorer=module.ScorePredictor(),
        refiner=module.PoseRefinePredictor(),
        debug=0,
        debug_dir=str(output),
        glctx=module.dr.RasterizeCudaContext(),
    )


def track(request, depths, output):
    """Estimate initial poses using the aligned depth sequence."""
    from ego_sim.motion import frozen_sources

    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    options = settings["foundationpose"]
    if settings.get("pose_fitter") != "foundationpose" or settings.get("shape_backend") != "mesh":
        raise ValueError("FoundationPose requires mesh rigid fitting")
    if options.get("mode", "register") != "register":
        raise ValueError(
            "Only independent per-sample register is implemented; dense tracking requires a separate candidate"
        )
    binding = foundationpose_binding(options)
    request_hash = sha256(request)
    report = read_json(depths / "depth.json")
    depth_hash = sha256(depths / "depth.json")
    if report["status"] != "complete":
        raise ValueError("Complete scene-aligned depth is required")
    if report["source_sha256"].get(str(Path(request).resolve())) != request_hash:
        raise ValueError("Scene-aligned depth belongs to a different request")
    if any(sha256(p) != h for p, h in report["source_sha256"].items()):
        raise ValueError("Depth source evidence changed")
    output.mkdir(parents=True, exist_ok=False)
    base = Path(cfg["baseline_scene"])
    episodes = []
    for video in cfg["videos"]:
        identity = video["id"]
        folder = base / identity / "mjlab"
        scene = read_json(folder / "scene.json")
        raw = frozen_sources.samples(cfg, identity)
        mesh_path = (folder / scene["object"]["asset_npz"]).resolve()
        mesh = read_npz(mesh_path)
        mesh_hash = sha256(mesh_path)
        episode_hash = sha256(folder / "episode.npz")
        rows = [r for r in report["rows"] if r["episode"] == identity]
        results = []
        poses = []
        estimator = None
        for row in rows:
            index = row["index"]
            if row["source_frame"] != raw["source_frame"][index] or row["held_out"] != bool(raw["held_out"][index]):
                raise ValueError("Depth and pose fitting split differ")
            pose = np.full((4, 4), np.nan)
            score = None
            reason = "held_out" if row["held_out"] else "unavailable_depth"
            if row["available"] and not row["held_out"]:
                path = depths / row["file"]
                image = depths / "inputs" / row["image"]
                if sha256(path) != row["sha256"] or sha256(image) != row["image_sha256"]:
                    raise ValueError("Scene-aligned depth or source image changed")
                data = read_npz(path)
                rgb = np.asarray(Image.open(image).convert("RGB"))
                if (data["mask"] & data["valid"]).any():
                    if estimator is None:
                        estimator = make_estimator(options, mesh, output / identity / "debug")
                    estimator.scores = None
                    pose = rigid_matrix(
                        estimator.register(
                            K=data["K"],
                            rgb=rgb,
                            depth=data["depth"],
                            ob_mask=data["mask"],
                            iteration=options.get("iterations", 5),
                        )
                    )
                    scores = getattr(estimator, "scores", None)
                    if scores is not None:
                        values = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
                        if values.size and np.isfinite(values.flat[0]):
                            score = float(values.flat[0])
                    if score is None:
                        # Upstream returns a translation-only fallback before scoring
                        # when erosion leaves too few depth pixels. It is not a fit.
                        pose = np.full((4, 4), np.nan)
                        reason = "unscored_registration"
                    else:
                        reason = "registered"
                else:
                    reason = "no_visible_target_depth"
            poses.append(pose)
            results.append(dict(index=row["index"], state=reason, score=score))
        dest = output / identity
        dest.mkdir(exist_ok=True)
        if mesh_hash != sha256(mesh_path) or episode_hash != sha256(folder / "episode.npz"):
            raise ValueError("Mesh or frozen episode changed during pose initialization")
        np.savez_compressed(
            dest / "poses.npz",
            object_to_camera=np.array(poses),
            t=[r["time"] for r in rows],
            source_frame=[r["source_frame"] for r in rows],
            index=[r["index"] for r in rows],
        )
        episodes.append(
            dict(
                id=identity,
                rows=results,
                poses_sha256=sha256(dest / "poses.npz"),
                mesh_sha256=mesh_hash,
                episode_sha256=episode_hash,
            )
        )
        del estimator
    if foundationpose_binding(options) != binding:
        raise ValueError("FoundationPose inputs changed during execution")
    if (
        sha256(request) != request_hash
        or sha256(depths / "depth.json") != depth_hash
        or any(sha256(p) != h for p, h in report["source_sha256"].items())
    ):
        raise ValueError("Pose initialization source evidence changed during execution")
    result = dict(
        schema="ego_sim.pose_initializations.v1",
        status="complete",
        episodes=episodes,
        model=binding,
        depth_sha256=depth_hash,
        observations_sha256=report["observations_sha256"],
        frame="OpenCV object-to-camera; uncentered source mesh coordinates",
        mode="independent register",
        request_sha256=request_hash,
        initializations_only=True,
    )
    write_json(output / "poses.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["depth", "track"])
    parser.add_argument("request", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    globals()[args.action](args.request, args.input, args.output)
