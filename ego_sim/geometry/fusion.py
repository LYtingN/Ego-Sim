"""Fuse fitting views into observed geometry; withhold validation views from fusion and texture."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.geometry.completion import CompletionConfig, complete_surface
from ego_sim.io import read_json, read_npz, sha256, validate_video_splits
from ego_sim.io import write_json_atomic as write_json
from ego_sim.perception.texture import resize_transform


def fuse(request, views, depth, masks, registration, output):
    """Fuse registered observations into a scene representation."""
    cfg = read_json(request)
    summary = read_json(registration / "registration.json")
    for path, digest in summary["input_sha256"].items():
        if sha256(path) != digest:
            raise ValueError("Registration input changed")
    if sha256(registration / "camera.npz") != summary["camera_sha256"]:
        raise ValueError("Registered cameras changed")
    camera = read_npz(registration / "camera.npz")
    sampling = read_json(views / "sampling.json")
    mask_report = read_json(masks / "masks.json")
    depth_report = read_json(depth / "depth.json")
    if sha256(masks / "exclusion_masks.npz") != mask_report["artifacts_sha256"]["exclusion_masks.npz"]:
        raise ValueError("Exclusion masks changed")
    excluded = read_npz(masks / "exclusion_masks.npz")["fusion"]
    selected = np.flatnonzero(camera["accepted"] & (camera["split"] == "fit"))
    if len(selected) < 2:
        raise ValueError("At least two accepted fitting views are required")
    output.mkdir(parents=True, exist_ok=False)
    images, depths, valid, intrinsic, poses = [], [], [], [], []
    for i in selected:
        row = sampling["rows"][i]
        if sha256(views / row["image"]) != row["sha256"]:
            raise ValueError("Fitting RGB changed")
        depth_row = depth_report["rows"][i]
        if sha256(depth / depth_row["file"]) != depth_row["sha256"]:
            raise ValueError("Fitting depth changed")
        rgb = cv2.cvtColor(cv2.imread(str(views / row["image"])), cv2.COLOR_BGR2RGB)
        d = read_npz(depth / f"{i:06d}.npz")
        h, w = d["depth"].shape
        width = min(w, cfg.get("fusion_image_size", 384))
        size = (width, round(h * width / w))
        A = resize_transform((w, h), size)
        images.append(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) / 255.0)
        depths.append(cv2.resize(d["depth"], size, interpolation=cv2.INTER_NEAREST) * camera["depth_scale"][i])
        valid.append(
            cv2.resize((d["valid"] & ~excluded[i]).astype("uint8"), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        )
        intrinsic.append(A @ camera["intrinsics"][i])
        poses.append(camera["camera_to_world"][i])
    pred = dict(
        img_no_norm=np.array(images),
        depth_z=np.array(depths)[..., None],
        mask=np.array(valid)[..., None],
        intrinsics=np.array(intrinsic),
        camera_poses=np.array(poses),
    )
    surface, quality = complete_surface(pred, CompletionConfig(**cfg.get("fusion", {})))
    np.savez_compressed(output / "surface-photo.npz", **surface)
    np.savez_compressed(
        output / "observations.npz",
        **pred,
        sample_indices=selected,
        episode=np.array([sampling["rows"][i]["episode"] for i in selected]),
    )
    report = dict(
        schema="ego_sim.video_fusion.v1",
        quality=quality,
        used_samples=selected.tolist(),
        used_episodes=sorted({sampling["rows"][i]["episode"] for i in selected}),
        validation_views_used_for_geometry=False,
        validation_views_used_for_texture=False,
        source_views=str(views.resolve()),
        source_registration=str(registration.resolve()),
        input_sha256={
            str(p.resolve()): sha256(p)
            for p in [
                request,
                registration / "registration.json",
                views / "sampling.json",
                depth / "depth.json",
                masks / "exclusion_masks.npz",
            ]
        },
        artifacts_sha256={name: sha256(output / name) for name in ["surface-photo.npz", "observations.npz"]},
    )
    write_json(output / "fusion.json", report)
    print({"views": len(selected), "faces": len(surface["bg_tri"])}, flush=True)
    return report


def raycast_scene(baseline):
    """Construct the raycasting scene for visibility tests."""
    import open3d as o3d

    params = read_json(baseline / "parameters.json")
    ep = baseline / params["episodes"][0]["id"] / "mjlab"
    cfg = read_json(ep / "scene.json")
    bg = read_npz(ep / cfg["background_asset_npz"])
    scene = o3d.t.geometry.RaycastingScene()

    def add(vertices, faces):
        scene.add_triangles(
            o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)), o3d.core.Tensor(np.asarray(faces, dtype=np.uint32))
        )

    add(bg["bg_xyz"], bg["bg_tri"])
    for obj in cfg.get("physical_scene", {}).get("static_objects", []):
        if obj.get("collision_only") or obj.get("shape") != "mesh":
            continue
        asset = read_npz(ep / obj["asset_npz"])
        rotation = Rotation.from_quat(obj["quaternion"], scalar_first=True).as_matrix()
        add(asset["vertices"] @ rotation.T + obj["position"], asset["faces"])
    return scene, params, bg


def merge_surfaces(old, new, faces):
    """Stack texture atlases without changing either source's texture pixels."""
    a, b = old["bg_rgb"], new["bg_rgb"]
    h, w = a.shape[0] + b.shape[0], max(a.shape[1], b.shape[1])
    atlas = np.zeros((h, w, 3), np.uint8)
    atlas[: a.shape[0], : a.shape[1]] = a
    atlas[a.shape[0] :, : b.shape[1]] = b
    uv_a = old["bg_uv"].copy()
    uv_b = new["bg_uv"].copy()
    uv_a[:, 0] *= a.shape[1] / w
    uv_a[:, 1] = (b.shape[0] + uv_a[:, 1] * a.shape[0]) / h
    uv_b[:, 0] *= b.shape[1] / w
    uv_b[:, 1] *= b.shape[0] / h
    used, inverse = np.unique(faces, return_inverse=True)
    return dict(
        bg_xyz=np.concatenate([old["bg_xyz"], new["bg_xyz"][used]]),
        bg_tri=np.concatenate([old["bg_tri"], inverse.reshape(-1, 3) + len(old["bg_xyz"])]).astype("int32"),
        bg_uv=np.concatenate([uv_a, uv_b[used]]),
        bg_rgb=atlas,
    )


def compose(request, fusion, output):
    """Combine observed surfaces with the requested baseline."""
    import open3d as o3d

    cfg = read_json(request)
    baseline = Path(cfg["baseline_scene"])
    scene, params, old = raycast_scene(baseline)
    source = read_npz(fusion / "surface-photo.npz")
    obs = read_npz(fusion / "observations.npz")
    W = np.asarray(params["world_from_photo"])
    new = dict(source, bg_xyz=source["bg_xyz"] @ W[:3, :3].T + W[:3, 3])
    centers = new["bg_xyz"][new["bg_tri"]].mean(1)
    sequences = {v["id"]: v.get("source_sequence") or str(Path(v["path"]).resolve()) for v in cfg["videos"]}
    votes = {sequences[str(ep)]: np.zeros(len(centers), bool) for ep in np.unique(obs["episode"])}
    valid_views = np.zeros(len(centers), int)
    height, width = obs["depth_z"].shape[1:3]
    yy, xx = np.indices((height, width))
    pixels = np.stack([xx, yy, np.ones_like(xx)], -1)
    per_view = []
    composition = cfg.get("composition", {})
    absolute_tolerance = float(composition.get("depth_absolute_tolerance", 0.035))
    relative_tolerance = float(composition.get("depth_relative_tolerance", 0.035))
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("Depth consistency tolerances must be nonnegative")
    for i, (K, C) in enumerate(zip(obs["intrinsics"], obs["camera_poses"], strict=False)):
        camera = W @ C
        directions = pixels @ np.linalg.inv(K).T @ camera[:3, :3].T
        rays = np.concatenate([np.broadcast_to(camera[:3, 3], directions.shape), directions], -1).astype("float32")
        old_depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        local = (centers - camera[:3, 3]) @ camera[:3, :3]
        proj = local @ K.T
        uv = np.rint(proj[:, :2] / np.maximum(proj[:, 2:], 1e-8)).astype(int)
        inside = (local[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        ids = np.flatnonzero(inside)
        x, y = uv[ids].T
        d = obs["depth_z"][i, y, x, 0]
        consistent = obs["mask"][i, y, x, 0] & (
            np.abs(local[ids, 2] - d) <= absolute_tolerance + relative_tolerance * d
        )
        ids, x, y = ids[consistent], x[consistent], y[consistent]
        valid_views[ids] += 1
        missing = ~np.isfinite(old_depth[y, x])
        votes[sequences[str(obs["episode"][i])]][ids[missing]] = True
        per_view.append(
            dict(
                sample=int(obs["sample_indices"][i]),
                no_baseline_surface_pixels=int((~np.isfinite(old_depth)).sum()),
                consistent_novel_faces=int(missing.sum()),
            )
        )
    novel_episodes = np.array(list(votes.values())).sum(0)
    validation = validate_video_splits(cfg["videos"])
    default = min(2, validation["fit_sequences"]) if cfg.get("mode") == "candidate" else 2
    minimum = cfg.get("composition", {}).get("minimum_novel_episodes", default)
    if not isinstance(minimum, int) or minimum < 1 or (cfg.get("mode") != "candidate" and minimum < 2):
        raise ValueError("Validated composition requires at least two source sequences")
    keep = (novel_episodes >= minimum) & (valid_views >= 2)
    if not keep.any():
        raise ValueError("No additions meet source-sequence and multiview support in uncovered regions")
    output.mkdir(parents=True, exist_ok=False)
    merged = merge_surfaces(old, new, new["bg_tri"][keep])
    np.savez_compressed(output / "background.npz", **merged)
    np.savez_compressed(
        output / "addition-evidence.npz", retained=keep, novel_episodes=novel_episodes, valid_views=valid_views
    )
    report = dict(
        schema="ego_sim.background_candidate.v1",
        baseline=str(baseline.resolve()),
        fused_faces=len(keep),
        retained_addition_faces=int(keep.sum()),
        baseline_faces=len(old["bg_tri"]),
        combined_faces=len(merged["bg_tri"]),
        method=(
            f"append surfaces missing in at least {minimum} fitting source sequences; preserve existing atlas pixels"
        ),
        minimum_novel_episodes=minimum,
        source_validation=validation,
        per_view=per_view,
        scope="candidate pending native render checks; no whole-object completion",
        collision_changed=False,
        trajectories_changed=False,
        input_sha256={
            str(p.resolve()): sha256(p)
            for p in [request, fusion / "surface-photo.npz", fusion / "observations.npz", baseline / "parameters.json"]
        },
        background_sha256=sha256(output / "background.npz"),
    )
    write_json(output / "candidate.json", report)
    print({"added_faces": int(keep.sum()), "combined_faces": len(merged["bg_tri"])}, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    f = sub.add_parser("fuse")
    for key in ["request", "views", "depth", "masks", "registration", "output"]:
        f.add_argument(key, type=Path)
    c = sub.add_parser("compose")
    for key in ["request", "fusion", "output"]:
        c.add_argument(key, type=Path)
    a = vars(p.parse_args())
    operation = a.pop("operation")
    (fuse if operation == "fuse" else compose)(**a)
