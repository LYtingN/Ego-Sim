"""Localize each fusion view independently against the shared photo reference."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ego_sim.geometry.registration import RegistrationConfig, build_map, depth_scale, match_map, solve_camera
from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.perception.texture import input_transforms, prediction_masks


def registered_inputs(cfg, root, *, require_depth=False):
    """Check registered view inputs against the upstream run."""
    from ego_sim.scene_workflow import current_step, inspect

    root = Path(root)
    state = read_json(root / "workflow.json")
    ready = {r["operation"]: r["status"] for r in inspect(root)["steps"]}
    operations = ["views.prepare", "masks.segment", "camera.register"]
    if require_depth:
        operations.append("depth.infer")
    if state["pipeline"] != "background" or any(ready.get(op) != "complete" for op in operations):
        raise ValueError("Require verified background observations and cameras")
    old = read_json(root / "request.json")
    baseline = read_json(Path(cfg["baseline_scene"]) / "parameters.json").get("background", {}).get("photo_reference")
    references = [r for r in [cfg.get("photo_reference"), baseline] if r]
    if not references or any(Path(old["photo_reference"]).resolve() != Path(r).resolve() for r in references):
        raise ValueError("Registered views require the same photo reference")
    videos = {v["id"]: v for v in cfg["videos"]}
    for row in old["videos"]:
        if row["id"] not in videos or any(
            videos[row["id"]].get(k) != row.get(k) for k in ["path", "split", "source_sequence"]
        ):
            raise ValueError("Source identity or split differs from camera evidence")
    return {op: root / current_step(state, op)["output"] for op in operations}


def reference_map(cfg, settings):
    """Load the localization map for the reference scene."""
    from ego_sim.perception.photos import photo_exclusions

    root = Path(cfg["photo_reference"])
    prediction = read_npz(root / "predictions.npz")
    inputs, transforms = input_transforms(root, prediction)
    prediction["source_to_prediction_pixels"] = transforms
    images = []
    for row in inputs:
        if sha256(row["source"]) != row["sha256"]:
            raise ValueError("Photo reference input hash mismatch")
        images.append(cv2.cvtColor(cv2.imread(row["source"]), cv2.COLOR_BGR2RGB))
    mask_path = cfg.get("reference_masks")
    if mask_path is None and cfg.get("baseline_scene"):
        params = read_json(Path(cfg["baseline_scene"]) / "parameters.json")
        mask_path = params.get("background", {}).get("masks")
    excluded, photo_mask_evidence = photo_exclusions(root, prediction, "registration")
    if mask_path:
        masks = read_npz(mask_path)
        explicit = prediction_masks(prediction, masks["masks"], str(masks.get("pixel_space", "source"))).any(1)
        excluded = explicit if excluded is None else excluded | explicit
    fmap = build_map(prediction, excluded=excluded, config=settings, source_images=images)
    evidence = dict(
        predictions_sha256=sha256(root / "predictions.npz"),
        inputs_sha256=sha256(root / "inputs.json"),
        exclusion_source=mask_path,
        exclusion_sha256=sha256(mask_path) if mask_path else None,
        photo_exclusions=photo_mask_evidence,
        reference_features=len(fmap["points"]),
    )
    return fmap, evidence


def register(request, views, depth_folder, output, mask_folder=None):
    """Register camera views against the reference map."""
    cfg = read_json(request)
    settings = RegistrationConfig(**cfg.get("registration", {}))
    samples = read_json(views / "sampling.json")
    depth_report = read_json(depth_folder / "depth.json")
    mask_folder = mask_folder or views
    mask_report = read_json(mask_folder / "masks.json")
    if depth_report["status"] != "complete" or depth_report["sampling_sha256"] != sha256(views / "sampling.json"):
        raise ValueError("Depth evidence is incomplete or stale")
    if mask_report["sampling_sha256"] != sha256(views / "sampling.json"):
        raise ValueError("Masks are stale")
    for name, digest in mask_report["artifacts_sha256"].items():
        if sha256(mask_folder / name) != digest:
            raise ValueError(f"Mask artifact changed: {name}")
    output.mkdir(parents=True, exist_ok=False)
    fmap, evidence = reference_map(cfg, settings)
    np.savez_compressed(output / "reference-map.npz", **fmap)
    masks = read_npz(mask_folder / "exclusion_masks.npz")["registration"]
    n = len(samples["rows"])
    cameras = np.full((n, 4, 4), np.nan)
    scales = np.full(n, np.nan)
    intrinsic = np.empty((n, 3, 3))
    rows = []
    for i, sample in enumerate(samples["rows"]):
        record = depth_report["rows"][i]
        if record["sample_index"] != i or sha256(depth_folder / record["file"]) != record["sha256"]:
            raise ValueError("Depth frame mismatch")
        if sha256(views / sample["image"]) != sample["sha256"]:
            raise ValueError("RGB evidence changed")
        depth = read_npz(depth_folder / record["file"])
        rgb = cv2.cvtColor(cv2.imread(str(views / sample["image"])), cv2.COLOR_BGR2RGB)
        K = depth["intrinsics"]
        points, pixels, source_views, evaluated_K, meta = match_map(rgb, K, fmap, settings, masks[i])
        if not np.allclose(evaluated_K, K):
            raise ValueError("Prepare views at or below registration max_image_size")
        camera, quality = solve_camera(points, pixels, K, source_views, meta["evaluation_size"], settings)
        row = dict(
            sample_index=i,
            episode=sample["episode"],
            split=sample["split"],
            source_frame=sample["source_frame"],
            time_s=sample["time_s"],
            camera_check=quality,
            accepted=False,
            depth_check=None,
        )
        intrinsic[i] = K
        if camera is not None:
            scale, scale_quality = depth_scale(points, pixels, camera, K, depth["depth"], depth["valid"] & ~masks[i])
            row["depth_check"] = scale_quality
            if scale is not None:
                cameras[i], scales[i] = camera, scale
                row["accepted"] = True
        rows.append(row)
        write_json(output / "progress.json", {"rows": rows})
        print(
            (
                f"{i}: {sample['episode']} {sample['split']} "
                f"accepted={row['accepted']} matches={quality['matches']} "
                f"reason={quality['reason']}"
            ),
            flush=True,
        )
    np.savez_compressed(
        output / "camera.npz",
        camera_to_world=cameras,
        depth_scale=scales,
        intrinsics=intrinsic,
        accepted=np.isfinite(scales),
        split=np.array([r["split"] for r in rows]),
    )
    report = dict(
        schema="ego_sim.fusion_registration.v1",
        rows=rows,
        reference=evidence,
        accepted_fit=sum(r["accepted"] and r["split"] == "fit" for r in rows),
        accepted_validation=sum(r["accepted"] and r["split"] == "validation" for r in rows),
        camera_sha256=sha256(output / "camera.npz"),
        input_sha256={
            str(p.resolve()): sha256(p)
            for p in [request, views / "sampling.json", mask_folder / "masks.json", depth_folder / "depth.json"]
        },
        coordinate_frame="photo reconstruction; not measured metric ground truth",
        camera_method="independent SIFT/PnP per view with disjoint reprojection check",
        object_masks_used_to_fit_pose=False,
        temporal_pose_interpolation=False,
    )
    write_json(output / "registration.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("depth", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--masks", type=Path)
    a = p.parse_args()
    register(a.request, a.views, a.depth, a.output, a.masks)
