"""Photo inference, textured mesh and mjlab export with hash-verified caching."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ego_sim import ROOT
from ego_sim.io import sha256
from ego_sim.io import write_json_atomic as write_json

BACKENDS = {
    "pi4": ("Pi4", "ego_sim.perception.pi4", "configs/photo-pi4.json"),
    "calibrated": ("Calibrated RGB-D", "ego_sim.perception.calibrated", "configs/photo-calibrated.json"),
}


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def input_manifest(source):
    """Build a manifest of source photographs."""
    source = Path(source)
    selected = None
    if source.is_file():
        selection = json.loads(source.read_text())
        if selection.get("schema") != "ego_sim.photo_inputs.v1":
            raise ValueError("Expected ego_sim.photo_inputs.v1")
        selected = selection["images"]
        files = [(source.resolve().parent / row["source"]).resolve() for row in selected]
        if len(set(files)) != len(files):
            raise ValueError("Photo selection contains duplicate files")
    else:
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(files) < 2:
        raise ValueError("At least two overlapping scene images are required")
    rows = []
    for i, path in enumerate(files):
        checksum = sha256(path)
        if selected is not None and selected[i]["sha256"] != checksum:
            raise ValueError("Selected source photo changed: " + str(path))
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.load()
            rows.append({"source": str(path.resolve()), "sha256": checksum, "size": list(image.size)})
    return rows


def reuse_inference(source, target, inputs, backend, profile):
    """Verify the provenance of reusable photo predictions."""
    info = json.loads((source / "inference.json").read_text())
    old_inputs = json.loads((source / "inputs.json").read_text())
    if info.get("status") != "complete" or info.get("backend") != BACKENDS[backend][0]:
        raise ValueError("Cached inference must be complete and use the requested backend")
    if json.loads((source / "profile.json").read_text()) != json.loads(profile.read_text()):
        raise ValueError("Cached inference profile differs from the requested profile")
    if len(inputs) != len(old_inputs):
        raise ValueError("Cached inference has a different number of source photos")
    for current, old in zip(inputs, old_inputs, strict=False):
        if current["sha256"] != old["sha256"] or current["size"] != old["size"]:
            raise ValueError("Cached input hashes/order differ from the requested photos")
        if Path(old["image"]).name != old["image"]:
            raise ValueError("Prepared image paths must be simple filenames")
        prepared = source / "images" / old["image"]
        if old.get("prepared_sha256") and sha256(prepared) != old["prepared_sha256"]:
            raise ValueError("Cached prepared RGB hash mismatch")
        with Image.open(current["source"]) as original, Image.open(prepared) as saved:
            if not np.array_equal(
                np.asarray(ImageOps.exif_transpose(original).convert("RGB")), np.asarray(saved.convert("RGB"))
            ):
                raise ValueError("Cached prepared RGB differs from the original photo")
    with np.load(source / "predictions.npz", allow_pickle=False) as pred:
        validation = validate_predictions(pred, len(inputs))
    target.mkdir()
    shutil.copytree(source / "images", target / "images")
    for name in ("inputs.json", "profile.json", "inference.json", "predictions.npz", "camera-calibration.json"):
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    provenance = {
        "source_run": str(source),
        "predictions_sha256": sha256(target / "predictions.npz"),
        "inference_executed_in_this_run": False,
        "validation": validation,
    }
    write_json(target / "inference-reuse.json", provenance)
    return provenance


def run(args):
    """Execute the requested photo workflow."""
    images, output = args.images.resolve(), args.output.resolve()
    profile = (args.profile or ROOT / BACKENDS[args.backend][2]).resolve()
    inputs = input_manifest(images)
    calibrated = args.backend == "calibrated"
    calibration_sources = {}
    if calibrated:
        from ego_sim.perception.calibrated import inputs as calibrated_inputs

        calibration_sources = calibrated_inputs(images)[2]
        if args.reuse_inference:
            raise ValueError("Calibrated inputs are imported directly; reuse-inference is for model inference")
    configuration = json.loads(profile.read_text())
    completion_profile = getattr(args, "completion_profile", None)
    segmentation = getattr(args, "segmentation", None)
    if completion_profile:
        from ego_sim.geometry.completion import CompletionConfig

        CompletionConfig(**json.loads(completion_profile.read_text())).validate()
    if args.texture_max_size < 0 or args.atlas_max_size < 32:
        raise ValueError("Invalid texture/atlas size")
    if not 1 <= configuration["mesh_min_views"] <= len(inputs):
        raise ValueError("mesh_min_views must be between 1 and the input view count")
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    snapshot = output / "source-snapshot"
    snapshot.mkdir()
    hashes = {}
    for source in sorted((ROOT / "ego_sim").rglob("*.py")) + [ROOT / "third_party.lock.json"]:
        relative = source.relative_to(ROOT)
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        hashes[str(relative)] = sha256(dest)
    shutil.copy2(profile, output / "profile.json")
    if completion_profile:
        shutil.copy2(completion_profile, output / "completion-profile.json")
    if segmentation:
        settings = json.loads(segmentation.read_text())
        for key in ["checkpoint", "prompts"]:
            if settings["segmentation"].get(key):
                settings["segmentation"][key] = str(
                    (segmentation.resolve().parent / settings["segmentation"][key]).resolve()
                )
        if settings["segmentation"].get("prompts"):
            shutil.copy2(settings["segmentation"]["prompts"], output / "photo-prompts.json")
            settings["segmentation"]["prompts"] = str(output / "photo-prompts.json")
        write_json(output / "segmentation-request.json", settings)
    state = {
        "schema_version": 1,
        "status": "running",
        "backend": args.backend,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "inputs": inputs,
        "profile_sha256": sha256(output / "profile.json"),
        "code_sha256": hashes,
        "stages": [],
        "texture_max_size": args.texture_max_size,
        "atlas_max_size": args.atlas_max_size,
        "training_ready": False,
        "scale_measured": calibrated,
        "manual_corrections": False,
        "calibration_sources_sha256": calibration_sources,
    }
    if segmentation:
        state["manual_corrections"] = bool(settings["segmentation"].get("prompts"))
    if completion_profile:
        state["completion_profile_sha256"] = sha256(output / "completion-profile.json")
    write_json(output / "pipeline.json", state)
    # Execute the snapshot so subsequent workspace edits cannot change this run.
    env = dict(os.environ, PYTHONPATH=str(snapshot), PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("HF_HOME", str(ROOT / "models/hf"))
    env.setdefault("TORCH_HOME", str(ROOT / "models/torch"))
    env.setdefault("MPLCONFIGDIR", "/tmp/ego-mpl")
    env.setdefault("WARP_CACHE_PATH", "/tmp/ego-warp")
    if args.software_render:
        env.update(MUJOCO_GL="egl", EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1", PYOPENGL_PLATFORM="egl")

    def stage(name, command=None, callback=None):
        row = {"name": name, "status": "running", "command": command}
        state["stages"].append(row)
        write_json(output / "pipeline.json", state)
        start = time.monotonic()
        print(f"{name}: started", flush=True)
        try:
            if command:
                row["log"] = f"{name}.log"
                with (output / row["log"]).open("w") as log:
                    subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            else:
                row["result"] = callback()
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            row["seconds"] = time.monotonic() - start
            write_json(output / "pipeline.json", state)
        print(f"{name}: complete ({row['seconds']:.1f}s)", flush=True)

    try:
        if args.reuse_inference:
            stage(
                "reuse-inference",
                callback=lambda: reuse_inference(
                    args.reuse_inference.resolve(), scene, inputs, args.backend, output / "profile.json"
                ),
            )
        else:
            command = [str(args.inference_python.absolute()), "-u", "-m", BACKENDS[args.backend][1]]
            command += [str(images), str(scene), "--profile", str(output / "profile.json")]
            if not calibrated:
                model = args.model or ROOT / "models/pi4/model.safetensors"
                repo = args.repo or ROOT / "third_party/Pi4"
                command += ["--checkpoint", str(model.resolve()), "--repo", str(repo.resolve())]
            stage("calibrated-inputs" if calibrated else "inference", command)
        if segmentation:
            stage(
                "segmentation",
                [
                    str(args.mesh_python.absolute()),
                    "-u",
                    "-m",
                    "ego_sim.perception.photos",
                    "mask",
                    str(scene),
                    str(output / "segmentation-request.json"),
                ],
            )
        mesh_command = [
            str(args.mesh_python.absolute()),
            "-u",
            "-m",
            "ego_sim.perception.photos",
            "mesh",
            str(scene),
            "--texture-max-size",
            str(args.texture_max_size),
            "--atlas-max-size",
            str(args.atlas_max_size),
        ]
        if completion_profile:
            mesh_command += ["--completion-profile", str(output / "completion-profile.json")]
        stage("mesh", mesh_command)
        if not args.no_render:
            stage("render", [str(args.sim_python.absolute()), "-u", "-m", "ego_sim.viewer.photos", str(scene)])
            if completion_profile:
                stage(
                    "render-evidence",
                    [
                        str(args.sim_python.absolute()),
                        "-u",
                        "-m",
                        "ego_sim.viewer.photos",
                        str(scene),
                        "--evidence",
                        "--no-orbit",
                    ],
                )
        if input_manifest(images) != inputs:
            raise ValueError("Source photos changed during execution")
        for path, digest in calibration_sources.items():
            if sha256(path) != digest:
                raise ValueError("Calibration changed during execution: " + path)
        artifacts = ["scene/predictions.npz", "scene/mesh/scene.glb", "scene/mesh/surface.npz"]
        if calibrated:
            artifacts.append("scene/calibration.json")
        if segmentation:
            artifacts += [
                "segmentation-request.json",
                "scene/segmentation/masks.json",
                "scene/segmentation/exclusion_masks.npz",
                "scene/segmentation/segmentation.jpg",
            ]
            if (output / "photo-prompts.json").exists():
                artifacts.append("photo-prompts.json")
        if not args.no_render:
            artifacts += ["scene/mjlab/comparison.jpg", "scene/mjlab/orbit.mp4"]
        if completion_profile:
            artifacts += ["completion-profile.json", "scene/mesh/evidence.glb"]
            if not args.no_render:
                artifacts += ["scene/mjlab-evidence/comparison.jpg"]
        state.update(
            status="complete",
            artifacts={p: sha256(output / p) for p in artifacts},
            render_status="skipped" if args.no_render else "complete",
        )
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["finished_at_utc"] = datetime.now(UTC).isoformat()
        write_json(output / "pipeline.json", state)
    print(f"Scene: {scene}", flush=True)
    return state


def main():
    """Parse the photo reconstruction command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Image directory or ego_sim.photo_inputs.v1 JSON selection")
    parser.add_argument("output", type=Path, help="New directory; previous results are never overwritten")
    parser.add_argument("--backend", choices=BACKENDS, default="pi4")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--reuse-inference", type=Path, help="Completed run with matching photos, backend and profile")
    parser.add_argument("--segmentation", type=Path, help="Shared segmentation request for photo background exclusions")
    for name in ("inference", "mesh", "sim"):
        parser.add_argument(f"--{name}-python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--texture-max-size", type=int, default=2048, help="Per-photo texture limit; 0 uses inference RGB"
    )
    parser.add_argument("--atlas-max-size", type=int, default=8192)
    parser.add_argument(
        "--completion-profile", type=Path, help="Separate meshing configuration; does not invalidate cached inference"
    )
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--software-render", action="store_true", help="Use Mesa EGL when no GPU renderer is accessible"
    )
    run(parser.parse_args())


def prepare(source, output, profile=None):
    """Prepare photographs for inference."""
    inputs = input_manifest(source)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    if profile is not None:
        shutil.copy2(profile, output / "profile.json")
    rows = []
    for i, row in enumerate(inputs):
        path = Path(row["source"])
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.save(output / "images" / f"{i:06d}.png")
            rows.append(
                {
                    **row,
                    "view": i,
                    "image": f"{i:06d}.png",
                    "prepared_sha256": sha256(output / "images" / f"{i:06d}.png"),
                    "exif_present": bool(original.getexif()),
                }
            )
    (output / "inputs.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def segment_photos(run, request):
    """Generate semantic masks for the photos."""
    from ego_sim.io import read_json
    from ego_sim.perception.fusion_views import segment_views

    folder = run / "segmentation"
    folder.mkdir(exist_ok=False)
    (folder / "images").symlink_to((run / "images").resolve(), target_is_directory=True)
    rows = read_json(run / "inputs.json")
    write_json(folder / "sampling.json", dict(photo_inputs_sha256=sha256(run / "inputs.json"), rows=rows))
    segment_views(request, folder)


def photo_exclusions(run, predictions, kind="fusion"):
    """Determine which pixels to exclude from photo reconstruction."""
    import cv2

    from ego_sim.io import read_json, read_npz
    from ego_sim.perception.texture import input_transforms

    folder = run / "segmentation"
    if not folder.exists():
        return None, None
    report = read_json(folder / "masks.json")
    sampling = read_json(folder / "sampling.json")
    if report["sampling_sha256"] != sha256(folder / "sampling.json") or sampling["photo_inputs_sha256"] != sha256(
        run / "inputs.json"
    ):
        raise ValueError("Photo masks belong to different source views")
    for name, digest in report["artifacts_sha256"].items():
        if sha256(folder / name) != digest:
            raise ValueError("Photo exclusion masks changed")
    for name, digest in report["instance_sources"].items():
        if sha256(name) != digest:
            raise ValueError("Photo mask source evidence changed")
    masks = read_npz(folder / "exclusion_masks.npz")[kind]
    rows, transforms = input_transforms(run, predictions)
    n, h, w = predictions["mask"].shape[:3]
    if masks.ndim != 3 or len(masks) != n or not np.isin(masks, [0, 1]).all():
        raise ValueError("Photo exclusions require one binary source mask per view")
    for row, mask in zip(rows, masks, strict=False):
        if list(mask.shape[::-1]) != row["size"]:
            raise ValueError("Photo mask dimensions differ from source images")
        if sha256(run / "images" / row["image"]) != row["prepared_sha256"]:
            raise ValueError("Prepared source photo changed")
    excluded = np.array(
        [
            cv2.warpPerspective(mask.astype("uint8"), transform, (w, h), flags=cv2.INTER_NEAREST, borderValue=1).astype(
                bool
            )
            for mask, transform in zip(masks, transforms, strict=False)
        ]
    )
    return excluded, dict(
        report_sha256=sha256(folder / "masks.json"),
        masks_sha256=sha256(folder / "exclusion_masks.npz"),
        kind=kind,
        reviewed_prompts=bool(read_json(folder / "detections.json").get("manual_corrections")),
        excluded_fraction=excluded.mean((1, 2)).tolist(),
    )


def mesh(run, texture_max_size=0, atlas_max_size=8192, completion_profile=None):
    """Construct the scene mesh from predictions."""
    import trimesh

    from ego_sim.geometry.mesh import make_dense_mesh

    output = run / "mesh"
    output.mkdir(exist_ok=False)
    cfg = json.loads((run / "profile.json").read_text())
    pred = dict(np.load(run / "predictions.npz"))
    validation = validate_predictions(pred, len(json.loads((run / "inputs.json").read_text())))
    (output / "prediction-validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    excluded, mask_evidence = photo_exclusions(run, pred)
    if excluded is not None:
        pred = dict(pred, mask=pred["mask"].astype(bool) & ~excluded[..., None])
    if completion_profile:
        from ego_sim.geometry.completion import CompletionConfig, complete_surface

        completion = CompletionConfig(**json.loads(completion_profile.read_text())).validate()
        arrays, report = complete_surface(pred, completion)
        shutil.copy2(completion_profile, output / "completion-profile.json")
    else:
        arrays, report = make_dense_mesh(pred, min_views=cfg["mesh_min_views"])
    if texture_max_size:
        from ego_sim.perception.texture import retexture

        arrays, report["texture"] = retexture(run, pred, arrays, texture_max_size, atlas_max_size)
    np.savez_compressed(output / "surface.npz", **arrays)
    visual = trimesh.visual.texture.TextureVisuals(uv=arrays["bg_uv"], image=Image.fromarray(arrays["bg_rgb"]))
    surface = trimesh.Trimesh(arrays["bg_xyz"], arrays["bg_tri"], visual=visual, process=False)
    surface.export(output / "scene.glb")
    if "bg_face_kind" in arrays:
        from ego_sim.geometry.completion import evidence_surface

        evidence = evidence_surface(arrays)
        visual = trimesh.visual.texture.TextureVisuals(uv=evidence["bg_uv"], image=Image.fromarray(evidence["bg_rgb"]))
        trimesh.Trimesh(evidence["bg_xyz"], evidence["bg_tri"], visual=visual, process=False).export(
            output / "evidence.glb"
        )
    valid = pred["mask"][..., 0] & np.isfinite(pred["pts3d"]).all(-1)
    rgb = np.clip(pred["img_no_norm"] * 255, 0, 255).astype(np.uint8)
    trimesh.points.PointCloud(pred["pts3d"][valid], colors=rgb[valid]).export(run / "points.ply")
    calibration = json.loads((run / "calibration.json").read_text()) if (run / "calibration.json").exists() else None
    report.update(
        photo_exclusions=mask_evidence,
        manual_corrections=bool(mask_evidence and mask_evidence["reviewed_prompts"]),
        shape_completion=report.get("shape_completion", False),
        collision_ready=False,
        representation="Static visual surface; inferred patches labeled separately; no separate manipulable bodies",
        scale="metres from calibrated input" if calibration else "model estimate, not measured",
        geometry_source=calibration["depth_kind"] if calibration else "estimated photo depth",
        training_ready=False,
    )
    (output / "mesh.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def validate_predictions(pred, expected_views=None):
    """Check that predictions match the input manifest."""
    required = ("pts3d", "depth_z", "intrinsics", "camera_poses", "mask", "img_no_norm")
    missing = [name for name in required if name not in pred]
    if missing:
        raise ValueError(f"Missing prediction fields: {missing}")
    depth = pred["depth_z"]
    if depth.ndim != 4 or depth.shape[-1] != 1:
        raise ValueError("depth_z must have shape [views, height, width, 1]")
    n, h, w = depth.shape[:3]
    if n < 2 or min(h, w) < 2 or (expected_views is not None and n != expected_views):
        raise ValueError("Invalid image dimensions or input/prediction view count mismatch")
    for name, shape in {
        "pts3d": (n, h, w, 3),
        "mask": depth.shape,
        "img_no_norm": (n, h, w, 3),
        "intrinsics": (n, 3, 3),
        "camera_poses": (n, 4, 4),
    }.items():
        if pred[name].shape != shape:
            raise ValueError(f"{name} must have shape {shape}")
    for name in ("camera_poses", "intrinsics", "img_no_norm"):
        if not np.isfinite(pred[name]).all():
            raise ValueError(f"{name} contains non-finite values")
    if pred["img_no_norm"].min() < 0 or pred["img_no_norm"].max() > 1.001:
        raise ValueError("RGB values must be in [0, 1]")
    poses, K = pred["camera_poses"], pred["intrinsics"]
    rotation = poses[:, :3, :3]
    if not (
        np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(rotation), 1.0, atol=1e-3)
        and np.allclose(poses[:, 3], [0.0, 0.0, 0.0, 1.0])
    ):
        raise ValueError("Camera poses must be rigid OpenCV camera-to-world transforms")
    if not (np.all(K[:, 0, 0] > 0) and np.all(K[:, 1, 1] > 0) and np.allclose(K[:, 2], [0.0, 0.0, 1.0])):
        raise ValueError("Invalid pinhole intrinsics")
    if not np.isin(pred["mask"], [0, 1]).all():
        raise ValueError("Validity mask must be binary")
    rows = []
    for i in range(n):
        good = pred["mask"][i, ..., 0].astype(bool)
        if not good.any():
            raise ValueError(f"View {i} has no valid observations")
        points, z = pred["pts3d"][i][good], depth[i, ..., 0][good]
        if not np.isfinite(points).all() or not np.isfinite(z).all() or np.any(z <= 0):
            raise ValueError(f"View {i} has invalid geometry inside its validity mask")
        local = (points - poses[i, :3, 3]) @ poses[i, :3, :3]
        if not np.allclose(local[:, 2], z, atol=1e-4, rtol=1e-3):
            raise ValueError(f"View {i}: depth and world points use inconsistent coordinates")
        # Bounded sampling keeps this audit usable on larger collections.
        step = max(1, len(points) // 10000)
        projected = local[::step] @ K[i].T
        pixels = np.stack(np.where(good)[::-1], axis=-1)[::step]
        error = np.linalg.norm(projected[:, :2] / projected[:, 2:3] - pixels, axis=-1)
        p95 = float(np.percentile(error, 95))
        rows.append(
            {
                "view": i,
                "valid_pixels": int(good.sum()),
                "reprojection_p95_px": p95,
                "pointmap_matches_pinhole_within_2px_p95": p95 <= 2.0,
            }
        )
    return {
        "status": "passed",
        "views": rows,
        "image_size": [w, h],
        "scope": (
            "File and rigid-coordinate validity; pointmap/pinhole "
            "residuals reported separately, not ground-truth "
            "accuracy"
        ),
    }


def _main_default():
    main()


def _main_mesh():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("mesh")
    p.add_argument("run", type=Path)
    p.add_argument(
        "--texture-max-size", type=int, default=0, help="Original-photo texture size limit; 0 preserves inference RGB"
    )
    p.add_argument("--atlas-max-size", type=int, default=8192)
    p.add_argument("--completion-profile", type=Path, help="Enable observed recovery and bounded local hole completion")
    args = parser.parse_args()
    mesh(args.run, args.texture_max_size, args.atlas_max_size, args.completion_profile)


def _main_mask():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["mask"])
    parser.add_argument("run", type=Path)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    segment_photos(args.run, args.request)


def export(reference, output):
    """Export the reconstructed photo scene."""
    from ego_sim.io import read_json
    from ego_sim.workflow.bootstrap import export_photo_baseline

    reference = reference.resolve()
    run = reference.parent
    state = read_json(run / "pipeline.json")
    required = {"scene/predictions.npz", "scene/mesh/surface.npz", "scene/mesh/scene.glb"}
    if reference.name != "scene" or state["status"] != "complete" or not required <= state.get("artifacts", {}).keys():
        raise ValueError("Export requires a completed photo run")
    sources = {run / p: h for p, h in state["artifacts"].items()}
    sources.update({run / "source-snapshot" / p: h for p, h in state["code_sha256"].items()})
    sources.update({Path(row["source"]): row["sha256"] for row in state["inputs"]})
    sources.update({Path(p): h for p, h in state.get("calibration_sources_sha256", {}).items()})
    sources[run / "profile.json"] = state["profile_sha256"]
    prepared = read_json(reference / "inputs.json")
    if [{k: r[k] for k in ("source", "sha256", "size")} for r in prepared] != state["inputs"]:
        raise ValueError("Prepared photos differ from the completed run")
    for path, expected in sources.items():
        if sha256(path) != expected:
            raise ValueError("Photo run evidence changed: " + str(path))
    sources[run / "pipeline.json"] = sha256(run / "pipeline.json")
    sources.update({reference / p: sha256(reference / p) for p in ["inputs.json", "profile.json", "inference.json"]})
    export_photo_baseline(reference, output)
    params = read_json(output / "parameters.json")
    params["source_sha256"].update({str(p): h for p, h in sources.items()})
    write_json(output / "parameters.json", params)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "mesh":
        _main_mesh()
    elif len(sys.argv) > 1 and sys.argv[1] == "mask":
        _main_mask()
    elif len(sys.argv) > 1 and sys.argv[1] == "export":
        parser = argparse.ArgumentParser(description="Export a verified photo run as a candidate scene baseline")
        parser.add_argument("command", choices=["export"])
        parser.add_argument("reference", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args()
        export(args.reference, args.output)
    else:
        _main_default()
