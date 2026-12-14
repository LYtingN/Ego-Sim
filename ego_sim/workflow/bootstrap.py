"""Create scene requests from a photo baseline and ego videos."""

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim import ROOT
from ego_sim.io import (
    EPISODE_REFERENCES,
    clone_episode,
    isolated_output,
    read_json,
    sha256,
    validate_video_splits,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.perception.photos import BACKENDS, input_manifest
from ego_sim.workflow.runtime import probe, resolve_runtimes


def inspection_view(points, camera):
    """Choose a camera for inspecting the initial scene."""
    center = np.median(points, axis=0)
    offset = camera[:3, 3] - center
    distance = float(np.linalg.norm(offset))
    if distance < 1e-6:
        offset = -camera[:3, 2]
        distance = max(float(np.linalg.norm(np.ptp(points, axis=0))), 0.5)
    return dict(
        lookat=center.tolist(),
        distance=distance * 1.25,
        azimuth=float(np.degrees(np.arctan2(-offset[1], -offset[0]))),
        elevation=float(-np.degrees(np.arctan2(offset[2], np.linalg.norm(offset[:2])))),
    )


def export_photo_baseline(reference, output):
    """Adapt the photo interchange to the rigid viewer without fabricating a prop."""
    from ego_sim.perception.calibrated import world_transform
    from ego_sim.perception.photos import validate_predictions

    with np.load(reference / "predictions.npz", allow_pickle=False) as source:
        pred = dict(source)
    inputs = read_json(reference / "inputs.json")
    validate_predictions(pred, len(inputs))
    for row in inputs:
        if sha256(row["source"]) != row["sha256"]:
            raise ValueError("Reference photo changed")
    with np.load(reference / "mesh/surface.npz", allow_pickle=False) as source:
        surface = dict(source)
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "assets"
    assets.mkdir()
    W = world_transform(pred)
    calibrated = (reference / "calibration.json").exists()
    calibration = read_json(reference / "calibration.json") if calibrated else None
    surface["bg_xyz"] = surface["bg_xyz"] @ W[:3, :3].T
    np.savez_compressed(assets / "background.npz", **surface)
    folder = output / "photo-inspection/mjlab"
    folder.mkdir(parents=True)
    capture = folder.parent / "capture/images"
    capture.mkdir(parents=True)
    rgb = np.clip(pred["img_no_norm"] * 255, 0, 255).astype("uint8")
    n, h, w = rgb.shape[:3]
    for i, image in enumerate(rgb):
        Image.fromarray(image).save(capture / f"{i:06d}.jpg", quality=95)
    cameras = W @ pred["camera_poses"]
    parked = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    parked[:, :3, 3] = [0, 0, 10]
    np.savez_compressed(
        folder / "episode.npz",
        t=np.arange(n, dtype=float),
        camera=cameras,
        head=cameras,
        object=parked,
        hands=np.full((n, 2, 21, 3), np.nan),
        intrinsics=pred["intrinsics"][0],
        intrinsics_per_frame=pred["intrinsics"],
        image_size=[w, h],
        top_rgb=np.zeros((256, 256, 3), "uint8"),
        static_box_textures=np.empty((0, 256, 256, 3), "uint8"),
    )
    scene = dict(
        object=dict(shape="none", size_m=[0, 0, 0], mass_kg=1.0, friction=0.0),
        background_asset_npz="../../assets/background.npz",
        physical_scene={"static_objects": []},
        support={"size_m": [0, 0]},
        hand_tracking=False,
        calibrated_render_camera=True,
        render_background_mesh=True,
        appearance="baked_rgb",
        viewer=inspection_view(surface["bg_xyz"], cameras[0]),
        replay={"notice": "照片视角检查；照片序号不是时间。没有交互物体、手部轨迹或碰撞模型。"},
        provenance=dict(
            geometry=calibration["depth_kind"] if calibrated else "observed photo surface",
            scale_measured=calibrated,
            trajectories=False,
            object="geometry-free viewer compatibility body; not a reconstructed asset",
        ),
    )
    write_json(folder / "scene.json", scene)
    write_json(
        output / "parameters.json",
        dict(
            schema="ego_sim.photo_baseline.v1",
            world_from_photo=W.tolist(),
            episodes=[{"id": "photo-inspection"}],
            background={"photo_reference": str(reference.resolve())},
            source_sha256={
                str((reference / p).resolve()): sha256(reference / p)
                for p in ["predictions.npz", "inputs.json", "mesh/surface.npz"]
            },
            training_ready=False,
            metric_scale=calibrated,
            interactive_objects=[],
            input_kind="calibrated RGB-D view selection"
            if calibrated
            else "unordered photo cameras, not measured trajectories",
        ),
    )
    return output


def import_bundle(request, output):
    """Create a baseline from a verified playback bundle."""
    from ego_sim.viewer.bundle import local, status

    cfg = read_json(request)
    base = request.resolve().parent
    source, output = isolated_output(base / cfg["bundle"], output)
    status(source)
    gallery = read_json(source / "gallery.json")
    known = {r["id"]: r for r in gallery["episodes"]}
    videos = cfg["videos"]
    ids = [v["id"] for v in videos]
    mode = cfg.get("reference", "bundle")
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(known):
        raise ValueError("Select unique known bundle episodes")
    if mode not in {"bundle", "source"}:
        raise ValueError("Select bundle or source references")
    manifest = read_json(source / "bundle.json")
    hashes = {str(local(source, p)): h for p, h in manifest["files_sha256"].items()}
    hashes[str(source / "bundle.json")] = sha256(source / "bundle.json")
    for video in videos:
        video["path"] = str((base / video["path"]).resolve())
        if sha256(video["path"]) != video["sha256"]:
            raise ValueError("Source video hash differs: " + video["id"])
        split = known[video["id"]].get("review", {}).get("split")
        if split and video["split"] != split:
            raise ValueError("Preserve the bundle fitting/validation split")
        hashes[video["path"]] = video["sha256"]
    if cfg.get("photos"):
        hashes.update({r["source"]: r["sha256"] for r in input_manifest(base / cfg["photos"])})
    sampling = cfg.get("capture_sampling")
    if sampling is not None:
        from ego_sim.workflow.capture_sampling import validate as validate_sampling

        if mode != "source" or set(sampling) != set(ids):
            raise ValueError("Capture sampling requires source references and an explicit selection for every episode")
        for identity in ids:
            _, _, _, images = validate_sampling(local(source, known[identity]["scene"]), sampling[identity], base)
            hashes.update({str(p): sha256(p) for p in images.values()})
    output.mkdir(parents=True, exist_ok=False)
    derived = {"task-trajectory.npz", "task-planning.json", "hand-object-trajectory.npz", "contact-correction.npz"}
    for video in videos:
        identity = video["id"]
        src = local(source, known[identity]["scene"])
        dest = output / identity / "mjlab"
        inherited = (name for name in EPISODE_REFERENCES if mode == "bundle" or name not in derived)
        model = clone_episode(src, dest, references=inherited, capture=sampling is None)
        if mode == "source":
            for key in ["surface_contact", "task_trajectory"]:
                model.pop(key, None)
        if cfg.get("source_preprocessing"):
            model.setdefault("replay", {})["source_preprocessing"] = cfg["source_preprocessing"]
        model.setdefault("provenance", {})["import"] = dict(
            bundle=str(source),
            reference=mode,
            scope="Verified cached reconstruction; original model accuracy and metric scale are not certified",
        )
        if sampling is not None:
            from ego_sim.workflow.capture_sampling import apply as sample_capture

            sample_capture(src, dest, sampling[identity], base)
            model["provenance"]["import"]["capture_sampling"] = "capture-sampling.json"
        write_json(dest / "scene.json", model)
    report = dict(
        source_bundle=str(source),
        reference=mode,
        episodes=videos,
        source_sha256=hashes,
        request_sha256=sha256(request),
        reconstruction_accepted=False,
        capture_resampled=sampling is not None,
    )
    write_json(output / "parameters.json", report)
    return dict(scene=str(output), episodes=ids, reference=mode, verified_source_files=len(hashes))


def checked_config(request):
    """Read a bootstrap configuration and enforce capture evidence requirements."""
    cfg = read_json(request)
    from ego_sim.workflow.intake import bind_scale

    bind_scale(cfg, request.resolve().parent)
    if cfg.get("fusion"):
        bind_scale(dict(cfg["fusion"], videos=cfg.get("videos", [])), request.resolve().parent)
    if cfg.get("schema") != "ego_sim.scene_bootstrap.v1":
        raise ValueError("Expected ego_sim.scene_bootstrap.v1")
    return cfg


def check(request):
    """Check prerequisites before creating a scene."""
    cfg = checked_config(request)
    if cfg.get("bundle"):
        from ego_sim.viewer.bundle import local, status

        base = request.resolve().parent
        source = base / cfg["bundle"]
        ready = status(source)["complete"]
        if cfg.get("capture_sampling") is not None:
            from ego_sim.workflow.capture_sampling import validate as validate_sampling

            known = {row["id"]: row for row in read_json(source / "gallery.json")["episodes"]}
            ids = [v["id"] for v in cfg["videos"]]
            if cfg.get("reference", "bundle") != "source" or set(cfg["capture_sampling"]) != set(ids):
                raise ValueError(
                    "Capture sampling requires source references and an explicit selection for every episode"
                )
            for identity in ids:
                validate_sampling(local(source, known[identity]["scene"]), cfg["capture_sampling"][identity], base)
        return dict(ready=ready, mode="bundle")
    base = request.resolve().parent
    errors, inputs = [], []
    mode = cfg.get("mode", cfg.get("fusion", {}).get("mode", "validated"))
    if mode not in {"candidate", "validated"}:
        errors.append("Bootstrap mode must be candidate or validated")
    if cfg.get("fusion", {}).get("mode", mode) != mode:
        errors.append("Bootstrap and fusion modes must agree")
    validation = None
    try:
        inputs = input_manifest(base / cfg["photos"])
    except (OSError, KeyError, ValueError) as exc:
        errors.append(f"photos: {exc}")
    videos = [dict(v, path=str((base / v["path"]).resolve())) for v in cfg.get("videos", [])]
    try:
        validation = validate_video_splits(videos)
        if mode == "candidate" and not validation["fit_sequences"]:
            errors.append("Candidate construction requires a fitting video")
        elif mode != "candidate" and (validation["fit_sequences"] < 2 or not validation["independent_validation"]):
            errors.append("Background reconstruction requires two fitting videos and an independent validation video")
        ids = [v["id"] for v in videos]
        hashes = [sha256(v["path"]) for v in videos]
        if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
            errors.append("Video IDs and source contents must be unique")
    except (OSError, KeyError, ValueError) as exc:
        errors.append(f"videos: {exc}")
    photo = cfg.get("photo", {})
    backend = photo.get("backend", "pi4")
    if backend not in BACKENDS:
        errors.append("Unknown photo backend: " + str(backend))
    infer_photo = backend != "calibrated" and not photo.get("reuse_reference")
    if backend == "calibrated":
        if photo.get("reuse_reference"):
            errors.append("Calibrated photos are imported directly, without reuse_reference")
        try:
            from ego_sim.perception.calibrated import inputs as calibrated_inputs

            calibrated_inputs(base / cfg["photos"])
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"calibration: {exc}")
    for name, value in [
        ("photo profile", photo.get("profile")),
        *(
            [
                ("photo checkpoint", photo.get("checkpoint", str(ROOT / "models/pi4/model.safetensors"))),
                ("photo repo", photo.get("repo", str(ROOT / "third_party/Pi4"))),
            ]
            if infer_photo
            else []
        ),
        *([("cached photo inference", photo["reuse_reference"])] if photo.get("reuse_reference") else []),
        *[
            (section + " checkpoint", cfg.get("fusion", {}).get(section, {}).get("checkpoint"))
            for section in ["segmentation", "depth"]
        ],
    ]:
        if not value or not (base / value).exists():
            errors.append(f"Missing {name}: {value}")
    runtime = None
    try:
        runtimes = resolve_runtimes(cfg, base)
        required = ["vision_python", "sim_python", "depth_python"] + (["photo_python"] if infer_photo else [])
        for key in required:
            if key not in runtimes:
                errors.append("Missing runtime role: " + key)
        selected = {k: v for k, v in runtimes.items() if k in required}
        runtime = probe(
            selected, segmentation_backend=cfg.get("fusion", {}).get("segmentation", {}).get("backend", "grounded_sam2")
        )
        errors.extend(f"{row['python']}: {message}" for row in runtime["runtimes"] for message in row["errors"])
    except (OSError, KeyError, ValueError) as exc:
        errors.append(f"runtimes: {exc}")
    return dict(
        ready=not errors,
        errors=errors,
        photos=len(inputs),
        videos=len(videos),
        mode=mode,
        validation=validation,
        runtime_check=runtime,
        scope="Input and runtime preflight; no reconstruction or acceptance",
    )


def bootstrap(request, output):
    """Build the initial scene and downstream workflow request."""
    cfg = checked_config(request)
    if cfg.get("bundle"):
        return import_bundle(request, output)
    preflight = check(request)
    if not preflight["ready"]:
        raise ValueError("Bootstrap preflight failed:\n" + "\n".join(preflight["errors"]))
    base = request.resolve().parent

    def resolve(value):
        return (base / value).resolve()

    photos = resolve(cfg["photos"])
    inputs = input_manifest(photos)
    videos = cfg["videos"]
    paths = [str(resolve(v["path"])) for v in videos]
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    runtimes = resolve_runtimes(cfg, base)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(
        schema="ego_sim.bootstrap_run.v1",
        request=str(request.resolve()),
        request_sha256=sha256(request),
        source_sha256={**{r["source"]: r["sha256"] for r in inputs}, **{p: sha256(p) for p in paths}},
        status="running",
        steps=[],
        started_at=datetime.now(UTC).isoformat(),
    )
    if cfg.get("runtime_profile"):
        state["source_sha256"][cfg["runtime_profile"]] = sha256(cfg["runtime_profile"])
    state["preflight"] = preflight
    write_json(output / "bootstrap.json", state)
    env = dict(
        os.environ,
        HF_HOME=str(ROOT / "models/hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
    )

    def step(name, cmd):
        row = {"name": name, "command": cmd, "status": "running", "log": f"{name}.log"}
        state["steps"].append(row)
        write_json(output / "bootstrap.json", state)
        with (output / row["log"]).open("w") as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row.update(exit_code=result.returncode, status="complete" if result.returncode == 0 else "failed")
        write_json(output / "bootstrap.json", state)
        if result.returncode:
            raise RuntimeError(f"{name} failed; inspect {output / row['log']}")

    try:
        photo = cfg["photo"]
        mask_request = output / "photo-segmentation.json"
        segmentation = {k: v for k, v in cfg["fusion"]["segmentation"].items() if k != "prompts"}
        segmentation.update(photo.get("segmentation", {}))
        for key in ["checkpoint", "prompts"]:
            if segmentation.get(key):
                segmentation[key] = str(resolve(segmentation[key]))
        write_json(mask_request, dict(threads=cfg["fusion"].get("threads", 4), segmentation=segmentation))
        inference_python = (
            runtimes["photo_python"]
            if photo.get("backend", "pi4") != "calibrated" and not photo.get("reuse_reference")
            else runtimes["vision_python"]
        )
        cmd = [
            runtimes["vision_python"],
            "-m",
            "ego_sim.perception.photos",
            str(photos),
            str(output / "photo"),
            "--backend",
            photo.get("backend", "pi4"),
            "--no-render",
            "--software-render",
            "--segmentation",
            str(mask_request),
            "--profile",
            str(resolve(photo["profile"])),
            "--inference-python",
            inference_python,
            "--mesh-python",
            runtimes["vision_python"],
            "--sim-python",
            runtimes["sim_python"],
        ]
        for setting, flag in [("checkpoint", "--model"), ("repo", "--repo"), ("reuse_reference", "--reuse-inference")]:
            if photo.get(setting):
                cmd += [flag, str(resolve(photo[setting]))]
        step("photo-baseline", cmd)
        reference = output / "photo/scene"
        export_photo_baseline(reference, output / "baseline")
        # Sample explicit sources, even when clips live in different folders.
        from ego_sim.perception.video import sample

        inventory = output / "inventory"
        inventory.mkdir()
        listing = dict(schema="ego_sim.video_inventory.v1", status="complete", videos=[])
        for i, path in enumerate(paths):
            folder = inventory / f"{i:03d}"
            sample(Path(path), folder, count=cfg.get("inventory_samples", 16), max_size=768)
            listing["videos"].append(dict(source=path, sha256=sha256(path), sampling=f"{i:03d}/sampling.json"))
        write_json(inventory / "inventory.json", listing)
        fusion = dict(
            cfg["fusion"],
            schema="ego_sim.scene_workflow.v1",
            scene_id=cfg["scene_id"],
            mode=preflight["mode"],
            inventory=str(inventory),
            photo_reference=str(reference),
            baseline_scene=str(output / "baseline"),
            videos=[dict(v, path=p) for v, p in zip(videos, paths, strict=False)],
            runtimes={k: runtimes[k] for k in ["vision_python", "depth_python", "sim_python"]},
        )
        if cfg.get("runtime_profile"):
            fusion["runtime_profile"] = cfg["runtime_profile"]
        for section in ["segmentation", "depth"]:
            fusion[section] = dict(fusion[section], checkpoint=str(resolve(fusion[section]["checkpoint"])))
        if fusion["segmentation"].get("prompts"):
            fusion["segmentation"]["prompts"] = str(resolve(fusion["segmentation"]["prompts"]))
        write_json(output / "fusion-request.json", fusion)
        if any(sha256(p) != h for p, h in state["source_sha256"].items()) or sha256(request) != state["request_sha256"]:
            raise ValueError("Bootstrap sources or request changed while running")
        step(
            "workflow-init",
            [
                runtimes["vision_python"],
                "-m",
                "ego_sim.scene_workflow",
                "init",
                "--request",
                str(output / "fusion-request.json"),
                "--run",
                str(output / "workflow"),
            ],
        )
        state.update(
            status="complete",
            next_command=[
                runtimes["vision_python"],
                "-m",
                "ego_sim.scene_workflow",
                "run",
                "--run",
                str(output / "workflow"),
            ],
            scope=(
                "static visual baseline and fusion request; "
                "interactive assets still require a separate model and "
                "validation"
            ),
        )
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "bootstrap.json", state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--check", action="store_true", help="Check source splits and runtime imports before creating a run"
    )
    args = parser.parse_args()
    if not args.check and args.output is None:
        parser.error("output is required unless --check is used")
    report = check(args.request) if args.check else bootstrap(args.request, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.check and not report["ready"]:
        raise SystemExit(1)
