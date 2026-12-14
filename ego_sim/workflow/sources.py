"""Collect and verify the inputs that must remain immutable across a run."""

from pathlib import Path

from ego_sim.io import (
    EPISODE_REFERENCES,
    read_json,
    sha256,
)
from ego_sim.workflow.requests import scene_photo_reference
from ego_sim.workflow.state import current_step, file_hashes


def source_inputs(cfg):
    """Collect and hash every input required by the selected pipeline."""
    scene_photo_reference(cfg.get("baseline_scene"), cfg.get("photo_reference"))
    video_hashes = [sha256(v["path"]) for v in cfg["videos"]]
    if len(video_hashes) != len(set(video_hashes)):
        raise ValueError("Duplicate video content cannot enter separate fitting or validation episodes")
    from ego_sim.workflow.intake import bind_scale

    paths = {Path(v["path"]) for v in cfg["videos"]} | bind_scale(cfg, Path.cwd())
    paths.update(
        Path(cfg["scan_registration"][key])
        for key in ["mesh", "point_cloud", "gaussians"]
        if cfg.get("scan_registration", {}).get(key)
    )
    if cfg.get("runtime_profile"):
        paths.add(Path(cfg["runtime_profile"]))
    if cfg.get("segmentation", {}).get("prompts"):
        paths.add(Path(cfg["segmentation"]["prompts"]))
    for asset in cfg.get("assembly", {}).get("assets", []):
        for item in [asset, *asset.get("parts", [])]:
            paths.update(Path(item[k]) for k in ["source", "texture_source"] if item.get(k))
        if asset.get("source"):
            receipt = Path(asset["source"]).with_suffix(".generation.json")
            if receipt.exists():
                paths.add(receipt)
                scale = read_json(receipt).get("scale_fit")
                if scale:
                    if sha256(scale["path"]) != scale["sha256"]:
                        raise ValueError("Generated mesh scale evidence changed")
                    paths.add(Path(scale["path"]))
                    for source, expected in read_json(scale["path"]).get("source_sha256", {}).items():
                        if sha256(source) != expected:
                            raise ValueError("Generated mesh scale source evidence changed")
                        paths.add(Path(source))
        if asset.get("kind") == "reconstruction":
            from ego_sim.geometry.object_reconstruction import source_files

            paths.update(source_files(cfg, asset))
    if cfg.get("assembly", {}).get("camera_run"):
        from ego_sim.geometry.fusion_registration import registered_inputs

        paths.update(
            folder / name
            for folder in registered_inputs(cfg, cfg["assembly"]["camera_run"]).values()
            for name in file_hashes(folder)
        )
    for observation in cfg.get("assembly", {}).get("observations", []):
        from ego_sim.validation.assembly import mask_paths

        paths.add(Path(observation["mask"]))
        paths.update(mask_paths(observation.get("ignore_mask")))
    if cfg.get("inventory"):
        paths.add(Path(cfg["inventory"]) / "inventory.json")
    if cfg.get("photo_reference"):
        for name in ["predictions.npz", "inputs.json", "inference.json"]:
            paths.add(Path(cfg["photo_reference"]) / name)
        for row in read_json(Path(cfg["photo_reference"]) / "inputs.json"):
            paths.add(Path(row["source"]))
        masks = Path(cfg["photo_reference"]) / "segmentation"
        if masks.exists():
            paths.update(p for p in masks.rglob("*") if p.is_file())
    baseline = Path(cfg["baseline_scene"])
    for observation in cfg.get("assembly", {}).get("observations", []):
        from ego_sim.validation.assembly import source_image

        paths.add(source_image(baseline / observation["episode"] / "mjlab", observation["frame"]))
    for identity, layout in cfg.get("assembly", {}).get("episodes", {}).items():
        from ego_sim.validation.assembly import source_image

        for item in [*layout.get("static", []), layout.get("object", {})]:
            for row in item.get("pose_landmarks", []):
                if "frame" in row:
                    paths.add(source_image(baseline / identity / "mjlab", row["frame"]))
        for item in layout.get("moving", []):
            hinge = item.get("hinge", {})
            for frame in [*hinge.get("evidence_frames", []), *[r["frame"] for r in hinge.get("landmarks", [])]]:
                paths.add(source_image(baseline / identity / "mjlab", frame))
    paths.add(baseline / "parameters.json")
    params = read_json(baseline / "parameters.json")
    for path, expected in params.get("source_sha256", {}).items():
        if sha256(path) != expected:
            raise ValueError("Imported scene source changed: " + path)
        paths.add(Path(path))
    for ep in params["episodes"]:
        folder = baseline / ep["id"] / "mjlab"
        paths.update((folder.parent / "capture/images").glob("*.jpg"))
        from ego_sim.motion.reference import ReferenceState

        reference = ReferenceState(folder)
        if cfg.get("pipeline") == "surface_contact" and ep["id"] in cfg["surface_contact"]["episodes"]:
            if not (folder / "full-hand.npz").is_file():
                raise ValueError("Contact fitting requires full-hand evidence: " + ep["id"])
            if cfg["surface_contact"].get("initialization", "task") == "task" and reference.task is None:
                raise ValueError("Contact fitting requires a task reference: " + ep["id"])
        paths.update([folder / "scene.json", folder / "episode.npz"])
        paths.update(reference.paths.values())
        paths.update(folder / name for name in EPISODE_REFERENCES if (folder / name).exists())
        scene = read_json(folder / "scene.json")
        for key in ["background_asset_npz", "gaussian_asset_npz"]:
            if scene.get(key):
                paths.add((folder / scene[key]).resolve())
        from ego_sim.io import scene_assets

        for obj in scene_assets(scene):
            if obj.get("asset_npz"):
                paths.add((folder / obj["asset_npz"]).resolve())
    mask = cfg.get("reference_masks") or params.get("background", {}).get("masks")
    if mask:
        paths.add(Path(mask))
    paths.update(Path(cfg[s]["checkpoint"]) for s in ["segmentation", "depth"] if cfg.get(s, {}).get("checkpoint"))
    if cfg.get("pipeline") == "three_point":
        motion = cfg["motion"]
        from ego_sim.perception.calibrated import capture_inputs

        for video in cfg["videos"]:
            if video.get("calibrated_capture"):
                paths.update(Path(p) for p in capture_inputs(cfg, video)[1])
        if motion.get("temporal_camera_refinement"):
            from ego_sim.geometry.camera_consistency import source_files as camera_sources

            paths.update(camera_sources(cfg))
        paths.update(Path(motion["weights"]) / n for n in ["egohsi3r.pth", "detector.pt", "mano/mano_mean_params.npz"])
        paths.add(Path(motion["mano"]))
        cached = motion.get("cached_inference")
        if cached:
            paths.add(Path(cached) / "inference.json")
            summary = read_json(Path(cached) / "inference.json")
            if summary["status"] != "complete":
                raise ValueError("Cached motion inference is still running or failed")
            for row in summary["episodes"]:
                paths.update(Path(cached) / row["id"] / name for name in row["artifacts_sha256"])
    if cfg.get("pipeline") == "container":
        evidence = Path(cfg["object_refinement"]["evidence_run"])
        original = read_json(evidence / "workflow.json")
        for op in ["views.prepare", "masks.segment", "depth.infer", "camera.register"]:
            row = current_step(original, op)
            paths.update(evidence / row["output"] / name for name in row["artifacts_sha256"])
    if cfg.get("pipeline") == "rigid_motion":
        from ego_sim.motion.observations import source_files

        paths.update(Path(p) for p in source_files(cfg))
        settings = cfg["rigid_motion"]
        cached = settings.get("cached_observations")
        if settings.get("pose_fitter") == "foundationpose":
            from ego_sim.motion.pose_initialization import foundationpose_binding, support_files

            paths.update(support_files(cfg))
            paths.add(Path(settings["depth"]["checkpoint"]))
            paths.update(Path(p) for p in foundationpose_binding(settings["foundationpose"])["files_sha256"])
        if settings.get("occlusion_refinement"):
            from ego_sim.motion.occlusion import source_files as occlusion_sources

            paths.update(occlusion_sources(cfg))
        if settings.get("observation_request"):
            paths.add(Path(settings["observation_request"]))
        if settings.get("reuse_detection_checkpoints"):
            paths.update(Path(settings["reuse_detection_checkpoints"]).glob("*.json"))
        if cached:
            root = Path(cached)
            report = read_json(root / "observations.json")
            if report["status"] != "complete":
                raise ValueError("Object observation cache is incomplete")
            paths.add(root / "observations.json")
            for part, expected in report.get("parts", {}).items():
                path = Path(part) / "observations.json"
                if sha256(path) != expected:
                    raise ValueError("An observation collection part changed")
                paths.add(path)
            paths.update(root / r["id"] / "masks.npz" for r in report["episodes"])
    if cfg.get("pipeline") == "full_hand":
        from ego_sim.motion.hands import source_files

        paths.update(Path(p) for p in source_files(cfg))
    if cfg.get("pipeline") == "interaction_audit":
        from ego_sim.validation.interaction import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "camera_audit":
        from ego_sim.validation.camera import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "support_audit":
        from ego_sim.validation.support import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "event_observations":
        from ego_sim.contact.events import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "surface_contact":
        from ego_sim.contact.fit import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "task_trajectory":
        from ego_sim.motion.task import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "dynamics_audit":
        paths.add(Path(cfg["dynamics_audit"]["events"]))
        if set(v["id"] for v in cfg["videos"]) != {r["id"] for r in params["episodes"]}:
            raise ValueError("Free dynamics audit requires the complete episode set")
    if cfg.get("pipeline") == "trajectory_audit":
        from ego_sim.validation.trajectory import source_files

        paths.update(source_files(cfg))
    if cfg.get("pipeline") == "appearance":
        from ego_sim.geometry.appearance import source_files

        paths.update(source_files(cfg))
    return {str(p.resolve()): sha256(p) for p in sorted(paths)}
