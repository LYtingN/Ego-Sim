"""Normalize paths and validate workflow requests before creating a run."""

from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import (
    read_json,
    validate_video_splits,
)
from ego_sim.workflow.catalog import DIAGNOSTIC_PIPELINES, PIPELINES


def scene_photo_reference(baseline, reference=None):
    """Resolve the photo baseline and check its provenance."""
    if not baseline:
        return reference
    baseline = Path(baseline)
    parameters = baseline / "parameters.json"
    if not parameters.is_file():
        return reference
    source = read_json(parameters).get("background", {}).get("photo_reference")
    if not source:
        return reference
    expected = (parameters.resolve().parent / source).resolve()
    if reference and Path(reference).resolve() != expected:
        aliases = [
            (Path(reference) / name, expected / name) for name in ["inputs.json", "predictions.npz", "inference.json"]
        ]
        if not all(a.is_file() and a.resolve() == b.resolve() for a, b in aliases):
            raise ValueError("Photo reference differs from the baseline scene coordinate source")
        return str(reference)
    return str(expected)


def normalize_request(path, cfg=None):
    """Resolve relative inputs and validate the selected pipeline's request."""
    cfg = read_json(path) if cfg is None else cfg
    if cfg.get("retired"):
        raise ValueError(
            "Historical request retired. Create a fresh request "
            "with available inputs; use the replacement demo for "
            "playback."
        )
    if cfg.get("schema") != "ego_sim.scene_workflow.v1":
        raise ValueError("Expected ego_sim.scene_workflow.v1")
    base = path.resolve().parent
    from ego_sim.workflow.intake import bind_scale

    bind_scale(cfg, base)
    if cfg.get("pipeline", "background") not in PIPELINES:
        raise ValueError("Unknown workflow pipeline")
    if not isinstance(cfg.get("scene_id"), str) or not cfg["scene_id"].strip():
        raise ValueError("Provide a scene_id")

    def resolve(value):
        return str((base / value).resolve())

    for key in ["inventory", "photo_reference", "baseline_scene", "reference_masks", "runtime_profile"]:
        if cfg.get(key):
            cfg[key] = resolve(cfg[key])
    photo_required = cfg.get("pipeline", "background") in {"background", "three_point", "camera_audit"}
    reference = scene_photo_reference(cfg.get("baseline_scene"), cfg.get("photo_reference"))
    if reference and (photo_required or cfg.get("photo_reference")):
        cfg["photo_reference"] = reference
    if cfg.get("dependency_snapshot"):
        for row in cfg["dependency_snapshot"]["roots"]:
            row["source"] = resolve(row["source"])
        previous = cfg["dependency_snapshot"].pop("manifest", None)
        if previous:
            from ego_sim.workflow.snapshot import binding_parent

            records = {r["id"]: r for r in read_json(resolve(previous))["roots"]}
            for row in cfg["dependency_snapshot"]["roots"]:
                root = records[row["id"]]["snapshot"]
                for binding in row["bindings"]:
                    parent, key = binding_parent(cfg, binding)
                    if resolve(parent[key]) != str(Path(root).resolve()):
                        raise ValueError("Frozen dependency binding changed")
                row["source"] = str(Path(root).resolve())
    for video in cfg["videos"]:
        video["path"] = resolve(video["path"])
        for key in ["hand_geometry", "hand_decoded", "hand_registration", "object_observations", "calibrated_capture"]:
            if video.get(key):
                video[key] = resolve(video[key])
    if any(v.get("calibrated_capture") for v in cfg["videos"]):
        motion = cfg.get("motion", {})
        if motion.get("temporal_camera_refinement") or motion.get("static_surface_registration", {}).get("enabled"):
            raise ValueError("Calibrated cameras cannot be combined with estimated camera corrections")
    validation = validate_video_splits(cfg["videos"])
    names = [v["id"] for v in cfg["videos"]]
    paths = [v["path"] for v in cfg["videos"]]
    if len(set(names)) != len(names) or len(set(paths)) != len(paths):
        raise ValueError("Video IDs and source paths must be unique")
    pipeline = cfg.get("pipeline", "background")
    mode = cfg.get("mode", "validated")
    if mode not in {"candidate", "validated"}:
        raise ValueError("Workflow mode must be candidate or validated")
    single_candidate = mode == "candidate" and pipeline in {
        "background",
        "appearance",
        "scan_registration",
        "task_trajectory",
        "surface_contact",
    }
    if not cfg["videos"]:
        raise ValueError("Provide at least one video")
    if single_candidate and not any(v["split"] == "fit" for v in cfg["videos"]):
        raise ValueError("Candidate fitting requires a fitting video")
    if (
        not single_candidate
        and pipeline not in {"assembly", "three_point", "rigid_motion", "full_hand", *DIAGNOSTIC_PIPELINES}
        and {v["split"] for v in cfg["videos"]} != {"fit", "validation"}
    ):
        raise ValueError("Provide separate fitting and validation videos")
    if (
        not single_candidate
        and pipeline not in {"assembly", "three_point", "rigid_motion", "full_hand", *DIAGNOSTIC_PIPELINES}
        and validation["fit_sequences"] < 2
    ):
        raise ValueError("Conservative background composition requires two distinct fitting videos")
    for section in ["segmentation", "depth"]:
        if cfg.get(section, {}).get("checkpoint"):
            cfg[section]["checkpoint"] = resolve(cfg[section]["checkpoint"])
        elif pipeline == "background":
            raise ValueError(f"Provide {section} checkpoint")
    if pipeline in {"background", "rigid_motion"} or cfg.get("segmentation"):
        if cfg.get("segmentation", {}).get("backend", "grounded_sam2") not in {"grounded_sam2", "sam3"}:
            raise ValueError("Unknown segmentation backend")
    if cfg.get("segmentation", {}).get("prompts"):
        cfg["segmentation"]["prompts"] = resolve(cfg["segmentation"]["prompts"])
    from ego_sim.workflow.runtime import resolve_runtimes

    resolve_runtimes(cfg, base)
    if pipeline == "appearance":
        settings = cfg["appearance"]
        settings["background_run"] = resolve(settings["background_run"])
        from ego_sim.geometry.appearance import reconstructs

        reconstructs(settings)
    if pipeline == "scan_registration":
        for key in ["mesh", "point_cloud", "gaussians"]:
            if cfg["scan_registration"].get(key):
                cfg["scan_registration"][key] = resolve(cfg["scan_registration"][key])
    for key in ["weights", "repo", "mano", "cached_inference"]:
        if cfg.get("motion", {}).get(key):
            cfg["motion"][key] = resolve(cfg["motion"][key])
    if cfg.get("motion", {}).get("temporal_camera_refinement"):
        settings = cfg["motion"]["temporal_camera_refinement"]
        for key in ["registration", "evidence"]:
            settings[key] = resolve(settings[key])
        if settings.get("mode") == "joint_pose":
            settings["photo_evidence"] = resolve(settings["photo_evidence"])
            if not 0 < settings["max_translation_m"] <= 0.5:
                raise ValueError("Bound camera translation corrections")
            if not 0 < settings["min_baseline_ratio"] <= 1:
                raise ValueError("Prevent translation-baseline collapse")
            if settings.get("shared_focal"):
                shared = settings["shared_focal"]
                shared["metadata_evidence"] = resolve(shared["metadata_evidence"])
                lo, hi = shared["relative_bounds"]
                if not 0 < lo < 1 < hi < 3 or shared["log_prior_sigma"] <= 0:
                    raise ValueError("Bound shared focal estimation around source initialization")
        elif settings.get("mode", "orientation") != "orientation":
            raise ValueError("Unknown camera refinement mode")
        selected = settings["episodes"]
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(names):
            raise ValueError("Select unique known camera-refinement episodes")
        if settings["heldout_every"] < 2 or settings["min_matches"] < 8:
            raise ValueError("Independent static track checks required")
        if not 0 < settings["max_rotation_rad"] <= 0.5 or not 0 < settings["max_seconds"] <= 600:
            raise ValueError("Declare bounded camera correction and time budget")
    for key in [
        "registration",
        "inference",
        "checkpoint",
        "cached_observations",
        "observation_request",
        "reuse_detection_checkpoints",
        "resume_from",
    ]:
        if cfg.get("rigid_motion", {}).get(key):
            cfg["rigid_motion"][key] = resolve(cfg["rigid_motion"][key])
    settings = cfg.get("rigid_motion", {})
    if settings.get("source_mode", "registration") not in {"registration", "frozen_baseline"}:
        raise ValueError("Unknown rigid source_mode")
    if settings.get("source_mode") == "frozen_baseline" and settings.get("occlusion_refinement"):
        raise ValueError("Cached-inference occlusion refinement requires registration source_mode")
    if cfg.get("rigid_motion", {}).get("pose_fitter") == "foundationpose":
        settings = cfg["rigid_motion"]
        if settings.get("shape_backend") != "mesh":
            raise ValueError("FoundationPose requires shape_backend=mesh")
        if not {"depth_python", "pose_python"} <= set(cfg["runtimes"]):
            raise ValueError("FoundationPose needs depth_python and pose_python runtimes")
        settings["depth"]["checkpoint"] = resolve(settings["depth"]["checkpoint"])
        settings["foundationpose"]["repo"] = resolve(settings["foundationpose"]["repo"])
        for rows in settings["depth"].get("support_masks", {}).values():
            for row in rows:
                row["mask"] = resolve(row["mask"])
    occlusion = cfg.get("rigid_motion", {}).get("occlusion_refinement", {})
    if occlusion.get("prompts"):
        occlusion["prompts"] = resolve(occlusion["prompts"])
    if cfg.get("rigid_motion", {}).get("observation_parts"):
        cfg["rigid_motion"]["observation_parts"] = [resolve(p) for p in cfg["rigid_motion"]["observation_parts"]]
    if cfg.get("hand_motion", {}).get("mano"):
        cfg["hand_motion"]["mano"] = resolve(cfg["hand_motion"]["mano"])
    for asset in cfg.get("assembly", {}).get("assets", []):
        for item in [asset, *asset.get("parts", [])]:
            for key in ["source", "texture_source"]:
                if item.get(key):
                    item[key] = resolve(item[key])
        if asset.get("reconstruction"):
            from ego_sim.geometry.object_reconstruction import resolve_inputs

            resolve_inputs(asset, resolve)
    for observation in cfg.get("assembly", {}).get("observations", []):
        for key in ["mask", "ignore_mask"]:
            if observation.get(key):
                value = observation[key]
                observation[key] = (
                    [resolve(p) for p in value] if key == "ignore_mask" and isinstance(value, list) else resolve(value)
                )
    if cfg.get("assembly", {}).get("blender"):
        cfg["assembly"]["blender"] = resolve(cfg["assembly"]["blender"])
    if cfg.get("assembly", {}).get("camera_run"):
        cfg["assembly"]["camera_run"] = resolve(cfg["assembly"]["camera_run"])
    if pipeline == "task_trajectory":
        settings = cfg["task_trajectory"]
        settings["events"] = resolve(settings["events"])
        planning = settings.get("planning") or {}
        for key, allowed, default in [
            ("anchor_source", {"contact", "untouched"}, "contact"),
            ("grasp_center_source", {"hand", "ray_chord"}, "hand"),
            ("support_projection", {"vertical", "camera_ray", "bearing_fit"}, "vertical"),
        ]:
            if planning.get(key, default) not in allowed:
                raise ValueError("Unknown task planning " + key)
        if "visual_guidance" in planning:
            guidance = planning["visual_guidance"]
            if (
                planning.get("anchor_source") != "untouched"
                or not isinstance(guidance, dict)
                or guidance.get("source_preprocessing") not in ("resize_pad", "resize")
                or not 0 < guidance.get("min_silhouette_iou", 0) <= 1
                or set(guidance.get("evaluation_source_frames", {})) != set(names)
            ):
                raise ValueError(
                    "Visual guidance requires untouched anchors, "
                    "preprocessing, silhouette gate and evaluation frame "
                    "IDs"
                )
            if guidance.get("support_fit", "untouched") not in ("untouched", "static_interval"):
                raise ValueError("Unknown support fitting interval")
            guidance["observations"] = resolve(guidance["observations"])
        selected = settings["episodes"]
        if len(selected) != len(set(selected)) or set(selected) != set(names):
            raise ValueError("Task trajectories require every video exactly once")
        if any(key in settings for key in ["humanoid_root", "calibration_run", "whole_body_ik", "controller"]):
            raise ValueError("Task-space trajectories cannot load robot embodiment or controllers")
    if pipeline == "dynamics_audit":
        cfg["dynamics_audit"]["events"] = resolve(cfg["dynamics_audit"]["events"])
    if pipeline == "trajectory_audit":
        settings = cfg["trajectory_audit"]
        settings["events"] = resolve(settings["events"])
        selected = settings["episodes"]
        if len(selected) != len(set(selected)) or set(selected) != set(names):
            raise ValueError("Trajectory audit requires every video exactly once")
        if not isinstance(settings["subdivisions"], int) or settings["subdivisions"] < 2:
            raise ValueError("Audit requires between-knot probes")
        if not 0 < settings["wrist_proxy_radius_m"] < 1:
            raise ValueError("Declare a finite positive wrist proxy radius")
    if pipeline == "interaction_audit":
        cfg["contact_audit"]["dexagent_root"] = resolve(
            cfg["contact_audit"].get("dexagent_root", str(ROOT / "third_party/DexAgent"))
        )
    if pipeline == "camera_audit":
        for key in ["registration", "inference", "object_observations"]:
            if cfg["camera_audit"].get(key):
                cfg["camera_audit"][key] = resolve(cfg["camera_audit"][key])
    if pipeline == "support_audit":
        cfg["support_audit"]["events"] = resolve(cfg["support_audit"]["events"])
    if pipeline == "surface_contact":
        settings = cfg["surface_contact"]
        if {
            "contact_frame_prior",
            "penetration_tail_samples",
        } & settings.keys() or "anchor_slide_axis_local" in settings.get("joint_fit", {}):
            raise ValueError(
                "Withdrawn experimental contact settings; inspect the frozen experiment or use task initialization"
            )
        if settings.get("initialization", "task") not in {"source", "task"}:
            raise ValueError("Select source or task initialization")
        if settings.get("hand_evidence", "raw_camera_predictions") not in {
            "cached_full_hand",
            "raw_camera_predictions",
        }:
            raise ValueError("Unknown hand evidence")
        if settings.get("hand_evidence") == "cached_full_hand" and settings.get("contact_prior") != "nearest_surface":
            raise ValueError("Cached full hands require an explicit geometric contact prior")
        if settings.get("preserve_grasp_center") or settings.get("initialization") == "source":
            ids = settings["grasp_center_joints"]
            if len(ids) < 2 or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < 21 for i in ids):
                raise ValueError("Declare distinct grasp-centre joint indices")
            if settings.get("preserve_grasp_center") and not 0 < settings["gates"]["grasp_center_error_m"] <= 0.001:
                raise ValueError("Grasp-centre preservation requires a submillimetre gate")
        for key in ["events", "mano", "contactopt_provenance", "contactopt_license", "dexagent_root"]:
            settings[key] = resolve(settings[key])
        if settings.get("review_existing_run"):
            settings["review_existing_run"] = resolve(settings["review_existing_run"])
        selected = settings["episodes"]
        if len(selected) != len(set(selected)) or not set(selected) <= set(names):
            raise ValueError("Declare unique known surface-contact episodes")
        if not single_candidate and {v["split"] for v in cfg["videos"] if v["id"] in selected} != {"fit", "validation"}:
            raise ValueError("Keep independent fitting and validation videos")
        if settings["sample_hz"] < 2 * settings["control_hz"]:
            raise ValueError("Surface constraints require between-control samples")
        if settings["heldout_every"] < 2 or not 0 <= settings["heldout_offset"] < settings["heldout_every"]:
            raise ValueError("Invalid held-out image partition")
        if settings["iterations"] < 1:
            raise ValueError("Positive fixed optimization budget required")
        workers = settings.get("fit_workers", 1)
        if (
            not isinstance(workers, int)
            or not 1 <= workers <= 4
            or (settings.get("device", "cpu") != "cpu" and workers != 1)
        ):
            raise ValueError("Surface fitting allows 1-4 CPU workers or one GPU worker")
    if cfg.get("object_refinement", {}).get("evidence_run"):
        cfg["object_refinement"]["evidence_run"] = resolve(cfg["object_refinement"]["evidence_run"])
    if not cfg.get("baseline_scene") or (photo_required and not cfg.get("photo_reference")):
        raise ValueError(
            "This fusion recipe requires an initial photo "
            "reference and an exported baseline; run the photo "
            "workflow first"
        )
    labels = set(cfg.get("segmentation", {}).get("labels", []))
    for name in ["registration_exclude", "fusion_exclude", "fusion_keep", "hard_exclude"]:
        if not set(cfg.get("segmentation", {}).get(name, [])) <= labels:
            raise ValueError(f"{name} contains a label absent from detection labels")
    if not 1 <= int(cfg.get("limits", {}).get("max_candidate_attempts", 3)) <= 20:
        raise ValueError("max_candidate_attempts must be between 1 and 20")
    return cfg
