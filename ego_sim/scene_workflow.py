"""Versioned scene operations with frozen evidence, dependencies and scoped review."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ego_sim.io import (
    EPISODE_REFERENCES,
    clone_episode,
    read_json,
    sha256,
    validate_video_splits,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOG = {
    "views.prepare": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["inventory", "videos", "max_views_per_video"],
        "purpose": "Select timestamped fitting and validation observations.",
    },
    "masks.segment": {
        "depends": ["views.prepare"],
        "runtime": "vision_python",
        "settings": ["segmentation", "threads"],
        "purpose": "Detect instances, segment them and resolve semantic mask overlaps.",
    },
    "depth.infer": {
        "depends": ["views.prepare"],
        "runtime": "depth_python",
        "settings": ["depth", "threads"],
        "purpose": "Predict camera-frame depth and intrinsics with explicit model provenance.",
    },
    "camera.register": {
        "depends": ["views.prepare", "masks.segment", "depth.infer"],
        "runtime": "vision_python",
        "settings": ["photo_reference", "reference_masks", "baseline_scene", "registration"],
        "purpose": "Localize each view with held-out reprojection and depth-scale checks.",
    },
    "surface.fuse": {
        "depends": ["views.prepare", "masks.segment", "depth.infer", "camera.register"],
        "runtime": "vision_python",
        "settings": ["fusion", "fusion_image_size"],
        "purpose": "Fuse fitting views only; keep validation videos out of geometry and textures.",
    },
    "background.compose": {
        "depends": ["surface.fuse"],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "composition"],
        "purpose": "Propose observed additions while retaining the current scene.",
    },
    "scene.review": {
        "depends": ["views.prepare", "masks.segment", "camera.register", "background.compose"],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "acceptance"],
        "purpose": "Render native before/after views, check coverage and appearance regressions.",
    },
}
MOTION_CATALOG = {
    "motion.infer": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["motion", "videos"],
        "purpose": "Infer cameras and decode genuine wrist joints at original video timestamps.",
    },
    "motion.register": {
        "depends": ["motion.infer"],
        "runtime": "vision_python",
        "settings": ["motion", "registration", "baseline_scene"],
        "purpose": "Align cameras and wrists to the shared scene, retaining weak-registration flags.",
    },
    "motion.filter": {
        "depends": ["motion.register"],
        "runtime": "vision_python",
        "settings": ["motion"],
        "purpose": "Bounded hand-gap interpolation and segment-wise smoothing with raw evidence.",
    },
    "motion.export": {
        "depends": ["motion.register", "motion.filter"],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "motion"],
        "purpose": "Export per-video three-point trajectories and native mjlab episodes.",
    },
    "motion.review": {
        "depends": ["motion.register", "motion.filter", "motion.export"],
        "runtime": "sim_python",
        "settings": ["motion"],
        "purpose": "Render native motion previews and check coverage, gaps and source bounds.",
    },
}
CONTAINER_CATALOG = {
    "object.fit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["object_refinement", "baseline_scene"],
        "purpose": "Fit an independent tapered container using fitting masks and fixed scene cameras.",
    },
    "object.review": {
        "depends": ["object.fit"],
        "runtime": "sim_python",
        "settings": ["object_refinement"],
        "purpose": "Check held-out native object silhouettes, RGB and outside-object regressions.",
    },
}
RIGID_CATALOG = {
    "rigid.observe": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["rigid_motion", "videos", "segmentation"],
        "purpose": "Track one hand-supported object instance per video, retaining masks and timestamps.",
    },
    "rigid.fit": {
        "depends": ["rigid.observe"],
        "runtime": "vision_python",
        "settings": ["rigid_motion", "baseline_scene"],
        "purpose": "Fit known-shape motion with fixed cameras, held-out frames and bounded interpolation.",
    },
    "rigid.export": {
        "depends": ["rigid.fit"],
        "runtime": "vision_python",
        "settings": ["baseline_scene"],
        "purpose": "Replace initialization poses while preserving accepted hands, cameras and scene assets.",
    },
    "rigid.review": {
        "depends": ["rigid.observe", "rigid.fit", "rigid.export"],
        "runtime": "sim_python",
        "settings": ["rigid_motion"],
        "purpose": "Render native object motion against source images and verify preserved trajectories.",
    },
}
RIGID_POSE_CATALOG = {
    "rigid.observe": RIGID_CATALOG["rigid.observe"],
    "rigid.depth": {
        "depends": ["rigid.observe"],
        "runtime": "depth_python",
        "settings": ["rigid_motion", "baseline_scene", "videos"],
        "purpose": "Align original-pixel MoGe depth to an explicitly observed world support plane.",
    },
    "rigid.track": {
        "depends": ["rigid.depth"],
        "runtime": "pose_python",
        "settings": ["rigid_motion", "baseline_scene", "videos"],
        "purpose": "Register a mesh independently in each fitting sample; save camera-frame pose initializations.",
    },
    "rigid.fit": dict(RIGID_CATALOG["rigid.fit"], depends=["rigid.observe", "rigid.track"]),
    "rigid.export": RIGID_CATALOG["rigid.export"],
    "rigid.review": RIGID_CATALOG["rigid.review"],
}
HAND_CATALOG = {
    "hand.reconstruct": {
        "depends": [],
        "runtime": "hand_python",
        "settings": ["hand_motion", "videos", "baseline_scene"],
        "purpose": "Decode cached video MANO articulation and orientation; preserve wrists and bounded gaps.",
    },
    "hand.export": {
        "depends": ["hand.reconstruct"],
        "runtime": "vision_python",
        "settings": ["baseline_scene"],
        "purpose": (
            "Export named full-hand joints, local rotations and "
            "world quaternions without replacing scene or object "
            "motion."
        ),
    },
    "hand.review": {
        "depends": ["hand.reconstruct", "hand.export"],
        "runtime": "sim_python",
        "settings": ["hand_motion"],
        "purpose": (
            "Inspect native hand rendering and video projection; verify rotations, wrist and scene preservation."
        ),
    },
}
INTERACTION_CATALOG = {
    "interaction.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "videos", "contact_audit"],
        "purpose": (
            "Measure source-reviewed hand/object contact on compiled geometry; no trajectory edits or grasp acceptance."
        ),
    },
}
EVENT_CATALOG = {
    "events.prepare": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["videos", "events"],
        "purpose": "Prepare source-timestamped contact sheets for event and acting-hand review.",
    },
}
SURFACE_CONTACT_CATALOG = {
    "surface_contact.prepare": {
        "depends": [],
        "runtime": "hand_python",
        "settings": ["surface_contact", "baseline_scene", "videos"],
        "purpose": "Freeze video-camera evidence and native mesh geometry for full-hand reference refinement.",
    },
    "surface_contact.fit": {
        "depends": ["surface_contact.prepare"],
        "runtime": "hand_python",
        "settings": ["surface_contact", "baseline_scene"],
        "purpose": (
            "Optimize complete hand meshes and bounded object motion on a dense temporal grid; retain raw observations."
        ),
    },
    "surface_contact.review": {
        "depends": ["surface_contact.prepare", "surface_contact.fit"],
        "runtime": "hand_python",
        "settings": ["surface_contact"],
        "purpose": (
            "Independently inspect dense mesh contact, penetration,"
            " slip and held-out image evidence with native renders."
        ),
    },
}
CAMERA_AUDIT_CATALOG = {
    "camera.audit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "videos", "registration", "camera_audit"],
        "purpose": "Recheck exported cameras on static photo matches; no fitting or scene acceptance.",
    },
}
SUPPORT_AUDIT_CATALOG = {
    "support.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "videos", "support_audit"],
        "purpose": (
            "Audit exact initial reference poses under free gravity and declared static supports; no pose edits."
        ),
    },
}
DIAGNOSTIC_PIPELINES = {
    "dynamics_audit",
    "interaction_audit",
    "event_observations",
    "camera_audit",
    "support_audit",
    "trajectory_audit",
}
TRAJECTORY_CATALOG = {
    "trajectory.fit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["task_trajectory", "baseline_scene"],
        "purpose": (
            "Build smooth task-space grasp trajectories, preserving source hands/can and missing support; no robot."
        ),
    },
    "trajectory.review": {
        "depends": ["trajectory.fit"],
        "runtime": "sim_python",
        "settings": ["task_trajectory"],
        "purpose": "Check native scene/point/object geometry and timing without robot IK or dynamics.",
    },
}
TRAJECTORY_AUDIT_CATALOG = {
    "trajectory.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["trajectory_audit", "baseline_scene"],
        "purpose": (
            "Audit derived wrist motion against native scene "
            "geometry and speed limits without modifying or "
            "accepting a scene."
        ),
    },
}
ASSEMBLY_CATALOG = {
    "assets.build": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["assembly", "baseline_scene", "videos"],
        "purpose": (
            "Build local assets from parts, meshes or multiview "
            "silhouettes and texture, with separate convex "
            "colliders."
        ),
    },
    "scene.assemble": {
        "depends": ["assets.build"],
        "runtime": "vision_python",
        "settings": ["assembly", "baseline_scene", "videos"],
        "purpose": (
            "Assemble explicit task assets; retain observed "
            "geometry and trajectories separately from completion "
            "priors."
        ),
    },
    "assembly.review": {
        "depends": ["scene.assemble"],
        "runtime": "sim_python",
        "settings": ["assembly"],
        "purpose": "Render source-camera comparisons and evaluate declared instance masks; no grasp claim.",
    },
}
APPEARANCE_CATALOG = {
    "appearance.fit": {
        "depends": [],
        "runtime": "appearance_python",
        "settings": ["appearance", "baseline_scene", "photo_reference", "videos"],
        "purpose": "Fit background Gaussians with fixed surfaces or depth-constrained geometry and adaptive density.",
    },
    "appearance.review": {
        "depends": ["appearance.fit"],
        "runtime": "appearance_python",
        "settings": ["appearance", "videos"],
        "purpose": "Render source-camera Gaussian comparisons with separate fitting and validation evidence.",
    },
}
SCAN_CATALOG = {
    "scan.register": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["scan_registration", "baseline_scene"],
        "purpose": (
            "Fit a rigid scan-to-recording transform from observed points; keep references and collisions unchanged."
        ),
    },
    "scan.review": {
        "depends": ["scan.register"],
        "runtime": "sim_python",
        "settings": ["scan_registration", "videos"],
        "purpose": "Inspect registered scan appearance in native source cameras and report spatial holdout checks.",
    },
}
PIPELINES = {
    "dynamics_audit": {
        "dynamics.controls": dict(
            depends=[],
            runtime="sim_python",
            settings=["baseline_scene", "dynamics_audit"],
            purpose="Verify drop, push and symmetric two-pad lift before interpreting free motion.",
        ),
        "dynamics.audit": dict(
            depends=["dynamics.controls"],
            runtime="sim_python",
            settings=["baseline_scene", "dynamics_audit"],
            purpose="Prescribe fingertip motion and step the free object from its initial pose only.",
        ),
    },
    "scan_registration": SCAN_CATALOG,
    "appearance": APPEARANCE_CATALOG,
    "assembly": ASSEMBLY_CATALOG,
    "background": CATALOG,
    "three_point": MOTION_CATALOG,
    "container": CONTAINER_CATALOG,
    "rigid_motion": RIGID_CATALOG,
    "full_hand": HAND_CATALOG,
    "interaction_audit": INTERACTION_CATALOG,
    "event_observations": EVENT_CATALOG,
    "camera_audit": CAMERA_AUDIT_CATALOG,
    "support_audit": SUPPORT_AUDIT_CATALOG,
    "task_trajectory": TRAJECTORY_CATALOG,
    "trajectory_audit": TRAJECTORY_AUDIT_CATALOG,
    "surface_contact": SURFACE_CONTACT_CATALOG,
}
COMPONENT_DECISIONS = {
    "scan_registration": ("accept_scan_registration", "scan_registration"),
    "appearance": ("accept_background_appearance", "background_appearance"),
    "assembly": ("accept_task_scene_assembly", "task_scene_assembly"),
    "background": ("accept_background_patch", "background_fusion"),
    "three_point": ("accept_three_point_estimates", "three_point_trajectories"),
    "container": ("accept_container_visible_shape", "container_visible_shape"),
    "rigid_motion": ("accept_rigid_motion_estimates", "rigid_motion_trajectories"),
    "full_hand": ("accept_full_hand_estimates", "full_hand_trajectories"),
    "surface_contact": ("accept_surface_contact_reference", "full_hand_surface_contact"),
    "task_trajectory": ("accept_task_trajectory", "task_space_trajectory"),
}


def catalog_for(state):
    if "catalog" in state:
        return state["catalog"]
    if state.get("pipeline") == "rigid_motion" and state.get("rigid_motion", {}).get("pose_fitter") == "foundationpose":
        return RIGID_POSE_CATALOG
    if state.get("pipeline") == "assembly" and "code_sha256" in state:
        return {
            k: dict(v, depends=[] if k == "scene.assemble" else v["depends"])
            for k, v in ASSEMBLY_CATALOG.items()
            if k != "assets.build"
        }
    return PIPELINES[state.get("pipeline", "background")]


def now():
    return datetime.now(UTC).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hashes(folder):
    result = {}
    # followlinks includes referenced immutable observations; directories cannot
    # be recursive because tools only create links to earlier operation outputs.
    seen = set()
    for directory, children, files in os.walk(folder, followlinks=True):
        real = Path(directory).resolve()
        if real in seen:
            children[:] = []
            continue
        seen.add(real)
        children[:] = [x for x in children if x != "__pycache__"]
        for name in sorted(files):
            p = Path(directory) / name
            if p.suffix not in {".log", ".pyc"}:
                result[str(p.relative_to(folder))] = sha256(p)
    return result


@contextmanager
def locked(run):
    with (run / "workflow.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This workflow has a live writer; inspect status before resuming") from exc
        yield stream.fileno()


def writer_active(run):
    """Shared-filesystem lock remains observable across process namespaces."""
    with (run / "workflow.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
        return False


def scene_photo_reference(baseline, reference=None):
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


def source_inputs(cfg):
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


def initialize(request, run):
    cfg = normalize_request(request)
    for runtime in cfg["runtimes"].values():
        if not Path(runtime).is_file():
            raise FileNotFoundError(f"Missing runtime: {runtime}")
    inputs = source_inputs(cfg)
    run.mkdir(parents=True, exist_ok=False)
    if cfg.get("dependency_snapshot"):
        from ego_sim.workflow.snapshot import freeze

        cfg = freeze(cfg, run)
        inputs = source_inputs(cfg)
    write_json(run / "request.json", cfg)
    code = run / "source-snapshot/ego_sim"
    code.mkdir(parents=True)
    for p in (ROOT / "ego_sim").rglob("*.py"):
        dest = code / p.relative_to(ROOT / "ego_sim")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    scripts = run / "source-snapshot/scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "scripts/build_parametric_blender.py", scripts / "build_parametric_blender.py")
    state = dict(
        schema="ego_sim.workflow_run.v1",
        scene_id=cfg["scene_id"],
        created_at=now(),
        pipeline=cfg.get("pipeline", "background"),
        catalog=catalog_for(cfg),
        request_sha256=sha256(run / "request.json"),
        source_sha256=inputs,
        code_sha256=file_hashes(run / "source-snapshot"),
        steps={},
        revisions=[],
        current=None,
        delivery_claims={
            "background_fusion": False,
            "metric_scale": False,
            "complete_objects": False,
            "dynamic_grasp": False,
        },
        max_attempts=int(cfg.get("limits", {}).get("max_candidate_attempts", 3)),
    )
    if cfg.get("dependency_snapshot"):
        state["dependency_sha256"] = file_hashes(run / "dependency-snapshot")
    write_json(run / "workflow.json", state)
    return dict(
        run=str(run.resolve()), scene_id=cfg["scene_id"], operations=list(catalog_for(state)), source_files=len(inputs)
    )


def verify_sources(run, state, relocated_runs=None):
    if sha256(run / "request.json") != state["request_sha256"]:
        raise ValueError("Request changed; start a new revision instead of editing an active run")

    def source_matches(path, expected):
        source = Path(path)
        if relocated_runs and not source.exists() and source.is_relative_to(ROOT / "runs"):
            relative = source.relative_to(ROOT / "runs")
            if ".." in relative.parts:
                return False
            source = Path(relocated_runs) / relative
        return source.is_file() and sha256(source) == expected

    changed = [p for p, expected in state["source_sha256"].items() if not source_matches(p, expected)]
    if changed:
        raise ValueError(f"Workflow inputs changed: {changed}")
    if file_hashes(run / "source-snapshot") != state["code_sha256"]:
        raise ValueError("Frozen operation code changed")
    if "dependency_sha256" in state and file_hashes(run / "dependency-snapshot") != state["dependency_sha256"]:
        raise ValueError("Frozen runtime dependency changed")


def current_step(state, operation):
    records = state["steps"].get(operation, [])
    return records[-1] if records else None


def output_path(run, state, operation):
    row = current_step(state, operation)
    if not row or row["status"] != "complete":
        raise ValueError(f"Dependency is not complete: {operation}")
    return run / row["output"]


def command(run, state, operation):
    # Let older runs construct argv with their own frozen module layout.
    frozen = run / "source-snapshot/ego_sim/scene_workflow.py"
    if frozen.is_file() and sha256(frozen) != sha256(__file__):
        script = (
            "import json,sys; from pathlib import Path; "
            "from ego_sim.scene_workflow import command; "
            "cmd,out=command(Path(sys.argv[1]),json.load(sys.stdin),sys.argv[2]); "
            "print(json.dumps([cmd,str(out)]))"
        )
        root = frozen.parent.parent.resolve()
        # Artifact hashes can exceed the OS limit for a single argv entry.
        result = subprocess.run(
            [sys.executable, "-c", script, str(run.resolve()), operation],
            input=json.dumps(state),
            cwd=root,
            env=dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        cmd, output = json.loads(result.stdout)
        return cmd, Path(output)
    cfg = read_json(run / "request.json")
    args = ["-u", "-m"]
    request = str((run / "request.json").resolve())
    out = run / "operations" / operation / f"{len(state['steps'].get(operation, [])):03d}"

    def dep(name):
        return str(output_path(run, state, name).resolve())

    if operation == "assets.build":
        args += ["ego_sim.geometry.parametric", "build", request, "--output", str(out)]
    elif operation == "scan.register":
        args += ["ego_sim.geometry.scan", "register", request, str(out)]
    elif operation == "scan.review":
        args += ["ego_sim.geometry.scan", "review", request, dep("scan.register"), str(out)]
    elif operation == "appearance.fit":
        args += ["ego_sim.geometry.appearance", "fit", request, str(out)]
    elif operation == "appearance.review":
        args += ["ego_sim.geometry.appearance", "review", request, dep("appearance.fit"), str(out)]
    elif operation == "scene.assemble":
        args += ["ego_sim.geometry.assembly", "assemble", request, str(out), "--assets", dep("assets.build")]
    elif operation == "assembly.review":
        args += ["ego_sim.geometry.assembly", "review", request, dep("scene.assemble"), str(out)]
    elif operation == "views.prepare":
        args += ["ego_sim.perception.fusion_views", "prepare", request, str(out)]
    elif operation == "masks.segment":
        out.mkdir(parents=True)
        source = output_path(run, state, "views.prepare")
        (out / "images").symlink_to((source / "images").resolve(), target_is_directory=True)
        shutil.copy2(source / "sampling.json", out / "sampling.json")
        args += ["ego_sim.perception.fusion_views", "segment", request, str(out)]
    elif operation == "depth.infer":
        d = cfg["depth"]
        args += [
            "ego_sim.perception.depth",
            dep("views.prepare"),
            str(out),
            "--checkpoint",
            d["checkpoint"],
            "--device",
            d.get("device", "cpu"),
            "--resolution-level",
            str(d.get("resolution_level", 0)),
            "--refine-steps",
            str(d.get("refine_steps", 0)),
            "--threads",
            str(cfg.get("threads", 4)),
        ]
    elif operation == "camera.register":
        args += [
            "ego_sim.geometry.fusion_registration",
            request,
            dep("views.prepare"),
            dep("depth.infer"),
            str(out),
            "--masks",
            dep("masks.segment"),
        ]
    elif operation == "surface.fuse":
        args += [
            "ego_sim.geometry.fusion",
            "fuse",
            request,
            dep("views.prepare"),
            dep("depth.infer"),
            dep("masks.segment"),
            dep("camera.register"),
            str(out),
        ]
    elif operation == "background.compose":
        args += ["ego_sim.geometry.fusion", "compose", request, dep("surface.fuse"), str(out)]
    elif operation == "scene.review":
        args += [
            "ego_sim.validation.fusion",
            request,
            dep("views.prepare"),
            dep("masks.segment"),
            dep("camera.register"),
            dep("background.compose"),
            str(out),
        ]
    elif operation == "motion.infer":
        args += ["ego_sim.perception.motion", request, str(out), "--stage"]
    elif operation == "motion.register":
        args += ["ego_sim.motion.three_point", "register", request, str(Path(dep("motion.infer")) / "data"), str(out)]
    elif operation == "motion.filter":
        args += ["ego_sim.motion.three_point", "smooth", request, dep("motion.register"), str(out)]
    elif operation == "motion.export":
        args += [
            "ego_sim.motion.three_point",
            "export",
            request,
            dep("motion.register"),
            dep("motion.filter"),
            str(out),
        ]
    elif operation == "motion.review":
        args += [
            "ego_sim.motion.three_point",
            "review",
            request,
            dep("motion.register"),
            dep("motion.filter"),
            dep("motion.export"),
            str(out),
        ]
    elif operation == "object.fit":
        args += ["ego_sim.geometry.container", request, str(out)]
    elif operation == "object.review":
        args += ["ego_sim.geometry.container", "review", request, dep("object.fit"), str(out)]
    elif operation == "rigid.observe":
        args += ["ego_sim.motion.rigid", "cached_observations", request, str(out)]
    elif operation == "rigid.fit":
        args += ["ego_sim.motion.rigid", "fit", request, str(Path(dep("rigid.observe")) / "data"), str(out)]
        if cfg["rigid_motion"].get("pose_fitter") == "foundationpose":
            args += ["--initializations", dep("rigid.track")]
    elif operation == "rigid.depth":
        args += [
            "ego_sim.motion.pose_initialization",
            "depth",
            request,
            str(Path(dep("rigid.observe")) / "data"),
            str(out),
        ]
    elif operation == "rigid.track":
        args += ["ego_sim.motion.pose_initialization", "track", request, dep("rigid.depth"), str(out)]
    elif operation == "rigid.export":
        args += ["ego_sim.motion.rigid", "export", request, dep("rigid.fit"), str(out)]
    elif operation == "rigid.review":
        args += [
            "ego_sim.motion.rigid",
            "review",
            request,
            str(Path(dep("rigid.observe")) / "data"),
            dep("rigid.fit"),
            dep("rigid.export"),
            str(out),
        ]
    elif operation == "hand.reconstruct":
        args += ["ego_sim.motion.hands", "reconstruct", request, str(out)]
    elif operation == "hand.export":
        args += ["ego_sim.motion.hands", "export", request, dep("hand.reconstruct"), str(out)]
    elif operation == "hand.review":
        args += ["ego_sim.motion.hands", "review", request, dep("hand.reconstruct"), dep("hand.export"), str(out)]
    elif operation == "interaction.audit":
        args += ["ego_sim.validation.interaction", request, str(out)]
    elif operation == "camera.audit":
        args += ["ego_sim.validation.camera", request, str(out)]
    elif operation == "support.audit":
        args += ["ego_sim.validation.support", request, str(out)]
    elif operation == "events.prepare":
        args += ["ego_sim.contact.events", "prepare", request, str(out)]
    elif operation == "surface_contact.prepare":
        args += ["ego_sim.contact.fit", "prepare", request, str(out)]
    elif operation == "surface_contact.fit":
        args += ["ego_sim.contact.fit", "fit", request, dep("surface_contact.prepare"), str(out)]
    elif operation == "surface_contact.review":
        args += [
            "ego_sim.validation.contact",
            request,
            dep("surface_contact.prepare"),
            dep("surface_contact.fit"),
            str(out),
        ]
    elif operation == "trajectory.fit":
        args += ["ego_sim.motion.task", "fit", request, str(out)]
    elif operation == "trajectory.review":
        args += ["ego_sim.validation.task", request, dep("trajectory.fit"), str(out)]
    elif operation in ("dynamics.controls", "dynamics.audit"):
        args += ["ego_sim.validation.dynamics", request, str(out)]
        if operation == "dynamics.audit":
            args += ["--controls", dep("dynamics.controls")]
    elif operation == "trajectory.audit":
        args += ["ego_sim.validation.trajectory", request, str(out)]
    else:
        raise ValueError("Unregistered operation")
    runtime = catalog_for(state)[operation]["runtime"]
    if operation == "scan.review" and cfg["scan_registration"].get("gaussians"):
        runtime = "appearance_python"
    if operation == "assets.build" and any(
        a["kind"] == "mesh" and Path(a["source"]).suffix.lower() != ".npz" for a in cfg["assembly"]["assets"]
    ):
        runtime = "sim_python"
    if operation == "trajectory.fit" and cfg.get("task_trajectory", {}).get("planning"):
        runtime = "sim_python"
    return [cfg["runtimes"][runtime], *args], out


def process_identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        rest = text[text.rfind(")") + 2 :].split()
        return None if rest[0] == "Z" else rest[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def inspect(run, check_hashes=True, owns_lock=False):
    state = read_json(run / "workflow.json")
    if check_hashes:
        verify_sources(run, state)
    rows = []
    live_writer = False if owns_lock else writer_active(run)
    for operation, definition in catalog_for(state).items():
        row = current_step(state, operation)
        status = "pending" if row is None else row["status"]
        if row and status == "running":
            same_process = bool(
                row.get("process_start") and process_identity(row.get("pid")) == row.get("process_start")
            )
            status = "running" if live_writer or same_process else "interrupted"
        if row and status == "complete" and check_hashes:
            if file_hashes(run / row["output"]) != row["artifacts_sha256"]:
                status = "stale_outputs"
        rows.append(
            dict(
                operation=operation,
                status=status,
                depends=definition["depends"],
                attempts=len(state["steps"].get(operation, [])),
            )
        )
    statuses = {r["operation"]: r["status"] for r in rows}
    # A derived artifact cannot stay current if any prerequisite failed or changed.
    for row in rows:
        record = current_step(state, row["operation"])
        if row["status"] == "complete":
            current_dependencies = {d: (current_step(state, d) or {}).get("artifacts_sha256") for d in row["depends"]}
            if any(statuses[d] != "complete" for d in row["depends"]) or current_dependencies != record.get(
                "dependency_outputs", {}
            ):
                row["status"] = statuses[row["operation"]] = "stale_dependency"
    ready = [
        r["operation"]
        for r in rows
        if r["status"] in {"pending", "interrupted", "stale_outputs", "stale_dependency"}
        and all(statuses[d] == "complete" for d in r["depends"])
        and r["attempts"] < state["max_attempts"]
    ]
    review_name = list(catalog_for(state))[-1]
    review = current_step(state, review_name)
    decision = None
    blocked = []
    if statuses.get("camera.register") == "complete" and statuses.get("surface.fuse") != "complete":
        evidence = output_path(run, state, "camera.register") / "registration.json"
        registered = read_json(evidence)["accepted_fit"]
        if registered < 2:
            blocked.append(
                dict(
                    operation="surface.fuse",
                    code="insufficient_registered_fit_views",
                    available=registered,
                    required=2,
                    evidence=str(evidence),
                    evidence_sha256=sha256(evidence),
                    action="Inspect rejected cameras and static overlap; fork with adequate registered fitting views.",
                )
            )
            ready = [op for op in ready if op != "surface.fuse"]
            decision = "requires_camera_evidence"
    if statuses.get("motion.register") == "complete" and statuses.get("motion.export") != "complete":
        evidence = output_path(run, state, "motion.register") / "registration.json"
        episodes = read_json(evidence)["episodes"]
        if not any(r.get("status", "registered") in {"registered", "camera_only"} for r in episodes):
            blocked.append(
                dict(
                    operation="motion.export",
                    code="no_localized_motion_episodes",
                    available=0,
                    required=1,
                    evidence=str(evidence),
                    evidence_sha256=sha256(evidence),
                    episodes=[dict(id=r["id"], reason=r.get("reason", "registration_failed")) for r in episodes],
                    action=(
                        "Inspect camera and scale diagnostics; retain "
                        "localized observations and fork with sufficient "
                        "motion evidence."
                    ),
                )
            )
            ready = [op for op in ready if op != "motion.export"]
            decision = "requires_motion_evidence"
    if statuses[review_name] == "complete":
        evidence = read_json(run / review["output"] / "review.json")
        decision = (
            "submit_visual_review" if evidence["automatic_gates_passed"] else "revise_candidate_from_failed_checks"
        )
        if (
            evidence.get("validation", {}).get("independent_validation") is False
            and evidence.get("episodes")
            and all(r.get("automatic_checks_passed") for r in evidence["episodes"])
        ):
            decision = "candidate_complete_requires_independent_validation"
        if state.get("pipeline") in DIAGNOSTIC_PIPELINES:
            decision = "audit_complete_requires_interpretation"
        if state["current"] is not None:
            accepted = state["revisions"][state["current"]]
            if accepted.get("review_folder") == str((run / review["output"]).resolve()):
                decision = "revision_accepted"
        if decision != "revision_accepted" and any(
            r.get("review_folder") == str((run / review["output"]).resolve())
            and r.get("feedback", {}).get("decision") == "reject"
            for r in state.get("revisions", [])
        ):
            decision = "revise_candidate_from_visual_feedback"
    request_path = run / "request.json"
    # Fast inspection also supports minimal in-progress state records. Normal
    # hash-checked inspection already rejects a missing frozen request above.
    investigation = read_json(request_path).get("investigation", {}) if request_path.exists() else {}
    candidate = investigation.get("candidate")
    maximum = investigation.get("max_candidates")
    budget = None
    if isinstance(candidate, int) and isinstance(maximum, int) and candidate > 0 and maximum > 0:
        budget = dict(
            id=investigation.get("id"),
            candidate=candidate,
            max_candidates=maximum,
            exhausted=candidate >= maximum,
            scope="Declared scientific configurations; execution retries remain separate.",
        )
        if budget["exhausted"] and decision in {
            "revise_candidate_from_failed_checks",
            "revise_candidate_from_visual_feedback",
        }:
            decision = "investigation_budget_exhausted_requires_evidence"
    return dict(
        scene_id=state["scene_id"],
        steps=rows,
        next=ready[:1],
        decision=decision,
        blocked_operations=blocked,
        failures=[r["operation"] for r in rows if r["status"] == "failed"],
        current=state["current"],
        delivery_claims=state["delivery_claims"],
        investigation_budget=budget,
    )


def write_pointer(run, state):
    write_json(run / "workflow.json", state)
    write_json(
        run / "current-scene.json",
        {"revision": state["current"], "revisions": state["revisions"], "delivery_claims": state["delivery_claims"]},
    )


def verify_revision(record):
    if file_hashes(Path(record["review_folder"])) != record["review_artifacts_sha256"]:
        raise ValueError("Accepted revision evidence changed")
    # Viewers may add screenshots/logs. Only the committed inputs are bound.
    for name, expected in record["release_artifacts_sha256"].items():
        path = Path(record["scene"]) / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Accepted scene export changed")
    for name, expected in record["asset_sha256"].items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError("Accepted scene dependency changed")


def resolve_scene(run, episode=None):
    state = read_json(run / "workflow.json")
    verify_sources(run, state)
    if state["current"] is None:
        root = Path(read_json(run / "request.json")["baseline_scene"])
    else:
        rev = state["revisions"][state["current"]]
        root = Path(rev["scene"])
        verify_revision(rev)
    params = read_json(root / "parameters.json")
    ids = [x["id"] for x in params["episodes"]]
    cfg = read_json(run / "request.json")
    capabilities = []
    for identity in ids:
        scene = read_json(root / identity / "mjlab/scene.json")
        capabilities.append(
            dict(
                id=identity,
                object_asset=scene.get("object", {}).get("shape", "none") != "none",
                object_initialization_only=scene.get("object_motion") == "scene_initialization",
                three_point_tracking=bool(scene.get("three_point_tracking", False)),
                full_hand_tracking=bool(scene.get("full_hand_tracking", False)),
                hand_tracking=bool(scene.get("hand_tracking", True)),
            )
        )
    # A motion-only addition must not silently replace the richer scene in the
    # default viewer. Explicit episode choices still take precedence.
    default = cfg.get("default_episode") or next((x["id"] for x in capabilities if x["object_asset"]), ids[0])
    selected = episode or default
    if selected not in ids:
        raise ValueError(f"Episode must be one of {ids}")
    return dict(
        scene=str(root / selected / "mjlab"),
        episode=selected,
        revision=state["current"],
        capabilities=next(x for x in capabilities if x["id"] == selected),
        episodes=capabilities,
        delivery_claims=state["delivery_claims"],
    )


def select_revision(run, revision):
    with locked(run):
        state = read_json(run / "workflow.json")
        if state.get("pipeline") in DIAGNOSTIC_PIPELINES:
            raise ValueError("A diagnostic audit cannot select or accept a scene revision")
        verify_sources(run, state)
        decision, claim = COMPONENT_DECISIONS[state.get("pipeline", "background")]
        if revision is not None:
            if (
                not 0 <= revision < len(state["revisions"])
                or state["revisions"][revision]["feedback"]["decision"] != decision
            ):
                raise ValueError("Select an accepted revision or baseline")
            record = state["revisions"][revision]
            verify_revision(record)
        state["current"] = revision
        state["delivery_claims"][claim] = revision is not None
        write_pointer(run, state)
        return dict(current=revision, delivery_claims=state["delivery_claims"])


def execute(run, operation):
    catalog = catalog_for(read_json(run / "workflow.json"))
    if operation not in catalog:
        raise ValueError("Unknown operation; use catalog")
    with locked(run) as lock_fd:
        status = inspect(run, owns_lock=True)
        info = next(r for r in status["steps"] if r["operation"] == operation)
        if info["status"] == "complete":
            return dict(
                operation=operation,
                status="cached_complete",
                output=current_step(read_json(run / "workflow.json"), operation)["output"],
            )
        if info["status"] == "running" or any(r["status"] == "running" for r in status["steps"]):
            raise RuntimeError("A recorded worker is still alive; do not launch a duplicate")
        state = read_json(run / "workflow.json")
        statuses = {r["operation"]: r["status"] for r in status["steps"]}
        if any(statuses[d] != "complete" for d in catalog[operation]["depends"]):
            raise ValueError("Dependencies are not current")
        blocked = next((r for r in status["blocked_operations"] if r["operation"] == operation), None)
        if blocked:
            return dict(status="blocked", **blocked)
        if info["attempts"] >= state["max_attempts"]:
            raise ValueError("Attempt budget exhausted; inspect failure evidence and revise the request")
        cmd, output = command(run, state, operation)
        output.parent.mkdir(parents=True, exist_ok=True)
        logfile = output.parent / f"{output.name}.log"
        env = dict(
            os.environ,
            PYTHONPATH=str((run / "source-snapshot").resolve()),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HOME=str(ROOT / "models/hf"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
            MUJOCO_GL="egl",
            EGL_PLATFORM="surfaceless",
            LIBGL_ALWAYS_SOFTWARE="1",
            MPLCONFIGDIR="/tmp/ego-mpl",
            WARP_CACHE_PATH="/tmp/ego-warp",
        )
        row = dict(
            operation=operation,
            status="running",
            started_at=now(),
            command=cmd,
            output=str(output.relative_to(run)),
            log=str(logfile.relative_to(run)),
            dependency_outputs={d: current_step(state, d)["artifacts_sha256"] for d in catalog[operation]["depends"]},
        )
        state["steps"].setdefault(operation, []).append(row)
        write_json(run / "workflow.json", state)
        try:
            with logfile.open("w") as log:
                child = subprocess.Popen(
                    cmd, cwd=run / "source-snapshot", env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,)
                )
                row.update(pid=child.pid, process_start=process_identity(child.pid))
                write_json(run / "workflow.json", state)
                code = child.wait()
        except OSError as exc:
            row.update(finished_at=now(), status="failed", error=str(exc))
            write_json(run / "workflow.json", state)
            return dict(operation=operation, status="failed", error=str(exc), log=str(logfile))
        row.update(finished_at=now(), exit_code=code, status="complete" if code == 0 else "failed")
        if code == 0:
            row["artifacts_sha256"] = file_hashes(output)
            if not row["artifacts_sha256"]:
                row.update(status="failed", error="Worker returned no reviewable artifacts")
        write_json(run / "workflow.json", state)
        return dict(operation=operation, status=row["status"], output=str(output), log=str(logfile))


def submit_review(run, review_path):
    if read_json(run / "workflow.json").get("pipeline") in DIAGNOSTIC_PIPELINES:
        raise ValueError("A diagnostic audit cannot certify or export a corrected scene")
    if read_json(run / "workflow.json").get("pipeline", "background") != "background":
        return submit_component_review(run, review_path)
    feedback = read_json(review_path)
    with locked(run):
        status = inspect(run, owns_lock=True)
        if next(r["status"] for r in status["steps"] if r["operation"] == "scene.review") != "complete":
            raise ValueError("Native checks must be complete and current before feedback")
        state = read_json(run / "workflow.json")
        folder = output_path(run, state, "scene.review")
        proof = read_json(folder / "review.json")
        accepting = feedback.get("decision") == "accept_background_patch"
        cfg = read_json(run / "request.json")
        validation = validate_video_splits(cfg["videos"])
        if accepting and (validation["fit_sequences"] < 2 or not validation["independent_validation"]):
            raise ValueError("Background acceptance requires two fitting sequences and independent validation")
        if accepting and not proof["automatic_gates_passed"]:
            raise ValueError("Native checks must pass before accepting a background revision")
        samples = read_json(output_path(run, state, "views.prepare") / "sampling.json")["rows"]
        expected = {i for i, r in enumerate(samples) if r["split"] == "validation"}
        tested = {r["sample"] for r in proof["rows"] if r["split"] == "validation"}
        if accepting and (not expected or tested != expected):
            raise ValueError("Every selected validation view must have a native check before acceptance")
        if feedback.get("comparison_sha256") != sha256(folder / "comparison.jpg") or feedback.get(
            "review_sha256"
        ) != sha256(folder / "review.json"):
            raise ValueError("Feedback must refer to the exact rendered candidate and metrics")
        if (
            feedback.get("decision") not in {"accept_background_patch", "reject"}
            or not feedback.get("reviewer")
            or not feedback.get("observations")
        ):
            raise ValueError("Provide reviewer, observations and an explicit scoped decision")
        release = run / "revisions" / f"{len(state['revisions']):03d}"
        release.mkdir(parents=True, exist_ok=False)
        params = read_json(Path(cfg["baseline_scene"]) / "parameters.json")
        for ep in params["episodes"]:
            # Keep replay output outside the immutable operation tree. Export
            # small configs and trajectory links; shared assets remain shared.
            clone_episode(folder / "scene" / ep["id"] / "mjlab", release / ep["id"] / "mjlab")
        params["workflow_revision"] = len(state["revisions"])
        params["review"] = str((folder / "review.json").resolve())
        write_json(release / "parameters.json", params)
        revision = dict(
            id=len(state["revisions"]),
            created_at=now(),
            feedback=feedback,
            background_sha256=proof["background_sha256"],
            scene=str(release.resolve()),
            review_folder=str(folder.resolve()),
            review_artifacts_sha256=file_hashes(folder),
            release_artifacts_sha256=file_hashes(release),
            asset_sha256=source_inputs(dict(cfg, baseline_scene=str(release))),
        )
        state["revisions"].append(revision)
        if feedback["decision"] == "accept_background_patch":
            state["current"] = revision["id"]
            state["delivery_claims"]["background_fusion"] = True
        write_pointer(run, state)
        return revision


def submit_component_review(run, review_path):
    feedback = read_json(review_path)
    with locked(run):
        state = read_json(run / "workflow.json")
        status = inspect(run, owns_lock=True)
        operation = list(catalog_for(state))[-1]
        if next(r["status"] for r in status["steps"] if r["operation"] == operation) != "complete":
            raise ValueError("Component evidence is incomplete or stale")
        folder = output_path(run, state, operation)
        proof = read_json(folder / "review.json")
        decision, claim = COMPONENT_DECISIONS[state["pipeline"]]
        if (
            feedback.get("decision") not in {decision, "reject"}
            or not feedback.get("observations")
            or not feedback.get("reviewer")
        ):
            raise ValueError("Provide an explicit scoped component decision and observations")
        if feedback["decision"] == decision and not proof["automatic_gates_passed"]:
            raise ValueError("Component native checks did not pass")
        if feedback["decision"] == decision and state["pipeline"] in {"task_trajectory", "surface_contact"}:
            cfg = read_json(run / "request.json")
            selected = cfg[state["pipeline"]]["episodes"]
            if not validate_video_splits([v for v in cfg["videos"] if v["id"] in selected])["independent_validation"]:
                raise ValueError("Independent validation is missing; this component remains a candidate")
        if feedback["decision"] == decision and state["pipeline"] in {"appearance", "scan_registration"}:
            if not validate_video_splits(read_json(run / "request.json")["videos"])["independent_validation"]:
                raise ValueError("Independent validation is missing; this component remains a candidate")
        if feedback.get("comparison_sha256") != sha256(folder / "comparison.jpg") or feedback.get(
            "review_sha256"
        ) != sha256(folder / "review.json"):
            raise ValueError("Feedback must bind the exact component images and metrics")
        source = Path(proof["scene"])
        params = read_json(source / "parameters.json")
        if feedback["decision"] == "reject":
            # Rejection is evidence, not a release. Do not copy assets merely to
            # record a failed candidate (which may itself have incomplete assets).
            revision = dict(
                id=len(state["revisions"]),
                created_at=now(),
                feedback=feedback,
                scene=str(source.resolve()),
                component=state["pipeline"],
                review_folder=str(folder.resolve()),
                review_artifacts_sha256=file_hashes(folder),
            )
            state["revisions"].append(revision)
            write_pointer(run, state)
            return dict(id=revision["id"], scene=revision["scene"], delivery_claims=state["delivery_claims"])
        release = run / "revisions" / f"{len(state['revisions']):03d}"
        release.mkdir(parents=True)
        for ep in params["episodes"]:
            clone_episode(source / ep["id"] / "mjlab", release / ep["id"] / "mjlab")
        write_json(release / "parameters.json", params)
        if (source / "hand-trajectories.json").exists():
            shutil.copy2(source / "hand-trajectories.json", release / "hand-trajectories.json")
        if (source / "interaction-events.json").exists():
            shutil.copy2(source / "interaction-events.json", release / "interaction-events.json")
        from ego_sim.viewer.bundle import export_asset_index

        export_asset_index(release)
        cfg = read_json(run / "request.json")
        revision = dict(
            id=len(state["revisions"]),
            created_at=now(),
            feedback=feedback,
            scene=str(release.resolve()),
            component=state["pipeline"],
            review_folder=str(folder.resolve()),
            review_artifacts_sha256=file_hashes(folder),
            release_artifacts_sha256=file_hashes(release),
            asset_sha256=source_inputs(dict(cfg, baseline_scene=str(release))),
        )
        state["revisions"].append(revision)
        if feedback["decision"] == decision:
            state["current"] = revision["id"]
            state["delivery_claims"][claim] = True
        write_pointer(run, state)
        return dict(id=revision["id"], scene=revision["scene"], delivery_claims=state["delivery_claims"])


def diagnose(run):
    """Evidence-based repair choices for an outer agent; never execute arbitrary code."""
    status = inspect(run)
    state, cfg = read_json(run / "workflow.json"), read_json(run / "request.json")
    issues = list(status.get("blocked_operations", []))
    for row in status["steps"]:
        if row["status"] in {"failed", "interrupted", "stale_outputs", "stale_dependency"}:
            record = current_step(state, row["operation"])
            issues.append(
                dict(
                    code=row["status"],
                    operation=row["operation"],
                    evidence=record.get("log"),
                    action="Inspect log and dependency hashes before retrying or forking a request.",
                )
            )
            check = run / record["output"] / "input-check.json"
            if row["status"] == "failed" and check.is_file():
                issues.extend(
                    dict(item, operation=row["operation"], evidence=str(check), evidence_sha256=sha256(check))
                    for item in read_json(check).get("issues", [])
                )
    if state.get("pipeline", "background") != "background":
        if any(r["operation"] == "scene.assemble" and r["status"] == "complete" for r in status["steps"]):
            assembled = output_path(run, state, "scene.assemble")
            for episode in read_json(assembled / "assembly.json")["episodes"]:
                scene = Path(episode["scene"])
                for actor in read_json(scene).get("physical_scene", {}).get("moving_objects", []):
                    for view in actor.get("hinge", {}).get("angle_fit", {}).get("views", []):
                        if view["at_joint_limit"]:
                            issues.append(
                                dict(
                                    code="hinge_angle_at_limit",
                                    episode=episode["id"],
                                    instance=actor["name"],
                                    frame=view["frame"],
                                    angle_rad=view["angle_rad"],
                                    rms_px=view["rms_px"],
                                    evidence=str(scene),
                                    evidence_sha256=sha256(scene),
                                    action=(
                                        "Inspect source-pixel residuals and native images. "
                                        "Check camera, geometry and hinge constraints; do not "
                                        "relax limits to conceal a mismatch."
                                    ),
                                )
                            )
        last = list(catalog_for(state))[-1]
        record = current_step(state, last)
        evidence = (
            read_json(run / record["output"] / "review.json") if record and record["status"] == "complete" else None
        )
        issues.extend(evidence.get("issues", []) if evidence else [])
        if (evidence or {}).get("validation", {}).get("independent_validation") is False:
            issues.append(
                dict(
                    code="independent_validation_missing",
                    action=(
                        "Continue candidate stages; obtain a separate source "
                        "recording before accepting the reconstruction."
                    ),
                )
            )
        for item in (evidence or {}).get("observation_coverage", {}).get("missing", []):
            issues.append(
                dict(
                    code="instance_unchecked",
                    **item,
                    action=(
                        "Inspect this participant in the source frames, add "
                        "its observation mask, then fit and render the asset "
                        "in a fork."
                    ),
                )
            )
        for item in (evidence or {}).get("instance_comparisons", []):
            if not item["passed"]:
                issues.append(
                    dict(
                        code="instance_silhouette",
                        episode=item["episode"],
                        instance=item["instance"],
                        frame=item["frame"],
                        iou=item["iou"],
                        min_iou=item["min_iou"],
                        evidence=str(run / record["output"] / item["comparison"]),
                        comparison_sha256=item["comparison_sha256"],
                        action=(
                            "Inspect source-camera shape, placement and occlusion; "
                            "revise the responsible asset or reference in a fork."
                        ),
                    )
                )
        return dict(
            **status,
            pipeline=state["pipeline"],
            review=evidence,
            issues=issues,
            unresolved_claims=[k for k, v in state["delivery_claims"].items() if not v],
            limits=[
                "Estimated camera center is a head proxy.",
                "Unseen shape and missing motion are not measurements.",
                "Interpolation and smoothing do not establish metric accuracy or dynamic grasp.",
            ],
        )

    def result(op, name):
        row = next(r for r in status["steps"] if r["operation"] == op)
        if row["status"] == "complete":
            return read_json(output_path(run, state, op) / name)
        return None

    masks = result("masks.segment", "masks.json")
    if masks:
        absent = [label for label, count in masks["label_counts"].items() if count == 0]
        if absent:
            issues.append(
                dict(
                    code="undetected_labels",
                    labels=absent,
                    evidence="masks.segment/masks.json",
                    action=(
                        "Inspect source crops and masks. A missing detection "
                        "is not proof an object is absent; revise labels or "
                        "use a closer observation."
                    ),
                )
            )
        overlap = sum(masks.get("retained_overlap_pixels", []))
        if overlap:
            issues.append(
                dict(
                    code="nested_mask_overlap",
                    pixels=overlap,
                    evidence="masks.segment/masks.json",
                    action=(
                        "Review fusion_keep versus hard_exclude against raw "
                        "images; retained static instances currently override "
                        "furniture masks."
                    ),
                )
            )
    cameras = result("camera.register", "registration.json")
    if cameras:
        rejected = [r["sample_index"] for r in cameras["rows"] if not r["accepted"]]
        if rejected:
            issues.append(
                dict(
                    code="unregistered_views",
                    samples=rejected,
                    evidence="camera.register/registration.json",
                    action=(
                        "Inspect static feature overlap, dynamic masks, camera "
                        "model and timestamps; add overlapping views if "
                        "evidence is insufficient."
                    ),
                )
            )
    review = result("scene.review", "review.json")
    if review and (
        review.get("validation", {}).get("independent_validation") is False
        or review.get("validation", {}).get("fit_sequences", 2) < 2
    ):
        issues.append(
            dict(
                code="independent_validation_missing",
                evidence="scene.review/review.json",
                action=(
                    "Inspect the candidate; acceptance requires two "
                    "fitting recordings and a separate validation "
                    "recording."
                ),
            )
        )
    if review and review.get("validation_views", 0) and not review["automatic_gates_passed"]:
        issues.append(
            dict(
                code="native_regression",
                evidence="scene.review/review.json",
                action=(
                    "Keep the baseline. Inspect failed held-out views and "
                    "revise mask/registration/fusion settings in a fork; "
                    "do not loosen gates to conceal a regression."
                ),
            )
        )
    unresolved = [name for name, achieved in state["delivery_claims"].items() if not achieved]
    return dict(
        scene_id=cfg["scene_id"],
        next=status["next"],
        decision=status["decision"],
        issues=issues,
        investigation_budget=status["investigation_budget"],
        unresolved_claims=unresolved,
        contracts={
            "background": "registered fitting views + held-out native renders + version-bound visual review",
            "complete_objects": "independent assets, hidden-surface evidence or explicit priors, collision review",
            "metric_scale": "measured reference and coordinate/gravity calibration",
            "dynamic_grasp": "free simulation without reference pose forcing; stable grasp, transfer and release",
        },
        stop_conditions=[
            "Exhausted attempt budget",
            "Missing viewpoints or measurements",
            "Persistent native regression",
        ],
        available_actions=["step", "fork", "review", "select"],
        external_agent_required=True,
    )


def handle(request):
    action = request["action"]
    if action == "catalog":
        if request.get("run"):
            return catalog_for(read_json(Path(request["run"]) / "workflow.json"))
        if request.get("request"):
            return catalog_for(read_json(Path(request["request"])))
        return catalog_for(request)
    run = Path(request["run"]).resolve()
    if action == "init":
        return initialize(Path(request["request"]).resolve(), run)
    if action == "fork":
        parent = Path(request["from_run"]).resolve()
        relocated = request.get("relocated_runs")
        if relocated and not request.get("request"):
            raise ValueError("Forking a relocated archive requires a new request with live paths")
        verify_sources(parent, read_json(parent / "workflow.json"), relocated)
        result = initialize(Path(request.get("request") or parent / "request.json").resolve(), run)
        state = read_json(run / "workflow.json")
        state["parent_run"] = str(parent)
        if relocated:
            state["parent_relocated_runs"] = str(Path(relocated).resolve())
        state["parent_state_sha256"] = sha256(parent / "workflow.json")
        write_json(run / "workflow.json", state)
        return result
    if action in {"status", "next"}:
        return inspect(run)
    if action == "diagnose":
        return diagnose(run)
    if action == "step":
        return execute(run, request["operation"])
    if action == "review":
        if read_json(run / "workflow.json").get("pipeline") in DIAGNOSTIC_PIPELINES:
            raise ValueError("A diagnostic audit cannot certify or export a corrected scene")
        return submit_review(run, Path(request["feedback"]))
    if action == "select":
        value = request.get("revision", "baseline")
        return select_revision(run, None if value == "baseline" else int(value))
    if action == "resolve":
        return resolve_scene(run, request.get("episode"))
    if action == "run":
        completed = []
        for _ in range(int(request.get("max_steps", len(CATALOG)))):
            status = inspect(run)
            if not status["next"]:
                break
            result = execute(run, status["next"][0])
            completed.append(result)
            if result["status"] != "complete":
                break
        return dict(executed=completed, status=inspect(run))
    raise ValueError("Unknown workflow action")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "catalog",
            "init",
            "fork",
            "status",
            "next",
            "diagnose",
            "step",
            "run",
            "review",
            "select",
            "resolve",
            "serve",
        ],
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument(
        "--operation", choices=sorted({x for c in [*PIPELINES.values(), RIGID_POSE_CATALOG] for x in c})
    )
    parser.add_argument("--pipeline", choices=list(PIPELINES), default="background")
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument(
        "--relocated-runs", type=Path, help="Fork only: find missing parent runs/ inputs here with original hashes"
    )
    parser.add_argument("--revision", default="baseline")
    parser.add_argument("--episode")
    parser.add_argument("--max-steps", type=int, default=len(CATALOG))
    args = parser.parse_args()
    if args.action == "serve":
        for line in sys.stdin:
            try:
                response = {"ok": True, "result": handle(json.loads(line))}
            except Exception as exc:
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response, ensure_ascii=False), flush=True)
    else:
        payload = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if v is not None}
        result = handle(payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.action == "step" and result["status"] not in {"complete", "cached_complete"}:
            sys.exit(1)
        if args.action == "run" and (result["status"]["failures"] or result["status"]["blocked_operations"]):
            sys.exit(1)
