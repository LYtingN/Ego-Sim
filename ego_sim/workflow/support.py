"""Reject unsupported object and motion combinations before creating a run."""

from pathlib import Path

import numpy as np

from ego_sim.geometry.parametric import validate_asset
from ego_sim.io import read_json


def _rigid_only(item, context, *, allow_hinge=False):
    if item.get("deformable") or "deformable" in (item.get("kind"), item.get("shape")):
        raise ValueError(f"{context} cannot deform. Supply a rigid asset with fixed geometry.")
    if item.get("joints") or item.get("articulated") or "articulated" in (item.get("kind"), item.get("shape")):
        raise ValueError(
            f"{context} cannot be articulated. Only a single hinge on a moving scene instance is supported."
        )
    if "hinge" in item and not allow_hinge:
        raise ValueError(f"{context} cannot have a hinge. Declare a hinged obstacle in assembly.episodes.<id>.moving.")


def _assembly(settings):
    for asset in settings.get("assets", []):
        _rigid_only(asset, f"Asset {asset.get('id')}")
        for part in asset.get("parts", []):
            _rigid_only(part, f"Part {part.get('name')}")
            if part.get("shape") == "torus" and part.get("collision"):
                raise ValueError("A torus cannot be a single convex collider. Supply separate convex parts.")
        validate_asset(asset)
    for episode, layout in settings.get("episodes", {}).items():
        if layout.get("object"):
            _rigid_only(layout["object"], f"{episode} task object")
        for item in layout.get("static", []):
            _rigid_only(item, f"{episode} static instance")
        for item in layout.get("moving", []):
            _rigid_only(item, f"{episode} moving instance", allow_hinge=True)
            if "hinge" in item and "trajectory" in item:
                raise ValueError(f"{episode} moving instance requires either a hinge or a trajectory")
            if "hinge" not in item and not str(item.get("trajectory", "")).startswith("object_pose_"):
                raise ValueError(f"{episode} moving instance requires a hinge or an object_pose_* trajectory")
            if {"pose", "keyframes", "pose_landmarks", "image_placement"} & item.keys():
                raise ValueError(f"{episode} moving instance cannot also use static placement or task keyframes")


def _rigid_backend(settings):
    backend = settings.get("shape_backend", "cylinder")
    fitter = settings.get("pose_fitter", "legacy")
    if backend not in ("cylinder", "mesh"):
        raise ValueError("Unsupported shape_backend. Use cylinder or mesh for a known rigid object.")
    if fitter == "foundationpose" and backend != "mesh":
        raise ValueError("FoundationPose requires shape_backend=mesh")
    if fitter == "absolute_multistart" and backend != "cylinder":
        raise ValueError("absolute_multistart requires shape_backend=cylinder")
    if fitter not in ("legacy", "absolute_multistart", "foundationpose"):
        raise ValueError(f"Unsupported pose_fitter {fitter!r} for {backend}")


def validate_object_support(cfg):
    """Check declared motion and, where available, the inherited object geometry."""
    pipeline = cfg.get("pipeline")
    if pipeline == "assembly":
        _assembly(cfg["assembly"])
        return
    if pipeline not in ("rigid_motion", "task_trajectory", "surface_contact"):
        return
    settings = cfg[pipeline]
    _rigid_only(settings, pipeline)
    if pipeline == "rigid_motion":
        _rigid_backend(settings)
    ray = pipeline == "task_trajectory" and (settings.get("planning") or {}).get("grasp_center_source") == "ray_chord"
    if not cfg.get("baseline_scene"):
        return
    for video in cfg["videos"]:
        episode = video["id"]
        if "episodes" in settings and episode not in settings["episodes"]:
            continue
        folder = Path(cfg["baseline_scene"]) / episode / "mjlab"
        if not (folder / "scene.json").is_file():
            continue
        obj = read_json(folder / "scene.json").get("object", {})
        _rigid_only(obj, f"{episode} inherited object")
        shape = obj.get("shape")
        if shape is not None and shape not in ("box", "cylinder", "mesh"):
            raise ValueError(f"{episode} requires a rigid task object, got {shape}")
        if shape == "mesh" and not obj.get("asset_npz"):
            raise ValueError(f"{episode} requires asset_npz for a mesh object")
        if pipeline == "rigid_motion":
            if settings.get("shape_backend", "cylinder") == "mesh":
                if not obj.get("asset_npz"):
                    raise ValueError(f"{episode} mesh fitting requires an inherited object asset_npz")
            else:
                size = obj.get("size_m")
                if shape == "box" or (size and not np.isclose(size[0], size[1])):
                    raise ValueError(f"{episode} requires a cylindrical object or shape_backend=mesh with a mesh asset")
        if ray and shape == "mesh":
            with np.load(folder / obj["asset_npz"], allow_pickle=False) as mesh:
                if sum(k.startswith("collision_vertices_") for k in mesh.files) != 1:
                    raise ValueError(f"{episode} ray_chord requires a single convex mesh collider")
