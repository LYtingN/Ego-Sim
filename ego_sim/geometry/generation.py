"""Generate a completion-prior mesh with an external SAM 3D Objects checkout."""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.io import read_json, sha256
from ego_sim.io import write_json_atomic as write_json


def geometry_digest(vertices, faces):
    """Hash the geometry used by the generation receipt."""
    import hashlib

    digest = hashlib.sha256()
    for value, dtype in [(vertices, "<f8"), (faces, "<i8")]:
        array = np.ascontiguousarray(value, dtype=dtype)
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def bound_file(value, base):
    """Resolve one generated asset dependency and verify its hash."""
    path = (base / value["path"]).resolve()
    if sha256(path) != value["sha256"]:
        raise ValueError("Generation evidence changed: " + str(path))
    return path


def model_binding(model, base):
    """Bind the model configuration to its checkpoint files."""
    repo = (base / model["repo"]).resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", model["revision"]) or revision != model["revision"]:
        raise ValueError("SAM 3D Objects checkout does not match the requested revision")
    # Local patches must be explicit; they cannot hide behind a git revision.
    patch = subprocess.check_output(["git", "-C", str(repo), "diff", "HEAD", "--binary"])
    import hashlib

    patch_hash = hashlib.sha256(patch).hexdigest()
    if patch and model.get("patch_sha256") != patch_hash:
        raise ValueError("Declare the SAM 3D Objects local patch SHA256")
    weights = (base / model["checkpoint_dir"]).resolve()
    config = (weights / model["config"]).resolve()
    if not config.is_relative_to(weights):
        raise ValueError("Model config must belong to checkpoint_dir")
    paths = sorted(
        p
        for p in weights.rglob("*")
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json", ".pt", ".pth", ".ckpt", ".safetensors"}
    )
    if config not in paths or not any(p.suffix in {".pt", ".pth", ".ckpt", ".safetensors"} for p in paths):
        raise ValueError("Provide model configuration and local checkpoint files")
    return dict(
        repo=str(repo),
        revision=revision,
        config=str(config),
        patch_sha256=patch_hash,
        weights_sha256={str(p): sha256(p) for p in paths},
        entrypoint_sha256=sha256(repo / "notebook/inference.py"),
    )


def load_model(binding):
    """Load the optional mesh generator."""
    if not os.environ.get("CONDA_PREFIX"):
        raise RuntimeError(
            "SAM 3D notebook requires CONDA_PREFIX; launch with scripts/run_sam3d.sh PYTHON CUDA_TOOLKIT_PREFIX ..."
        )
    if (
        os.environ.get("CUDA_HOME")
        and Path(os.environ["CUDA_HOME"]).resolve() != Path(os.environ["CONDA_PREFIX"]).resolve()
    ):
        raise RuntimeError(
            "SAM 3D would overwrite CUDA_HOME from CONDA_PREFIX; explicitly align them with scripts/run_sam3d.sh"
        )
    path = Path(binding["repo"]) / "notebook/inference.py"
    sys.path.insert(0, str(Path(binding["repo"]).resolve()))
    import sam3d_objects

    if not Path(sam3d_objects.__file__).resolve().is_relative_to(Path(binding["repo"]).resolve()):
        raise ValueError("Loaded SAM 3D Objects package differs from the declared checkout")
    spec = importlib.util.spec_from_file_location("ego_external_sam3d_inference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Inference(binding["config"], compile=False)


def scale_binding(settings, cfg, base):
    """Only one uniform scale, justified by at least two independent fit videos."""
    if not settings.get("scale_fit"):
        return None
    path = bound_file(settings["scale_fit"], base)
    report = read_json(path)
    if report.get("status", "complete") != "complete":
        raise ValueError("Scale fit is incomplete or failed")
    if any(sha256(p) != h for p, h in report.get("source_sha256", {}).items()):
        raise ValueError("Scale-fit source evidence changed")
    scale = report.get("metres_per_unit")
    if (
        report.get("schema") != "ego_sim.object_scale_fit.v1"
        or not isinstance(scale, (int, float))
        or isinstance(scale, bool)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Invalid uniform object scale fit")
    videos = {v["id"]: v for v in cfg["videos"]}
    sequences = set()
    video_hashes = set()
    observations = report.get("observations", [])
    for row in observations:
        video = videos.get(row["episode"])
        if not video or video["split"] != "fit" or row.get("held_out", False):
            raise ValueError("Only fitting frames may constrain generated mesh scale")
        if not np.isfinite(row["residual_m"]) or not row.get("stationary_on_support"):
            raise ValueError("Scale fit needs stationary support observations and finite residuals")
        sequences.add(video.get("source_sequence", video["sha256"]))
        video_hashes.add(video["sha256"])
    if len(sequences) < 2 or len(video_hashes) < 2:
        raise ValueError("Scale fit requires two independent fitting recordings")
    if not re.fullmatch("[0-9a-f]{64}", str(report.get("raw_geometry_sha256", ""))):
        raise ValueError("Scale fit must bind the unscaled generated geometry")
    result = dict(
        path=str(path),
        sha256=sha256(path),
        metres_per_unit=float(scale),
        observations=observations,
        raw_geometry_sha256=report["raw_geometry_sha256"],
    )
    if report.get("raw_to_asset"):
        result["raw_to_asset"] = report["raw_to_asset"]
    return result


def generate(request, output):
    """Generate a local object mesh and record its provenance."""
    request, output = Path(request).resolve(), Path(output).resolve()
    cfg = read_json(request)
    base = request.parent
    settings = cfg["generation"]
    identity = settings["id"]
    if cfg.get("schema") != "ego_sim.asset_generation.v1":
        raise ValueError("Expected ego_sim.asset_generation.v1")
    if not isinstance(identity, str) or Path(identity).name != identity or identity in {"", ".", ".."}:
        raise ValueError("Invalid generated asset ID")
    if settings.get("provenance", "completion_prior") != "completion_prior":
        raise ValueError("Generated meshes must remain completion_prior")
    seed = settings["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Provide an integer seed in [0, 2**32)")
    ids = [v["id"] for v in cfg["videos"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate generation video IDs")
    videos = {v["id"]: v for v in cfg["videos"]}
    source = settings["image"]
    if source["episode"] not in videos or videos[source["episode"]]["split"] != "fit" or source.get("held_out", False):
        raise ValueError("Asset generation requires a fitting, non-evaluation source frame")
    if (
        not isinstance(source["source_frame"], int)
        or isinstance(source["source_frame"], bool)
        or source["source_frame"] < 0
    ):
        raise ValueError("Provide the original source frame index")
    video = bound_file(videos[source["episode"]], base)
    image_path = bound_file(source, base)
    mask_path = bound_file(settings["mask"], base)
    image = np.asarray(Image.open(image_path).convert("RGB"))
    raw_mask = np.asarray(Image.open(mask_path).convert("L"))
    if raw_mask.shape != image.shape[:2] or not np.isin(raw_mask, [0, 1, 255]).all() or not raw_mask.any():
        raise ValueError("Generation needs a nonempty binary mask in original source pixels")
    scale = scale_binding(settings, cfg, base)
    binding = model_binding(settings["model"], base)
    # Do not place outputs beneath evidence, or overwrite an earlier generation.
    if any(
        p.is_relative_to(output) for p in [request, video, image_path, mask_path, *map(Path, binding["weights_sha256"])]
    ):
        raise ValueError("Generation output must be separate from source evidence")
    output.mkdir(parents=True, exist_ok=False)
    sources = {str(p): sha256(p) for p in [request, video, image_path, mask_path]}
    report = dict(
        schema="ego_sim.asset_generation_result.v1",
        status="running",
        id=identity,
        provenance="completion_prior",
        source_sha256=sources,
        seed=seed,
        model=binding,
        runtime_environment=dict(
            python=sys.executable, conda_prefix=os.environ.get("CONDA_PREFIX"), cuda_home=os.environ.get("CUDA_HOME")
        ),
        source_episode=source["episode"],
        source_frame=source["source_frame"],
        scale_fit=scale,
        coordinate_frame="upstream GLB local; no predicted camera/world layout applied",
        upstream_mesh_to_glb_rotation=[[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        units="metres" if scale else "model_units",
        metric_scale_measured=False,
        collision_geometry_generated=False,
        reconstruction_accepted=False,
    )
    receipt = output / f"{identity}.generation.json"
    write_json(receipt, report)
    try:
        prediction = load_model(binding)(image, raw_mask > 0, seed=seed)
        mesh = prediction.get("glb")
        if mesh is None or not hasattr(mesh, "vertices") or not hasattr(mesh, "export"):
            raise ValueError("SAM 3D Objects returned no exportable GLB mesh")
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(faces) or not np.isfinite(vertices).all():
            raise ValueError("SAM 3D Objects returned invalid mesh geometry")
        report["raw_bounds"] = np.stack([vertices.min(0), vertices.max(0)]).tolist()
        report["raw_size"] = np.ptp(vertices, axis=0).tolist()
        report["raw_geometry_sha256"] = geometry_digest(vertices, faces)
        if scale and scale["raw_geometry_sha256"] != report["raw_geometry_sha256"]:
            raise ValueError("Scale fit belongs to different generated geometry")
        # Layout estimates are provenance only, not a calibrated world transform.
        report["predicted_layout"] = {}
        for key in ["scale", "rotation", "translation"]:
            if key in prediction:
                value = prediction[key]
                value = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
                if not np.isfinite(value).all():
                    raise ValueError("Nonfinite predicted layout")
                report["predicted_layout"][key] = value.tolist()
        mesh = mesh.copy()
        if scale:
            if scale.get("raw_to_asset"):
                mesh.apply_transform(np.asarray(scale["raw_to_asset"]["matrix"]))
                report.update(
                    raw_to_asset=scale["raw_to_asset"], coordinate_frame="z-up, bounding-box centered, metres"
                )
            else:
                mesh.apply_scale(scale["metres_per_unit"])
        path = output / f"{identity}.glb"
        mesh.export(str(path))
        if any(sha256(p) != h for p, h in sources.items()) or model_binding(settings["model"], base) != binding:
            raise ValueError("Generation inputs changed during inference")
        if scale and sha256(scale["path"]) != scale["sha256"]:
            raise ValueError("Scale evidence changed during generation")
        report.update(
            status="complete",
            mesh=path.name,
            mesh_sha256=sha256(path),
            size=np.ptp(np.asarray(mesh.vertices), axis=0).tolist(),
            triangles=len(faces),
        )
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(receipt, report)
    return report


def validate_generated_import(source, asset):
    """A raw generated GLB is not silently accepted as an observed metric mesh."""
    source = Path(source)
    receipt = source.with_suffix(".generation.json")
    if not receipt.exists():
        return
    report = read_json(receipt)
    if report.get("status") != "complete" or report.get("mesh_sha256") != sha256(source):
        raise ValueError("Generated mesh receipt is incomplete or changed")
    if report.get("units") != "metres" or not report.get("scale_fit"):
        raise ValueError("Generated mesh needs a supported uniform scale before metric asset import")
    scale = report["scale_fit"]
    if sha256(scale["path"]) != scale["sha256"]:
        raise ValueError("Generated mesh scale evidence changed")
    evidence = read_json(scale["path"])
    if evidence.get("status", "complete") != "complete" or evidence.get("raw_geometry_sha256") != report.get(
        "raw_geometry_sha256"
    ):
        raise ValueError("Generated mesh scale evidence is failed or belongs to another geometry")
    if any(sha256(p) != h for p, h in evidence.get("source_sha256", {}).items()):
        raise ValueError("Generated mesh scale source evidence changed")
    if asset["provenance"] != "completion_prior":
        raise ValueError("Generated mesh must remain completion_prior")
