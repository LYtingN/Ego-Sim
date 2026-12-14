"""Resolve shared runtime paths and probe imports without loading models."""

import json
import os
import subprocess

from ego_sim.io import read_json

MODULES = {
    "vision_python": ["numpy", "scipy", "av", "cv2", "trimesh", "torch", "torchvision", "transformers", "sam2"],
    "photo_python": ["torch", "flex_gemm"],
    "motion_python": [
        "torch",
        "torchvision",
        "transformers",
        "ultralytics",
        "smplx",
        "roma",
        "einops",
        "dill",
        "omegaconf",
        "timm",
        "accelerate",
    ],
    "hand_python": ["torch", "smplx", "scipy", "mujoco"],
    "depth_python": ["torch", "cv2"],
    "pose_python": ["torch", "trimesh", "cv2", "nvdiffrast", "pytorch3d", "warp"],
    "sim_python": ["mujoco", "mjlab", "trimesh", "coacd"],
    "appearance_python": ["torch", "gsplat", "mujoco", "mjlab"],
}


def resolve_runtimes(cfg, base):
    """Resolve executable paths from a profile or inline mapping."""
    values = cfg["runtimes"]
    if isinstance(values, str):
        profile = (base / values).resolve()
        cfg["runtime_profile"] = str(profile)
        values, base = read_json(profile), profile.parent
    if not isinstance(values, dict) or any(not isinstance(v, str) or not v for v in values.values()):
        raise ValueError("runtimes must be an executable-path mapping or a JSON file containing one")
    cfg["runtimes"] = {k: os.path.abspath(base / v) for k, v in values.items()}
    return cfg["runtimes"]


def probe(runtimes, require_photo_cuda=True, segmentation_backend="grounded_sam2", *, modules_by_role=None):
    """Probe runtime modules without loading inference models."""
    if segmentation_backend not in {"grounded_sam2", "sam3"}:
        raise ValueError("Unknown segmentation backend")
    required = MODULES if modules_by_role is None else modules_by_role
    groups = {}
    for role, executable in runtimes.items():
        groups.setdefault(executable, []).append(role)
    rows = []
    code = """import importlib, json, sys
result = {'imports': {}}
for name in json.loads(sys.argv[1]):
    try:
        module = importlib.import_module(name)
        result['imports'][name] = {'ok': True, 'version': getattr(module, '__version__', None)}
        if name == 'torch': result['cuda_available'] = module.cuda.is_available()
    except Exception as exc:
        result['imports'][name] = {'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)}
print('EGO_RUNTIME_JSON=' + json.dumps(result))
"""
    for executable, roles in groups.items():
        modules = sorted({name for role in roles for name in required.get(role, [])})
        if segmentation_backend == "sam3" and "vision_python" in roles:
            modules = sorted(
                {
                    name
                    for role in roles
                    for name in (
                        [m for m in required.get(role, []) if m not in {"sam2", "transformers"}] + ["sam3"]
                        if role == "vision_python"
                        else required.get(role, [])
                    )
                }
            )
        # Load Torch before native collision extensions that register conflicting symbols.
        if "torch" in modules:
            modules.remove("torch")
            modules.insert(0, "torch")
        row = dict(python=executable, roles=roles, ready=False)
        try:
            result = subprocess.run(
                [executable, "-c", code, json.dumps(modules)],
                capture_output=True,
                text=True,
                timeout=60,
                env=dict(
                    os.environ,
                    PYTHONDONTWRITEBYTECODE="1",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    MPLCONFIGDIR="/tmp/ego-mpl",
                    YOLO_CONFIG_DIR="/tmp/ego-yolo",
                ),
            )
            if result.returncode:
                raise RuntimeError(result.stderr[-1500:])
            report = next(
                line.split("=", 1)[1]
                for line in reversed(result.stdout.splitlines())
                if line.startswith("EGO_RUNTIME_JSON=")
            )
            row.update(json.loads(report))
            row["errors"] = [f"{name}: {value['error']}" for name, value in row["imports"].items() if not value["ok"]]
            if require_photo_cuda and "photo_python" in roles and not row.get("cuda_available"):
                row["errors"].append(
                    "Pi4 requires a working CUDA device; CPU meshing only supports verified cached inference"
                )
            if "appearance_python" in roles and not row.get("cuda_available"):
                row["errors"].append("Gaussian appearance requires a working CUDA device")
            row["ready"] = not row["errors"]
        except (OSError, subprocess.SubprocessError, RuntimeError, StopIteration, ValueError) as exc:
            row["errors"] = [f"{type(exc).__name__}: {exc}"]
        rows.append(row)
    return dict(
        ready=all(row["ready"] for row in rows),
        runtimes=rows,
        models_loaded=False,
        scope="Import and device checks only; model inference and rendering are not certified",
    )
