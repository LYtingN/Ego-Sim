"""Combine model inventory and import probes for one installation tier."""

import sys
from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import read_json, sha256
from ego_sim.workflow.models import status
from ego_sim.workflow.runtime import MODULES, probe, resolve_runtimes

ACCESS = {
    "MANO": "Request the hand model at https://mano.is.tue.mpg.de/ and follow its terms.",
    "SAM 3": "Request gated access at https://huggingface.co/facebook/sam3 and follow docs/object_model_adapters.md.",
}
INSTALL = {
    "sim_python": "Follow the quick start in docs/guide.md to install the sim extra and Mesa EGL.",
    "hand_python": "Install the contact extra with CPU Torch and set hand_python to that interpreter.",
    "vision_python": "Install the geometry extra and segmentation dependencies from docs/installation.md.",
    "photo_python": "Install pinned Pi4 and FlexGEMM on the CUDA inference host.",
    "motion_python": "Install the motion extra and pinned EgoHSI3R with compatible TorchVision.",
    "depth_python": "Install the patched MoGe checkout and point depth_python to that environment.",
}
SIM = [*MODULES["sim_python"], "torch", "scipy", "numpy", "PIL", "cv2", "imageio_ffmpeg", "ego_sim"]


def stages(tier, backend):
    """Specify model and source requirements for the default route of each tier."""
    if tier == "synthetic":
        return [("synthetic transfer", "sim_python", [], [])]
    masks = ["SAM 3"] if backend == "sam3" else ["GroundingDINO", "SAM2"]
    if tier == "public":
        rows = [
            ("HOT3D import", "hand_python", ["MANO"], ["hand_tracking_toolkit"]),
            ("HOT3D masks", "vision_python", ["SAM2"], ["sam2"]),
        ]
    elif tier == "own":
        rows = [
            ("photo geometry", "photo_python", ["Pi4"], ["Pi4"]),
            ("segmentation", "vision_python", masks, [] if backend == "sam3" else ["sam2"]),
            ("depth", "depth_python", ["MoGe-3"], ["MoGe"]),
            ("motion", "motion_python", ["EgoHSI3R", "MANO"], ["EgoHSI3R"]),
        ]
    else:
        raise ValueError("Unknown installation tier")
    return rows + [
        ("native review and replay", "sim_python", [], []),
        ("surface contact", "hand_python", ["MANO"], ["DexAgent"]),
    ]


def public_inputs():
    """Check pinned HOT3D files by digest without decoding them."""
    manifest = read_json(ROOT / "examples/public-loco/hot3d-source.json")
    missing = []
    for row in manifest["files"]:
        path = ROOT / manifest["destination"] / row["path"]
        if not path.is_file() or sha256(path) != row["sha256"]:
            missing.append(str(path))
    return missing, manifest["license_url"]


def check(tier, config, profile=None, backend="grounded_sam2"):
    """Report stage blockers without running models or accepting licensing terms."""
    if backend == "sam3" and tier != "own":
        raise ValueError("Optional SAM 3 is only available with --preflight own")
    if profile is None and tier != "synthetic":
        profile = ROOT / (
            "examples/public-loco/runtimes.json" if tier == "public" else "examples/contact-pipeline/runtimes.json"
        )
    interpreters = (
        resolve_runtimes({"runtimes": str(profile.resolve())}, Path.cwd())
        if profile
        else {"sim_python": sys.executable}
    )
    entries = stages(tier, backend)
    roles = {role: interpreters[role] for _, role, _, _ in entries if role in interpreters}
    modules = dict(MODULES, sim_python=SIM, hand_python=[*SIM, "smplx"], depth_python=["torch", "cv2", "moge"])
    if tier == "public":
        modules["hand_python"].append("av")
        modules["vision_python"] = ["torch", "torchvision", "sam2", "cv2", "numpy", "trimesh"]
    probes = probe(roles, segmentation_backend=backend, modules_by_role=modules)
    inventory = {r["name"]: r for r in status(config)["components"]} if any(row[2] for row in entries) else {}
    rows = []
    for label, role, weights, sources in entries:
        details = next((r for r in probes["runtimes"] if role in r["roles"]), None)
        errors = []
        todo = []
        access = []
        if details is None:
            errors.append(f"Missing runtime key {role}")
        else:
            required = modules[role]
            if role == "vision_python" and backend == "sam3":
                required = [m for m in required if m not in ("sam2", "transformers")] + ["sam3"]
            if "imports" not in details:
                errors.extend(details["errors"])
            else:
                for module in required:
                    item = details["imports"][module]
                    if not item["ok"]:
                        errors.append(module + ": " + item["error"])
                if role == "photo_python" and not details.get("cuda_available"):
                    errors.append("Pi4 inference requires CUDA")
        if errors:
            if tier == "public":
                todo.append(
                    "Follow examples/public-loco/hot3d/README.md for .venv-map (geometry and SAM2) "
                    "and .venv-interaction-cpu (contact,captures)."
                )
            else:
                todo.append(INSTALL[role])
        for name in weights:
            if name in ACCESS:
                access.append(ACCESS[name])
            component = inventory.get(name)
            if not component or not component["available"]:
                errors.extend((component or {}).get("missing") or [f"Missing model inventory for {name}"])
                todo.append(
                    f"Install {name} in the paths specified by configs/model-stack.json per docs/installation.md."
                )
        for source in sources:
            if not (ROOT / "third_party" / source).is_dir():
                errors.append("Missing third_party/" + source)
                todo.append(f"Install the pinned {source} checkout per docs/installation.md or the linked example.")
        if label == "HOT3D import":
            missing, license_url = public_inputs()
            access.append("Review HOT3D terms at " + license_url)
            errors.extend(missing)
            if missing:
                todo.append("Follow examples/public-loco/hot3d/README.md to fetch and verify the pinned files.")
        rows.append(
            dict(
                stage=label,
                role=role,
                python=interpreters.get(role),
                models=weights,
                access=access,
                ready=not errors,
                errors=errors,
                actions=todo,
            )
        )
    return dict(
        tier=tier,
        ready=all(r["ready"] for r in rows),
        stages=rows,
        models_loaded=False,
        scope="Imports, file inventory and declared requirements only. No license, driver or execution certification.",
    )
