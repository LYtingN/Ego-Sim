"""Build local assets from parts, meshes or scene-bound image observations."""

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ego_sim import ROOT
from ego_sim.geometry.assets import export_preview, parts_for
from ego_sim.io import read_json, read_npz, sha256, write_json


def validate_asset(asset):
    """Validate the geometry, evidence and material declarations."""
    identity = asset["id"]
    if not isinstance(identity, str) or not identity or Path(identity).name != identity or identity in {".", ".."}:
        raise ValueError("Invalid asset ID")
    if asset.get("provenance") not in {"observed_fit", "completion_prior"} or not asset.get("evidence"):
        raise ValueError("Each asset requires provenance and source evidence")
    if (
        not np.isfinite([asset.get("mass_kg", 1), asset.get("friction", 0.6)]).all()
        or asset.get("mass_kg", 1) <= 0
        or asset.get("friction", 0.6) < 0
    ):
        raise ValueError("Asset mass must be positive and friction nonnegative")
    if asset["kind"] == "reconstruction":
        if (
            Path(asset.get("source", "")).suffix.lower() != ".npz"
            or len(asset.get("reconstruction", {}).get("observations", [])) < 2
        ):
            raise ValueError("Object reconstruction requires a local NPZ prior and at least two fitting observations")
        return
    if asset["kind"] == "mesh":
        if not asset.get("source") or Path(asset["source"]).suffix.lower() not in {".npz", ".glb", ".ply", ".stl"}:
            raise ValueError("Mesh assets require an NPZ, GLB, PLY or STL source in metre units")
        return
    parts = parts_for(asset)
    if not parts or len({p["name"] for p in parts}) != len(parts):
        raise ValueError("Declare unique nonempty parts")
    for part in parts:
        if (
            part["shape"] not in {"box", "cylinder", "torus"}
            or len(part["size"]) != (3 if part["shape"] == "box" else 2)
            or len(part["position"]) != 3
            or len(part["rotation"]) != 3
            or not np.isfinite([*part["size"], *part["position"], *part["rotation"]]).all()
            or min(part["size"]) <= 0
        ):
            raise ValueError("Invalid asset part geometry")
        scale = np.asarray(part.get("scale", [1, 1, 1]), float)
        if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Positive part scale required")
        if "color" in part:
            color = np.asarray(part["color"], float)
            if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
                raise ValueError("Part colors must be finite RGB in [0, 1]")
        if not isinstance(part.get("collision"), bool):
            raise ValueError("Declare collision participation per part")


def mesh_summary(path):
    """Check visual and collision arrays and summarize their bounds."""
    data = read_npz(path)
    colliders = sorted(k.removeprefix("collision_vertices_") for k in data if k.startswith("collision_vertices_"))
    if not colliders or set(colliders) != {str(i) for i in range(len(colliders))}:
        raise ValueError("Mesh assets require numbered convex collision parts")
    for vertex_key, face_key in [
        ("vertices", "faces"),
        *[(f"collision_vertices_{i}", f"collision_faces_{i}") for i in colliders],
    ]:
        v, f = data[vertex_key], data[face_key]
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or len(v) < 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError("Invalid mesh vertices or triangle indices")
        if vertex_key != "vertices":
            import trimesh

            mesh = trimesh.Trimesh(v, f, process=True)
            if not mesh.is_watertight or not mesh.is_convex:
                raise ValueError("Collision parts must be closed and convex")
    if ("uv" in data) != ("texture" in data):
        raise ValueError("Supply both UVs and texture, or neither")
    if "vertex_colors" in data:
        colors = data["vertex_colors"]
        if colors.shape not in {(len(data["vertices"]), 3), (len(data["vertices"]), 4)} or colors.dtype != np.uint8:
            raise ValueError("Vertex colors must be RGB or RGBA uint8 with one row per vertex")
    if "texture" in data:
        uv, tex = data["uv"], data["texture"]
        if (
            uv.shape != (len(data["vertices"]), 2)
            or not np.isfinite(uv).all()
            or tex.ndim != 3
            or tex.shape[2] != 3
            or min(tex.shape[:2]) < 1
            or tex.dtype != np.uint8
        ):
            raise ValueError("Mesh assets require finite vertex UVs and an RGB uint8 texture")
    return dict(
        size_m=np.ptp(data["vertices"], axis=0).tolist(),
        triangles=len(data["faces"]),
        collision_parts=len(colliders),
        textured="texture" in data,
        vertex_colored="vertex_colors" in data,
    )


def build(parameters, output, backend=None, blender=None):
    """Build the requested assets and write their evidence receipts."""
    settings = parameters.get("assembly", parameters)
    assets = settings["assets"]
    backend = backend or settings.get("backend", "preview")
    blender = blender or settings.get("blender")
    if backend not in {"preview", "blender"}:
        raise ValueError("Select preview or blender explicitly")
    if not assets or len({a["id"] for a in assets}) != len(assets):
        raise ValueError("Declare unique nonempty assets")
    for asset in assets:
        validate_asset(asset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "parameters.json", dict(assets=assets, backend=backend))
    folder = output / "assets"
    procedural = [a for a in assets if a["kind"] not in {"mesh", "reconstruction"}]
    reports = {}
    blueprint = output / "blueprint.json"
    write_json(blueprint, dict(assets=[dict(a, parts=parts_for(a)) for a in procedural]))
    if procedural and backend == "blender":
        executable = blender or shutil.which("blender")
        if not executable:
            raise FileNotFoundError("Blender is required; no preview fallback")
        with (output / "blender.log").open("w") as log:
            subprocess.run(
                [
                    str(executable),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(ROOT / "scripts/build_parametric_blender.py"),
                    "--",
                    str(blueprint.resolve()),
                    str(folder.resolve()),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        receipt = read_json(folder / "blender-export.json")
        if not receipt["blender_executed"]:
            raise RuntimeError("Missing Blender execution receipt")
        reports = {r["id"]: dict(r, backend="blender", blender_version=receipt["version"]) for r in receipt["assets"]}
    folder.mkdir(exist_ok=True)
    rows = []
    for asset in assets:
        identity = asset["id"]
        target = folder / f"{identity}.npz"
        if asset["kind"] == "reconstruction":
            from ego_sim.geometry.object_reconstruction import reconstruct

            mesh_summary(Path(asset["source"]))
            reports[identity] = reconstruct(parameters, asset, target)
        elif asset["kind"] == "mesh":
            source = Path(asset["source"])
            from ego_sim.geometry.generation import validate_generated_import

            validate_generated_import(source, asset)
            if source.suffix.lower() == ".npz":
                mesh_summary(source)
                shutil.copy2(source, target)
                collision = None
            else:
                from ego_sim.geometry.collision import prepare

                collision = prepare(source, target)
            reports[identity] = dict(backend="import", source_sha256=sha256(source), collision_preparation=collision)
        elif backend == "preview":
            reports[identity] = export_preview(asset, folder)
        rows.append(
            dict(
                reports[identity],
                id=identity,
                provenance=asset["provenance"],
                evidence=asset["evidence"],
                path=f"assets/{identity}.npz",
                sha256=sha256(target),
                **mesh_summary(target),
            )
        )
    report = dict(assets=rows, parameters_sha256=sha256(output / "parameters.json"), declared_assets_built=True)
    write_json(output / "build.json", report)
    return report


def main():
    """Dispatch the asset preparation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("request", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["preview", "blender"])
    p.add_argument("--blender")
    p = sub.add_parser("generate")
    p.add_argument("request", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("scale")
    p.add_argument("request", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        from ego_sim.geometry.generation import generate

        generate(args.request, args.output)
        return
    if args.command == "scale":
        from ego_sim.geometry.object_scale import scale_mesh

        scale_mesh(args.request, args.output)
        return
    cfg = read_json(args.request)
    settings = cfg.get("assembly", cfg)
    for asset in settings["assets"]:
        for item in [asset, *asset.get("parts", [])]:
            for key in ["source", "texture_source"]:
                if item.get(key):
                    item[key] = str((args.request.resolve().parent / item[key]).resolve())
        if asset.get("reconstruction"):
            from ego_sim.geometry.object_reconstruction import resolve_inputs

            resolve_inputs(asset, lambda p: str((args.request.resolve().parent / p).resolve()))
    if cfg.get("baseline_scene"):
        cfg["baseline_scene"] = str((args.request.resolve().parent / cfg["baseline_scene"]).resolve())
    build(cfg, args.output, args.backend, args.blender)


if __name__ == "__main__":
    main()
