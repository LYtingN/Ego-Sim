"""Prepare arbitrary rigid meshes with CoACD and import them into mjlab.

Each convex component remains a separate MuJoCo geom. Combining all components
into one collision mesh would fill concavities again and invalidate contacts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def visual_mesh(arrays):
    """Restore the visual appearance carried by an NPZ mesh for model input."""
    import trimesh

    if ("uv" in arrays) != ("texture" in arrays):
        raise ValueError("Supply both UVs and texture, or neither")
    kwargs = {}
    if "vertex_colors" in arrays:
        colors = np.asarray(arrays["vertex_colors"])
        if colors.shape not in {(len(arrays["vertices"]), 3), (len(arrays["vertices"]), 4)} or colors.dtype != np.uint8:
            raise ValueError("Vertex colors must be RGB or RGBA uint8 with one row per vertex")
        kwargs["vertex_colors"] = colors.copy()
    if "texture" in arrays:
        from PIL import Image

        uv, texture = np.asarray(arrays["uv"]), np.asarray(arrays["texture"])
        if (
            uv.shape != (len(arrays["vertices"]), 2)
            or not np.isfinite(uv).all()
            or texture.ndim != 3
            or texture.shape[2] != 3
            or min(texture.shape[:2]) < 1
            or texture.dtype != np.uint8
        ):
            raise ValueError("Mesh assets require finite vertex UVs and an RGB uint8 texture")
        kwargs.pop("vertex_colors", None)
        kwargs["visual"] = trimesh.visual.texture.TextureVisuals(uv=uv.copy(), image=Image.fromarray(texture))
    return trimesh.Trimesh(arrays["vertices"], arrays["faces"], process=False, **kwargs)


def prepare(source, output, scale=1.0, threshold=0.03):
    """Prepare convex collision geometry separately from the visual mesh."""
    import coacd
    import trimesh

    source_arrays = None
    if source.suffix == ".npz":
        source_arrays = dict(np.load(source, allow_pickle=False))
        mesh = visual_mesh(source_arrays)
    else:
        mesh = trimesh.load(str(source), force="mesh", process=False)
    mesh.apply_scale(scale)
    if not np.isfinite(mesh.vertices).all() or len(mesh.faces) < 4:
        raise ValueError("Expected a finite rigid mesh with at least four faces")
    coacd.set_log_level("warn")
    collision_source = mesh.copy()
    collision_source.merge_vertices()
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(collision_source.vertices), np.asarray(collision_source.faces)),
        threshold=threshold,
        seed=0,
        max_convex_hull=64,
    )
    values = {"vertices": np.asarray(mesh.vertices, dtype=np.float32), "faces": np.asarray(mesh.faces, dtype=np.int32)}
    if source_arrays:
        values.update({k: source_arrays[k] for k in ("uv", "texture", "vertex_colors") if k in source_arrays})
    elif mesh.visual.kind == "vertex":
        values["vertex_colors"] = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8).copy()
    for i, (vertices, faces) in enumerate(parts):
        values[f"collision_vertices_{i}"] = vertices
        values[f"collision_faces_{i}"] = faces
    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        material = getattr(mesh.visual, "material", None)
        image = getattr(material, "image", None)
        if image is None:
            image = getattr(material, "baseColorTexture", None)
        if image is not None:
            values["uv"] = mesh.visual.uv
            values["texture"] = np.asarray(image.convert("RGB"))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **values)
    report = {
        "source": str(source.resolve()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scale": scale,
        "collision_backend": "CoACD",
        "convex_parts": len(parts),
        "threshold": threshold,
        "metric_scale_measured": False,
        "watertight_source": bool(collision_source.is_watertight),
        "vertex_colored": "vertex_colors" in values,
        "textured": "texture" in values,
        "unobserved_volume": "CoACD collision approximation; not independently measured",
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def mesh_spec(obj, fixed=False):
    """Asset paths resolve relative to scene.json before this function is called."""
    import mujoco

    with np.load(obj["asset_npz"]) as asset:
        arrays = dict(asset)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="rigid")
    if not fixed:
        body.add_freejoint(name="free")
    kwargs = {}
    if "uv" in arrays:
        kwargs.update(usertexcoord=arrays["uv"].ravel(), userfacetexcoord=arrays["faces"].ravel())
    group = 5 if fixed or obj.get("trajectory") else 1
    if not obj.get("collision_only", False):
        spec.add_mesh(
            name="visual",
            uservert=arrays["vertices"].ravel(),
            userface=arrays["faces"].ravel(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
            **kwargs,
        )
        default_rgba = [1.0, 1.0, 1.0, 1.0] if "texture" in arrays else [0.65, 0.65, 0.65, 1.0]
        mat = spec.add_material(name="surface", rgba=obj.get("rgba", default_rgba), specular=0.05)
        mat.emission = obj.get("material_emission", 0.0)
        if "texture" in arrays and "uv" in arrays:
            rgb = arrays["texture"]
            spec.add_texture(
                name="rgb",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                width=rgb.shape[1],
                height=rgb.shape[0],
                nchannel=3,
                data=rgb[::-1].ravel(),
            )
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "rgb"
        body.add_geom(
            name="visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="visual",
            material="surface",
            contype=0,
            conaffinity=0,
            mass=0,
            group=group,
        )
    ids = sorted(int(k.removeprefix("collision_vertices_")) for k in arrays if k.startswith("collision_vertices_"))
    if not ids:
        raise ValueError("Missing convex collision parts; prepare the asset with CoACD first")
    from scipy.spatial import ConvexHull

    volumes = np.array([ConvexHull(arrays[f"collision_vertices_{i}"]).volume for i in ids])
    masses = obj.get("mass_kg", 1.0) * volumes / volumes.sum()
    for index, i in enumerate(ids):
        name = f"collision_{i}"
        spec.add_mesh(
            name=name,
            uservert=arrays[f"collision_vertices_{i}"].ravel(),
            userface=arrays[f"collision_faces_{i}"].ravel(),
        )
        body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=name,
            rgba=(0, 0, 0, 0),
            mass=masses[index],
            friction=(obj.get("friction", 0.7), 0.005, 0.0001),
            contype=6 if fixed else 1,
            conaffinity=1 if fixed else (3 if obj.get("trajectory") else 2),
            group=group,
            solref=obj.get("solref", (0.004, 1)),
            solimp=(0.95, 0.99, 0.001, 0.5, 2),
        )
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.mesh, args.output, args.scale)))
