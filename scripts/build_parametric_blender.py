"""Blender entrypoint: blender -b --python this_file -- blueprint.json output_dir.

No pip packages are required in Blender beyond its bundled NumPy. The input
blueprint is emitted by ego_sim.geometry.parametric; all paths are explicit.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ego_sim.geometry.assets import MATERIALS, pack_asset


def material(part, reference=None):
    """Create the configured Blender material."""
    name = part.get("material", "white")
    color = part.get("color", MATERIALS[name])
    mat = bpy.data.materials.new(part["name"])
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.6
    bsdf.inputs["Metallic"].default_value = 0.55 if name in ("metal", "silver") else 0.0
    if reference is not None:
        image = bpy.data.images.new("observed_can_label", width=reference.shape[1], height=reference.shape[0])
        rgba = np.ones((*reference.shape[:2], 4), np.float32)
        rgba[..., :3] = reference / 255.0
        image.pixels.foreach_set(rgba[::-1].ravel())
        image.pack()
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def create_part(part, root):
    """Build one procedural part under the asset root."""
    size = part["size"]
    reference = part.get("texture_source")
    tex = None
    if reference:
        with np.load(reference) as a:
            v, f, uv, tex = [a[k].copy() for k in ("vertices", "faces", "uv", "texture")]
        v *= np.array([size[0], size[0], size[1] / 2]) / np.max(np.abs(v), axis=0)
        mesh = bpy.data.meshes.new(part["name"])
        mesh.from_pydata(v.tolist(), [], f.tolist())
        mesh.update()
        obj = bpy.data.objects.new(part["name"], mesh)
        bpy.context.collection.objects.link(obj)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
    else:
        if part["shape"] == "box":
            bpy.ops.mesh.primitive_cube_add(size=1)
            obj = bpy.context.object
            obj.scale = size
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        elif part["shape"] == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=size[0], depth=size[1])
            obj = bpy.context.object
        elif part["shape"] == "torus":
            bpy.ops.mesh.primitive_torus_add(
                major_segments=48, minor_segments=12, major_radius=size[0], minor_radius=size[1]
            )
            obj = bpy.context.object
        else:
            raise ValueError(part["shape"])
    obj.name = root.name + "/" + part["name"]
    obj.parent = root
    obj.location = part["position"]
    obj.rotation_euler = part["rotation"]
    obj.scale = part.get("scale", [1, 1, 1])
    obj.data.materials.append(material(part, tex))
    if part.get("bevel", 0):
        modifier = obj.modifiers.new("editable_edge_radius", "BEVEL")
        modifier.width = part["bevel"]
        modifier.segments = 3
    obj["collision_part"] = bool(part["collision"])
    obj["source_shape"] = part["shape"]
    obj.hide_render = not part.get("visible", True)
    if obj.hide_render:
        obj.hide_set(True)
    return obj


def evaluated_mesh(obj, part):
    """Extract evaluated mesh geometry and texture coordinates."""
    deps = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(deps)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        v = np.array([obj.matrix_local @ p.co for p in mesh.vertices])
        faces = np.array([t.vertices[:] for t in mesh.loop_triangles], np.int32)
        if part.get("texture_source"):
            uv = np.array([[mesh.uv_layers.active.data[i].uv[:] for i in t.loops] for t in mesh.loop_triangles])
            with np.load(part["texture_source"]) as a:
                texture = a["texture"].copy()
        else:
            uv = np.full((len(faces), 3, 2), 0.5)
            color = part.get("color", MATERIALS[part.get("material", "white")])
            texture = np.full((8, 8, 3), np.rint(np.array(color) * 255), np.uint8)
        return dict(
            vertices=v[faces].reshape(-1, 3),
            faces=np.arange(len(faces) * 3).reshape(-1, 3),
            uv=uv.reshape(-1, 2),
            texture=texture,
        )
    finally:
        evaluated.to_mesh_clear()


def main(blueprint, output):
    """Build all assets in the supplied Blender blueprint."""
    data = json.loads(Path(blueprint).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    records = []
    for asset in data["assets"]:
        root = bpy.data.objects.new(asset["id"], None)
        bpy.context.collection.objects.link(root)
        root["parameters_json"] = json.dumps(asset.get("parameters", {}))
        root["evidence"] = asset["evidence"]
        children = [create_part(p, root) for p in asset["parts"]]
        bpy.context.view_layer.update()
        meshes = [evaluated_mesh(obj, part) for obj, part in zip(children, asset["parts"], strict=False)]
        arrays = pack_asset(asset["parts"], meshes)
        np.savez_compressed(output / (asset["id"] + ".npz"), **arrays)
        bpy.ops.object.select_all(action="DESELECT")
        root.select_set(True)
        for obj, p in zip(children, asset["parts"], strict=False):
            if p.get("visible", True):
                obj.select_set(True)
        bpy.context.view_layer.objects.active = root
        world = root.matrix_world.copy()
        root.matrix_world = Matrix.Identity(4)
        bpy.context.view_layer.update()
        bpy.ops.export_scene.gltf(
            filepath=str(output / (asset["id"] + ".glb")), export_format="GLB", use_selection=True
        )
        root.matrix_world = world
        bpy.context.view_layer.update()
        records.append(
            dict(
                id=asset["id"],
                vertices=len(arrays["vertices"]),
                triangles=len(arrays["faces"]),
                parts=len(children),
                collision_parts=sum(p["collision"] for p in asset["parts"]),
            )
        )
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))
    (output / "blender-export.json").write_text(
        json.dumps(
            dict(
                backend="blender",
                blender_executed=True,
                version=bpy.app.version_string,
                blueprint=str(Path(blueprint).resolve()),
                assets=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    main(*args)
