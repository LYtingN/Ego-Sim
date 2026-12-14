"""Editable part blueprints shared by Blender and the CPU diagnostic exporter.

Object dimensions/poses belong to a scene recipe, never to this module. Hidden
structure and dynamics are priors; a closed mesh does not make them observations."""

from pathlib import Path

import numpy as np

MATERIALS = {
    "white": [0.88, 0.87, 0.84],
    "metal": [0.62, 0.65, 0.66],
    "black": [0.055, 0.06, 0.065],
    "rubber": [0.025, 0.025, 0.028],
    "silver": [0.73, 0.75, 0.76],
    "floor": [0.36, 0.37, 0.37],
    "fabric": [0.075, 0.08, 0.085],
}


def export_glb(mesh, path):
    """Export the textured asset as a binary glTF file."""
    import trimesh
    from PIL import Image

    visual = trimesh.visual.texture.TextureVisuals(uv=mesh["uv"], image=Image.fromarray(mesh["texture"]))
    trimesh.Trimesh(mesh["vertices"], mesh["faces"], visual=visual, process=False).export(path)


def parts_for(asset):
    """Local +Z up; table origin at top center, chair origin at floor center."""
    from scipy.spatial.transform import Rotation

    p = asset.get("parameters", {})
    parts = []

    def add(name, shape, position, size, material, rotation=(0, 0, 0), collision=True, **extra):
        parts.append(
            dict(
                name=name,
                shape=shape,
                position=list(position),
                size=list(size),
                rotation=list(rotation),
                material=material,
                collision=collision,
                **extra,
            )
        )

    def box(name, pos, size, mat="white", bevel=0.003):
        add(name, "box", pos, size, mat, bevel=bevel)

    def rod(name, a, b, radius, mat="metal"):
        a, b = np.asarray(a), np.asarray(b)
        axis = b - a
        length = np.linalg.norm(axis)
        if length <= 0:
            raise ValueError("Zero-length rod")
        # A proper rotation maps the primitive cylinder's Z axis onto the rod.
        z = axis / length
        x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(z, x), z])
        add(name, "cylinder", (a + b) / 2, [radius, length], mat, Rotation.from_matrix(R).as_euler("xyz").tolist())

    kind = asset["kind"]
    if kind == "compound":
        return asset["parts"]
    if kind == "training_table":
        L, D, H = p["length"], p["depth"], p["height"]
        t = p["top_thickness"]
        box("top", [0, 0, -t / 2], [L, D, t], bevel=0.005)
        box("underside_rail", [0, 0, -t - 0.028], [L * 0.85, 0.055, 0.056])
        box("modesty_panel", [0, D * p["panel_offset"], -t - 0.10], [L * 0.84, 0.012, 0.18])
        for i, x in enumerate([-L * p["leg_inset"], L * p["leg_inset"]]):
            rod(f"column_{i}", [x, 0, -H + 0.09], [x, 0, -t - 0.035], p["leg_radius"], "white")
            for j, s in enumerate([-1, 1]):
                y = D * 0.43 * s
                rod(f"foot_{i}_{j}", [x, 0, -H + 0.09], [x, y, -H + 0.045], 0.017, "white")
                rod(f"caster_fork_{i}_{j}", [x, y, -H + 0.035], [x, y, -H + 0.065], 0.010)
                add(f"wheel_{i}_{j}", "cylinder", [x, y, -H + 0.028], [0.028, 0.021], "rubber", [np.pi / 2, 0, 0])
    elif kind == "caster_chair":
        W, D, seat, top = p["width"], p["depth"], p["seat_height"], p["back_height"]
        box("seat", [0, 0, seat - 0.025], [W, D, 0.05], "black", 0.035)
        # The back is a solid approximation of the observed mesh fabric.
        box("back_frame", [0, -D * 0.43, (top + seat + 0.10) / 2], [W * 0.96, 0.032, top - seat - 0.10], "black", 0.018)
        for i in range(14):
            z = seat + 0.13 + (top - seat - 0.16) * i / 13
            box(f"back_rib_{i}", [0, -D * 0.43 - 0.019, z], [W * 0.87, 0.006, 0.004], "fabric", 0.001)
        for i, sx in enumerate([-1, 1]):
            for j, sy in enumerate([-1, 1]):
                start = [sx * W * 0.44, sy * D * 0.35, seat - 0.025]
                foot = [sx * W * 0.53, sy * D * 0.60, 0.035]
                rod(f"leg_{i}_{j}", start, foot, p["tube_radius"])
                add(
                    f"wheel_{i}_{j}", "cylinder", [foot[0], foot[1], 0.026], [0.026, 0.022], "rubber", [np.pi / 2, 0, 0]
                )
            rod(
                f"back_post_{i}",
                [sx * W * 0.47, -D * 0.40, seat - 0.03],
                [sx * W * 0.47, -D * 0.47, top - 0.10],
                p["tube_radius"],
            )
            rod(
                f"arm_post_{i}",
                [sx * W * 0.49, -D * 0.18, seat],
                [sx * W * 0.49, -D * 0.18, seat + 0.19],
                p["tube_radius"],
            )
            box(f"arm_pad_{i}", [sx * W * 0.50, 0, seat + 0.20], [0.055, D * 0.65, 0.025], "black", 0.012)
    elif kind == "food_can":
        r, h, rim = p["radius"], p["height"], p["rim_radius"]
        # Texture source is optional and scales with the editable dimensions.
        add(
            "body",
            "cylinder",
            [0, 0, 0],
            [r - rim * 0.30, h - 2 * rim],
            "silver",
            collision=False,
            texture_source=asset.get("texture_source"),
        )
        for name, sign in [("top", 1), ("bottom", -1)]:
            z = sign * (h / 2 - rim)
            add(name + "_lid", "cylinder", [0, 0, z], [r - rim, rim], "silver", collision=False)
            add(name + "_rim", "torus", [0, 0, z], [r - rim, rim], "silver", collision=False)
        if p.get("pull_tab", False):
            # Assumed detail, not a recovered articulation or an opening lid.
            add(
                "pull_tab",
                "torus",
                [0, r * 0.15, h / 2 - rim * 0.1],
                [r * 0.20, rim * 0.65],
                "silver",
                collision=False,
                scale=[1, 1.6, 0.45],
            )
        add("collision_envelope", "cylinder", [0, 0, 0], [r, h], "silver", visible=False)
    elif kind == "floor":
        box("floor", [0, 0, -p["thickness"] / 2], [p["length"], p["depth"], p["thickness"]], "floor", 0)
    else:
        raise ValueError(f"Unsupported parametric asset kind: {kind}")
    return parts


def part_mesh(part):
    """CPU preview geometry. Blender applies its own bevel modifiers separately."""
    import trimesh
    from scipy.spatial.transform import Rotation

    shape, size = part["shape"], part["size"]
    reference = part.get("texture_source")
    if reference:
        with np.load(reference) as a:
            v, f, uv, texture = [a[k].copy() for k in ("vertices", "faces", "uv", "texture")]
        half = np.max(np.abs(v), axis=0)
        v *= np.array([size[0], size[0], size[1] / 2]) / half
    else:
        if shape == "box":
            mesh = trimesh.creation.box(extents=size)
        elif shape == "cylinder":
            mesh = trimesh.creation.cylinder(radius=size[0], height=size[1], sections=64)
        elif shape == "torus":
            mesh = trimesh.creation.torus(size[0], size[1], major_sections=48, minor_sections=12)
        else:
            raise ValueError(shape)
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        color = part.get("color", MATERIALS.get(part.get("material", "white")))
        texture = np.full((8, 8, 3), np.rint(np.array(color) * 255), np.uint8)
        uv = np.full((len(v), 2), 0.5)
    v = v * np.array(part.get("scale", [1, 1, 1]))
    v = v @ Rotation.from_euler("xyz", part["rotation"]).as_matrix().T + part["position"]
    return dict(vertices=v, faces=f, uv=uv, texture=texture)


def pack_asset(parts, meshes):
    """Combine materials into one atlas; keep each convex collision part separate."""
    visible = [(p, m) for p, m in zip(parts, meshes, strict=False) if p.get("visible", True)]
    H = max(m["texture"].shape[0] for _, m in visible)
    W = sum(m["texture"].shape[1] + 4 for _, m in visible)
    atlas = np.zeros((H, W, 3), np.uint8)
    vertices = []
    faces = []
    texcoords = []
    x = n = 0
    for _p, m in visible:
        tex = m["texture"]
        h, w = tex.shape[:2]
        # Two-pixel gutters prevent material bleeding on small palette entries.
        atlas[:h, x : x + w + 4] = np.pad(tex, ((0, 0), (2, 2), (0, 0)), mode="edge")
        uv = m["uv"].copy()
        uv[:, 0] = (x + 2 + uv[:, 0] * w) / W
        uv[:, 1] = 1 - (1 - uv[:, 1]) * h / H
        vertices.append(m["vertices"])
        faces.append(m["faces"] + n)
        texcoords.append(uv)
        n += len(m["vertices"])
        x += w + 4
    data = dict(
        vertices=np.concatenate(vertices).astype("float32"),
        faces=np.concatenate(faces).astype("int32"),
        uv=np.concatenate(texcoords).astype("float32"),
        texture=atlas,
    )
    index = 0
    for p, m in zip(parts, meshes, strict=False):
        if p["collision"]:
            if p["shape"] == "torus":
                raise ValueError("A concave torus cannot be one convex collider")
            data[f"collision_vertices_{index}"] = m["vertices"].astype("float32")
            data[f"collision_faces_{index}"] = m["faces"].astype("int32")
            index += 1
    if not index:
        raise ValueError("Asset has no collision geometry")
    return data


def export_preview(asset, folder):
    """Pack procedural parts and independent collision meshes for CPU preview."""
    parts = parts_for(asset)
    meshes = [part_mesh(p) for p in parts]
    data = pack_asset(parts, meshes)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{asset['id']}.npz", **data)
    export_glb(data, str(folder / f"{asset['id']}.glb"))
    return {
        "backend": "cpu_parametric_preview",
        "blender_executed": False,
        "parts": len(parts),
        "collision_parts": sum(p["collision"] for p in parts),
        "triangles": len(data["faces"]),
        "bevels_applied": False,
    }
