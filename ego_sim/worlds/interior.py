"""Reusable room assemblies for agent-authored worlds. All lengths in metres."""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz

from .builder import Body, rgba, vec


def texture(world, out, name, pixels, repeat=(1, 1)):
    Image.fromarray(pixels).save(out / (name + ".png"))
    ET.SubElement(world.asset, "texture", name=name, type="2d", file=name + ".png")
    ET.SubElement(
        world.asset, "material", name=name, texture=name, texrepeat=vec(repeat), specular=".04", shininess=".15"
    )


def mesh(world, body, out, name, vertices, faces, uv=None, **attrs):
    """MuJoCo binary mesh. Keep collision hulls independent of surface topology."""
    with (out / (name + ".msh")).open("xb") as stream:
        np.array([len(vertices), 0, 0 if uv is None else len(uv), len(faces)], "<i4").tofile(stream)
        np.asarray(vertices, "<f4").tofile(stream)
        if uv is not None:
            np.asarray(uv, "<f4").tofile(stream)
        np.asarray(faces, "<i4").tofile(stream)
    ET.SubElement(
        world.asset, "mesh", name=name, file=name + ".msh", inertia="convex" if attrs["group"] == "3" else "shell"
    )
    ET.SubElement(body.node, "geom", name=name, type="mesh", mesh=name, **attrs)


def asset(world, out, name, path, pose, dynamic=None, color=None):
    part = world.body(name)
    part.node.attrib.pop("euler")
    part.node.set("pos", vec(pose[:3, 3]))
    part.node.set("quat", vec(Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)))
    a = read_npz(path)
    pieces = sorted(k for k in a if k.startswith("collision_vertices_"))
    if dynamic:
        if not pieces:
            raise ValueError("Movable asset requires collision geometry")
        part.free(name + "-joint")
    style = {"rgba": rgba(color or "#adb4bf")}
    uv = None
    if not color and "texture" in a and "uv" in a:
        texture(world, out, name, a["texture"][::-1])
        uv = a["uv"]
        style = dict(material=name)
    mesh(
        world,
        part,
        out,
        name,
        a["vertices"],
        a["faces"],
        uv,
        group="1",
        mass="0",
        contype="0",
        conaffinity="0",
        **style,
    )
    for key in pieces:
        i = key.split("_")[-1]
        mesh(
            world,
            part,
            out,
            f"{name}-solid-{i}",
            a[key],
            a["collision_faces_" + i],
            group="3",
            rgba="0 0 0 0",
            mass=str((dynamic or 1) / len(pieces)),
        )
    return part


def office_seat(body, p):
    """Shell with curved horizontal ribs, upholstered seat, paired arms and casters."""
    w, d, h = p["size"]
    seat = p["seat"]
    c, edge, metal = p["colors"]
    body.box("seat-core", (0, 0, seat - 0.035), (w * 0.89, d * 0.88, 0.056), c)
    for j in range(13):
        y = (j - 6) * d * 0.067
        body.box(
            f"pad-{j}",
            (0, y, seat - 0.009 - 0.01 * (j / 6) ** 2),
            (w * (0.9 - 0.055 * (j / 6) ** 4), d * 0.069, 0.023),
            edge,
            collision=False,
        )
    for sign in [-1, 1]:
        x = sign * w * 0.45
        for k in [-1, 1]:
            wheel = (x, k * d * 0.49, 0.033)
            body.cyl(f"wheel-{sign}-{k}", wheel, 0.033, 0.028, c, axis="x")
            body.cyl(f"cap-{sign}-{k}", wheel, 0.013, 0.031, metal, axis="x", collision=False)
            body.rod(f"strut-{sign}-{k}", wheel, (x * 0.83, k * d * 0.34, seat - 0.028), 0.014, metal)
        body.rod(f"arm-{sign}", (x * 0.91, 0.035, seat - 0.035), (x, 0.025, seat + 0.167), 0.012, metal)
        body.box(f"rest-{sign}", (x, -0.012, seat + 0.172), (0.039, d * 0.53, 0.025), c)
        body.rod(f"post-{sign}", (x * 0.81, d * 0.34, seat - 0.04), (x * 0.88, d * 0.405, h - 0.047), 0.014, metal)
    for k in range(9):
        a = (k - 4) / 4
        x = w * 0.43 * a
        y = d * 0.48 - p["bow"] * a * a
        width = w * 0.111
        yaw = math.atan(-2 * p["bow"] * a / (w * 0.43))
        bottom = seat + 0.11 + 0.03 * a * a
        top = h - 0.026 * a * a
        body.box(f"back-{k}", (x, y, (bottom + top) / 2), (width, 0.028, top - bottom), c, yaw=yaw)
        for j in range(11):
            body.box(
                f"rib-{k}-{j}",
                (x, y + 0.015, bottom + (j + 0.5) * (top - bottom) / 11),
                (width, 0.005, 0.004),
                edge,
                yaw=yaw,
                collision=False,
            )


def desk(body, size, color, frame):
    x, y, h = size
    body.box("slab", (0, 0, h - 0.018), (x, y, 0.036), color)
    for i in [-1, 1]:
        for j in [-1, 1]:
            body.box(
                f"leg-{i}-{j}",
                (i * (x / 2 - 0.055), j * (y / 2 - 0.06), (h - 0.036) / 2),
                (0.038, 0.038, h - 0.036),
                frame,
            )


def pattern(world, out, p, frames):
    """Generate a repeatable weave/wood grain from declared material priors."""
    if p["texture"] == "patch":
        im = frames[p["capture"]]
        corners = np.array(p["quad"], np.float32)
        if not ((corners >= 0) & (corners < im.shape[1::-1])).all():
            raise ValueError("Invalid texture crop")
        warp = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [127, 0], [127, 127], [0, 127]]))
        patch = cv2.warpPerspective(im, warp, (128, 128))
        tile = np.concatenate([patch, patch[::-1]])
        texture(world, out, p["name"], np.hstack([tile, tile[:, ::-1]]), p.get("repeat", [1, 1]))
        return
    rng = np.random.default_rng(42)
    grain = rng.standard_normal((512, 512)).astype("f")
    if p["texture"] == "wood":
        grain = cv2.GaussianBlur(grain, (1, 91), 20) * 29 + grain * 1.3
    else:
        grain = grain * 6 + cv2.GaussianBlur(grain, (5, 41), 9) * 55
    pix = np.array(list(bytes.fromhex(p["color"].lstrip("#"))))
    texture(world, out, p["name"], np.clip(pix + grain[:, :, None], 0, 255).astype("uint8"), p.get("repeat", [1, 1]))


def components(world, out, spec, frames):
    """Compose editable assemblies using local, right-handed coordinates."""
    for p in spec:
        name = p["name"]
        parent = world
        if "attach" in p:
            node = next(b for b in world.node.iter("body") if b.get("name") == p["attach"])
            parent = Body(node)
        part = parent.body(name, p["pos"], p.get("yaw", 0), group=p.get("group", 1))
        kind = p.get("kind", "parts")
        if kind == "seat":
            office_seat(part, p)
        elif kind == "desk":
            desk(part, p["size"], p["color"], p["frame"])
        elif kind == "grid":
            nx, ny = p["count"]
            sx, sy = p["step"]
            w, d, h = p["size"]
            for i in range(nx):
                for j in range(ny):
                    part.box(
                        f"{name}-{i}-{j}",
                        (i * sx, j * sy, 0),
                        (w, d, h),
                        p["colors"][(i + j) % len(p["colors"])],
                        collision=p.get("collision", False),
                    )
        elif kind == "panel":
            if p.get("texture"):
                pattern(world, out, p, frames)
            part.box(
                name,
                (0, 0, 0),
                p["size"],
                p["color"],
                material=name if p.get("texture") else None,
                collision=p.get("collision", True),
            )
        elif kind != "parts":
            raise ValueError(kind)
        for index, item in enumerate(p.get("parts", [])):
            pos, size, color, *extras = item
            options = extras[0] if extras else {}
            for n in range(options.get("count", 1)):
                center = np.asarray(pos) + np.asarray(options.get("step", [0, 0, 0])) * n
                kw = dict(collision=options.get("collision", True), yaw=options.get("yaw", 0))
                key = f"{name}-part-{index}-{n}"
                if len(size) == 3:
                    part.box(key, center, size, color, **kw)
                else:
                    part.cyl(key, center, *size, color, axis=options.get("axis", "z"), **kw)


def hinged_panel(world, p):
    panel = world.body(p["name"], p["pos"])
    panel.hinge(p["name"], p["axis"], p["limits"], p.get("damping", 0.15))
    panel.box(p["name"], p["center"], p["size"], p["color"], mass=p["mass"])
