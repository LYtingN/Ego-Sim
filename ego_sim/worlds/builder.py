"""Small MJCF authoring primitives. Lengths are full extents in metres, angles radians."""

import math
import xml.etree.ElementTree as ET


def vec(values):
    values = tuple(values)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("non-finite coordinate")
    return " ".join(f"{v:.10g}" for v in values)


def rgba(color):
    if not isinstance(color, str):
        return vec(color)
    c = bytes.fromhex(color.removeprefix("#"))
    if len(c) not in (3, 4):
        raise ValueError(color)
    return vec(v / 255 for v in (c + b"\xff" if len(c) == 3 else c))


class Body:
    def __init__(self, node, group=1):
        self.node = node
        self.group = group

    def body(self, name, pos=(0, 0, 0), yaw=0, *, group=None, euler=None):
        node = ET.SubElement(self.node, "body", name=name, pos=vec(pos), euler=vec(euler or (0, 0, yaw)))
        return Body(node, self.group if group is None else group)

    def hinge(self, name, axis=(0, 0, 1), limits=(0, 1.6), damping=0.3, friction=0.05):
        self._joint("hinge", name, axis, limits, damping, friction)

    def slide(self, name, axis=(0, -1, 0), limits=(0, 0.3), damping=1, friction=0.25):
        self._joint("slide", name, axis, limits, damping, friction)

    def _joint(self, kind, name, axis, limits, damping, friction):
        if limits[0] >= limits[1]:
            raise ValueError(name)
        ET.SubElement(
            self.node,
            "joint",
            type=kind,
            name=name,
            axis=vec(axis),
            range=vec(limits),
            limited="true",
            damping=str(damping),
            frictionloss=str(friction),
        )

    def free(self, name):
        ET.SubElement(self.node, "freejoint", name=name)

    def _solid(
        self,
        name,
        kind,
        pos,
        size,
        color,
        *,
        collision=True,
        mass=None,
        yaw=0,
        euler=None,
        ends=None,
        material=None,
        friction=None,
    ):
        if min(size) <= 0 or (mass is not None and (mass < 0 or not collision)):
            raise ValueError(name)
        shape = dict(type=kind, size=vec(size))
        if ends:
            shape["fromto"] = vec(ends)
        else:
            shape.update(pos=vec(pos), euler=vec(euler or (0, 0, yaw)))
        view = dict(material=material) if material else dict(rgba=rgba(color))
        ET.SubElement(
            self.node, "geom", name=name, **shape, **view, group=str(self.group), mass="0", contype="0", conaffinity="0"
        )
        if collision:
            attr = {} if mass is None else dict(mass=str(mass))
            if friction is not None:
                attr.update(friction=vec(friction))
            ET.SubElement(self.node, "geom", name=name + "__collision", **shape, group="3", rgba="0 0 0 0", **attr)

    def box(self, name, pos, size, color, **kw):
        self._solid(name, "box", pos, [v / 2 for v in size], color, **kw)

    def cyl(self, name, pos, radius, height, color, *, axis="z", **kw):
        if axis != "z":
            kw["euler"] = {"x": (0, math.pi / 2, 0), "y": (math.pi / 2, 0, 0)}[axis]
        self._solid(name, "cylinder", pos, [radius, height / 2], color, **kw)

    def sphere(self, name, pos, radius, color, **kw):
        self._solid(name, "sphere", pos, [radius], color, **kw)

    def rod(self, name, start, end, radius, color, **kw):
        self._solid(name, "cylinder", (), [radius], color, ends=(*start, *end), **kw)


class World(Body):
    def __init__(self, name="agent-world"):
        self.root = ET.Element("mujoco", model=name)
        ET.SubElement(self.root, "compiler", angle="radian", inertiafromgeom="auto")
        ET.SubElement(
            self.root, "option", timestep="0.002", gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic"
        )
        v = ET.SubElement(self.root, "visual")
        ET.SubElement(v, "global", offwidth="1280", offheight="720")
        ET.SubElement(v, "map", znear=".001", zfar="8")
        ET.SubElement(v, "headlight", ambient=".53 .53 .55", diffuse=".28 .28 .28", specular=".08 .08 .08")
        self.asset = ET.SubElement(self.root, "asset")
        super().__init__(ET.SubElement(self.root, "worldbody"))
        ET.SubElement(
            self.node,
            "light",
            name="diffuse",
            pos="0 0 5",
            dir="0.2 -0.25 -1",
            type="directional",
            castshadow="false",
            diffuse=".30 .30 .28",
            specular=".01 .01 .01",
        )

    def xml(self):
        ET.indent(self.root)
        return ET.tostring(self.root, encoding="unicode")
