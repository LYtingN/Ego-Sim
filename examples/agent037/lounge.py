"""Close-range lounge details for the second RGB interpretation of Aura 037.

The sofa fronts, bag rims, rail ends and shirt shoulders are triangulated from
the fit views. Cushions, folds, bag contents, ornamentation and invisible sides
are procedural completions. Textiles and carried props are visual references,
not rigid colliders or a simulation of cloth.
"""

import xml.etree.ElementTree as ET
from math import cos, pi, sin

import numpy as np
from scipy.spatial import ConvexHull

from ego_sim.worlds.builder import rgba, vec

from .furniture import chair, desk, rack, robot_arm, screen, sofa

BLACK = "#16141c"
IVORY = "#fffaf2"


def _remove(w, *names):
    for node in list(w.node):
        if node.get("name", "").removesuffix("__collision") in names:
            w.node.remove(node)


def _path(body, name, points, radius, color):
    for i, (a, b) in enumerate(zip(points, points[1:], strict=False)):
        body.rod(name + str(i), a, b, radius, color, collision=False)


def _mesh(w, b, name, pos, color, xyz, faces, euler=(0, 0, 0)):
    # Inline meshes keep the scene self-contained for offscreen validation.
    ET.SubElement(
        w.asset,
        "mesh",
        name=name,
        vertex=vec(np.round(xyz, 6).ravel()),
        face=" ".join(str(i) for i in np.asarray(faces).ravel()),
        smoothnormal="true",
    )
    ET.SubElement(
        b.node,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        group="1",
        pos=vec(pos),
        euler=vec(euler),
        rgba=rgba(color),
        mass="0",
        contype="0",
        conaffinity="0",
    )


def _puff(w, b, name, p, size, color, euler=(0, 0, 0), power=0.34):
    """Superellipsoid in place of sharp planar cushion edges."""

    def curve(x):
        return np.sign(x) * np.abs(np.round(x, 10)) ** power

    a, h = np.meshgrid(np.linspace(0, 2 * pi, 24, endpoint=False), np.linspace(-pi / 2, pi / 2, 13))
    pts = np.stack([curve(np.cos(h) * np.cos(a)), curve(np.cos(h) * np.sin(a)), curve(np.sin(h))], axis=-1)
    points = np.unique(pts.reshape(-1, 3), axis=0) * np.asarray(size) * 0.5
    faces = ConvexHull(points).simplices
    v = points[faces]
    inward = np.sum(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * v[:, 0], axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    _mesh(w, b, name, p, color, points, faces, euler)


def _panel(w, b, name, f, color):
    # Front grid normals point along local -Y. Duplicate and seal the back
    # with 6 mm seam thickness to avoid single-sided fabric disappearing.
    m, n = 25, 13
    xyz = np.array([f(i / (m - 1) * 2 - 1, j / (n - 1)) for j in range(n) for i in range(m)])
    count = m * n
    faces = []
    for j in range(n - 1):
        for i in range(m - 1):
            k = i + m * j
            faces.extend([(k, k + m, k + 1), (k + m, k + m + 1, k + 1)])
    faces.extend((c + count, b1 + count, a + count) for a, b1, c in faces.copy())
    ring = (
        list(range(0, count, m))
        + list(range(count - m + 1, count))
        + list(range(count - m - 1, 0, -m))
        + list(range(m - 2, -1, -1))
    )
    for a, c in zip(ring, ring[1:], strict=False):
        faces.extend([(a, c + count, c), (a, a + count, c + count)])
    _mesh(w, b, name, (0, 0, 0), color, np.vstack([xyz, xyz + [0, 0.006, 0]]), faces)


def _top(w, b, name, color):
    def field(u, v):
        shoulder = 0.033 * max(0.0, (abs(u) - 0.55) / 0.45)
        neck = 0.052 * max(0.0, 1 - (u / 0.55) ** 2)
        drop = (shoulder + neck) * (1 - v) + v * (0.703 + 0.004 * cos(8 * u))
        depth = 0.003 * sin(u * 12 + v * 5) + 0.002 * cos(23 * u - 4 * v) + 0.004 * cos(5 * u) * v
        return u * (0.164 - 0.021 * sin(pi * v)), depth, -drop

    _panel(w, b, name, field, color)
    for s in (-1, 1):

        def sleeve(u, v, s=s):
            return (s * (0.15 + 0.047 * sin(3 * v)) + 0.028 * u, 0.013 + 0.01 * sin(v * 4 + u), -0.034 - 0.659 * v)

        _panel(w, b, name + f"_arm{s}", sleeve, color)
    _path(
        b,
        name + "_collar",
        [(x, -0.001, -0.052 * (1 - (x / 0.09) ** 2)) for x in np.linspace(-0.09, 0.09, 13)],
        0.006,
        BLACK,
    )


def _garments(w):
    # Rail endpoints and front-facing shoulder corners, 145/155/160/165.
    _remove(w, "linen", "shirt", *(f"hanger{i}" for i in range(4)))
    rack(w, "linen", -5.425, 1.652, pi - 0.133, clothes=True, width=1.13)
    for i in range(3):
        c = w.body(f"loop{i}", pos=(-5.23 - 0.069 * i, 1.626 + 0.009 * i, 1.62), yaw=1.704)
        hook = [(0.032 * cos(t), 0, 0.032 * sin(t)) for t in np.linspace(2.95, -1.61, 9)]
        _path(
            c,
            f"hook{i}_",
            [*hook, (0, 0, -0.103), (-0.197, 0, -0.192), (0.197, 0, -0.192), (0, 0, -0.103)],
            0.005,
            BLACK,
        )
        if i:
            _top(w, c.body(f"coat{i}", pos=(0, 0, -0.125)), f"knit{i}", ["", "#171a28", "#777781"][i])
    shirt = w.body("henley", pos=(-5.221, 1.65, 1.385), yaw=1.704)
    _top(w, shirt, "shirt", "#b56080")
    rim = [(x, 0.001, -0.044 * (1 - (x / 0.09) ** 2)) for x in np.linspace(-0.09, 0.09, 17)]
    _path(shirt, "trim", rim, 0.005, IVORY)
    shirt.box("placket", (0.011, -0.005, -0.091), (0.026, 0.004, 0.078), "#3b3145", collision=False)
    for i in range(3):
        shirt.cyl(f"stud{i}", (-0.002, -0.009, -0.065 - 0.021 * i), 0.004, 0.002, "#c89c6f", axis="y", collision=False)


def _seats(w):
    # White seat top near z=.40, grey seat z=.43, from 240/245/250/270/275/280.
    _remove(w, "pearl", "slate", "sofa_package0", "sofa_package1", "ottoman")
    for name, x, y, yaw, width, gray in [
        ("pearl", -8.413, 1.585, pi / 2 + 0.018, 1.428, False),
        ("slate", -7.027, 0.265, pi - 0.049, 1.814, True),
    ]:
        b = sofa(w, name, x, y, yaw, width=width, gray=gray, extras=False)
        tone = "#a2a0a5" if gray else "#f0e5d9"
        for child in list(b.node):
            key = child.get("name")
            if not key.endswith("__collision") and any(k in key for k in ("_seat", "_arm", "_edge", "_back", "_round")):
                b.node.remove(child)
        for s in (-1, 1):
            tag = f"{name}_{s}"
            dx = s * width / 4
            _puff(w, b, tag + "_seat", (dx, -0.09, 0.35), (width / 2 - 0.004, 0.684, 0.16), tone, power=0.25)
            _puff(w, b, tag + "_arm", (s * (width / 2 - 0.083), -0.089, 0.57), (0.166, 0.55, 0.139), tone)
            for i, (cy, cz) in enumerate(((0.253, 0.567), (0.303, 0.856))):
                _puff(
                    w, b, f"{tag}_back{i}", (dx, cy, cz), (width / 2 - 0.003, 0.231, 0.30), tone, (-0.118, 0, 0), 0.30
                )
    _puff(w, w, "ottoman", (-7.023, 1.025, 0.145), (0.51, 0.34, 0.29), "#3c363f", (0, -0.17, -1.1), power=0.8)
    w.cyl("ottoman_base", (-7.023, 1.025, 0.128), 0.143, 0.226, "#352f37")
    throws = [
        ("linen", (-6.695, 0.336, 0.716), (0.396, 0.14, 0.407), "#d9d9da", (0.39, -0.07, 0.10)),
        ("suede", (-7.049, 0.289, 0.61), (0.31, 0.13, 0.337), "#714d39", (0.205, -0.19, 0.065)),
        ("lemon", (-7.512, 0.348, 0.492), (0.342, 0.306, 0.124), "#ffe797", (0.01, 0.035, -0.081)),
        ("pink", (-6.636, 0.525, 0.495), (0.401, 0.32, 0.148), "#f3e0d7", (0.09, -0.05, -0.27)),
        ("hem", (-6.732, 0.706, 0.377), (0.184, 0.138, 0.407), "#f0dcd1", (0.46, -0.06, -0.38)),
        ("drape", (-6.673, 0.019, 0.871), (0.376, 0.255, 0.341), IVORY, (0.21, -0.04, -0.12)),
    ]
    for tag, p, size, tone, e in throws:
        _puff(w, w, tag + "_pillow", p, size, tone, e, 0.44)
    _puff(w, w, "round_pillow", (-7.521, 0.183, 0.707), (0.27, 0.135, 0.287), "#193252", (0.14, 0, 0.16), 0.86)
    for j in range(19):
        u = j / 18
        w.sphere(
            f"garland{j}",
            (-7.542 + 0.041 * sin(j * 2), 0.023 + 0.241 * u, 1.032 - 0.184 * u**2),
            0.023,
            ("#faedf0", "#e77583", "#eeafb6")[j % 3],
            collision=False,
        )
    toy = w.body("plush", pos=(-7.783, 0.543, 0.56), yaw=pi - 0.14)
    for tag, p, size in [
        ("head", (0, -0.081, 0), (0.246, 0.214, 0.196)),
        ("belly", (0, 0.052, 0.096), (0.212, 0.26, 0.217)),
        ("tail", (0, 0.206, 0.16), (0.148, 0.204, 0.169)),
        ("muzzle", (0, -0.128, -0.042), (0.135, 0.175, 0.115)),
    ]:
        _puff(w, toy, "teddy_" + tag, p, size, IVORY, power=0.86)
    for s in [-1, 1]:
        toy.sphere(f"teddy_eye{s}", (0.038 * s, -0.171, 0.04), 0.013, BLACK, collision=False)
        toy.sphere(f"teddy_paw{s}", (0.101 * s, 0.018, 0.122), 0.054, IVORY, collision=False)
        toy.sphere(f"teddy_ear{s}", (0.10 * s, -0.059, 0.052), 0.045, IVORY, collision=False)
    toy.sphere("teddy_nose", (0, -0.203, -0.005), 0.013, BLACK, collision=False)
    for s in [-1, 1]:
        toy.sphere(f"ribbon{s}", (0.083 + 0.019 * s, -0.074, 0.096), 0.021, "#b62946", collision=False)


def _bags(w):
    # The shopping bag and paper rolls from 245, 270, 275 and 280.
    b = w.body("bag", pos=(-8.373, 1.74, 0.43), yaw=1.674)
    b.box("bag_inside", (0, 0, 0.095), (0.183, 0.266, 0.19), "#263043")
    for s in (-1, 1):
        b.box(f"bag_wall{s}", (0.094 * s, 0, 0.115), (0.005, 0.268, 0.23), "#324128")
        b.box(f"bag_fold{s}", (0, 0.136 * s, 0.115), (0.19, 0.004, 0.23), "#33452a")
        path = [
            (0.094 * s * (1 - 0.75 * sin(t)), 0.068 * cos(t), 0.222 + 0.022 * sin(t)) for t in np.linspace(0, pi, 15)
        ]
        _path(b, f"bag_loop{s}_", path, 0.002, BLACK)
    rolls = w.body("rolls", pos=(-8.411, 1.971, 0.535), yaw=1.67)
    for i in range(4):
        x = 0.048 * (1 if i % 2 else -1)
        y = 0.048 * (1 if i // 2 else -1)
        _puff(w, rolls, f"roll{i}", (x, y, 0), (0.097, 0.097, 0.21), "#fafbff", power=0.391)
        rolls.cyl(f"roll_eye{i}", (x, y, 0.106), 0.014, 0.003, "#b2b3bb", collision=False)
        for j, c in enumerate(("#312878", "#efb832", "#b5355b", "#194776")):
            rolls.cyl(
                f"roll_band{i}_{j}",
                (x, y, (-0.078, -0.024, 0.019, 0.032)[j]),
                0.052,
                (0.024, 0.044, 0.012, 0.009)[j],
                c,
                collision=False,
            )
    handle = [(0.079 * cos(t), 0, 0.102 + 0.062 * sin(t)) for t in np.linspace(0, pi, 11)]
    _path(rolls, "handle_", handle, 0.006, "#f1f2fa")


def decorate(w, out):
    _garments(w)
    _seats(w)
    _bags(w)
    _benches(w)
    _nook(w)
    _extras(w)


def _benches(w):
    # Back-projected table corners and chair seat silhouettes in 155, 182, 185, 235 and 310.
    for j in range(2):
        _remove(w, *(k + str(j) for k in ("table", "arm", "armB", "wheelchair", "notes")), f"chair{j}_0", f"chair{j}_1")
    h = 0.735
    desk(w, "table0", -4.893, 3.139, width=1.43, depth=0.722, height=h)
    for i, x in enumerate([-4.698, -5.235]):
        chair(w, f"chair0_{i}", x, 2.49, pi - 0.11)
        chair(w, f"oc_{i}", x + 0.032 + 0.06 * (1 - 2 * i), 3.88, 0, office=True)
    # Markers and teal-banded cards next to the little inspection arms.
    for i, (x, y, a) in enumerate([(-4.66, 3.18, -0.4), (-4.541, 2.93, -0.38)]):
        card = w.body(f"card{i}", (x, y, h + 0.001), yaw=a)
        card.box(f"id{i}", (0, 0, 0), (0.117, 0.163, 0.002), IVORY, collision=False)
        for s in (-1, 1):
            card.box(f"idbar{i}_{s}", (0.049 * s, 0, 0.0015), (0.016, 0.162, 0.001), "#6fc6d4", collision=False)
        card.box(f"idred{i}", (0.019, -0.029, 0.002), (0.017, 0.062, 0.002), "#b65e77", collision=False)
    for i, c in enumerate(["#0c6d86", "#38474c", "#aa2733", "#147679"]):
        x, y, a = -4.544 + 0.018 * i, 3.193 + 0.018 * i, 2.43 - i * 0.13
        _path(w, f"pen{i}", [(x, y, h + 0.006), (x + 0.099 * cos(a), y + 0.099 * sin(a), h + 0.006)], 0.006, IVORY)
        _path(w, f"cap{i}", [(x, y, h + 0.006), (x + 0.032 * cos(a), y + 0.032 * sin(a), h + 0.006)], 0.006, c)
    w.box("stationery", (-4.286, 2.871, h + 0.007), (0.171, 0.17, 0.014), IVORY)
    robot_arm(w, "miniA", -5.413, 3.154, 1.78, z=h, mini=True)
    robot_arm(w, "miniB", -4.438, 3.326, -0.08, z=h, mini=True)
    w.box("boom", (-4.385, 2.788, 1.01), (0.022, 0.021, 0.566), BLACK)
    for s in (-1, 1):
        _path(
            w,
            f"lamp{s}",
            [(-4.385 + s * 0.013, 2.788, 0.755), (-4.385 + s * 0.013, 2.718, 1.084), (-4.385 + s * 0.013, 3.147, 1.37)],
            0.007,
            BLACK,
        )
    w.box("glow", (-4.385, 3.147, 1.37), (0.151, 0.052, 0.042), IVORY)
    desk(w, "table1", -7.17, 2.989, width=1.267, depth=0.753, height=0.793, red=True)
    for i, x in enumerate([-6.904, -7.445]):
        chair(w, f"chair1_{i}", x, 2.33, pi - 0.055)
        for j in range(2):
            robot_arm(w, f"small{i}_{j}", x, 2.727 + 0.468 * j, pi * j, z=0.793, mini=True)
    w.box("lunch_box", (-7.167, 2.976, 0.833), (0.26, 0.214, 0.08), "#e9c92b")
    for i, (x, y) in enumerate([(-6.914, 2.743), (-7.41, 3.091), (-7.087, 2.936), (-4.479, 3.074), (-5.385, 3.261)]):
        z = 0.803 if i < 3 else 0.745
        path = [
            (x + 0.141 * cos(t), y + 0.184 * sin(t), z + 0.011 * sin(t * 2)) for t in np.linspace(0, pi * 1.875, 20)
        ]
        _path(w, f"usb{i}_", path, 0.003, BLACK)


def _nook(w):
    # Between couch and partition. Small utility desk and display from 270, 310–330.
    _remove(w, "tv", "console", "cinema", "display", "tea", "tea_glass", "tea_toaster")
    desk(w, "console", -9.947, 1.472, pi / 2, width=1.049, depth=0.484, height=0.738)
    screen(w, "tv", -9.854, 1.643, pi / 2, z=0.738)
    screen(w, "lcd", -10.019, 1.287, pi / 2, z=0.738, white=True)
    for j in range(3):
        w.box(f"blue_dish{j}", (-9.91, 2.24, 0.17 + 0.264 * j), (0.409, 0.299, 0.085), "#305264")
    w.cyl("trolley_stem", (-9.91, 2.24, 0.396), 0.019, 0.792, "#344d66")
    w.cyl("wastebin", (-9.577, 2.394, 0.146), 0.122, 0.292, "#6995a0")
    night = w.body("low", (-8.78, 3.091, 0))
    night.box("low_top", (0, 0, 0.442), (1.01, 0.524, 0.026), "#efcfad")
    night.box("low_base", (0, 0, 0.118), (0.96, 0.486, 0.025), "#ecd2b8")
    for j in range(4):
        x, y = (-0.454 if j % 2 else 0.454), (-0.191 if j // 2 else 0.191)
        night.box(f"leg{j}", (x, y, 0.215), (0.041, 0.041, 0.43), "#dec4aa")
    for j in range(2):
        pos = (-9.628, 3.398 + j * 0.785, 0.227)
        _puff(w, w, f"beanbag{j}", pos, (0.8, 0.705, 0.456), "#ccb596", power=0.69)
        w.cyl(f"pad{j}", pos, 0.23, 0.38, "#cfb99e")
    case = w.body("stack", (-8.35, 4.116, 0))
    for j in range(3):
        case.box(f"case_level{j}", (0, 0, 0.034 + j * 0.495), (0.694, 0.472, 0.048), BLACK)
    for s in (-1, 1):
        case.box(f"case_side{s}", (0.327 * s, 0, 0.51), (0.041, 0.47, 1.019), BLACK)
    for j in range(4):
        case.box(f"binder{j}", (-0.23 + j * 0.153, -0.025, 0.746), (0.143, 0.28, 0.382), BLACK)
        case.box(
            f"binder_label{j}", (-0.23 + j * 0.153, -0.17, 0.689), (0.139, 0.01, 0.222), "#cbcbd5", collision=False
        )
    w.box("video_foot", (-7.298, 4.916, 0.061), (0.76, 0.514, 0.122), BLACK)
    w.box("video_mast", (-7.298, 4.916, 0.71), (0.061, 0.072, 1.354), BLACK)
    w.box("cinema", (-7.298, 4.855, 1.386), (1.222, 0.047, 0.729), BLACK)
    w.box("rear_case", (-8.996, 5.397, 0.514), (1.409, 0.544, 1.028), BLACK)
    w.box("tea_toaster", (-8.415, 5.397, 1.181), (0.42, 0.38, 0.306), IVORY)
    w.box("tea_glass", (-8.415, 5.2, 1.184), (0.29, 0.02, 0.21), BLACK)


def _extras(w):
    # Angled lamp on the short table, workstation leads and spare hanger rail.
    night = w.body("green_arm", (-9.115, 3.247, 0.456))
    night.box("green_base", (0, 0, 0.025), (0.125, 0.165, 0.05), BLACK)
    joints = [(0, 0, 0.03), (-0.071, 0.045, 0.181), (0.145, -0.012, 0.149), (0.205, -0.015, 0.119)]
    for j, p in enumerate(joints):
        night.cyl(f"green_pivot{j}", p, 0.034, 0.087, BLACK, axis="y")
        night.cyl(f"green_disc{j}", p, 0.02, 0.09, "#9ea0a1", axis="y")
    _path(night, "green_link", joints, 0.019, "#9db942")
    night.box("green_claw", (0.26, -0.015, 0.119), (0.061, 0.107, 0.046), "#acd142")
    night.cyl("mouse_pad", (0.285, -0.015, 0.01), 0.071, 0.018, BLACK)
    for i in range(2):
        x = -9.487 + 0.254 * i
        b = w.body(f"redbag{i}", (x, 0.625, 0))
        b.box(f"redbox{i}", (0, 0, 0.165), (0.201, 0.261, 0.33), "#8a1f31")
        _path(
            b,
            f"redarc{i}_",
            [(0.091 * sin(t), -0.126, 0.319 + 0.1 * cos(t)) for t in np.linspace(-pi / 2, pi / 2, 9)],
            0.009,
            "#af3247",
        )
    blue = w.body("tiny", (-9.257, 0.628, 0.457))
    blue.sphere("tiny_head", (0, 0, 0.087), 0.09, "#7dc4dc")
    blue.sphere("tiny_belly", (0, 0, -0.038), 0.089, "#7dc4dc")
    for s in [-1, 1]:
        blue.sphere(f"tiny_ear{s}", (0, s * 0.078, 0.139), 0.037, "#7dc4dc")
        blue.sphere(f"tiny_eye{s}", (0.084, s * 0.039, 0.1), 0.007, BLACK)
    blue.sphere("tiny_muzzle", (0.085, 0, 0.074), 0.027, IVORY)
    chair(w, "user", -9.274, 1.41, -pi / 2 + 0.19, office=True)
    desk_color = "#eed6b9"
    w.node.find(".//geom[@name='console_top']").set("rgba", rgba(desk_color))
    w.box("console_face", (-9.751, 1.47, 0.647), (0.086, 1.016, 0.081), desk_color)
    for k, y in enumerate([1.375, 1.726]):
        x = -9.585 + 0.078 * k
        _path(
            w,
            f"console_cord{k}_",
            [(-9.878, y, 0.746), (-9.68, y, 0.746), (x, y, 0.61), (x - 0.061, y - 0.054, 0.052)],
            0.004,
            BLACK,
        )
    rack(w, "spare", -5.964, 4.42, clothes=True, width=1.082)
    w.box("spare_suit", (-5.859, 4.412, 1.07), (0.434, 0.101, 0.816), BLACK)
    for i in range(11):
        w.box(f"stripe{i}", (-5.859, 4.355, 0.718 + 0.044 * i), (0.426, 0.014, 0.008), "#7e7d7a", collision=False)
    _puff(w, w, "footstool_top", (-9.627, 4.185, 0.576), (0.76, 0.701, 0.31), "#e3ded1", power=0.57)
    w.box("video_cabinet", (-7.272, 5.51, 0.289), (1.512, 0.378, 0.578), "#e2e7ef")
    w.box("video_shelf", (-7.272, 5.316, 0.276), (1.445, 0.026, 0.284), "#797f88")
    w.box("lampfoot", (-8.234, 4, 1.073), (0.177, 0.111, 0.031), BLACK)
    _path(w, "uplight", [(-8.234, 4, 1.09), (-8.234, 4, 1.511), (-8.062, 3.794, 1.778)], 0.014, BLACK)
    w.box("lampshade", (-8.062, 3.794, 1.778), (0.216, 0.06, 0.059), IVORY)
