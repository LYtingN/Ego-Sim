"""Detailed visual profiles for props. Thin trim never changes inertia or grasp contacts."""

from math import cos, pi, sin

import numpy as np

from ego_sim.worlds.builder import Body

from .lounge import _mesh, _path


def drawers(w, h):
    b = w.body("wire_cart", (-8.885, -0.061, 0))
    blue = "#3274ce"
    for i in range(3):
        z = (i + 1) * h / 3 - 0.018
        b.box(f"wire_tray{i}", (0, 0, z), (0.31, 0.31, 0.036), blue)
        b.box(f"tray_liner{i}", (0, 0, z + 0.018), (0.263, 0.269, 0.001), "#abc0d0", collision=False)
        for s in (-1, 1):
            for j in range(9):
                b.cyl(
                    f"basket{i}_{s}_{j}",
                    (s * 0.132, (j - 4) * 0.031, z - h / 6),
                    0.002,
                    h / 3,
                    "#cdd4de",
                    collision=False,
                )
            for j in range(3):
                b.cyl(
                    f"wire_rail{i}_{s}_{j}",
                    (s * 0.132, 0, z - 0.04 - 0.058 * j),
                    0.002,
                    0.265,
                    "#cdd4de",
                    collision=False,
                    axis="y",
                )
    for i in range(4):
        b.cyl(f"leg_cart{i}", (0.137 * (-1) ** i, 0.137 * (-1) ** (i // 2), h / 2), 0.008, h, blue)


def profile(w, body, name, p, rings, color, n=48):
    # Closed, indexed surface of revolution around local Z.
    pts = [(radius * cos(a), radius * sin(a), z) for z, radius in rings for a in np.arange(n) * (2 * pi / n)]
    pts.extend([(0, 0, rings[0][0]), (0, 0, rings[-1][0])])
    faces = []
    for k in range(n):
        l1 = (k + 1) % n
        for j in range(len(rings) - 1):
            i = j * n + k
            b = j * n + l1
            faces.extend([(i, b, i + n), (b, b + n, i + n)])
        end = (len(rings) - 1) * n
        faces.extend([(end + n, l1, k), (end + n + 1, end + k, end + l1)])
    _mesh(w, body, name, p, color, np.array(pts), faces)


def props(w):
    def get(name):
        return Body(w.node.find(f"body[@name='{name}']"))

    bottle = get("fridge_bottle")
    for key in ["fridge_pet", "fridge_shoulder", "fridge_taper", "fridge_neck"]:
        bottle.node.remove(bottle.node.find(f"geom[@name='{key}']"))
    profile(
        w,
        bottle,
        "flask",
        (0, 0, 0),
        [
            (-0.154, 0.035),
            (-0.149, 0.042),
            (-0.141, 0.045),
            (-0.028, 0.045),
            (-0.024, 0.043),
            (-0.018, 0.045),
            (0.08, 0.045),
            (0.089, 0.043),
            (0.098, 0.038),
            (0.107, 0.031),
            (0.114, 0.02),
            (0.119, 0.018),
            (0.129, 0.018),
        ],
        "#a1cada9f",
    )
    for i in range(28):
        t = 2 * pi * i / 28
        bottle.cyl(f"knurl{i}", (0.019 * cos(t), 0.019 * sin(t), 0.142), 0.0008, 0.021, "#d7d9de", collision=False)
    for i in range(3):
        bottle.cyl(f"flask_stripe{i}", (0, 0, 0.050 + 0.005 * i), 0.0458, 0.001, "#629cc0", collision=False)
    for i in range(3):
        angles = np.linspace(-0.6, 0.6, 18) + i * 2 * pi / 3
        _path(
            bottle,
            f"wave{i}_",
            [(0.0459 * cos(t), 0.0459 * sin(t), 0.021 + 0.006 * sin(6 * t)) for t in angles],
            0.0017,
            "#23568a",
        )
    shirt = get("henley")
    for j in range(3):
        u = np.linspace(-0.111, 0.111, 27)
        _path(
            shirt,
            f"collar{j}_",
            [(t, -0.006, 0.003 * j - 0.053 * (1 - (t / 0.111) ** 2)) for t in u],
            0.0038,
            ["#352738", "#e8e6dd", "#252434"][j],
        )
    for i in range(12):
        shirt.box(f"weave{i}", (0.01, -0.007, -0.052 - 0.006 * i), (0.022, 0.001, 0.002), "#705a69", collision=False)
    for j in [-1, 1]:
        _path(
            shirt,
            f"seam{j}_",
            [(j * (0.148 - 0.017 * sin(3 * t)), -0.004, -0.04 - 0.646 * t) for t in np.linspace(0, 1, 20)],
            0.0018,
            "#9f526e",
        )
    rolls = get("rolls")
    for i in range(4):
        x, y = [0.048 * (1 if j else -1) for j in (i % 2, i // 2)]
        for j in range(4):
            rolls.cyl(
                f"edge_wrap{i}_{j}",
                (x, y, 0.055 + 0.009 * j),
                0.051,
                0.003,
                ["#bcc4d2", "#737fb4", "#a1c6de", "#d1607c"][j],
                collision=False,
            )
        rolls.cyl(f"core{i}", (x, y, 0.108), 0.010, 0.002, "#8b8692", collision=False)
        for j in range(4):
            t = j * pi / 2
            rolls.box(
                f"print{i}_{j}",
                (x + 0.052 * cos(t), y + 0.052 * sin(t), -0.008),
                (0.002, 0.021, 0.029),
                "#c14453",
                yaw=t,
                collision=False,
            )
    pen = get("marker")
    pen.cyl("marker_end", (0.054, 0, 0), 0.007, 0.004, "#313b4b", axis="x", collision=False)
    pen.box("marker_clip", (-0.073, 0, 0.009), (0.057, 0.005, 0.003), "#364453", collision=False)
    for j in range(6):
        pen.cyl(f"cap_ridge{j}", (-0.10 + j * 0.002, 0, 0), 0.0093, 0.001, "#41485d", axis="x", collision=False)
    kitchen = get("kitchen")
    for j in range(12):
        a = j * pi / 6
        kitchen.box(
            f"fan_slot{j}",
            (1.726 + 0.065 * cos(a), 3.977 + 0.065 * sin(a), 0.9645),
            (0.081, 0.011, 0.001),
            "#2f3039",
            yaw=a + 0.43,
            collision=False,
        )
    for j in range(8):
        a = j * pi / 4
        kitchen.cyl(
            f"drain_perforation{j}",
            (1.63 + 0.028 * cos(a), 4.544 + 0.028 * sin(a), 0.6805),
            0.005,
            0.001,
            "#0b0e18",
            collision=False,
        )
