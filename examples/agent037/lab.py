"""Office refinements from the RGB-only map.

Desk planes are fit to feature clusters. Corners come from triangulated
correspondences and rays to these planes. Cords and display contents are
visual priors. The drawing tool can roll freely. No drawing or arm motion is
assumed here and the equipment on display is fixed to the desks.
"""

import xml.etree.ElementTree as ET
from math import sin

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline

from ego_sim.worlds.builder import vec

from .furniture import chair, desk, rack, robot_arm, screen
from .room import HALF, INK, WHITE, WOOD

BLACK = "#14141c"
RED = "#af1e25"
GOLD = "#ffd33b"
STEEL = "#afb5bf"
PAPER = "#fffefc"


def _wire(w, name, points, color=BLACK, radius=0.004, steps=18):
    # Parametrize by cumulative chord length to keep loops reasonably smooth.
    d = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    samples = CubicSpline(d, points)(np.linspace(0, d[-1], steps + 1))
    samples[:, 2] = np.maximum(radius, samples[:, 2])
    for j in range(steps):
        w.rod(f"{name}{j}", samples[j], samples[j + 1], radius, color, collision=False)


def _station(w, name, x, y, z):
    """Twin grippers, including elevated fingertips, flex harness and camera pole."""
    b = robot_arm(w, name, x, y, -HALF, z=z)
    # Relative spacing from the two jaws in views 427, 430 and 455.
    for g in b.node.findall("geom"):
        key = g.get("name").removesuffix("__collision")
        if key.startswith((name + "_1_", name + "_-1_")):
            attr = "pos" if "pos" in g.attrib else "fromto"
            p = np.fromstring(g.get(attr), sep=" ").reshape(-1, 3)
            p[:, 0] *= 1.19
            p[:, 1] *= 0.57
            p[:, 2] += 0.073
            g.set(attr, vec(p.ravel()))
            if "_palm" in key:
                g.set("size", ".053 .036 .027")
        elif key == name + "_base":
            g.set("size", ".093 .126 .012")
        elif key in (name + "_bridge", name + "_head", name + "_camera"):
            a = np.fromstring(g.get("pos"), sep=" ")
            a[2] += 0.073
            g.set("pos", vec(a))
    b.cyl(name + "_neck", (0, 0, 0.863), 0.021, 0.14, BLACK)
    b.cyl(name + "_scope", (0, 0, 0.947), 0.046, 0.083, WHITE, axis="x")
    b.box(name + "_visor", (0, -0.031, 0.943), (0.090, 0.047, 0.04), BLACK)
    for s in (-1, 1):
        for j in range(3):
            b.rod(
                f"{name}_strut{s}_{j}",
                (0.036 * s, j * 0.07 - 0.07, 0.078),
                (0.086 * s, j * 0.07 - 0.07, 0.024),
                0.007,
                STEEL,
            )
            b.cyl(f"{name}_stud{s}_{j}", (0.078 * s, j * 0.07 - 0.07, 0.028), 0.005, 0.008, BLACK, collision=False)
        _wire(
            b,
            f"{name}_flex{s}_",
            [
                (s * 0.061, 0, 0.018),
                (s * 0.064, 0.008, 0.254),
                (s * 0.109, -0.01, 0.464),
                (s * 0.113, 0, 0.726),
                (s * 0.185, 0, 0.721),
            ],
            steps=10,
        )
        b.cyl(f"{name}_spindle{s}", (s * 0.206, -0.062, 0.278), 0.026, 0.068, WHITE, axis="y")
        b.cyl(f"{name}_shaft{s}", (s * 0.206, -0.097, 0.278), 0.012, 0.007, STEEL, axis="y")
        _wire(
            b,
            f"{name}_swing{s}_",
            [
                (s * 0.21, 0, 0.713),
                (s * 0.29, 0.03, 0.64),
                (s * 0.25, -0.015, 0.483),
                (s * 0.274, -0.059, 0.298),
                (s * 0.229, -0.073, 0.217),
            ],
            steps=10,
            radius=0.003,
        )
    return b


def _drawing(w):
    # 420/425/427/430/455. Pad corners intersect z=.630, yielding a rotated A4 sheet.
    h = 0.628
    desk(w, "draw", -0.666, 6.966, -HALF - 0.044, width=1.425, depth=0.745, height=h)
    _station(w, "draw_arm", -0.445, 6.587, h)
    w.box("sketchbook", (-0.735, 6.584, h + 0.002), (0.21, 0.295, 0.004), PAPER, yaw=-0.064)
    for j in (-1, 1):
        w.box(f"lab_tape{j}", (-0.84, 6.59 + j * 0.075, h + 0.0008), (0.025, 0.024, 0.0016), "#eee6cd", collision=False)
    pen = w.body("marker", pos=(-0.735, 6.661, 0.643), yaw=-0.51)
    pen.free("marker_free")
    pen.cyl("marker_barrel", (0, 0, 0), 0.009, 0.107, PAPER, axis="x", mass=0.021)
    pen.cyl("marker_cap", (-0.08, 0, 0), 0.009, 0.053, INK, axis="x", mass=0.006)
    # Small rolling resistance is a prior for plastic resting on paper.
    # The unrestricted six-DOF pen otherwise drifts off the sheet in a 10 s idle run.
    for geom in pen.node.findall("geom[@group='3']"):
        geom.attrib.update(condim="6", friction=".78 .003 .0005")
    for j in range(3):
        pen.cyl(f"lab_band{j}", (-0.023 + j * 0.031, 0, 0), 0.0091, 0.004, STEEL, axis="x", collision=False)
    # Emergency stop and breakout board. Button position is a static proxy.
    w.box("stop_base", (-0.551, 6.91, h + 0.009), (0.098, 0.098, 0.018), BLACK)
    w.box("stop_cover", (-0.551, 6.91, h + 0.024), (0.091, 0.091, 0.012), GOLD)
    w.cyl("stop_button", (-0.551, 6.91, h + 0.041), 0.023, 0.024, RED)
    for j in range(4):
        w.cyl(
            f"lab_screw{j}",
            (-0.551 + 0.038 * (-1) ** j, 6.91 + 0.038 * (-1) ** (j // 2), h + 0.031),
            0.004,
            0.003,
            STEEL,
            collision=False,
        )
    w.box("notepad", (-0.412, 7.05, h + 0.009), (0.12, 0.086, 0.018), BLACK, yaw=0.15)
    w.box("lab_lcd", (-0.412, 7.05, h + 0.019), (0.10, 0.075, 0.002), "#ecb275", yaw=0.15, collision=False)
    w.box("lab_pcb", (-0.343, 7.061, h + 0.012), (0.018, 0.075, 0.014), "#2e6543")
    for j in range(4):
        w.box(
            f"ink{j}",
            (-0.441 + 0.020 * j, 7.045 + 0.003 * j, h + 0.021),
            (0.003, 0.043 - 0.004 * j, 0.001),
            "#7e4b29",
            yaw=0.15,
            collision=False,
        )
    w.box("lab_brick", (-0.497, 7.347, h + 0.018), (0.083, 0.174, 0.036), BLACK, yaw=0.073)
    w.box("lab_specs", (-0.497, 7.347, h + 0.037), (0.051, 0.104, 0.002), "#3c4852", yaw=0.073, collision=False)
    w.box("notebook", (-0.755, 7.393, h + 0.014), (0.211, 0.415, 0.028), "#282831", yaw=0.55)
    w.box("sticker", (-0.802, 7.324, h + 0.029), (0.035, 0.156, 0.002), WHITE, yaw=0.55, collision=False)
    w.cyl("lab_spool", (-0.755, 7.393, h + 0.045), 0.023, 0.034, BLACK)
    w.cyl("lab_roll", (-0.755, 7.393, h + 0.063), 0.015, 0.003, STEEL, collision=False)
    for j, (points, color) in enumerate(
        [
            ([(-0.47, 7.04), (-0.636, 7.063), (-0.666, 7.214), (-0.544, 7.337)], "#35274b"),
            (
                [
                    (-0.492, 7.268),
                    (-0.624, 7.179),
                    (-0.664, 6.961),
                    (-0.747, 7.062),
                    (-0.835, 7.008),
                    (-0.816, 6.929),
                    (-0.725, 6.934),
                    (-0.691, 7.016),
                    (-0.828, 7.015),
                ],
                "#382451",
            ),
            (
                [
                    (-0.506, 7.401),
                    (-0.527, 7.52),
                    (-0.405, 7.519),
                    (-0.353, 7.25),
                    (-0.402, 7.268),
                    (-0.399, 7.444),
                    (-0.334, 7.31),
                    (-0.422, 7.265),
                    (-0.481, 7.3),
                ],
                BLACK,
            ),
            ([(-0.508, 6.91), (-0.436, 6.885), (-0.304, 6.845)], RED),
        ]
    ):
        _wire(w, f"lab_cord{j}_", [(x, y, h + 0.005) for x, y in points], color, 0.003, steps=len(points) * 3)
    w.cyl("lab_adapter", (-0.649, 6.938, h + 0.016), 0.015, 0.048, BLACK, axis="y")
    w.box("lab_usb", (-0.831, 7.014, h + 0.006), (0.027, 0.015, 0.012), "#534580")
    w.box("lab_plug", (-0.852, 7.014, h + 0.005), (0.015, 0.014, 0.005), STEEL)
    # The low desk shares its surface elevation with the neighbouring robot bench.
    desk(w, "high", -0.635, 8.422, -HALF, width=1.425, depth=0.741, height=h)
    _station(w, "high_arm", -0.401, 8.009, h)
    w.box("bench_riser", (-0.783, 8.132, 0.936), (0.446, 0.883, 0.021), "#765642")
    for j in range(4):
        w.box(
            f"bench_strut{j}",
            (-0.783 + (-1) ** j * 0.195, 8.132 + (-1) ** (j // 2) * 0.405, 0.777),
            (0.02, 0.02, 0.298),
            "#704d39",
        )
    w.cyl("bench_can", (-0.694, 8.103, 1.05), 0.036, 0.207, RED)
    w.cyl("bench_can_lid", (-0.694, 8.103, 1.157), 0.032, 0.007, STEEL)
    w.box("bench_case", (-0.721, 8.804, 0.638), (0.209, 0.285, 0.02), INK)
    w.box("bench_lid", (-0.61, 8.804, 0.728), (0.016, 0.286, 0.192), BLACK)
    w.cyl("bench_thermos", (-0.772, 9.01, 0.732), 0.035, 0.208, "#962a31")
    w.box("bench_supply", (-0.701, 8.124, 0.202), (0.398, 0.41, 0.404), WOOD)
    for j, color in enumerate([BLACK, PAPER]):
        y = 6.98 + 0.295 * j
        _wire(
            w,
            f"lab_drop{j}_",
            [
                (-0.341, y, 0.618),
                (-0.495, y, 0.183),
                (-0.61, y - 0.101, 0.008),
                (-0.877, y - 0.136, 0.007),
                (-0.95, y + 0.065, 0.007),
                (-0.65, y + 0.081, 0.008),
                (-0.496, y + 0.138, 0.056),
                (-0.322, y + 0.33, 0.612),
            ],
            color,
            0.006,
        )
    # Detached stand visible below the right side of the drawing table in 427.
    g = w.body("bench_stand", (-0.053, 5.73, 0), yaw=-HALF)
    g.box("stand_foot", (0, 0, 0.017), (0.28, 0.196, 0.034), WHITE)
    g.box("stand_post", (0, 0, 0.22), (0.033, 0.066, 0.401), STEEL)
    if w.node.find("body[@name='low_screen']") is None:
        g.box("stand_panel", (0, 0.119, 0.546), (0.481, 0.039, 0.247), BLACK)
    g.box("stand_hub", (0, 0, 0.429), (0.202, 0.072, 0.044), BLACK)
    # A fan of loose cables around the white floor stand in frames 427 and 430.
    # Only the route is visible. The wires do not act as physical constraints.
    for i in range(4):
        x = -0.179 - 0.049 * i
        y = 5.917 - 0.113 * i
        w.box(f"lab_ac{i}", (x, y + 0.154, 0.025), (0.14, 0.063, 0.05), BLACK)
        w.box(f"lab_ac_rating{i}", (x, y + 0.154, 0.051), (0.095, 0.039, 0.002), "#53595f", collision=False)
        _wire(
            w,
            f"lab_mains{i}_",
            [
                (x, y + 0.154, 0.025),
                (x - 0.102, y + 0.149, 0.009),
                (x - 0.1, 5.527 - 0.078 * i, 0.009),
                (-0.19, 5.309 - 0.076 * i, 0.009),
                (-0.176, 5.106 - 0.065 * i, 0.009),
                (-0.074, 5.207 - 0.055 * i, 0.009),
                (-0.217, 5.448 - 0.074 * i, 0.009),
                (-0.03, 5.641 - 0.095 * i, 0.009),
                (0.055, 5.787, 0.009),
            ],
            steps=23,
        )
    for i in (-1, 1):
        p = [(i * 0.075, 0, 0.427), (i * 0.155, -0.054, 0.308), (i * 0.16, -0.187, 0.162), (i * 0.153, -0.316, 0.038)]
        for j in range(3):
            g.rod(f"stand_link{i}_{j}", p[j], p[j + 1], 0.014, PAPER)
            g.sphere(f"stand_motor{i}_{j}", p[j], 0.021, BLACK)


def decorate(w, out):
    """Replace coarse blockouts using the same fitted frame coordinates."""
    remove = {
        "draw",
        "draw_arm",
        "marker",
        "high",
        "high_arm",
        "rear",
        "rear_arm",
        "station_shelf",
        "lockers",
        "bookcase",
    }
    for item in list(w.node):
        name = item.get("name", "")
        if (item.tag == "body" and (name in remove or name.startswith(("office", "bay", "monitor")))) or (
            item.tag == "geom"
            and name.startswith(
                (
                    "lead",
                    "keyboard",
                    "keys",
                    "books",
                    "stop_",
                    "sketchbook",
                    "notebook",
                    "sticker",
                    "notepad",
                    "ink",
                    "power",
                )
            )
        ):
            w.node.remove(item)
    _drawing(w)
    _office(w)
    _finish(w, out)


def _office(w):
    # Frames 380, 385, 390, 392, 395 and 400. The desks aligned against
    # the window are arranged as a pair and an L, with a smaller bench beyond.
    desk(w, "bay0", -6.723, 8.705, HALF, width=1.419, depth=0.739, height=0.749)
    desk(w, "bay1", -7.538, 7.177, -HALF, width=1.466, depth=0.738, height=0.749)
    desk(w, "bay4", -9.57, 7.19, HALF, width=1.429, depth=0.729, height=0.749)
    desk(w, "bay5", -8.893, 8.478, 0, width=1.112, depth=0.639, height=0.774, red=True)
    screen(w, "monitor0", -6.925, 8.47, -HALF, z=0.749, white=True)
    screen(w, "monitor1", -6.913, 9.116, -HALF + 0.685, z=0.749, white=True)
    screen(w, "monitor4", -9.617, 7.666, HALF, z=0.749)
    chair(w, "office0", -5.895, 8.306, -HALF + 0.23, office=True)
    chair(w, "office1", -8.164, 7.24, HALF - 0.135, office=True)
    chair(w, "office4", -8.855, 7.582, HALF + 0.13, office=True)
    for j in range(2):
        w.cyl(f"lab_can{j}", (-9.058 + 0.275 * j, 8.282, 0.892), 0.045, 0.236, RED)
        w.cyl(f"lab_can_cap{j}", (-9.058 + 0.275 * j, 8.282, 1.014), 0.041, 0.008, STEEL)
    rack(w, "bookcase", -6.931, 9.646, width=1.38)
    rack(w, "station_shelf", -0.27, 9.59, width=0.778)
    for j in range(3):
        w.box(f"lab_terminal{j}", (-7.301 + j * 0.387, 9.636, 1.104), (0.356, 0.258, 0.109), INK)
        robot_arm(w, f"lab_head{j}", -7.145 + j * 0.225, 9.601, z=1.519, mini=True)
    for j in range(2):
        robot_arm(w, f"lab_micro{j}", -0.27, 9.59, z=1.05 + j * 0.468, mini=True)
    _wire(
        w,
        "lab_chair_wire",
        [
            (-7.56, 6.45, 0.694),
            (-7.633, 6.318, 0.316),
            (-7.57, 6.28, 0.005),
            (-7.161, 6.27, 0.005),
            (-7.081, 6.54, 0.005),
            (-7.146, 6.526, 0.005),
            (-7.128, 6.264, 0.005),
            (-7.095, 6.408, 0.005),
            (-6.989, 6.391, 0.005),
        ],
    )
    w.box("lab_outlet", (-6.974, 6.394, 0.003), (0.100, 0.17, 0.006), "#6f727c", collision=False)
    # Office display edge, at the end of the walkway
    w.box("lockers", (-5.266, 9.515, 1.175), (1.059, 0.53, 2.35), BLACK)
    for i in range(2):
        x = -5.266 + 0.523 * (i - 0.5)
        for j in range(2):
            w.box(f"locker_front{i}_{j}", (x, 9.235, 0.598 + 1.164 * j), (0.494, 0.029, 1.143), "#12111a")
            w.cyl(f"locker_handle{i}_{j}", (x + 0.044 * (-1) ** j, 9.196, 1.258), 0.023, 0.05, STEEL, axis="y")
    chair(w, "office5", -5.122, 8.608, 0, office=True)
    # Monitor footprints and tabletop extents in 385 and 402
    h = 0.79
    desk(w, "bay2", -4.066, 8.474, -HALF, width=1.54, depth=0.747, height=h)
    desk(w, "bay3", -3.306, 8.474, HALF, width=1.54, depth=0.747, height=h)
    chair(w, "office3", -2.535, 8.511, -HALF + 0.13, office=True)
    portrait = screen(w, "monitor2", -3.826, 8.302, -HALF + 0.059, z=h, white=True)
    for g in portrait.node.findall("geom"):
        tag = g.get("name", "").removesuffix("__collision")
        if tag in ("monitor2_case", "monitor2_glass"):
            g.set("size", ".173 .019 .318" if tag.endswith("_case") else ".162 .0015 .307")
            g.set("pos", "0 -.011 .358" if tag.endswith("_case") else "0 -.031 .358")
        elif tag == "monitor2_light":
            g.set("pos", ".15 -.03 .053")
    portrait.box("lab_display", (0, -0.033, 0.358), (0.324, 0.001, 0.614), "#bfc4d0", collision=False)
    for j in range(26):
        length = 0.046 + abs(0.163 * sin(j * 8.14))
        portrait.box(
            f"lab_row{j}",
            (-0.124 + 0.5 * length, -0.034, 0.632 - j * 0.021),
            (length, 0.001, 0.006),
            "#989da6",
            collision=False,
        )
    screen(w, "monitor3", -3.875, 8.826, -HALF + 0.505, z=h)
    screen(w, "monitor6", -3.495, 8.328, HALF, z=h)
    w.box("lab_laptop", (-4.133, 8.553, h + 0.009), (0.208, 0.279, 0.018), STEEL)
    w.box("lab_laptop_keys", (-4.117, 8.547, h + 0.019), (0.124, 0.251, 0.002), BLACK, collision=False)
    w.box("lab_laptop_glass", (-4.027, 8.553, h + 0.115), (0.015, 0.279, 0.210), BLACK)
    for k, y in enumerate((8.339, 8.796)):
        w.box(f"keys_red{k}", (-4.24, y, h + 0.006), (0.114, 0.108, 0.012), "#68141d")
        for i in range(4):
            for j in range(4):
                w.box(
                    f"lab_key{k}_{i}_{j}",
                    (-4.279 + i * 0.026, y - 0.039 + j * 0.026, h + 0.016),
                    (0.022, 0.022, 0.009),
                    RED,
                    collision=False,
                )
    for j, (x, y, z) in enumerate([(-4.171, 8.912, h), (-3.468, 8.139, h), (-6.833, 8.202, 0.749)]):
        w.box(f"lab_tissue{j}", (x, y, z + 0.028), (0.106, 0.173, 0.056), "#d5eae9")
        for i in (-1, 1):
            w.sphere(f"lab_paper{j}_{i}", (x + 0.009 * i, y + 0.027 * i, z + 0.072), 0.034, PAPER, collision=False)
    for j in (-1, 1):
        p = (-3.217, 8.056 + j * 0.101, h + 0.019)
        w.box(f"lab_grip{j}", p, (0.128, 0.127, 0.038), INK)
        for i in (-1, 1):
            w.rod(f"lab_grip{j}_{i}", (p[0] + 0.034 * i, p[1], p[2]), (p[0], p[1], h + 0.148), 0.014, RED)
    w.box("lab_tray", (-3.933, 7.924, h + 0.022), (0.351, 0.288, 0.044), PAPER)
    w.box("lab_tab", (-3.933, 8.054, h + 0.045), (0.345, 0.024, 0.002), GOLD, collision=False)
    for j, x in enumerate([-4.176, -4.393]):
        w.cyl(f"lab_audio{j}", (x, 7.946, h + 0.067), 0.067, 0.048, BLACK, axis="x")
    _wire(
        w,
        "lab_headset",
        [
            (-4.176, 7.946, h + 0.067),
            (-4.173, 8.044, h + 0.032),
            (-4.268, 8.104, h + 0.028),
            (-4.391, 8.045, h + 0.033),
            (-4.393, 7.946, h + 0.067),
        ],
        radius=0.015,
        steps=12,
    )
    # Stacks and bags partially occluded behind the desks. Exact boundaries inferred.
    w.box("lab_cabinet", (-2.144, 9.384, 0.433), (1.177, 0.468, 0.866), INK)
    for i, count in enumerate((3, 6, 7, 3)):
        x = -2.546 + 0.267 * i
        for j in range(count):
            w.box(
                f"lab_books{i}_{j}",
                (x, 9.342, 0.891 + j * 0.05),
                (0.248, 0.352, 0.05),
                "#e2dfd9" if j % 2 else PAPER,
                yaw=0.033 * sin(i + j),
            )
            w.box(
                f"lab_spine{i}_{j}",
                (x, 9.163, 0.891 + j * 0.05),
                (0.225, 0.006, 0.013),
                ("#c9a5a1", STEEL, "#adc999")[j % 3],
                collision=False,
            )
    for j, (x, y, dx, dy, dz, color) in enumerate(
        [
            (-2.489, 7.156, 0.614, 0.331, 0.324, BLACK),
            (-3.222, 7.274, 0.516, 0.393, 0.348, "#294373"),
            (-2.117, 7.121, 0.248, 0.276, 0.39, WOOD),
            (-4.515, 7.56, 0.393, 0.251, 0.27, "#281f1c"),
            (-2.632, 7.804, 0.373, 0.374, 0.542, PAPER),
            (-1.748, 8.161, 0.417, 0.326, 0.383, "#6d2739"),
        ]
    ):
        w.box(f"lab_bag{j}", (x, y, dz / 2), (dx, dy, dz), color)
        if j in (1, 2):
            for i in (-1, 1):
                w.sphere(f"lab_towel{j}_{i}", (x + i * dx * 0.152, y, dz + 0.026), 0.094, WHITE)
        else:
            _wire(
                w,
                f"lab_strap{j}_",
                [
                    (x - dx * 0.31, y, dz),
                    (x - dx * 0.22, y, dz + 0.086),
                    (x + dx * 0.22, y, dz + 0.086),
                    (x + dx * 0.31, y, dz),
                ],
                INK,
                0.014,
                steps=8,
            )


def _finish(w, out):
    # Procedural walnut, based on the directional grain visible in views 427-455.
    size = 512
    rng = np.random.default_rng(37)
    grain = np.full((size, size, 3), [123.0, 97.0, 81.0])
    for rows, cols, mag in ((20, 3, 4), (80, 7, 3), (200, 10, 3), (512, 6, 2), (512, 512, 1.4)):
        tile = Image.fromarray(rng.normal(0, mag, (rows, cols)).astype("f"))
        grain += np.asarray(tile.resize((size, size), Image.Resampling.BICUBIC))[..., None]
    Image.fromarray(np.clip(grain, 0, 255).astype("uint8")).save(out / "lab-walnut.png")
    ET.SubElement(w.asset, "texture", name="lab_grain", type="2d", file="lab-walnut.png")
    ET.SubElement(w.asset, "material", name="lab_walnut", texture="lab_grain", specular=".025")
    for name in ("draw", "high", "bay0", "bay1", "bay2", "bay3", "bay4"):
        g = w.node.find(f"body[@name='{name}']/geom[@name='{name}_top']")
        g.attrib.pop("rgba")
        g.set("material", "lab_walnut")
