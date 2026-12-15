"""Architectural priors and furnishings, aligned to the shared RGB map.

Coordinates are the fitted horizontal Manhattan frame. Front is local -Y.
Repeated/hollow items, alcoves and occluded contents are approximations.
"""

import xml.etree.ElementTree as ET
from math import cos, pi, sin

from . import fridge
from .furniture import chair, desk, rack, robot_arm, screen, sofa

INK = "#1d1e29"
WHITE = "#e1e5ec"
BLUE = "#2462a8"
RED = "#b03840"
WOOD = "#c29b70"

HALF = pi / 2


def shell(w):
    # Floor point extent, window frames and doorway base from 0, 135, 390, 505.
    left, right, bottom, top = -10.25, 2.04, -0.78, 9.98
    x, y = (left + right) / 2, (bottom + top) / 2
    a, b = right - left, top - bottom
    h = 3.08
    s = w.body("architecture", group=0)
    ET.SubElement(w.asset, "texture", name="oak_tile", type="2d", file="oak.png")
    ET.SubElement(
        w.asset, "material", name="oak", texture="oak_tile", texuniform="true", texrepeat=".56 .56", specular=".06"
    )
    s.box("floor", (x, y, -0.06), (a, b, 0.12), WHITE, material="oak")
    s.box("porch", (x, -0.02, 0.0003), (a, 1.52, 0.0005), "#edeaea", collision=False)
    s.box("lid", (x, y, h + 0.05), (a, b, 0.10), "#d4d9e3")
    for i, (u, v, length, angle) in enumerate(
        [(x, bottom, a, pi), (x, top, a, 0), (left, y, b, HALF), (right, y, b, -HALF)]
    ):
        wall = s.body(f"wall{i}", pos=(u, v, 0), yaw=angle)
        wall.box(f"plaster{i}", (0, 0.05, h / 2), (length, 0.1, h), "#dee0e7")
        wall.box(f"skirting{i}", (0, -0.009, 0.045), (length, 0.018, 0.09), "#33363d")
        wall.box(f"bulkhead{i}", (0, -0.08, h - 0.1), (length, 0.16, 0.2), WHITE)
        for j, dx in enumerate([-0.34, 0, 0.34]):
            wall.box(f"panel{i}_{j}", (dx * length, -0.002, 1.51), (0.008, 0.005, 2.8), "#bec3d0", collision=False)
    for idx, (dx, dy, span, yaw, n) in enumerate(
        [
            (-7.26, bottom, 4.2, pi, 5),
            (-2.65, bottom, 3.6, pi, 4),
            (-7.0, top, 4.55, 0, 6),
            (-1.83, top, 4.14, 0, 5),
            (-9.0, top, 1.1, 0, 1),
        ]
    ):
        g = s.body(f"glass{idx}", pos=(dx, dy, 0), yaw=yaw)
        g.box(f"sill{idx}", (0, -0.065, 0.66), (span + 0.12, 0.13, 0.06), WHITE)
        g.box(f"window{idx}", (0, -0.023, 1.63), (span, 0.04, 1.9), "#59748c" if yaw else "#8cb0ce")
        for k in range(n + 1):
            g.box(f"mullion{idx}_{k}", (span * (k / n - 0.5), -0.048, 1.63), (0.045, 0.026, 1.97), WHITE)
        if not yaw:
            for k in range(18):
                g.box(
                    f"blind{idx}_{k}", (0, -0.066, 0.75 + 0.105 * k), (span, 0.012, 0.017), "#b3c3d4", collision=False
                )
    for i in range(2):
        s.box(f"entry{i}", (-0.5 + i * 0.91, bottom + 0.04, 1.13), (0.91, 0.08, 2.26), WHITE)
        s.box(f"entry_glass{i}", (-0.5 + i * 0.91, bottom + 0.09, 1.31), (0.71, 0.02, 1.60), "#42576b")
        s.box(f"entry_handle{i}", (-0.15 + i * 0.21, bottom + 0.13, 1), (0.045, 0.065, 0.26), "#90999c")
    for i in range(5):
        for j in range(4):
            s.box(
                f"light{i}_{j}",
                (-9 + i * 2.46, 0.48 + j * 2.64, h - 0.014),
                (1.22, 0.23, 0.026),
                "#fafaff",
                collision=False,
            )
            s.box(
                f"vent{i}_{j}",
                (-9 + i * 2.46, 1.33 + j * 2.64, h - 0.012),
                (0.34, 0.34, 0.022),
                "#818798",
                collision=False,
            )


def cabinet(w, name, x, y, yaw, width, depth, height, color):
    g = w.body(name, pos=(x, y, 0), yaw=yaw)
    g.box(name + "base", (0, 0, 0.05), (width - 0.07, depth - 0.07, 0.1), INK)
    g.box(name + "case", (0, 0, height / 2 + 0.04), (width, depth, height - 0.12), color)
    g.box(name + "top", (0, 0, height - 0.02), (width + 0.012, depth + 0.01, 0.04), WHITE)
    for j, side in enumerate((-1, 1)):
        g.box(
            name + f"door{j}",
            (side * width / 4, -depth / 2 - 0.007, height / 2 + 0.04),
            (width / 2 - 0.012, 0.014, height - 0.15),
            color,
        )
        g.rod(
            name + f"pull{j}",
            (0.053 * side, -depth / 2 - 0.036, height * 0.52),
            (0.053 * side, -depth / 2 - 0.036, height * 0.67),
            0.011,
            "#85858b",
        )
    return g


def kitchen(w):
    # 10, 45, 80. Upper case projects over a near-vertical plane x=1.34.
    fridge.build(w, 1.614, 3.355, -HALF)
    b = cabinet(w, "kitchen", 1.646, 4.32, -HALF, 1.27, 0.615, 0.89, "#dec7a4")
    b.box("induction", (0.312, 0, 0.91), (0.356, 0.31, 0.04), INK)
    b.cyl("burner", (0.312, 0, 0.935), 0.12, 0.01, "#2e3033")
    b.box("sink", (-0.28, 0, 0.894), (0.53, 0.39, 0.008), "#919ba7")
    b.box("basin", (-0.28, 0, 0.9), (0.48, 0.33, 0.006), "#485564")
    for j, (start, end) in enumerate(
        [
            ((-0.25, 0.23, 0.89), (-0.25, 0.23, 1.19)),
            ((-0.25, 0.23, 1.19), (-0.25, 0.01, 1.19)),
            ((-0.25, 0.01, 1.19), (-0.25, 0.01, 1.13)),
        ]
    ):
        b.rod(f"faucet{j}", start, end, 0.016, "#bdc7d0")
    for i in range(4):
        b.cyl(f"detergent{i}", (-0.53 + 0.065 * i, 0.255, 0.965), 0.025, 0.15, [BLUE, WHITE, "#76ada0", WHITE][i])
    side = cabinet(w, "sideboard", 1.70, 2.72, -HALF, 0.676, 0.545, 0.91, "#f1ece5")
    side.box("microwave", (0, 0, 1.078), (0.5, 0.4, 0.336), WHITE)
    side.box("microwave_window", (-0.039, -0.205, 1.08), (0.35, 0.012, 0.226), INK)
    side.box("microwave_pad", (0.199, -0.21, 1.08), (0.06, 0.02, 0.178), "#717777")
    side.cyl("basket", (0, 0, 1.30), 0.145, 0.108, "#c19f4f")
    cabinet(w, "storeroom", 1.70, 1.91, -HALF, 0.8, 0.59, 2.10, WHITE)
    for j, y in enumerate([1.747, 2.37, 4.7]):
        x = 0.445 if j < 2 else 0.77
        g = w.body(f"cart{j}", pos=(x, y, 0))
        for i in range(4):
            g.cyl(
                f"wheel{j}_{i}",
                ((1 if i % 2 else -1) * 0.193, (1 if i // 2 else -1) * 0.224, 0.056),
                0.056,
                0.035,
                INK,
                axis="x",
            )
        g.box(f"cart{j}_base", (0, 0, 0.148), (0.49, 0.59, 0.086), WOOD)
        g.box(f"cart{j}_crate", (0, 0, 0.263), (0.475, 0.57, 0.144), BLUE)
        for k in range(5):
            g.box(
                f"cart{j}_contents{k}",
                (-0.165 + 0.082 * k, 0, 0.401),
                (0.076, 0.28 + 0.03 * k, 0.132),
                [WHITE, INK, WHITE, BLUE, WHITE][k],
            )
    w.cyl("entry_cylinder", (1.14, 0.831, 0.281), 0.094, 0.562, RED)
    w.box("entry_notice", (1.135, 0.831, 0.91), (0.012, 0.27, 0.19), "#cc7277", collision=False)


def lounge(w):
    # Couches face each other at right angles. 160, 240, 250, 310, 335.
    sofa(w, "pearl", -8.918, 1.701, HALF, width=1.84)
    sofa(w, "slate", -7.028, 0.378, pi, width=1.89, gray=True)
    screen(w, "tv", -9.71, 1.70, HALF, z=0.72)
    desk(w, "console", -9.76, 1.7, HALF, width=1.35, depth=0.45, height=0.72)
    for i in range(2):
        w.box(f"sofa_package{i}", (-8.90, 1.94 + i * 0.31, 0.53), (0.24, 0.235, 0.2), ["#45604e", "#ddd8b4"][i])
    w.cyl("ottoman", (-7.263, 1.10, 0.16), 0.244, 0.32, "#403b41")
    desk(w, "sofa_side", -8.37, 0.344, width=0.55, depth=0.526, height=0.48)
    cabinet(w, "tea", -8.594, 3.988, 0, 0.95, 0.47, 1.16, INK)
    w.box("tea_toaster", (-8.415, 3.977, 1.313), (0.42, 0.38, 0.306), WHITE)
    w.box("tea_glass", (-8.415, 3.78, 1.316), (0.29, 0.02, 0.21), INK)
    desk(w, "display", -7.39, 4.915, width=1.5, depth=0.4, height=0.7)
    screen(w, "cinema", -7.39, 4.94, z=0.7)
    rack(w, "linen", -5.51, 1.505, pi, clothes=True)
    w.box("shirt", (-5.52, 1.604, 1.16), (0.434, 0.062, 0.73), "#963964", collision=False)
    for i in range(4):
        w.rod(
            f"hanger{i}",
            (-5.72 + 0.115 * i, 1.507, 1.62),
            (-5.72 + 0.115 * i, 1.581, 1.49),
            0.014,
            INK,
            collision=False,
        )
    rack(w, "garments", -4.52, 4.759, 0, clothes=True, black=True)
    w.box("garments_coat", (-4.55, 4.75, 1.225), (0.61, 0.12, 0.75), INK)
    for j, x in enumerate([-4.84, -7.05]):
        desk(w, f"table{j}", x, 3.128, width=1.556, depth=0.736, height=0.74, red=bool(j))
        for k in range(2):
            chair(w, f"chair{j}_{k}", x + 0.35 - 0.58 * k, 2.466, pi - 0.08)
        chair(w, f"wheelchair{j}", x + 0.124, 3.921, 0, office=True)
        robot_arm(w, f"arm{j}", x + 0.34, 3.209, z=0.74, mini=True)
        robot_arm(w, f"armB{j}", x - 0.32, 3.294, z=0.74, mini=True)
        w.box(f"notes{j}", (x + 0.634, 2.99, 0.745), (0.186, 0.159, 0.01), WHITE)
    for j in range(2):
        cx = -2.80 - 0.427 * j
        w.box(f"bin{j}", (cx, 1.391, 0.296), (0.358, 0.386, 0.592), "#b9bdc4")
        w.box(f"bin_lid{j}", (cx, 1.391, 0.618), (0.38, 0.408, 0.053), WHITE)
        w.box(f"recycling{j}", (cx, 1.391, 0.647), (0.132, 0.088, 0.005), ["#4d976f", BLUE][j], collision=False)
    w.cyl("vacuum", (-2.369, 1.16, 0.05), 0.164, 0.1, INK)
    w.cyl("vacuum_lid", (-2.369, 1.16, 0.111), 0.15, 0.022, WHITE)
    w.box("dolly", (-2.233, 0.217, 0.113), (0.92, 0.587, 0.075), BLUE)
    for i in range(4):
        w.cyl(
            f"dolly_wheel{i}",
            (-2.233 + (-0.34 if i % 2 else 0.34), 0.217 + (-0.202 if i // 2 else 0.202), 0.038),
            0.038,
            0.035,
            INK,
            axis="y",
        )
    for i in (-1, 1):
        w.rod(
            f"dolly_post{i}", (-2.615, 0.217 + i * 0.224, 0.142), (-2.615, 0.217 + i * 0.224, 0.898), 0.014, "#aaaeb6"
        )
    w.rod("dolly_bar", (-2.615, -0.007, 0.898), (-2.615, 0.441, 0.898), 0.014, INK)
    w.box("laundry", (-3.09, 0.302, 0.404), (0.38, 0.411, 0.808), "#ada89d")
    w.box("recycle_card", (-3.993, 1.31, 0.365), (0.776, 0.054, 0.73), WOOD)


def workstations(w):
    # 385-435. Repeated desk kits and a lowered drawing bench.
    for j, (x, y, a) in enumerate(
        [(-6.962, 8.596, HALF), (-7.832, 8.59, -HALF), (-3.87, 8.632, -HALF), (-3.026, 8.63, HALF), (-6.6, 7.19, 0)]
    ):
        desk(w, f"bay{j}", x, y, a, width=1.442, depth=0.755, height=0.74)
        screen(w, f"monitor{j}", x + 0.19 * (-sin(a)), y + 0.19 * cos(a), a, z=0.74, white=j % 2 == 0)
        chair(w, f"office{j}", x + 0.776 * sin(a), y - 0.776 * cos(a), pi + a - 0.18, office=True)
    rack(w, "bookcase", -6.887, 9.62, width=1.45)
    rack(w, "station_shelf", -1.139, 9.62)
    cabinet(w, "lockers", -5.16, 9.525, 0, 1.19, 0.555, 2.37, INK)
    for k in range(6):
        w.box(
            f"books{k}",
            (-3.984, 8.98, 0.76 + 0.04 * k),
            (0.29, 0.21, 0.04),
            WHITE if k % 2 else "#cccbc9",
            yaw=0.12 * cos(k),
        )
    desk(w, "draw", -0.642, 6.958, -HALF, width=1.584, depth=0.779, height=0.64)
    robot_arm(w, "draw_arm", -0.493, 6.622, -HALF, z=0.64)
    w.box("sketchbook", (-0.794, 6.605, 0.649), (0.244, 0.30, 0.018), "#fffef9")
    w.box("stop_base", (-0.579, 6.914, 0.67), (0.114, 0.111, 0.060), "#ffcf2e")
    w.cyl("stop_button", (-0.579, 6.914, 0.718), 0.044, 0.036, RED)
    w.box("notebook", (-0.7, 7.406, 0.658), (0.235, 0.414, 0.036), INK, yaw=-0.19)
    w.box("sticker", (-0.693, 7.423, 0.678), (0.163, 0.012, 0.005), "#acb7c4", collision=False)
    pen = w.body("marker", pos=(-0.801, 6.634, 0.671), yaw=0.21)
    pen.free("marker_free")
    pen.cyl("marker_barrel", (0, 0, 0), 0.009, 0.132, WHITE, axis="x", mass=0.021)
    pen.cyl("marker_cap", (0.08, 0, 0), 0.009, 0.028, INK, axis="x", mass=0.006)
    desk(w, "high", -0.63, 8.391, -HALF, width=1.17, depth=0.621, height=0.92)
    robot_arm(w, "high_arm", -0.46, 8.341, -HALF, z=0.92)
    desk(w, "rear", 0.338, 5.657, -HALF, width=1.034, depth=0.712, height=0.637)
    robot_arm(w, "rear_arm", 0.336, 5.75, -HALF, z=0.637, mini=True)
    for i, (x, y, yaw) in enumerate(
        [(-1.64, 4.064, -HALF), (-0.636, 4.998, -HALF), (0.294, 4.772, 0), (-4.077, 1.829, -HALF)]
    ):
        n = f"mobile{i}"
        m = w.body(n, pos=(x, y, 0), yaw=yaw)
        if i == 0:
            m.box(n + "base", (0, 0, 0.146), (0.506, 0.611, 0.272), INK)
            for j in [-1, 1]:
                m.cyl(f"{n}wheel{j}", (0.254 * j, 0, 0.115), 0.115, 0.058, "#424551", axis="x")
            m.box(n + "mast", (0, 0.154, 0.826), (0.134, 0.134, 1.139), INK)
            m.box(n + "stripe", (0, 0.079, 0.912), (0.062, 0.016, 0.652), "#bebfc6", collision=False)
            robot_arm(m, n + "upper", 0, 0.068, z=0.931)
        else:
            m.cyl(n + "base", (0, 0, 0.081), 0.154, 0.162, INK)
            m.cyl(n + "post", (0, 0, 0.356), 0.121, 0.423, WHITE)
            m.box(n + "chassis", (0, 0, 0.624), (0.249, 0.21, 0.136), INK)
            robot_arm(m, n + "upper", 0, 0, z=0.685, mini=True)
    for i in range(3):
        g = w.body(f"parcel{i}", pos=(0.98 + 0.27 * i, 5.396, 0.151))
        g.free(f"parcel_free{i}")
        g.box(f"crate{i}", (0, 0, 0), (0.252, 0.389, 0.301), WOOD, mass=0.48)
        g.box(f"tape{i}", (0, 0, 0.151), (0.045, 0.38, 0.001), "#edd3ae", collision=False)


def details(w):
    # Furniture and electronics observed in 45, 135, 330, 385, 420, 425 and 520.
    # Simplified proxies. Visible cords have no collision or electrical behavior.
    for i, (x, y) in enumerate([(1.51, 5.97), (1.08, 5.928), (0.49, 3.73)]):
        b = w.body(f"storage{i}", pos=(x, y, 0))
        b.box(f"storage_box{i}", (0, 0, 0.223), (0.403, 0.46, 0.446), WOOD)
        b.box(f"storage_tape{i}", (0, 0, 0.447), (0.04, 0.45, 0.002), "#dec196", collision=False)
        b.box(f"shipping_tag{i}", (-0.202, 0.058, 0.282), (0.003, 0.125, 0.086), WHITE, collision=False)
    w.box("road_case", (1.59, 6.937, 0.601), (0.501, 0.506, 1.202), INK)
    for a in (-1, 1):
        w.box(f"edge{a}", (1.334, 6.937 + 0.209 * a, 0.601), (0.012, 0.024, 1.20), "#aaaeb1", collision=False)
        w.box(f"latch{a}", (1.32, 6.935, 0.601 + 0.26 * a), (0.031, 0.05, 0.086), "#84848a")
    for i in range(3):
        w.box(f"sink_tile{i}", (1.941, 3.905 + 0.41 * i, 1.11), (0.027, 0.408, 0.396), "#f7f7f6")
    w.box("black_cart", (-5.809, 0.146, 0.363), (0.431, 0.466, 0.726), INK)
    w.box("black_cart_panel", (-5.809, 0.38, 0.393), (0.397, 0.006, 0.323), "#323336", collision=False)
    w.box("cart_trim", (-5.809, 0.38, 0.617), (0.295, 0.01, 0.025), "#737272", collision=False)
    for j in range(3):
        w.box(
            f"cushion_stack{j}",
            (-8.258, 0.392, 0.56 + 0.116 * j),
            (0.376, 0.335, 0.116),
            ["#466789", "#852e36", "#70bbc8"][j],
            yaw=0.12 * sin(j),
        )
    x, y = -4.49, 1.86
    w.cyl("fanbase", (x, y, 0.035), 0.144, 0.07, WHITE)
    w.cyl("fanpost", (x, y, 0.331), 0.022, 0.561, WHITE)
    w.cyl("fanhousing", (x, y, 0.675), 0.183, 0.1, "#c6cbd0", axis="y")
    w.cyl("fancenter", (x, y + 0.06, 0.675), 0.047, 0.04, WHITE, axis="y")
    for k in range(18):
        w.rod(
            f"fantrim{k}",
            (x, y + 0.055, 0.675),
            (x + 0.177 * cos(k * pi / 9), y + 0.055, 0.675 + 0.177 * sin(k * pi / 9)),
            0.004,
            WHITE,
            collision=False,
        )
    for j in range(3):
        cx = -0.163 + j * 0.123
        w.box(f"power{j}", (cx, 5.53, 0.044), (0.097, 0.26, 0.088), "#30353b")
        for k in range(18):

            def cable(i, cx=cx, j=j):
                return (cx + 0.169 * sin(i * 0.8), 5.62 + i * 0.066, 0.008 + 0.003 * j)

            w.rod(f"cord{j}_{k}", cable(k), cable(k + 1), 0.006, INK, collision=False)
    for j in range(2):
        for k in range(12):

            def lead(i, j=j):
                return (
                    -0.336 - 0.265 * i / 12,
                    6.641 + 0.042 * j + 0.641 * i / 12 + 0.065 * sin(i * 0.8),
                    0.648 + j * 0.007,
                )

            w.rod(f"lead{j}_{k}", lead(k), lead(k + 1), 0.005, INK, collision=False)
    for k in range(2):
        x = -3.871 + k * 0.836
        w.box(f"keyboard{k}", (x, 8.215, 0.756), (0.146, 0.299, 0.032), "#232632")
        for j in range(11):
            w.box(f"keys{k}_{j}", (x, 8.087 + 0.025 * j, 0.774), (0.131, 0.017, 0.006), "#4c5155", collision=False)
    w.box("notepad", (-0.581, 7.061, 0.648), (0.121, 0.113, 0.016), "#db9c65")
    for j in range(4):
        w.box(f"ink{j}", (-0.54 - 0.015 * j, 7.061, 0.657), (0.004, 0.084, 0.002), "#583928", collision=False)
