"""Compact refrigerator inferred from fit frames 81, 89–107 and 110–117.

Observed: a right hinge, lower pull, four cold blue shelf edges, two door
racks, a single blue-label bottle and counter appliances. Scale, clearances,
lower drawer motion, hidden walls, bottle fill mass and joint resistance are
priors. Coordinates are in metres, with the front facing local -Y.
"""

from math import cos, pi, sin

WHITE = "#f4f3ef"
ENAMEL = "#e7e9ee"
LINER = "#dfe7ec"
GASKET = "#a6acb7"
GLASS = "#b8e3f587"
RIM = "#e9f6ff"
HINGE_X, HINGE_Y = 0.241, -0.263
BOTTLE_CENTER = (0.115, -0.145, 0.599)


def build(w, x, y, yaw):
    """Install the case and independent free bottle in a 0.50 × 0.55 m footprint."""
    case = w.body("fridge_case", pos=(x, y, 0), yaw=yaw)
    case.box("fridge_toe", (0, 0.025, 0.018), (0.458, 0.455, 0.036), "#525864")
    case.box("fridge_base", (0, 0.031, 0.045), (0.50, 0.488, 0.018), ENAMEL)
    case.box("fridge_back", (0, 0.255, 0.599), (0.45, 0.04, 1.09), LINER)
    for side in (-1, 1):
        case.box(f"fridge_wall_{side}", (0.2375 * side, 0.031, 0.599), (0.025, 0.488, 1.09), ENAMEL)
    case.box("fridge_divider", (0, 0.011, 0.352), (0.45, 0.448, 0.032), LINER)
    case.box("fridge_shadow", (0, -0.218, 0.349), (0.49, 0.01, 0.028), "#525864")
    case.box("fridge_top", (0, 0.031, 1.152), (0.50, 0.488, 0.016), WHITE)
    for i, z in enumerate((0.52, 0.652, 0.79, 0.942)):
        case.box(f"fridge_shelf_{i}", (0, 0.102, z), (0.44, 0.262, 0.007), GLASS)
        case.box(f"fridge_shelf_lip_{i}", (0, -0.031, z), (0.44, 0.006, 0.01), RIM)
        for side in (-1, 1):
            case.box(f"fridge_shelf_support_{i}_{side}", (0.215 * side, 0.118, z - 0.009), (0.02, 0.232, 0.011), GASKET)
    _freezer(case)
    _door(case)
    _appliances(case)

    # The bottle is supported entirely by contacts with the moving door bin.
    bx, by, bz = BOTTLE_CENTER
    bottle = w.body(
        "fridge_bottle", pos=(x + bx * cos(yaw) - by * sin(yaw), y + bx * sin(yaw) + by * cos(yaw), bz), yaw=yaw
    )
    _water(bottle)


def _freezer(case):
    drawer = case.body("fridge_freezer", pos=(0, -0.25, 0.19))
    drawer.slide("fridge_slide", axis=(0, -1, 0), limits=(0, 0.30), damping=6, friction=1)
    drawer.box("fridge_freezer_face", (0, 0, 0), (0.49, 0.05, 0.294), ENAMEL, mass=2)
    drawer.box("fridge_freezer_floor", (0, 0.231, -0.117), (0.418, 0.412, 0.016), LINER, mass=0.65)
    drawer.box("fridge_freezer_back", (0, 0.429, -0.012), (0.418, 0.016, 0.194), LINER, mass=0.3)
    for side in (-1, 1):
        drawer.box(f"fridge_freezer_side_{side}", (0.201 * side, 0.223, -0.012), (0.016, 0.396, 0.194), LINER, mass=0.3)
        drawer.cyl(
            f"fridge_freezer_foot_{side}", (0.078 * side, -0.031, 0.038), 0.029, 0.012, WHITE, axis="y", mass=0.03
        )
        drawer.cyl(
            f"fridge_freezer_stem_{side}", (0.078 * side, -0.052, 0.038), 0.015, 0.038, WHITE, axis="y", mass=0.02
        )
    drawer.cyl("fridge_freezer_handle", (0, -0.071, 0.038), 0.014, 0.176, WHITE, axis="x", mass=0.08)


def _door(case):
    door = case.body("fridge_door", pos=(HINGE_X, HINGE_Y, 0))
    door.hinge("fridge_hinge", axis=(0, 0, 1), limits=(0, 1.79), damping=0.55, friction=0.15)

    # Dimensions below use closed case coordinates for easy clearance checks.
    def p(x, y, z):
        return x - HINGE_X, y - HINGE_Y, z

    door.box("fridge_panel", p(0, -0.25, 0.754), (0.49, 0.05, 0.786), ENAMEL, mass=4.1)
    door.box("fridge_seal", p(0, -0.222, 0.754), (0.482, 0.006, 0.768), GASKET, mass=0.17)
    door.box("fridge_liner", p(0, -0.212, 0.754), (0.418, 0.014, 0.73), LINER, mass=0.48)
    door.box("fridge_upper_lip", p(0, -0.279, 1.104), (0.487, 0.008, 0.009), WHITE, mass=0.04)
    door.cyl("fridge_inner_trim", p(0, -0.188, 1.083), 0.017, 0.417, WHITE, axis="x", mass=0.1)
    for side in (-1, 1):
        z = 0.765 + side * 0.085
        door.cyl(f"fridge_foot_{side}", p(-0.183, -0.284, z), 0.032, 0.018, WHITE, axis="y", mass=0.05)
        door.cyl(f"fridge_stem_{side}", p(-0.183, -0.308, z), 0.016, 0.042, WHITE, axis="y", mass=0.03)
    door.cyl("fridge_handle", p(-0.183, -0.327, 0.765), 0.014, 0.19, WHITE, mass=0.12)

    # Leave the top of each rack open. The bottom bin's inside floor is z=.443.
    for rack, z, h in (("water", 0.438, 0.097), ("egg", 0.904, 0.058)):
        prefix = f"fridge_{rack}"
        door.box(prefix + "_floor", p(0, -0.143, z), (0.372, 0.124, 0.01), GLASS, mass=0.09)
        door.box(prefix + "_guard", p(0, -0.084, z + 0.005 + h / 2), (0.372, 0.006, h), GLASS, mass=0.06)
        door.box(prefix + "_rim", p(0, -0.084, z + h + 0.005), (0.372, 0.006, 0.003), RIM, collision=False)
        for side in (-1, 1):
            door.box(
                f"{prefix}_end_{side}", p(0.183 * side, -0.146, z + 0.005 + h / 2), (0.006, 0.118, h), GLASS, mass=0.025
            )
            door.box(
                f"{prefix}_rail_{side}",
                p(0.183 * side, -0.146, z + h + 0.005),
                (0.006, 0.118, 0.003),
                RIM,
                collision=False,
            )
    for row in range(2):
        for col in range(6):
            door.cyl(
                f"fridge_egg_cup_{row}_{col}",
                p(0.057 * (col - 2.5), -0.175 + row * 0.058, 0.921),
                0.023,
                0.023,
                "#8ebad786",
                collision=False,
            )
    # Small white clip-on caddy at the hinge end of the egg tray.
    door.box("fridge_caddy", p(0.116, -0.064, 0.897), (0.122, 0.034, 0.003), WHITE, mass=0.01)
    for side in (-1, 1):
        door.box(
            f"fridge_caddy_long_{side}",
            p(0.116, -0.064 + 0.0155 * side, 0.9255),
            (0.122, 0.003, 0.054),
            WHITE,
            mass=0.01,
        )
        door.box(
            f"fridge_caddy_short_{side}",
            p(0.116 + 0.0595 * side, -0.064, 0.9255),
            (0.003, 0.028, 0.054),
            WHITE,
            mass=0.005,
        )


def _water(bottle):
    bottle.free("fridge_bottle_free")
    bottle.cyl("fridge_pet", (0, 0, -0.036), 0.045, 0.238, "#c6e8ef64", mass=0.29)
    bottle.cyl("fridge_shoulder", (0, 0, 0.091), 0.039, 0.016, "#bed9e571", mass=0.012)
    bottle.cyl("fridge_taper", (0, 0, 0.107), 0.031, 0.016, "#bed9e56f", mass=0.009)
    bottle.cyl("fridge_neck", (0, 0, 0.122), 0.018, 0.014, "#dee9edb0", mass=0.006)
    bottle.cyl("fridge_cap", (0, 0, 0.142), 0.019, 0.026, WHITE, mass=0.009)
    bottle.cyl("fridge_tamper_ring", (0, 0, 0.128), 0.021, 0.004, "#d1d6df", collision=False)
    for i in range(7):
        bottle.cyl(f"fridge_pet_rib_{i}", (0, 0, -0.143 + 0.018 * i), 0.0458, 0.002, "#effbff85", collision=False)
    for i in range(10):
        a = i * pi / 5
        bottle.sphere(
            f"fridge_pet_foot_{i}", (0.033 * cos(a), 0.033 * sin(a), -0.147), 0.008, "#d8edf8c4", collision=False
        )
    for i, (z, h, color) in enumerate(
        (
            (-0.009, 0.013, "#102e54"),
            (0.0, 0.005, "#cf794a"),
            (0.019, 0.033, "#dfe9ec"),
            (0.042, 0.013, "#5484a8"),
            (0.064, 0.031, "#104d8a"),
        )
    ):
        bottle.cyl(f"fridge_label_{i}", (0, 0, z), 0.0455, h, color, collision=False)


def _appliances(case):
    """Fixed props from fit 81–82. Cable routes beyond the plugs are approximate."""
    top = case.body("fridge_counter", pos=(0, 0, 1.16))
    top.box("fridge_multitap", (-0.264, 0.113, -0.17), (0.028, 0.055, 0.213), WHITE)
    top.box("fridge_switch", (-0.279, 0.113, -0.086), (0.004, 0.021, 0.019), "#b74834", collision=False)
    for i, color in enumerate(("#5b6069", "#181b25", "#efebe6", "#2c323e")):
        z = -0.125 - i * 0.039
        top.box(f"fridge_plug_{i}", (-0.293, 0.113, z), (0.03, 0.03, 0.025), color, collision=False)
        top.rod(
            f"fridge_strain_relief_{i}",
            (-0.308, 0.113, z),
            (-0.318, 0.113, z + (0.008 if i == 0 else -0.008)),
            0.005,
            color,
            collision=False,
        )
        # Route cables along the side and out of sight at the rear edge.
        path = [
            (-0.318, 0.113, z + (0.008 if i == 0 else -0.008)),
            (-0.328, 0.117, z + (0.014 if i == 0 else -0.019)),
            (-0.331, 0.129, z - 0.011 - 0.019 * i),
            (-0.328, 0.147, z - 0.077 - 0.025 * i),
            (-0.312, 0.177, z - 0.150 - 0.025 * i),
            (-0.277, 0.226, z - 0.196 - 0.025 * i),
            (-0.254, 0.273, z - 0.204 - 0.025 * i),
        ]
        for j, (start, end) in enumerate(zip(path, path[1:], strict=False)):
            top.rod(f"fridge_cable_{i}_{j}", start, end, 0.0036, color, collision=False)

    cooker = top.body("fridge_cooker", pos=(-0.113, 0.133, 0))
    cooker.box("fridge_cooker_base", (0, 0, 0.008), (0.166, 0.166, 0.016), "#505661")
    cooker.box("fridge_cooker_case", (0, 0, 0.086), (0.158, 0.182, 0.14), WHITE)
    cooker.box("fridge_cooker_lid", (0, 0, 0.164), (0.158, 0.156, 0.016), WHITE)
    for side in (-1, 1):
        cooker.box(f"fridge_cooker_side_{side}", (0.0855 * side, 0, 0.086), (0.013, 0.156, 0.14), WHITE)
        cooker.cyl(
            f"fridge_cooker_roll_{side}", (0.079 * side, 0, 0.159), 0.013, 0.156, WHITE, axis="y", collision=False
        )
        cooker.cyl(
            f"fridge_cooker_edge_{side}", (0, 0.078 * side, 0.159), 0.013, 0.158, WHITE, axis="x", collision=False
        )
        for corner in (-1, 1):
            cooker.cyl(
                f"fridge_cooker_corner_{side}_{corner}",
                (0.079 * side, 0.078 * corner, 0.0875),
                0.013,
                0.143,
                WHITE,
                collision=False,
            )
            cooker.sphere(
                f"fridge_cooker_cap_{side}_{corner}",
                (0.079 * side, 0.078 * corner, 0.159),
                0.013,
                WHITE,
                collision=False,
            )
    cooker.cyl("fridge_cooker_vent", (0, 0, 0.174), 0.029, 0.004, "#bbc5d0", collision=False)
    cooker.box("fridge_cooker_panel", (0, -0.093, 0.084), (0.16, 0.005, 0.11), "#b1bac8", collision=False)
    cooker.box("fridge_cooker_display", (-0.046, -0.096, 0.115), (0.048, 0.002, 0.018), "#444d57", collision=False)
    cooker.box("fridge_cooker_sticker", (0.052, -0.096, 0.055), (0.051, 0.002, 0.034), "#9b4054", collision=False)
    for i in range(4):
        cooker.cyl(
            f"fridge_cooker_button_{i}",
            (-0.008 + 0.024 * i, -0.098, 0.115),
            0.009,
            0.004,
            WHITE if i < 3 else "#bd652d",
            axis="y",
            collision=False,
        )

    kettle = top.body("fridge_kettle", pos=(0.095, 0.133, 0))
    kettle.cyl("fridge_kettle_base", (0, 0, 0.009), 0.077, 0.018, GASKET)
    kettle.cyl("fridge_kettle_body", (0, 0, 0.088), 0.072, 0.14, WHITE)
    kettle.cyl("fridge_kettle_lid", (0, 0, 0.163), 0.063, 0.01, ENAMEL)
    kettle.cyl("fridge_kettle_knob", (0, 0, 0.173), 0.024, 0.01, WHITE)
    kettle.rod("fridge_kettle_spout", (-0.051, 0, 0.124), (-0.098, 0, 0.162), 0.016, WHITE)
    kettle.box("fridge_kettle_gauge", (0, -0.072, 0.09), (0.024, 0.002, 0.077), "#91aac4", collision=False)
    kettle.rod("fridge_kettle_handle", (0.104, 0, 0.046), (0.104, 0, 0.145), 0.011, ENAMEL)
    for i, z in enumerate((0.046, 0.145)):
        kettle.rod(f"fridge_kettle_bridge_{i}", (0.068, 0, z), (0.104, 0, z), 0.011, ENAMEL)

    top.box("fridge_packet", (-0.184, -0.15, 0.009), (0.096, 0.086, 0.018), "#badfdc")
    top.box("fridge_packet_label", (-0.184, -0.15, 0.019), (0.083, 0.076, 0.002), WHITE, collision=False)
    top.box("fridge_soap", (-0.088, -0.093, 0.053), (0.073, 0.073, 0.106), "#cfd6e5")
    top.box("fridge_soap_label", (-0.088, -0.13, 0.056), (0.057, 0.002, 0.077), "#a09cb8", collision=False)
    top.cyl("fridge_pump", (-0.088, -0.093, 0.13), 0.013, 0.048, ENAMEL)
    top.box("fridge_pump_head", (-0.099, -0.093, 0.158), (0.052, 0.014, 0.009), WHITE)
    for i, color in enumerate((WHITE, "#b3dedb")):
        cx = 0.023 + 0.112 * i
        top.box(f"fridge_tissue_box_{i}", (cx, -0.075, 0.033), (0.103, 0.173, 0.066), color)
        top.box(f"fridge_tissue_slot_{i}", (cx, -0.075, 0.067), (0.02, 0.106, 0.002), GASKET, collision=False)
        top.box(
            f"fridge_tissue_{i}",
            (cx, -0.075, 0.084),
            (0.003, 0.09, 0.044),
            WHITE,
            euler=(0.13, 0.29, 0.06),
            collision=False,
        )
