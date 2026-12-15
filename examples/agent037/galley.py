"""Kitchen and entry fit from RGB frames 10, 15, 35–50, 135, 365, 517–550.

Fixed clutter, solid equipment envelopes and concealed pipe routes are priors.
The basin has an actual recess. Wirework, print, cables and trim are visual only.
"""

from math import cos, pi, sin

from ego_sim.worlds.builder import Body, rgba, vec

WHITE = "#fbfbfa"
CREAM = "#fffdf3"
BLACK = "#191920"
BLUE = "#123f87"
GREY = "#989da4"
CARDBOARD = "#b3865f"


def _sink(w):
    # Counter corners from 10, 45, 550 and basin outline backprojected from 50.
    g = w.body("kitchen")
    g.box("plinth", (1.65, 4.33, 0.046), (0.51, 1.24, 0.092), "#49372c")
    g.box("cupboard", (1.65, 4.33, 0.372), (0.55, 1.248, 0.56), "#d0bfa5")
    for i, (y, width) in enumerate([(3.984, 0.54), (4.437, 0.35), (4.787, 0.34)]):
        g.box(f"cupboard_face{i}", (1.36, y, 0.47), (0.029, width, 0.755), "#e7d4b8")
        cy = [4.182, 4.544, 4.666][i]
        g.rod(f"cupboard_bar{i}", (1.313, cy, 0.39), (1.313, cy, 0.525), 0.007, GREY)
        for k, z in enumerate([0.39, 0.525]):
            g.rod(f"cupboard_foot{i}_{k}", (1.31, cy, z), (1.35, cy, z), 0.007, GREY)
    for i, (x, y, u, v) in enumerate(
        [
            (1.63, 3.99, 0.62, 0.60),
            (1.63, 4.921, 0.62, 0.082),
            (1.385, 4.585, 0.13, 0.59),
            (1.88, 4.585, 0.12, 0.59),
        ]
    ):
        g.box(f"counter{i}", (x, y, 0.87), (u, v, 0.04), CREAM)
    g.box("wash_floor", (1.635, 4.585, 0.662), (0.37, 0.59, 0.02), "#777980")
    for j, (x, y, u, v) in enumerate(
        [(1.44, 4.585, 0.02, 0.59), (1.83, 4.585, 0.02, 0.59), (1.635, 4.28, 0.37, 0.02), (1.635, 4.89, 0.37, 0.02)]
    ):
        g.box(f"basin{j}", (x, y, 0.761), (u, v, 0.178), "#94969c")
    g.cyl("plug", (1.63, 4.544, 0.674), 0.059, 0.004, "#494a4d", collision=False)
    g.cyl("drain", (1.63, 4.544, 0.678), 0.042, 0.004, "#26282c", collision=False)
    g.box("splash", (1.937, 4.33, 1.025), (0.016, 1.276, 0.27), "#e4dfd8")
    g.box("splash_trim", (1.921, 4.33, 0.989), (0.016, 1.275, 0.014), "#b9b3ac")
    g.cyl("tap_base", (1.855, 4.567, 0.942), 0.024, 0.104, GREY)
    g.box("tap_lever", (1.836, 4.561, 0.991), (0.055, 0.035, 0.016), "#90bc4f")
    for i in range(10):

        def pt(j):
            return (1.76 + 0.088 * cos(j * pi / 10), 4.567, 0.948 + 0.072 * sin(j * pi / 10))

        g.rod(f"tap_curve{i}", pt(i), pt(i + 1), 0.011, "#c0c2c3")
    g.cyl("tap_mouth", (1.672, 4.567, 0.941), 0.014, 0.019, BLACK)
    for i, color in enumerate(["#b2d7ca", "#dd7744"]):
        y = 4.57 + 0.084 * i
        g.cyl(f"bottle{i}", (1.768, y, 0.754), 0.033, 0.164, color)
        g.cyl(f"cap{i}", (1.768, y, 0.844), 0.022, 0.016, color)
    g.cyl("roll", (1.856, 4.345, 0.968), 0.041, 0.156, WHITE)
    g.cyl("roll_core", (1.856, 4.345, 1.047), 0.016, 0.003, GREY, collision=False)
    for i in range(7):
        g.rod(
            f"rack_bar{i}",
            (1.424, 4.802 + 0.019 * i, 0.917),
            (1.846, 4.802 + 0.019 * i, 0.917),
            0.003,
            WHITE,
            collision=False,
        )
    g.box("rack_end", (1.63, 4.933, 0.951), (0.431, 0.022, 0.119), WHITE)
    for i in range(12):
        x = 1.427 + 0.036 * i
        g.rod(f"rack_spoke{i}", (x, 4.92, 0.915), (x, 4.92, 1.031), 0.002, GREY, collision=False)
    # Instruction placard. Color blocks only, no invented text.
    g.box("leaflet", (1.396, 4.457, 0.891), (0.15, 0.31, 0.002), "#f1eeed", collision=False)
    for i, color in enumerate(["#dfecdc", "#c7d0e4", "#f7dfdf"]):
        y = 4.358 + i * 0.098
        g.box(f"guide{i}", (1.371, y, 0.893), (0.073, 0.09, 0.001), color, collision=False)
        for j in range(3):
            g.box(f"line{i}_{j}", (1.359 + 0.017 * j, y, 0.894), (0.005, 0.063, 0.001), GREY, collision=False)
    g.box("legend", (1.449, 4.46, 0.893), (0.01, 0.251, 0.001), "#913b3f", collision=False)
    g.box("hob_base", (1.726, 3.977, 0.913), (0.304, 0.29, 0.046), "#c5c6c5")
    g.box("hob", (1.726, 3.977, 0.949), (0.319, 0.31, 0.026), "#222125")
    g.cyl("ring", (1.726, 3.977, 0.963), 0.108, 0.002, "#110f11", collision=False)
    g.cyl("switch_hob", (1.812, 3.767, 0.902), 0.043, 0.024, "#9c2418")
    g.cyl("switch_inlay", (1.812, 3.767, 0.915), 0.028, 0.002, "#bf392d", collision=False)
    # Sideboard and countertop oven.
    b = Body(w.node.find("body[@name='sideboard']"))
    b.node.find("geom[@name='sideboardtop']").set("rgba", rgba("#946444"))
    b.node.find("geom[@name='basket']").set("rgba", rgba("#9d8c4d"))
    b.box("oven_handle", (0, -0.243, 1.18), (0.442, 0.038, 0.03), WHITE)
    b.box("oven_glass", (0, -0.219, 1.093), (0.473, 0.015, 0.195), "#100f15")
    b.box("oven_display", (0, -0.222, 0.951), (0.133, 0.018, 0.047), BLACK)
    for j, x in enumerate([-0.155, 0.155]):
        b.cyl(f"dial{j}", (x, -0.226, 0.949), 0.027, 0.031, GREY, axis="y")
        b.cyl(f"dial{j}_inner", (x, -0.243, 0.949), 0.021, 0.004, WHITE, axis="y", collision=False)
    b.box("napkin_case", (-0.144, -0.149, 1.282), (0.161, 0.105, 0.072), WHITE)
    b.box("napkin_print", (-0.144, -0.203, 1.282), (0.141, 0.006, 0.046), "#929fb7", collision=False)


def _entry(w):
    # Shoe rack, cloth basket and sorting station in 15, 135, 517, 525.
    g = w.body("entry_rack", (-3.141, 0.203, 0))
    for i in range(4):
        g.box(f"tier{i}", (0, 0, 0.077 + 0.207 * i), (0.329, 0.444, 0.017), "#757571")
    for k in range(4):
        g.cyl(f"post{k}", (0.161 * (-1) ** k, 0.22 * (-1) ** (k // 2), 0.41), 0.009, 0.82, GREY)
    for j in range(2):
        g.cyl(f"shoe_rail{j}", (0.161 * (-1) ** j, 0, 0.82), 0.011, 0.45, GREY, axis="y")
        for i, (x, y, z, c) in enumerate(
            [(-3.150, 0.117 + j * 0.16, 0.726, "#24273b"), (0.04, -0.144 + j * 0.18, 0.025, BLACK)]
        ):
            g.box(f"slipper{i}_{j}", (x + 3.141, y - 0.203, z), (0.233, 0.107, 0.045), c, yaw=0.05)
            g.box(f"toe{i}_{j}", (x + 3.093, y - 0.203, z + 0.049), (0.136, 0.117, 0.068), c, yaw=0.05)
    g.cyl("red_tube", (0, -0.573, 0.283), 0.106, 0.566, "#af361d")
    g.cyl("red_trim", (0, -0.573, 0.032), 0.122, 0.064, BLACK)
    g.cyl("hose_pump", (1.06, -0.704, 0.335), 0.017, 0.67, BLACK)
    g.cyl("hose_handle", (1.06, -0.704, 0.67), 0.017, 0.269, BLACK, axis="x")
    g.cyl("hose_plate", (1.06, -0.704, 0.015), 0.092, 0.03, BLACK)
    wash = w.body("hamper", (-3.118, 0.717, 0))
    wash.box("linen_fill", (0, 0, 0.173), (0.31, 0.375, 0.346), "#30455b")
    for j in range(4):
        side = wash.body(f"frame{j}", yaw=j * pi / 2)
        d = 0.193 if j % 2 == 0 else 0.167
        a = 0.167 if j % 2 == 0 else 0.194
        side.box(f"fabric{j}", (0, d, 0.378), (a * 2, 0.012, 0.756), "#b4afa8")
        side.rod(f"wire_rim{j}", (-a, d, 0.756), (a, d, 0.756), 0.008, WHITE, collision=False)
        if j % 2 == 0:
            for k in [-1, 1]:
                side.rod(
                    f"brace{j}_{k}", (-k * a, d + 0.014, 0), (k * a, d + 0.014, 0.75), 0.009, WHITE, collision=False
                )
    for i in range(2):
        b = w.body(f"sorting{i}", (-2.917 - i * 0.351, 1.308, 0))
        b.box(f"bin{i}", (0, 0, 0.28), (0.28, 0.338, 0.56), "#e6e7ec")
        b.box(f"bin_lid{i}", (0, 0, 0.59), (0.324, 0.378, 0.06), WHITE)
        b.box(f"bin_panel{i}", (0, 0, 0.629), (0.276, 0.302, 0.018), "#c8c9c9")
        b.box(f"bin_latch{i}", (0, 0.163, 0.62), (0.103, 0.038, 0.02), "#a8a9ae", collision=False)
        b.box(f"pedal{i}", (0, 0.186, 0.028), (0.147, 0.05, 0.045), GREY)
        for j in range(6):
            b.box(f"teeth{i}_{j}", (-0.052 + j * 0.021, 0.186, 0.053), (0.014, 0.047, 0.008), WHITE, collision=False)
        for j, c in enumerate([["#4d976f", "#be474c"], ["#307eb2", "#505050", "#d6783a"]][i]):
            b.box(f"label{i}_{j}", (0.036 * (i + 1) - j * 0.072, 0.068, 0.64), (0.06, 0.057, 0.004), c, collision=False)
            b.box(
                f"mark{i}_{j}",
                (0.036 * (i + 1) - j * 0.072, 0.068, 0.643),
                (0.012, 0.035, 0.002),
                WHITE,
                collision=False,
            )
    b.box("recycle_print", (0, 0.171, 0.434), (0.168, 0.006, 0.147), "#72707b", collision=False)
    v = w.body("cleaner", (-2.55, 1.02, 0))
    v.cyl("vacuum", (0, 0, 0.05), 0.164, 0.1, BLACK)
    v.cyl("vacuum_lid", (0, 0, 0.111), 0.15, 0.022, "#ceced0")
    v.cyl("vacuum_eye", (0, -0.077, 0.129), 0.014, 0.015, BLACK, collision=False)
    v.box("vacuum_station", (0, -0.17, 0.051), (0.127, 0.082, 0.102), BLACK)
    for i in range(2):
        x = -2.62
        y = 0.217 + 0.223 * (-1) ** i
        w.box(f"mount{i}", (x, y, 0.17), (0.072, 0.06, 0.06), "#eabd41", collision=False)
        for j in range(3):
            w.cyl(f"bolt{i}_{j}", (x + 0.38 * j, y, 0.152), 0.013, 0.005, BLACK, collision=False)
    w.box("dolly_handle_plate", (-2.614, 0.217, 0.547), (0.026, 0.431, 0.134), "#414449")
    w.box("return_card", (-3.79, 1.07, 0.343), (0.637, 0.049, 0.686), CARDBOARD)
    w.box("station", (-3.74, 1.338, 0.065), (0.283, 0.229, 0.13), WHITE)
    w.cyl("station_stop", (-3.664, 1.359, 0.154), 0.032, 0.048, "#9a2130")
    w.cyl("station_post", (-3.816, 1.338, 0.276), 0.014, 0.292, BLACK)
    w.box("station_sign", (-3.816, 1.338, 0.395), (0.141, 0.038, 0.184), CREAM)
    w.box("station_icon", (-3.816, 1.362, 0.395), (0.064, 0.011, 0.114), "#265179", collision=False)
    # The right side locker has a gap for two upright cleaners.
    w.box("tall_unit", (1.686, 1.52, 1.01), (0.596, 0.688, 2.02), "#d3d5db")
    w.box("tall_door", (1.37, 1.696, 1.01), (0.036, 0.327, 2.016), "#eeeeed")
    w.box("tall_latch", (1.333, 1.692, 1.288), (0.05, 0.151, 0.18), BLACK)
    for j in range(2):
        y = 1.986 + 0.233 * j
        w.box(f"upright_base{j}", (1.573, y, 0.045), (0.303, 0.203, 0.09), WHITE)
        w.cyl(f"upright{j}", (1.573, y, 0.531), 0.029, 0.884, WHITE)
        w.box(f"upright_motor{j}", (1.573, y, 0.954), (0.084, 0.074, 0.188), WHITE)
        w.box(f"upright_switch{j}", (1.526, y, 0.983), (0.016, 0.035, 0.064), BLACK)
    w.cyl("entry_cylinder", (0.768, 0.705, 0.265), 0.086, 0.53, "#ad1221")
    w.cyl("entry_cap", (0.768, 0.705, 0.554), 0.044, 0.048, GREY)
    w.box("entry_notice", (0.895, 0.705, 0.871), (0.012, 0.215, 0.158), "#ad514d", collision=False)


def _carts(w):
    # Two adjacent load platforms and an independent rolling crate. The taller
    # items have simple envelopes. Cords and mesh sides do not generate contact.
    for i, (x, y, width, depth, c) in enumerate(
        [
            (0.426, 1.55, 0.48, 0.664, "#28433a"),
            (0.397, 2.896, 0.506, 1.886, "#c8a37c"),
            (0.825, 4.68, 0.449, 0.551, BLUE),
        ]
    ):
        g = w.body(f"cart{i}", pos=(x, y, 0))
        g.box(f"deck{i}", (0, 0, 0.138), (width, depth, 0.03), c)
        for k in range(4):
            g.cyl(
                f"wheel{i}_{k}",
                ((width / 2 - 0.053) * (-1) ** k, (depth / 2 - 0.152) * (-1) ** (k // 2), 0.062),
                0.062,
                0.037,
                BLACK,
                axis="x",
            )
    for j in range(2):
        w.rod(f"green_trolley{j}", (0.243 + 0.363 * j, 1.228, 0.157), (0.243 + 0.363 * j, 1.228, 0.82), 0.012, GREY)
    w.cyl("green_grip", (0.425, 1.228, 0.82), 0.021, 0.4, BLACK, axis="x")
    w.box("crate_front", (0.406, 1.42, 0.293), (0.349, 0.252, 0.28), CARDBOARD)
    w.box("towel_stack", (0.406, 1.42, 0.489), (0.326, 0.234, 0.112), CREAM, yaw=0.03)
    w.box("printer", (0.411, 1.717, 0.276), (0.321, 0.279, 0.246), WHITE)
    w.box("printer_slot", (0.411, 1.717, 0.405), (0.058, 0.202, 0.012), BLACK)
    w.box("stand", (0.377, 3.54, 0.347), (0.274, 0.27, 0.388), CARDBOARD)
    w.box("stand_pad", (0.377, 3.54, 0.559), (0.29, 0.29, 0.036), GREY)
    w.box("stand_mount", (0.377, 3.54, 0.616), (0.126, 0.44, 0.078), BLACK, yaw=0.36)
    for i, (x, y) in enumerate([(0.388, 2.33), (0.388, 2.979), (0.825, 4.68)]):
        if i == 2:
            w.cyl("clock", (x + 0.087, y, 0.502), 0.141, 0.084, BLACK, axis="x")
            w.cyl("clock_face", (x + 0.039, y, 0.502), 0.133, 0.012, "#464753", axis="x", collision=False)
            for j, z in enumerate([0.625, 0.488]):
                w.rod(
                    f"clockhand{j}", (x + 0.031, y, 0.502), (x + 0.031, y + 0.115 * j, z), 0.004, WHITE, collision=False
                )
        w.box(f"cart_load{i}", (x, y, 0.26), (0.381, 0.465, 0.214), "#454a54")
        for side in [-1, 1]:
            w.box(f"basket_rail{i}_{side}", (x + 0.212 * side, y, 0.395), (0.023, 0.542, 0.041), BLUE)
            w.box(f"basket_end{i}_{side}", (x, y + 0.26 * side, 0.395), (0.411, 0.023, 0.041), BLUE)
            w.box(f"basket_panel{i}_{side}", (x + 0.21 * side, y, 0.263), (0.01, 0.526, 0.22), "#275993ae")
            for j in range(7):
                w.cyl(
                    f"basket_wire{i}_{side}_{j}",
                    (x + 0.219 * side, y - 0.242 + 0.08 * j, 0.264),
                    0.004,
                    0.222,
                    GREY,
                    collision=False,
                )
        for j in range(3):
            w.box(
                f"paper{i}_{j}",
                (x - 0.105, y - 0.161 + 0.151 * j, 0.43),
                (0.129, 0.128, 0.126),
                WHITE if i != 0 else BLACK,
                yaw=0.11 * j,
            )
    for i in range(19):
        p = 0.323 - 0.106 * cos(i * 0.35)
        w.rod(
            f"wire_loose{i}",
            (p, 2.195 + 0.046 * i, 0.503 + 0.051 * sin(i * 0.63)),
            (0.323 - 0.106 * cos((i + 1) * 0.35), 2.241 + 0.046 * i, 0.503 + 0.051 * sin((i + 1) * 0.63)),
            0.005,
            WHITE,
            collision=False,
        )


def _service(w):
    # Freestanding equipment corridor visible in frames 10, 20, 27 and 35.
    panel = w.body("lab_backstop", (0.642, 7.456, 0), yaw=-0.078, group=0)
    for j in range(3):
        panel.box(f"partition{j}", (-0.5 + j * 0.5, 0, 1.168), (0.496, 0.081, 2.336), "#e2e3e7")
    panel.box("poster", (-0.478, -0.046, 1.495), (0.318, 0.011, 0.477), WHITE, collision=False)
    for j, c in enumerate(["#675649", "#5d785f", "#406295"]):
        panel.box(f"poster_fill{j}", (-0.478, -0.055, 1.403 + 0.097 * j), (0.302, 0.009, 0.097), c, collision=False)
    # The robot outline represents a parked prop. No articulation is inferred.
    g = w.body("service_robot", (0.485, 6.379, 0))
    for j in range(4):
        x = 0.204 * (-1) ** j
        y = 0.175 * (-1) ** (j // 2)
        g.cyl(f"caster{j}", (x, y, 0.048), 0.048, 0.038, BLACK, axis="x")
        g.cyl(f"frame_post{j}", (x, y, 0.451), 0.023, 0.718, WHITE)
    for j, z in enumerate([0.108, 0.454, 0.812]):
        g.box(f"panel_cart{j}", (0, 0, z), (0.479, 0.423, 0.039), WHITE)
    g.box("pc_box", (0, 0, 0.279), (0.379, 0.344, 0.303), "#41444e")
    g.box("pc_flap", (-0.088, -0.175, 0.269), (0.079, 0.009, 0.098), GREY)
    g.box("pc_ups", (0, 0, 0.627), (0.355, 0.326, 0.294), "#3a404a")
    for j in range(2):
        g.cyl(f"status_dial{j}", (-0.112 + j * 0.092, -0.17, 0.614), 0.031, 0.015, GREY, axis="y")
    g.cyl("robot_base", (0, 0, 0.89), 0.105, 0.117, BLACK)
    g.box("robot_core", (0, 0, 1.133), (0.215, 0.168, 0.374), WHITE)
    g.box("robot_jersey", (0, -0.093, 1.129), (0.137, 0.024, 0.208), BLACK)
    g.cyl("robot_neck", (0, 0, 1.431), 0.045, 0.221, BLACK)
    g.cyl("robot_cam", (0, 0, 1.568), 0.108, 0.092, BLACK)
    g.cyl("robot_cap", (0, 0, 1.623), 0.107, 0.029, WHITE)
    for j in (-1, 1):
        g.box(f"shoulder_plate{j}", (j * 0.148, 0, 1.305), (0.082, 0.137, 0.149), BLACK)
        arm = [
            (j * 0.19, 0, 1.336),
            (j * 0.224, 0, 1.227),
            (j * 0.275, -0.029, 1.066),
            (j * 0.303, -0.147, 1.033),
            (j * 0.317, -0.212, 0.962),
        ]
        for k in range(4):
            g.sphere(f"armature{j}_{k}", arm[k], 0.047, BLACK)
            g.rod(f"strut{j}_{k}", arm[k], arm[k + 1], 0.032, BLACK if k in (1, 3) else WHITE)
        g.cyl(f"armband{j}", (j * 0.208, 0, 1.287), 0.047, 0.022, "#b76026", collision=False)
        for k in (-1, 1):
            g.cyl(f"jaw{j}_{k}", (j * 0.317 + k * 0.021, -0.216, 0.94), 0.008, 0.069, "#922833")
    monitor = w.body("low_screen", (0.373, 5.498, 0), yaw=-1.25)
    monitor.cyl("screen_plate", (0, 0, 0.016), 0.136, 0.032, BLACK)
    monitor.box("screen_riser", (0, 0, 0.211), (0.069, 0.071, 0.39), BLACK)
    monitor.box("low_display", (0, -0.037, 0.458), (0.46, 0.047, 0.291), "#111119")
    for i, pos in enumerate([(-0.26, 3.104, 0.115), (-0.26, 2.841, 0.115), (0.986, 4.117, 0.115)]):
        parcel = w.node.find(f"body[@name='parcel{i}']")
        parcel.set("pos", vec(pos))
        for geom in parcel.findall("geom"):
            if geom.get("name").startswith("crate"):
                geom.set("size", ".151 .126 .115")
            else:
                geom.set("size", ".15 .022 .0005")
                geom.set("pos", "0 0 .1155")
        Body(parcel).box(f"parcel_tag{i}", (0.108, 0, 0.117), (0.059, 0.171, 0.001), WHITE, collision=False)
    w.node.find("body[@name='storage0']").set("pos", "1.316 5.552 0")
    w.node.find("body[@name='storage1']").set("pos", ".969 6.057 0")


def decorate(w, out):
    """Replace provisional blockouts. Keep the working fridge and moving bodies."""
    replaced = {
        "kitchen",
        "storeroom",
        "cart0",
        "cart1",
        "cart2",
        "storage2",
        "mobile2",
        "bin0",
        "bin1",
        "bin_lid0",
        "bin_lid1",
        "recycling0",
        "recycling1",
        "vacuum",
        "vacuum_lid",
        "laundry",
        "recycle_card",
        "entry_cylinder",
        "entry_notice",
        "sink_tile0",
        "sink_tile1",
        "sink_tile2",
    }
    for child in list(w.node):
        if child.get("name", "").removesuffix("__collision") in replaced:
            w.node.remove(child)
    _sink(w)
    _entry(w)
    _carts(w)
    _service(w)
    _parked(w)


def _parked(w):
    """Robots and floor cables. Visible configurations only, no locomotion."""
    for i in [1, 3]:
        b = Body(w.node.find(f"body[@name='mobile{i}']"))
        b.node.set("euler", vec((0, 0, 0 if i == 1 else pi / 2)))
        b.node.remove(b.node.find(f"body[@name='mobile{i}upper']"))
        b.box(f"visor{i}", (-0.071, -0.02, 0.762), (0.174, 0.145, 0.14), BLACK)
        b.box(f"sensor{i}", (-0.071, -0.095, 0.778), (0.134, 0.008, 0.078), "#283675", collision=False)
        b.cyl(f"sensor_mount{i}", (-0.071, -0.02, 0.836), 0.022, 0.012, BLACK)
        b.box(f"sensor_cut{i}", (0, -0.119, 0.36), (0.123, 0.036, 0.403), BLACK)
        b.box(f"sensor_pin{i}", (0, -0.136, 0.532), (0.102, 0.006, 0.016), "#45975b", collision=False)
        for j in [-1, 1]:
            b.box(f"cover{i}_{j}", (0.103 * j, -0.057, 0.334), (0.061, 0.097, 0.309), WHITE)
            b.cyl(f"axis{i}_{j}", (j * 0.117, -0.029, 0.533), 0.039, 0.047, BLACK, axis="x")
    arm = Body(w.node.find("body[@name='mobile0']"))
    for i in [-1, 1]:
        arm.cyl(f"tyre{i}", (i * 0.285, 0, 0.115), 0.065, 0.006, GREY, axis="x", collision=False)
        arm.rod(f"tie{i}", (0.046 * i, 0.143, 0.915), (0.084 * i, 0.051, 0.287), 0.026, BLACK)
    arm.box("estop_pad", (0.135, 0.128, 0.299), (0.064, 0.073, 0.034), "#ffcb4b")
    arm.cyl("estop", (0.135, 0.128, 0.332), 0.024, 0.032, "#a71919")
    w.box("adapter", (-0.375, 3.65, 0.058), (0.183, 0.278, 0.116), BLACK)
    w.box("adapter_label", (-0.375, 3.65, 0.118), (0.087, 0.19, 0.004), "#444550", collision=False)
    for k, start in enumerate(
        [
            [
                (-1.34, 4.012, 0.159),
                (-1.16, 3.93, 0.015),
                (-0.935, 3.84, 0.009),
                (-0.69, 3.8, 0.009),
                (-0.375, 3.754, 0.015),
            ],
            [
                (-0.375, 3.74, 0.015),
                (-0.49, 3.81, 0.009),
                (-0.57, 3.96, 0.009),
                (-0.433, 4.04, 0.009),
                (-0.304, 3.88, 0.009),
                (-0.39, 3.754, 0.015),
            ],
            [
                (-0.617, 4.998, 0.01),
                (-0.376, 4.827, 0.01),
                (-0.283, 4.689, 0.01),
                (-0.114, 4.849, 0.012),
                (0.156, 5.19, 0.012),
                (0.326, 5.516, 0.018),
            ],
        ]
    ):
        for j, (p, q) in enumerate(zip(start[:-1], start[1:], strict=True)):
            w.rod(f"floor_wire{k}_{j}", p, q, 0.007, BLACK, collision=False)
    w.box("packed_appliance", (-4.292, 1.08, 0.264), (0.375, 0.167, 0.528), CARDBOARD)
    w.box("packing_photo", (-4.292, 1.168, 0.264), (0.344, 0.01, 0.432), "#504238", collision=False)
