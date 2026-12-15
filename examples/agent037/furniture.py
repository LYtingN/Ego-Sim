"""Static furniture approximations from the Aura037 fit RGB frames.

Local front is -Y. All dimensions are metre-scale priors inferred from proportions.
Hidden supports, cushion profiles and the fixed robot configurations are completed
by hand. Thin trim, textiles and cables are visual only. Placement is external.
"""

from math import cos, pi, sin

_BLACK = "#181820"
_STEEL = "#afb2bb"
_RED = "#72212a"
_WHITE = "#ebecef"


def desk(w, name, x, y, yaw=0, width=1.4, depth=0.70, height=0.75, *, red=False):
    """Walnut lift desk (154, 392, 420) or pale wood table with red legs (270)."""
    b = w.body(name, pos=(x, y, 0), yaw=yaw)
    wood, edge = ("#e5caa8", "#c4a88b") if red else ("#795c49", "#624838")
    b.box(name + "_top", (0, 0, height - 0.014), (width, depth, 0.028), wood)
    b.box(name + "_lip", (0, 0, height - 0.030), (width - 0.004, depth - 0.004, 0.004), edge, collision=False)
    for s in (-1, 1):
        p = f"{name}_{s}"
        if red:
            dx, dy = s * (width / 2 - 0.052), depth / 2 - 0.052
            for k in (-1, 1):
                b.box(f"{p}_leg_{k}", (dx, k * dy, (height - 0.032) / 2), (0.049, 0.049, height - 0.032), _RED)
            b.box(p + "_rail", (dx, 0, height - 0.061), (0.026, 2 * dy, 0.058), _RED)
            b.box(p + "_apron", (0, s * dy, height - 0.061), (2 * abs(dx), 0.026, 0.058), _RED)
        else:
            dx = s * (width / 2 - 0.115)
            b.box(p + "_foot", (dx, 0, 0.017), (0.086, depth - 0.055, 0.034), _BLACK)
            b.box(p + "_inner", (dx, 0, height * 0.24 + 0.017), (0.073, 0.073, height * 0.48 - 0.034), "#24242c")
            b.box(p + "_outer", (dx, 0, height * 0.74 - 0.016), (0.084, 0.084, height * 0.52 - 0.032), _BLACK)
            b.box(p + "_band", (dx, 0, height * 0.48), (0.086, 0.086, 0.008), "#585761", collision=False)
            b.box(p + "_bracket", (dx, 0, height - 0.044), (0.095, depth - 0.16, 0.024), _BLACK)
    if not red:
        b.box(name + "_beam", (0, 0, height - 0.057), (width - 0.23, 0.069, 0.05), "#222126")
        b.box(
            name + "_controls",
            (0.32 * width, -0.5 * depth + 0.024, height - 0.043),
            (0.145, 0.046, 0.022),
            _BLACK,
            collision=False,
        )
    return b


def chair(w, name, x, y, yaw=0, office=False):
    """Slatted red dining chair or black mesh swivel chair (154, 182, 392)."""
    b = w.body(name, pos=(x, y, 0), yaw=yaw)
    if office:
        _swivel(b, name)
        return b
    b.box(name + "_seat", (0, -0.011, 0.443), (0.445, 0.422, 0.034), "#81262d")
    for s in (-1, 1):
        p = f"{name}_{s}"
        b.box(p + "_front", (s * 0.201, -0.197, 0.213), (0.038, 0.038, 0.426), _RED)
        b.box(p + "_post", (s * 0.201, 0.202, 0.455), (0.038, 0.038, 0.91), _RED)
        b.box(p + "_side", (s * 0.201, 0, 0.177), (0.022, 0.391, 0.032), _RED)
        b.box(p + "_brace", (0, s * 0.197, 0.136), (0.39, 0.022, 0.032), _RED)
        b.box(p + "_apron", (0, s * 0.197, 0.405), (0.39, 0.023, 0.042), "#651923")
        b.cyl(p + "_pin", (s * 0.201, 0.182, 0.863), 0.005, 0.004, "#aa8070", axis="y", collision=False)
    for j in range(5):
        b.box(f"{name}_slat_{j}", ((j - 2) * 0.064, 0.202, 0.694), (0.028, 0.02, 0.293), _RED)
    for j, h in enumerate((0.531, 0.864)):
        b.box(f"{name}_rail_{j}", (0, 0.202, h), (0.37, 0.03, 0.056), "#78242a")
    return b


def _swivel(b, name):
    for i in range(5):
        angle = i * 2 * pi / 5
        dx, dy = 0.293 * cos(angle), 0.293 * sin(angle)
        p = f"{name}_caster_{i}"
        b.rod(p + "_spoke", (0, 0, 0.135), (dx, dy, 0.078), 0.017, _STEEL)
        b.cyl(p + "_pin", (dx, dy, 0.063), 0.014, 0.038, "#45424a")
        b.sphere(p + "_wheel", (dx, dy, 0.029), 0.029, _BLACK)
    b.cyl(name + "_lift", (0, 0, 0.212), 0.035, 0.214, _BLACK)
    b.cyl(name + "_shaft", (0, 0, 0.357), 0.023, 0.106, _STEEL)
    b.box(name + "_seat", (0, -0.01, 0.441), (0.485, 0.456, 0.073), "#212027")
    b.cyl(name + "_roll", (0, -0.238, 0.441), 0.036, 0.485, "#212027", axis="x")
    b.box(name + "_hinge", (0, 0.187, 0.427), (0.115, 0.15, 0.078), _BLACK)
    for s in (-1, 1):
        p = f"{name}_{s}"
        b.rod(p + "_arm", (s * 0.225, 0.14, 0.419), (s * 0.277, 0.058, 0.657), 0.016, _STEEL)
        b.box(p + "_pad", (s * 0.277, -0.025, 0.663), (0.066, 0.306, 0.043), _BLACK)
        b.rod(p + "_side", (s * 0.229, 0.214, 0.442), (s * 0.229, 0.28, 0.973), 0.014, _BLACK)
    b.rod(name + "_spine", (0, 0.238, 0.425), (0, 0.295, 0.975), 0.019, _BLACK)
    for i, t in enumerate((0.12, 0.38, 1)):
        b.box(f"{name}_bar_{i}", (0, 0.214 + 0.066 * t, 0.442 + 0.531 * t), (0.467, 0.025, 0.031), _BLACK)
    # Open weave lets the table remain visible through the chair.
    for i in range(11):
        dx = 0.038 * (i - 5)
        b.rod(f"{name}_warp_{i}", (dx, 0.222, 0.506), (dx, 0.28, 0.97), 0.004, "#292730", collision=False)
    for i in range(8):
        t = 0.2 + 0.1 * i
        b.box(
            f"{name}_weft_{i}",
            (0, 0.214 + 0.066 * t, 0.442 + 0.531 * t),
            (0.46, 0.006, 0.007),
            "#292730",
            collision=False,
        )


def sofa(w, name, x, y, yaw=0, width=1.95, gray=False, *, extras=None):
    """Two-seat sofa (169, 252, 267, 336). Seat surface z=.43, front y=-.43."""
    b = w.body(name, pos=(x, y, 0), yaw=yaw)
    cloth, base, legs = ("#999799", "#848184", _BLACK) if gray else ("#eee4d6", "#795542", "#624432")
    b.box(name + "_base", (0, 0, 0.189), (width - 0.03, 0.819, 0.186), base)
    if not gray:
        b.box(name + "_lining", (0, 0, 0.23), (width - 0.022, 0.825, 0.112), "#dcd1c4")
    span = width / 2 - 0.012
    for s in (-1, 1):
        p = f"{name}_{s}"
        dx, ax = s * width / 4, s * (width / 2 - 0.092)
        for k in (-1, 1):
            b.cyl(f"{p}_leg_{k}", (ax, k * 0.344, 0.05), 0.019, 0.10, legs)
        b.box(p + "_seat", (dx, -0.053, 0.356), (span, 0.606, 0.148), cloth)
        b.cyl(p + "_edge", (dx, -0.356, 0.356), 0.074, span, cloth, axis="x")
        for j, (cy, cz) in enumerate(((0.269, 0.561), (0.311, 0.861))):
            # Round the upper/lower edges of each independently padded back section.
            h = 0.064 if j == 0 else 0.098
            b.box(f"{p}_back_{j}", (dx, cy, cz), (span, 0.21, h), cloth)
            for k in (-1, 1):
                b.cyl(f"{p}_round_{j}_{k}", (dx, cy, cz + k * h / 2), 0.105, span, cloth, axis="x")
        b.box(p + "_support", (ax, -0.052, 0.479), (0.155, 0.488, 0.105), base)
        b.box(p + "_arm", (ax, -0.052, 0.57), (0.163, 0.478, 0.131), cloth)
        b.cyl(p + "_arm_tip", (ax, -0.291, 0.57), 0.065, 0.163, cloth, axis="x")
    if extras is None:
        extras = gray
    if extras:
        _sofa_textiles(b, name, width)
    return b


def _sofa_textiles(b, name, width):
    """Visual estimates for the throws, pillows and plush on the grey couch."""
    dx = width / 4
    b.box(name + "_throw", (-dx, 0.295, 1.017), (0.346, 0.246, 0.024), "#fff8ed", collision=False)
    b.box(
        name + "_drape", (-dx, 0.156, 0.828), (0.345, 0.044, 0.394), "#eee6da", euler=(-0.21, 0, 0.03), collision=False
    )
    b.box(
        name + "_linen",
        (-dx, -0.019, 0.685),
        (0.421, 0.148, 0.428),
        "#dcdad4",
        euler=(-0.29, 0.12, 0.16),
        collision=False,
    )
    b.box(
        name + "_suede",
        (-0.04, 0.061, 0.631),
        (0.326, 0.104, 0.375),
        "#734f40",
        euler=(-0.24, 0.28, -0.09),
        collision=False,
    )
    b.box(name + "_pink", (-dx, -0.259, 0.497), (0.348, 0.31, 0.131), "#e5cfc6", yaw=-0.15, collision=False)
    b.box(
        name + "_hem",
        (-dx + 0.087, -0.436, 0.4),
        (0.14, 0.045, 0.304),
        "#e5cfc6",
        euler=(0.11, -0.08, 0),
        collision=False,
    )
    b.box(name + "_lemon", (dx, -0.067, 0.482), (0.371, 0.305, 0.099), "#f8dd85", yaw=0.08, collision=False)
    b.cyl(name + "_navy", (dx, 0.088, 0.675), 0.161, 0.125, "#203755", axis="y", collision=False)
    for key, pos, radius in (
        ("body", (dx + 0.194, -0.046, 0.594), 0.138),
        ("face", (dx + 0.176, -0.228, 0.56), 0.11),
        ("muzzle", (dx + 0.176, -0.308, 0.539), 0.064),
        ("nose", (dx + 0.176, -0.367, 0.557), 0.016),
    ):
        b.sphere(f"{name}_{key}", pos, radius, "#cb7186" if key == "nose" else "#fff7e9", collision=False)
    for s in (-1, 1):
        b.sphere(f"{name}_eye_{s}", (dx + 0.176 + s * 0.041, -0.322, 0.603), 0.012, _BLACK, collision=False)
        b.sphere(f"{name}_ear_{s}", (dx + 0.176 + s * 0.078, -0.205, 0.638), 0.047, "#fff6e8", collision=False)
        b.sphere(f"{name}_paw_{s}", (dx + 0.188 + s * 0.116, -0.084, 0.654), 0.059, "#fff6e8", collision=False)


def screen(w, name, x, y, yaw=0, z=0.75, *, white=False):
    """Desk monitor facing the sitter (317, 392)."""
    b = w.body(name, pos=(x, y, z), yaw=yaw)
    case = _WHITE if white else _BLACK
    b.box(name + "_foot", (0, 0, 0.009), (0.215, 0.163, 0.018), case)
    b.box(name + "_stem", (0, 0.043, 0.161), (0.048, 0.04, 0.286), case)
    b.cyl(name + "_pivot", (0, 0.025, 0.286), 0.029, 0.068, case, axis="x")
    b.box(name + "_case", (0, -0.011, 0.288), (0.542, 0.038, 0.319), case)
    b.box(name + "_glass", (0, -0.031, 0.293), (0.523, 0.003, 0.294), "#10141b", collision=False)
    b.sphere(name + "_light", (0.248, -0.03, 0.136), 0.002, "#9dbbcf", collision=False)
    return b


def robot_arm(w, name, x, y, yaw=0, z=0.75, *, mini=False):
    """Fixed display models of the twin grippers (420, 426) or tabletop arm (182)."""
    b = w.body(name, pos=(x, y, z), yaw=yaw)
    if mini:
        b.box(name + "_foot", (0, 0, 0.013), (0.106, 0.114, 0.026), _WHITE)
        b.cyl(name + "_turntable", (0, 0, 0.032), 0.039, 0.032, _BLACK)
        joints = [(0, 0, 0.06), (0, 0.056, 0.193), (0, -0.069, 0.166), (0, -0.122, 0.097)]
        for j, joint in enumerate(joints):
            b.cyl(f"{name}_housing_{j}", joint, 0.026, 0.062, _WHITE, axis="x")
            b.cyl(f"{name}_motor_{j}", joint, 0.016, 0.066, _BLACK, axis="x")
            if j:
                b.rod(f"{name}_link_{j}", joints[j - 1], joint, 0.019, _WHITE)
        b.box(name + "_board", (0, -0.138, 0.115), (0.06, 0.01, 0.029), "#295346")
        b.cyl(name + "_lens", (0, -0.146, 0.115), 0.009, 0.009, _BLACK, axis="y")
        for s in (-1, 1):
            b.rod(f"{name}_jaw_{s}", (s * 0.023, -0.118, 0.086), (s * 0.018, -0.175, 0.051), 0.009, _WHITE)
            b.box(f"{name}_pad_{s}", (s * 0.018, -0.182, 0.044), (0.014, 0.029, 0.023), "#214886")
        return b

    steel, rubber, casing = "#9b9da8", "#101119", "#262833"
    b.box(name + "_base", (0, 0, 0.013), (0.191, 0.206, 0.026), steel)
    b.box(name + "_mast", (0, 0, 0.36), (0.062, 0.081, 0.668), rubber)
    b.box(name + "_rail", (0, -0.041, 0.36), (0.007, 0.004, 0.654), casing, collision=False)
    b.box(name + "_bridge", (0, 0, 0.645), (0.328, 0.075, 0.084), _BLACK)
    b.box(name + "_head", (0, 0, 0.709), (0.123, 0.071, 0.044), casing)
    b.box(name + "_camera", (0, -0.04, 0.709), (0.11, 0.014, 0.034), rubber, collision=False)
    for s in (-1, 1):
        p = f"{name}_{s}"
        dx = s * 0.173
        b.cyl(p + "_lens", (s * 0.035, -0.048, 0.71), 0.007, 0.005, "#485365", axis="y", collision=False)
        b.rod(p + "_brace", (s * 0.077, 0, 0.024), (s * 0.03, 0, 0.086), 0.011, steel)
        for t in (-1, 1):
            b.cyl(f"{p}_bolt_{t}", (s * 0.078, t * 0.041, 0.028), 0.005, 0.006, rubber, collision=False)
        shoulder = (dx, 0, 0.647)
        elbow = (dx, -0.03, 0.418)
        wrist = (dx, -0.108, 0.227)
        b.cyl(p + "_shoulder", shoulder, 0.056, 0.102, rubber, axis="x")
        b.cyl(p + "_cap", (dx + s * 0.053, 0, 0.647), 0.037, 0.013, casing, axis="x")
        b.rod(p + "_upper", shoulder, elbow, 0.038, _BLACK)
        b.cyl(p + "_elbow", elbow, 0.048, 0.095, casing, axis="x")
        b.cyl(p + "_bearing", elbow, 0.029, 0.102, rubber, axis="x")
        b.rod(p + "_lower", elbow, wrist, 0.036, _BLACK)
        b.cyl(p + "_wrist", wrist, 0.038, 0.081, casing, axis="x")
        b.cyl(p + "_collar", (dx, -0.108, 0.194), 0.032, 0.047, steel)
        b.box(p + "_palm", (dx, -0.108, 0.154), (0.08, 0.053, 0.048), rubber)
        for t in (-1, 1):
            b.box(f"{p}_finger_{t}", (dx + t * 0.025, -0.108, 0.101), (0.013, 0.025, 0.059), steel)
            b.box(f"{p}_tip_{t}", (dx + t * 0.02, -0.108, 0.077), (0.012, 0.026, 0.02), rubber)
        route = [shoulder, (dx + s * 0.083, 0.02, 0.588), (dx + s * 0.074, -0.036, 0.284), wrist]
        for j, (start, end) in enumerate(zip(route, route[1:], strict=False)):
            b.rod(f"{p}_wire_{j}", start, end, 0.003, rubber, collision=False)
    return b


def rack(w, name, x, y, yaw=0, *, clothes=False, black=False, width=None):
    """Open shelving (392, 420) or free-standing garment rail (140, 169, 182)."""
    b = w.body(name, pos=(x, y, 0), yaw=yaw)
    if width is None:
        width = 0.95 if clothes else 0.90
    if clothes:
        paint = _BLACK if black else "#f6f3ed"
        for s in (-1, 1):
            p = f"{name}_{s}"
            dx = s * (width / 2 - 0.013)
            b.cyl(p + "_foot", (dx, 0, 0.026), 0.013, 0.45, paint, axis="y")
            b.cyl(p + "_post", (dx, 0, 0.797), 0.012, 1.544, paint)
            b.rod(p + "_bend", (dx, 0, 1.563), (dx - s * 0.055, 0, 1.62), 0.012, paint)
            for t in (-1, 1):
                b.cyl(f"{p}_stop_{t}", (dx, t * 0.21, 0.014), 0.015, 0.028, paint)
        b.cyl(name + "_rail", (0, 0, 1.62), 0.012, width - 0.127, paint, axis="x")
    else:
        for s in (-1, 1):
            for t in (-1, 1):
                b.box(f"{name}_post_{s}_{t}", (s * (width / 2 - 0.01), t * 0.17, 0.76), (0.02, 0.02, 1.52), _BLACK)
        for j, h in enumerate((0.104, 0.57, 1.036, 1.504)):
            b.box(f"{name}_shelf_{j}", (0, 0, h), (width, 0.36, 0.027), "#1c1c23")
    return b
