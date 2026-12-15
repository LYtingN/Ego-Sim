"""Inferred architectural details. Positions are in the shared RGB feature map."""

from ego_sim.worlds.builder import Body, rgba


def decorate(w):
    # Reverse-projected floor endpoints (350, 385), cupboard silhouettes
    # (15, 345, 365) and triangulated blind corners (5, 20, 380).
    s = Body(w.node.find("body[@name='architecture']"), group=0)
    for child in list(s.node):
        name = child.get("name", "")
        if name.startswith(("entry", "glass0", "glass1")):
            s.node.remove(child)
        elif name.startswith("light"):
            child.set("rgba", rgba("#d7deea"))
    plaster = "#e6e8ed"
    sash = "#edf0f2"
    seam = "#a8aeb8"
    toe = "#34363b"
    # Solid demountable partition. The opening on the east side stays traversable.
    s.box("divider", (-7.41, 5.86, 1.285), (5.64, 0.096, 2.57), plaster)
    for i in range(7):
        s.box(f"join{i}", (-4.61 - 0.92 * i, 5.86, 1.28), (0.007, 0.101, 2.56), seam, collision=False)
    s.box("divider_base", (-7.41, 5.86, 0.034), (5.64, 0.104, 0.068), toe)
    s.box("divider_foot", (-4.63, 5.86, 0.006), (0.17, 0.48, 0.012), seam)
    # Two short returns near the entrances, not a continuous flat wall.
    for j, (cx, width) in enumerate([(-4.128, 1.556), (1.47, 1.10)]):
        s.box(f"return{j}", (cx, 0.03, 1.54), (width, 1.62, 3.08), plaster)
        s.box(f"return_kick{j}", (cx, 0.851, 0.043), (width, 0.022, 0.086), toe)
        side = 1 if j == 0 else -1
        x = cx + side * (width * 0.5 + 0.008)
        s.box(f"hatch{j}", (x, 0.074, 0.72), (0.016, 1.065, 1.44), "#bfc5ce")
        s.box(f"lock{j}", (x + 0.015 * side, 0.45, 0.75), (0.024, 0.02, 0.03), toe)
        s.box(f"panel_switch{j}", (x + 0.009 * side, 0.59, 1.46), (0.018, 0.08, 0.137), toe)
        s.box(f"switch{j}", (x + 0.02 * side, 0.59, 1.46), (0.01, 0.069, 0.119), sash)
    # Approximate glazed doors and lower louvres. Glass is opaque like the RGB.
    for i, x in enumerate([0.265, -0.592, -1.762, -2.833, -5.56, -6.53, -7.85, -8.79]):
        deep = i in (2, 3, 4, 5)
        width = 1.037 if i in (2, 3) else 0.856
        s.box(f"aluminum{i}", (x, -0.716, 1.232), (width, 0.104, 2.464), sash)
        s.box(
            f"pane{i}",
            (x, -0.654, 1.253 if deep else 1.445),
            (width - 0.093, 0.023, 2.272 if deep else 1.813),
            "#445e70",
        )
        if not deep:
            for k in range(5):
                s.box(
                    f"slit{i}_{k}", (x, -0.661, 0.166 + 0.052 * k), (width - 0.13, 0.017, 0.029), toe, collision=False
                )
        if i in (1, 6):
            s.cyl(f"latch_base{i}", (x + 0.33, -0.618, 1.04), 0.034, 0.07, seam, axis="y")
            s.cyl(f"lever{i}", (x + 0.24, -0.583, 1.04), 0.018, 0.223, plaster, axis="x")
    for i, x in enumerate([-1.09, -7.235]):
        s.box(f"jamb{i}", (x, -0.702, 1.272), (0.119, 0.152, 2.544), sash)
        for j, z in enumerate((1.34, 1.49)):
            s.box(f"bell{i}_{j}", (x, -0.62, z), (0.045, 0.013, 0.079 if not j else 0.044), toe)
    for j in range(2):
        x = -2.82 + j * 1.70
        s.box(f"shade{j}", (x, 9.876, 1.722), (1.695, 0.021, 2.21), "#c6b49f", collision=False)
        for i in range(43):
            s.box(f"slat{j}_{i}", (x, 9.857, 0.65 + 0.051 * i), (1.693, 0.018, 0.009), "#b19e8c", collision=False)
    s.box("shade_pier", (-4.19, 9.907, 1.48), (0.94, 0.138, 2.96), plaster)
    s.box("shade_beam", (-4.12, 9.85, 2.955), (12.21, 0.25, 0.25), sash)
    for j in range(6):
        s.box(f"acoustic{j}", (-4.09, 0.36 + 1.78 * j, 3.077), (12.24, 0.01, 0.004), seam, collision=False)
    for j in range(7):
        s.box(f"joist{j}", (-9.53 + j * 1.78, 4.6, 3.077), (0.009, 10.65, 0.005), seam, collision=False)
    # Neutral light balance approximates the flat, cool source exposure.
    w.root.find("visual/headlight").attrib.update(ambient=".655 .66 .68", diffuse=".29 .29 .29", specular=".03 .03 .03")
    w.node.find("light").set("diffuse", ".174 .174 .162")


def equipment(w, out):
    """Mobile manipulator at rest and two teaching tables (25, 135, 185, 240)."""
    import math

    import numpy as np

    mobile = Body(w.node.find("body[@name='mobile0']"))
    # Front control strip, cable connectors, hubs and pale tilting faceplate.
    for i in (-1, 1):
        mobile.cyl(f"hub{i}", (0.286 * i, 0, 0.115), 0.081, 0.009, "#c0c6cf", axis="x")
        mobile.cyl(f"rim{i}", (0.291 * i, 0, 0.115), 0.032, 0.005, "#a1a4a9", axis="x")
    mobile.box("remote", (0, 0.062, 0.907), (0.049, 0.018, 0.308), "#f4b431")
    for i in range(5):
        mobile.cyl(
            f"rover_key{i}", (0, 0.049, 0.793 + 0.056 * i), 0.016, 0.012, "#d93529" if i == 0 else "#292932", axis="y"
        )
    mobile.box("faceplate", (0, 0.034, 1.63), (0.213, 0.06, 0.152), "#e7edf2", euler=(0.47, 0, 0))
    mobile.cyl("rover_estop_ring", (-0.171, -0.04, 0.294), 0.031, 0.024, "#f4b431")
    mobile.cyl("rover_estop", (-0.171, -0.04, 0.316), 0.025, 0.021, "#ab1c26")
    for i in range(4):
        mobile.cyl(f"input{i}", (-0.083 + 0.054 * i, -0.317, 0.14), 0.019, 0.036, "#b0b1bf", axis="y")
    w.box("rover_adapter", (-0.596, 3.838, 0.042), (0.176, 0.23, 0.084), "#242535")
    for s in (-1, 1):
        cable = [(-1.309, 4.063 + 0.043 * s, 0.14), (-1.278, 4.062 + 0.043 * s, 0.014)]
        for t in np.linspace(0, 1, 27):
            cable.append((-1.278 + 0.6 * t, 4.065 + 0.031 * s - 0.188 * t + 0.044 * math.sin(t * 7), 0.008))
        for i, (p, q) in enumerate(zip(cable, cable[1:], strict=False)):
            w.rod(f"cable{s}_{i}", p, q, 0.005, "#171827", collision=False)
    for j, x in enumerate((-4.84, -7.05)):
        for i in range(4):
            w.rod(
                f"pen{j}_{i}",
                (x + 0.54 + i * 0.027, 3.162, 0.747),
                (x + 0.59 + i * 0.023, 3.242, 0.748),
                0.005,
                ["#46669e", "#653441", "#363745", "#47604d"][i],
                collision=False,
            )
        for k in (-1, 1):
            points = [(x + 0.317 * k, 3.266, 0.789)]
            for t in np.linspace(0, 2 * math.pi, 22):
                points.append((x + (0.36 + 0.14 * math.cos(t)) * k, 3.343 + 0.087 * math.sin(t), 0.746))
            for i, (p, q) in enumerate(zip(points, points[1:], strict=False)):
                w.rod(f"armlead{j}_{k}_{i}", p, q, 0.003, "#171827", collision=False)
            w.box(f"board{j}_{k}", (x + 0.32 * k, 3.148, 0.886), (0.087, 0.023, 0.037), "#265242", collision=False)
    for j in range(2):
        mat = w.node.find(f"body[@name='table{j}']/geom[@name='table{j}_top']")
        if j == 0:
            mat.attrib.pop("rgba", None)
            mat.set("material", "lab_walnut")
