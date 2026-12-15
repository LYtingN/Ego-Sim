"""Force-limited parallel gripper in the RGB-derived room.

The door is open at reset. The robot approaches from the side, squeezes the
bottle and clears the low guard underneath the egg shelf. Only the gripper
has motors. This tests a scripted Cartesian task with known initial poses.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from ego_sim.worlds.builder import Body, vec
from ego_sim.worlds.cli import digest, verify

STEP = 0.002
PERIOD = 4.0
HOLD = 1.0
LIMIT = 0.10
RACK_TOL = 0.005


def _opened(model):
    # Transform the bottle by the same rigid displacement as the passive door.
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    p = d.body("fridge_door").xpos
    return p + rotation @ (d.body("fridge_bottle").xpos - p)


def install(scene):
    anchor = _opened(mj.MjModel.from_xml_path(str(scene)))
    xml = ET.parse(scene).getroot()
    for asset in xml.findall("asset/*[@file]"):
        asset.set("file", str((scene.parent / asset.get("file")).resolve()))
    carriage = Body(ET.SubElement(xml.find("worldbody"), "body", name="carriage", pos=vec(anchor + [0, 0.23, 0.016])))
    carriage.slide("reach", axis=(0, 1, 0), limits=(-0.255, 0.08), damping=4, friction=0)
    carriage.slide("lift", axis=(0, 0, 1), limits=(-0.01, 0.33), damping=4, friction=0)
    carriage.box("wrist", (0, 0.146, 0), (0.187, 0.067, 0.062), "#187f87", mass=0.52)
    carriage.cyl("coupler", (0, 0.212, 0), 0.029, 0.065, "#39485b", mass=0.15, axis="y")
    carriage.box("sensor", (0, 0.148, 0.038), (0.075, 0.052, 0.014), "#fcad48", mass=0.025)
    for i, side in enumerate([-1, 1]):
        jaw = carriage.body(f"finger{i}", (side * 0.074, 0, 0))
        jaw.slide(f"close{i}", axis=(-side, 0, 0), limits=(-0.002, 0.041), damping=22, friction=0)
        jaw.box(f"carrier{i}", (side * 0.012, 0.074, 0), (0.014, 0.077, 0.041), "#455669", mass=0.093)
        jaw.box(f"grip_pad{i}", (0, 0, 0), (0.021, 0.072, 0.079), "#f49a32", mass=0.052, friction=(1.32, 0.005, 0.0001))
    motors = ET.SubElement(xml, "actuator")
    for joint, limit in zip(("reach", "lift", "close0", "close1"), (35, 45, 9, 9), strict=True):
        ET.SubElement(
            motors, "motor", name=joint + "_drive", joint=joint, ctrlrange=vec((-limit, limit)), ctrllimited="true"
        )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), anchor


def _ramp(t, start, length):
    u = min(max((t - start) / length, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def _command(t, d, idle):
    if idle:
        target = (0.0, 0.0)
        pinch = 0.0
    else:
        target = (
            -0.23 * _ramp(t, 0.15, 0.65) + 0.215 * _ramp(t, 1.92, 0.59),
            0.129 * _ramp(t, 1.18, 0.7) + 0.089 * _ramp(t, 2.5, 0.41),
        )
        pinch = 2.6 * _ramp(t, 0.82, 0.08) + 3.8 * _ramp(t, 1.02, 0.09)
    d.ctrl[:2] = 6000 * (target - d.qpos[-4:-2]) - 147 * d.qvel[-4:-2] + [0.0, 0.985 * 9.81]
    d.ctrl[2:] = pinch


def run(model, anchor, seed=None, idle=False):
    d = mj.MjData(model)
    j = d.joint("fridge_bottle_free")
    offset = np.zeros(2) if seed is None else np.random.default_rng(seed).uniform(-0.002, 0.002, 2)
    j.qpos[:3] = anchor + [*offset, 0]
    j.qpos[3:] = [1, 0, 0, 0]
    initial = j.qpos[:3].copy()
    d.joint("fridge_hinge").qpos[0] = np.pi / 2
    mj.mj_forward(model, d)
    if not np.isclose(model.opt.timestep, STEP) or np.any(model.jnt_type[-4:] != mj.mjtJoint.mjJNT_SLIDE):
        raise ValueError("Expected 500 Hz controls and four gripper slides")
    robot = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == model.body("carriage").id))
    bottle = set(np.flatnonzero(model.geom_bodyid == model.body("fridge_bottle").id))
    pad = {model.geom(f"grip_pad{i}__collision").id: i for i in range(2)}
    floor = model.geom("fridge_water_floor__collision").id
    strikes = set()
    wrench = np.zeros(6)
    worst = 0.0
    rows = []
    frames = []
    for k in range(round(PERIOD / STEP)):
        # mj_step leaves contact and xpos at the pre-integration configuration.
        if k % 20 == 0:
            frames.append(d.qpos.copy())
        angle = d.joint("fridge_hinge").qpos[0]
        _command(k * STEP, d, idle)
        mj.mj_step(model, d)
        normal = [0.0, 0.0]
        support = []
        for ci, c in enumerate(d.contact):
            g, h = map(int, c.geom)
            if h in robot or g in bottle:
                g, h = h, g
            if g in robot or h in bottle:
                worst = max(worst, -float(c.dist))
            if g in robot:
                if g in pad and h in bottle:
                    mj.mj_contactForce(model, d, ci, wrench)
                    normal[pad[g]] += float(wrench[0])
                    if not idle:
                        continue
                strikes.add((model.geom(g).name, model.geom(h).name))
            elif h in bottle:
                support.append(g)
        rows.append(
            (
                k * STEP,
                d.body("fridge_bottle").xpos[2] - initial[2],
                *normal,
                float(bool(support)),
                float(floor in support),
                np.linalg.norm(d.body("fridge_bottle").xpos - initial),
                angle,
                *d.actuator_force,
            )
        )
    stats = np.array(rows)
    if not np.isfinite(stats).all() or np.any(d.warning.number) or abs(d.time - PERIOD) > 1e-8:
        raise RuntimeError("invalid simulation")
    tail = stats[-round(HOLD / STEP) :]
    ok = (
        (tail[:, 5].all() and tail[:, 6].max() <= RACK_TOL)
        if idle
        else (tail[:, 1].min() >= LIMIT and tail[:, 2:4].min() > 0 and not tail[:, 4].any())
    )
    return dict(
        seed=seed,
        idle=idle,
        offset_m=offset.tolist(),
        success=bool(ok and not strikes),
        strikes=sorted(strikes),
        max_robot_or_bottle_penetration_m=worst,
        min_lift_m=tail[:, 1].min(),
        min_pad_normal_N=tail[:, 2:4].min(axis=0).tolist(),
        supported_steps=int(tail[:, 4].sum()),
        rack_steps=int(tail[:, 5].sum()),
        max_displacement_m=tail[:, 6].max(),
        hinge_end_rad=tail[-1, 7],
    ), dict(qpos=np.stack(frames), stats=stats)


def trials(world, out, count):
    if count < 0:
        raise ValueError("count cannot be negative")
    binding = verify(world)
    out.mkdir(exist_ok=False, parents=True)
    model, anchor = install(world / "scene.xml")
    results = []
    for seed in [None, *range(300, 300 + count)]:
        result, trace = run(model, anchor, seed)
        print(result, flush=True)
        results.append(result)
        if seed is None:
            np.savez_compressed(out / "trace.npz", **trace)
    idle, control = run(model, anchor, idle=True)
    print(idle, flush=True)
    np.savez_compressed(out / "idle.npz", **control)
    report = dict(
        scene_sha256=binding["scene.xml"],
        controller_sha256=digest(Path(__file__)),
        mujoco=mj.__version__,
        traces={name: digest(out / name) for name in ["trace.npz", "idle.npz"]},
        task=(
            "Open door at reset, motorized side approach. No other gripper collisions. "
            "Last second requires >= 10 cm lift, both pads loaded, no other support. "
            "Idle requires rack support and <= 5 mm drift."
        ),
        fields=[
            "time_s",
            "lift_m",
            "pad0_N",
            "pad1_N",
            "external_contact",
            "rack_contact",
            "displacement_m",
            "door_rad",
            "reach_N",
            "lift_N",
            "close0_N",
            "close1_N",
        ],
        results=results,
        idle=idle,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def render(world, out, preview=False):
    """Replay validated states only. No pose assignment occurs during the test."""
    from contextlib import closing

    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    from .tour import shot

    report = json.loads((out / "results.json").read_text())
    if report["scene_sha256"] != verify(world)["scene.xml"] or any(
        digest(out / n) != h for n, h in report["traces"].items()
    ):
        raise ValueError("world or trace changed")
    model, _ = install(world / "scene.xml")
    d = mj.MjData(model)
    records = []
    for name in ["trace.npz", "idle.npz"]:
        with np.load(out / name) as trace:
            records.append((trace["qpos"], trace["stats"][::20]))
    shot(model.camera("ego"), (0.559, 3.661, 1.044), (1.225, 3.32, 0.691), 47)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    numeric = ImageFont.truetype("DejaVuSansMono.ttf", 18)

    def frame(renderer, k):
        image = Image.new("RGB", (1280, 576), "#101f30")
        draw = ImageDraw.Draw(image)
        for side, (positions, stats) in enumerate(records):
            x = 640 * side
            d.qpos[:] = positions[k]
            mj.mj_forward(model, d)
            renderer.update_scene(d, camera="ego")
            image.paste(Image.fromarray(renderer.render()), (x, 55))
            label = "AURA 037    /    PARALLEL GRIPPER" if not side else "CONTROL    /    IDLE"
            draw.text((x + 22, 14), label, font=font, fill="white" if not side else "#bad9fb")
            t, z, left, right = stats[k, :4]
            draw.text(
                (x + 22, 475),
                f"Lift {z * 1000:5.0f} mm      Pad forces {left:4.1f}  {right:4.1f} N",
                font=numeric,
                fill="white",
            )
            draw.rectangle((x + 22, 505, x + 615, 515), fill="#31516c")
            if z > 0:
                draw.rectangle((x + 22, 505, x + 22 + 593 * min(z / 0.25, 1), 515), fill="#71debb")
            draw.rectangle((x + 258, 501, x + 261, 519), fill="#ffb552")
        draw.text(
            (22, 534),
            f"MuJoCo    /    {t:.2f} s    /    500 Hz free dynamics    /    door open at reset",
            font=small,
            fill="#b4cfe1",
        )
        draw.text((662, 534), "Final second requires 100 mm lift and both pads loaded", font=small, fill="#ffcc89")
        return image

    with mj.Renderer(model, 400, 640, max_geom=max(model.ngeom + 100, 6000)) as renderer:
        if preview:
            sheet = Image.new("RGB", (960, 432 * 3))
            for row, k in enumerate([0, 25, 85]):
                sheet.paste(frame(renderer, k).resize((960, 432)), (0, row * 432))
            sheet.save(out / "preview.jpg", quality=95)
            return
        path = out / "pickup.mp4"
        if path.exists():
            raise FileExistsError(path)
        with closing(
            imageio_ffmpeg.write_frames(
                str(path),
                (1280, 576),
                fps=25,
                codec="libx264",
                quality=None,
                output_params=["-crf", "16", "-movflags", "+faststart", "-threads", "2"],
            )
        ) as enc:
            enc.send(None)
            for k in range(len(records[0][0])):
                enc.send(frame(renderer, k).tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("world", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    trials(a.world, a.out, a.count)
    if a.video:
        render(a.world, a.out)
