"""One continuous contact rollout, using two independently motorized manipulators.

The SCARA learns to open the passive door. The gripper waits on a transverse
slide outside the door arc. Only after checking rack support do we read the
simulated bottle position and align the pinch. This is a state-feedback
fixture experiment with inferred masses and friction, not a vision policy.
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from ego_sim.worlds.cli import digest, verify

from . import pickup, scara

OPEN_STEPS = 180 * 20
ALIGN_STEPS = 600
STAGE = 0.54


def install(scene):
    """Compile the original world once per controller, preserving the raw scene XML.

    Only the independent gripper subsystem is serialized by MuJoCo. Its dimensions
    and force limits are checked against the standalone hardware before use.
    """
    scene = Path(scene)
    gripper, anchor = pickup.install(scene)
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "pickup.xml"
        mj.mj_saveLastXML(str(file), gripper)
        source = ET.parse(file).getroot()
    xml = scara.install(scene)
    b = source.find("worldbody/body[@name='carriage']")
    b.insert(
        0,
        ET.Element("joint", name="traverse", axis="1 0 0", type="slide", limited="true", range="-.57 .06", damping="4"),
    )
    xml.find("worldbody").append(b)
    motors = xml.find("actuator")
    ET.SubElement(motors, "motor", name="traverse_drive", joint="traverse", ctrllimited="true", ctrlrange="-35 35")
    motors.extend(source.find("actuator"))
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if not np.isclose(model.opt.timestep, pickup.STEP) or model.nu != 8:
        raise ValueError("expected 500 Hz, eight motor inputs")
    np.testing.assert_allclose(model.actuator_ctrlrange[-4:], gripper.actuator_ctrlrange)
    np.testing.assert_allclose(model.jnt_range[-4:], gripper.jnt_range[-4:])
    for name in ("carriage", "finger0", "finger1"):
        np.testing.assert_allclose(model.body(name).mass, gripper.body(name).mass)
    for i in range(gripper.ngeom):
        src = gripper.geom(i)
        if gripper.body_rootid[src.bodyid[0]] == gripper.body("carriage").id:
            np.testing.assert_allclose(model.geom(src.name).size, src.size)
            np.testing.assert_allclose(model.geom(src.name).friction, src.friction)
    return model, anchor


def _control(d, arm, offset, k, lift):
    d.ctrl[:3] = [1120, 810, 122] * (arm - d.qpos[-8:-5]) - [61, 28, 1.9] * d.qvel[-8:-5]
    elapsed = (k - OPEN_STEPS) * pickup.STEP
    t = elapsed - ALIGN_STEPS * pickup.STEP
    ramp = pickup._ramp
    delta = offset if lift else np.zeros(3)
    x = -STAGE + (STAGE + delta[0]) * ramp(elapsed, 0.04, 1.05) if lift else -STAGE
    y = z = 0.0
    if lift:
        y = (-0.23 + delta[1]) * ramp(t, 0.15, 0.65) + 0.215 * ramp(t, 1.92, 0.59)
        z = delta[2] * ramp(elapsed, 0.04, 1.05) + 0.129 * ramp(t, 1.18, 0.7) + 0.089 * ramp(t, 2.5, 0.41)
    d.ctrl[3:6] = 6000 * (np.array([x, y, z]) - d.qpos[-5:-2]) - 147 * d.qvel[-5:-2] + [0, 0, 0.985 * 9.81]
    if lift and t >= 0.82:
        d.ctrl[6:] = 2.6 * ramp(t, 0.82, 0.08) + 3.8 * ramp(t, 1.02, 0.09)
    else:
        d.ctrl[6:] = -300 * d.qpos[-2:] - 6 * d.qvel[-2:]


def run(model, anchor, policy, seed=None, mode="both"):
    """Roll out in a single MjData. In open and idle modes, success is a negative-control pass."""
    if mode not in ("both", "open", "idle"):
        raise ValueError(mode)
    d = mj.MjData(model)
    initial = scara.solution(0)
    offset = np.zeros(2)
    if seed is not None:
        rng = np.random.default_rng(seed)
        initial += rng.uniform(-0.002, 0.002, 3)
        offset = rng.uniform(-0.002, 0.002, 2)
    d.qpos[-8:-5] = initial
    d.joint("traverse").qpos[0] = -STAGE
    d.joint("fridge_bottle_free").qpos[:2] += offset
    mj.mj_forward(model, d)
    pos = d.body("fridge_bottle").xpos
    start = pos.copy()
    hinge = d.joint("fridge_hinge").qpos
    if hinge[0] != 0:
        raise ValueError("expected closed door")
    roots = model.body_rootid[model.geom_bodyid]
    arm = model.body("platform").id
    jaw = model.body("carriage").id
    robot = (roots == arm) | (roots == jaw)
    bottle = model.geom_bodyid == model.body("fridge_bottle").id
    hook = {model.geom(n + "__collision").id for n in ("hook", "fridge_handle")}
    pads = {model.geom(f"grip_pad{i}__collision").id: i for i in range(2)}
    floor = model.geom("fridge_water_floor__collision").id
    pet = model.geom("fridge_pet__collision").id
    tree = cKDTree(policy["inputs"])
    targets = policy["targets"]
    goal = initial.copy()
    first_strikes = {}
    command = np.zeros(3)
    counts = 0
    wrench = np.zeros(6)
    stats = []
    frames = []
    worst = 0.0
    steps = OPEN_STEPS + ALIGN_STEPS + round(pickup.PERIOD / pickup.STEP)
    for k in range(steps):
        if k % 20 == 0:
            frames.append(d.qpos.copy())
            if k < OPEN_STEPS and mode != "idle":
                dist, idx = tree.query(np.r_[d.qpos[-8:-5], hinge], k=3)
                goal += 0.36 * (np.average(targets[idx], axis=0, weights=1 / (dist + 1e-5)) - goal)
        _control(d, goal, command, k, mode == "both")
        hinge_start = float(hinge[0])
        mj.mj_step(model, d)
        normals = [0.0, 0.0]
        external = rack = False
        for i, c in enumerate(d.contact):
            g, h = map(int, c.geom)
            if not (robot[g] or robot[h] or bottle[g] or bottle[h]):
                continue
            worst = max(worst, -float(c.dist))
            if {g, h} == hook and mode != "idle":
                counts += 1
                continue
            if robot[h] or bottle[g]:
                g, h = h, g
            if robot[g]:
                if g in pads and bottle[h] and mode == "both" and k >= OPEN_STEPS:
                    mj.mj_contactForce(model, d, i, wrench)
                    normals[pads[g]] += float(wrench[0])
                else:
                    pair = (model.geom(g).name, model.geom(h).name)
                    first_strikes.setdefault(pair, k * pickup.STEP)
            elif bottle[h]:
                external = True
                rack |= g == floor and h == pet
        if k + 1 == OPEN_STEPS:
            handoff = pos.copy()
            angle = float(hinge[0])
            opening = bool(
                rack
                and not first_strikes
                and ((abs(angle) < 0.01 and not counts) if mode == "idle" else (angle >= 1.35 and counts > 0))
            )
            if opening:
                command = handoff - anchor
            hook_steps = counts
        # The measured Cartesian positions and contacts are evaluated at the
        # beginning of the integration step, as is each saved qpos frame.
        stats.append(
            (k * pickup.STEP, hinge_start, pos[2] - start[2], *normals, external, rack, *pos, *d.actuator_force)
        )
    rows = np.array(stats)
    if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):
        raise RuntimeError("unexpected external forces")
    if np.any(d.warning.number) or not np.isfinite(rows).all() or abs(d.time - steps * pickup.STEP) > 1e-8:
        raise RuntimeError("invalid physics state")
    tail = rows[-round(pickup.HOLD / pickup.STEP) :]
    idle_ref = start if mode == "idle" else handoff
    drift = np.linalg.norm(tail[:, 7:10] - idle_ref, axis=1).max()
    if mode == "both":
        passed = tail[:, 2].min() >= pickup.LIMIT and tail[:, 3:5].min() > 0 and not tail[:, 5].any()
    else:
        passed = tail[:, 6].all() and drift <= pickup.RACK_TOL
        if mode == "idle":
            passed = passed and np.max(abs(tail[:, 1])) < 0.01
    result = dict(
        seed=seed,
        mode=mode,
        offset_m=offset.tolist(),
        opening_gate_passed=opening,
        handoff_m=handoff.tolist(),
        hook_contacts=hook_steps,
        angle_rad=angle,
        final_angle_rad=float(hinge[0]),
        min_lift_m=float(tail[:, 2].min()),
        min_pad_normal_N=tail[:, 3:5].min(axis=0).tolist(),
        support_steps=int(tail[:, 5].sum()),
        rack_steps=int(tail[:, 6].sum()),
        max_tail_displacement_m=float(drift),
        strikes=[[*pair, time] for pair, time in first_strikes.items()],
        penetration_m=worst,
        success=bool(opening and passed and not first_strikes),
    )
    return result, dict(qpos=np.array(frames), stats=rows)


def trials(world, arm, out, count=10):
    binding = verify(world)
    policy = arm / "policy.npz"
    meta = json.loads((arm / "results.json").read_text())
    if binding["scene.xml"] != meta["scene_sha256"] or digest(policy) != meta["policy_sha256"]:
        raise ValueError("mismatched opening policy")
    out.mkdir(parents=True, exist_ok=False)
    m, anchor = install(world / "scene.xml")
    results = []
    traces = {}
    with np.load(policy) as learner:
        for seed, mode in [(None, "both"), (None, "open"), (None, "idle")] + [
            (i, "both") for i in range(500, 500 + count)
        ]:
            result, trace = run(m, anchor, learner, seed, mode)
            print(result, flush=True)
            results.append(result)
            label = "trace" if mode == "both" and seed is None else mode if seed is None else f"trial{seed}"
            path = out / f"{label}.npz"
            np.savez_compressed(path, **trace)
            traces[path.name] = digest(path)
    report = dict(
        scene_sha256=binding["scene.xml"],
        policy_sha256=digest(policy),
        controllers={Path(p).name: digest(Path(p)) for p in (__file__, scara.__file__, pickup.__file__)},
        mujoco=mj.__version__,
        task="Passive door, learned hook trajectory then state-feedback pinch on transverse slide",
        controls="open and idle scores indicate correct negative-control behavior",
        opening_s=OPEN_STEPS * pickup.STEP,
        align_s=ALIGN_STEPS * pickup.STEP,
        state_fps=25,
        stats_hz=500,
        fields=[
            "time_s",
            "door_rad",
            "lift_m",
            "left_N",
            "right_N",
            "support",
            "rack",
            "bottle_x",
            "bottle_y",
            "bottle_z",
            *(m.actuator(i).name for i in range(m.nu)),
        ],
        traces=traces,
        results=results,
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    trials(*map(Path, sys.argv[1:4]), count=int(sys.argv[4]) if len(sys.argv) > 4 else 10)
