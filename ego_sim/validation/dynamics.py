"""CPU-only free-object diagnostic using the scene's original fingertip colliders."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import clone_episode, isolated_output, read_json, read_npz, write_json
from ego_sim.motion.planning import SupportPatch, geom_vertices

LIMITS = dict(rest_m=0.005, rest_deg=5.0, height_shortfall_m=0.05, end_deg=10.0, end_xy_m=0.05)


def score(actual, reference, tilt, rest, carry, on_target):
    """Apply the fixed rest, lift and placement criteria."""
    if not rest.any() or not carry.any():
        raise ValueError("Rest and carry intervals must have samples")
    motion = np.linalg.norm(actual[rest] - actual[0], axis=1).max()
    angle = tilt[rest].max()
    shortfall = (reference[carry, 2] - actual[carry, 2]).max()
    final = np.linalg.norm(actual[-1, :2] - reference[-1, :2])
    return dict(
        rest=bool(motion <= LIMITS["rest_m"] and angle <= LIMITS["rest_deg"]),
        lift=bool(shortfall <= LIMITS["height_shortfall_m"]),
        place=bool(on_target and tilt[-1] <= LIMITS["end_deg"] and final <= LIMITS["end_xy_m"]),
        max_rest_m=float(motion),
        max_rest_deg=float(angle),
        worst_shortfall_m=float(shortfall),
        final_tilt_deg=float(tilt[-1]),
        final_xy_m=float(final),
        target_support=bool(on_target),
    )


def variant(src, dst, control=False):
    """Build a separate scene with active fingertip proxies."""
    cfg = clone_episode(src, dst, references=(), capture=False)
    cfg.update(hand_tracking=True, three_point_tracking=False)
    if control:
        # contact_check assumes a flat support at world z=0 under the origin.
        cfg.pop("physical_scene", None)
        cfg.pop("background_asset_npz", None)
    write_json(dst / "scene.json", cfg)
    return cfg


def grid(end, dt):
    """Sample the physics timeline at a fixed step."""
    return np.arange(round(end / dt) + 1) * dt


def pinch(t, size):
    """Close pads symmetrically, lift 100 mm, hold two seconds, return and open."""
    from ego_sim.viewer.scene import PARK

    # Prescribe pad centres with 3 mm of compliant compression per side.
    close = np.interp(t, [0, 0.2, 0.6, 4.6, 5, 5.4], [0, 0, 1, 1, 0, 0])
    lift = np.interp(t, [0.6, 1.6, 3.6, 4.6], [0, 1, 1, 0])
    z = size[2] / 2 + 0.1 * (0.5 - 0.5 * np.cos(np.pi * lift))
    pads = np.tile(np.asarray(PARK, float), (len(t), 10, 1))
    pads[:, 5:7, 0] = (size[0] / 2 + 0.009 + 0.012 - 0.015 * close[:, None]) * [-1, 1]
    pads[:, 5:7, 2] = z[:, None]
    return pads, np.column_stack((np.zeros((len(t), 2)), z))


def rollout(env, pads, position, quat, target=None):
    """Prescribe fingertip motion while leaving the object free."""
    import mujoco

    from ego_sim.viewer.environment import TIP_NAMES

    model = env.sim.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    data.mocap_pos[:] = env.sim.data.mocap_pos[0].cpu().numpy()
    data.mocap_quat[:] = env.sim.data.mocap_quat[0].cpu().numpy()
    objects = {i for i in range(model.ngeom) if model.geom(i).name.startswith("object/") and model.geom_contype[i]}
    body = int(model.geom_bodyid[min(objects)])
    joint = model.body_jntadr[body]
    start = model.jnt_qposadr[joint]
    if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("A free object joint is required")
    data.qpos[start : start + 7] = np.r_[position, quat]
    tips = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.split("/")[0] in TIP_NAMES}
    jids = np.array([model.joint(f"{key}/{axis}").id for key in TIP_NAMES for axis in "xyz"])
    q, v = model.jnt_qposadr[jids], model.jnt_dofadr[jids]
    if len(tips) != 10 or set(q).intersection(range(start, start + 7)):
        raise ValueError("Unexpected hand collision or object layout")
    flat = pads.reshape(len(pads), -1)
    velocity = np.diff(flat, axis=0) / env.dt
    # Keep the original joint drives at the commanded position, with no control
    # feedback from the object. Only the hand slide coordinates are prescribed.
    actuators = [int(np.flatnonzero(model.actuator_trnid[:, 0] == jid).item()) for jid in jids]
    xyz = np.empty((len(flat), 3))
    rotation = np.empty((len(flat), 4))
    touches = np.zeros(len(flat), int)
    depth = np.zeros(len(flat))
    supported = np.zeros(len(flat), bool)
    target_id = model.geom(target).id if target else None
    for i, hand in enumerate(flat):
        data.qpos[q] = hand
        data.qvel[v] = velocity[i] if i < len(velocity) else 0.0
        data.ctrl[actuators] = hand
        xyz[i] = data.qpos[start : start + 3]
        rotation[i] = data.qpos[start + 3 : start + 7]
        if i < len(velocity):
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_forward(model, data)
        touched = set()
        for contact in data.contact:
            a, b = contact.geom
            if a not in objects and b not in objects:
                continue
            other = b if a in objects else a
            if other in tips:
                touched.add(other)
                depth[i] = max(depth[i], -contact.dist)
            if other == target_id and contact.dist <= 0:
                supported[i] = True
        touches[i] = len(touched)
    if any(w.number for w in data.warning) or not np.isfinite(xyz).all():
        raise ValueError("Invalid simulation or unexpected reset")
    if target:
        patch = SupportPatch(geom_vertices(model, data, target_id))
        supported[-1] &= patch.overlaps(xyz[-1, :2], 0)
    tilt = np.degrees(np.arccos(np.clip(Rotation.from_quat(rotation, scalar_first=True).as_matrix()[:, 2, 2], -1, 1)))
    return dict(
        position=xyz,
        quat_wxyz=rotation,
        tilt_deg=tilt,
        finger_count=touches,
        finger_penetration_m=depth,
        target_contact=supported,
    )


def evaluate(src, output, settings, events=None):
    """Run one control or recorded trajectory and measure free motion."""
    from ego_sim.viewer.scene import FINGERTIPS, PARK
    from ego_sim.viewer.simulation import RigidEpisode

    control = events is None
    folder = output / "mjlab"
    cfg = variant(src, folder, control)
    env = RigidEpisode(folder)
    try:
        if control:
            drop = env.contact_check()
            write_json(output / "sim-check.json", drop)
            print("Drop and push", drop, flush=True)
            t = grid(5.4, env.dt)
            pads, ref = pinch(t, cfg["object"]["size_m"])
            rotation = [1, 0, 0, 0]
            rest, carry, target = t < 0.2, (t >= 1.6) & (t <= 3.6), "support"
        else:
            hand = read_npz(src / "hand-object-trajectory.npz")
            source, clock = hand["t"], hand["playback_time_s"]
            if not (np.all(np.diff(clock) > 0) and np.all(np.diff(source) > 0)):
                raise ValueError("Expected monotonic playback and capture clocks")
            t = grid(clock[-1] - clock[0], env.dt)
            capture = np.interp(t + clock[0], clock, source)

            def sample(values):
                return np.column_stack([np.interp(capture, source, x) for x in values.T])

            ref = sample(hand["object_position"])
            rotation = Rotation.from_matrix(hand["object_rotation"][0]).as_quat(scalar_first=True)
            pads = np.tile(np.asarray(PARK, float), (len(t), 10, 1))
            offset = int(hand["side"]) * 5
            for i, tip in enumerate(FINGERTIPS):
                pads[:, offset + i] = sample(hand["joints"][:, tip])
            if not np.isfinite(pads).all() or not np.isfinite(ref).all():
                raise ValueError("Reference has gaps")

            def bounds(name):
                return events[name]["time_interval_s"]

            rest = capture < bounds("first_contact")[0]
            carry = (capture >= bounds("lift_off")[1]) & (capture <= bounds("set_down")[0])
            target = settings["target"]
        trace = rollout(env, pads, ref[0], rotation, target)
        np.savez_compressed(output / "free.npz", t=t, reference=ref, rest=rest, carry=carry, **trace)
        actual, tilt = trace["position"], trace["tilt_deg"]
        s = score(actual, ref, tilt, rest, carry, trace["target_contact"][-1])
        s.update(
            dynamics_steps=len(t) - 1,
            mass_kg=cfg["object"]["mass_kg"],
            friction=cfg["object"]["friction"],
            max_pad_overlap_m=float(trace["finger_penetration_m"].max()),
            max_raise_m=float((actual[:, 2] - actual[0, 2]).max()),
            min_carry_raise_m=float((actual[carry, 2] - actual[0, 2]).min()),
            max_tilt_deg=float(tilt.max()),
            max_fingers=int(trace["finger_count"].max()),
        )
        if control:
            s.update(
                drop_push=drop,
                hold_error_m=float(np.max(abs(actual[carry, 2] - ref[carry, 2]))),
                held_two_pads=bool(np.all(trace["finger_count"][carry] >= 2)),
            )
            s["passed"] = (
                all(s[k] for k in ["rest", "lift", "place", "held_two_pads"]) and s["hold_error_m"] <= LIMITS["rest_m"]
            )
        else:
            failures = []
            if not s["rest"]:
                failures.append("moved_before_contact")
            if not s["lift"]:
                failures.append("lost_lift" if s["max_raise_m"] > LIMITS["height_shortfall_m"] else "no_lift")
            if s["max_tilt_deg"] >= 90:
                failures.append("toppled")
            if not s["place"]:
                failures.append("off_target")
            s["failures"] = failures
        return s
    finally:
        env.env.close()


def audit(request, output, controls=None):
    """Require the control experiment before evaluating recorded episodes."""
    cfg = read_json(request)
    base, output = isolated_output(cfg["baseline_scene"], output)
    settings = cfg["dynamics_audit"]
    output.mkdir(parents=True, exist_ok=False)
    ids = [v["id"] for v in cfg["videos"]]
    if controls is None:
        result = evaluate(base / ids[0] / "mjlab", output, settings)
        write_json(output / "controls.json", result)
        if not result["passed"]:
            raise RuntimeError(f"Synthetic pinch failed: {result}")
        return
    if not read_json(controls / "controls.json")["passed"]:
        raise ValueError("Controls did not pass")
    events = {e["id"]: e["events"] for e in read_json(settings["events"])["episodes"]}
    rows = []
    for name in ids:
        row = evaluate(base / name / "mjlab", output / name, settings, events[name])
        rows.append(dict(id=name, **row))
        write_json(output / name / "metrics.json", row)
        print(name, row, flush=True)
    write_json(
        output / "review.json",
        dict(
            episodes=rows,
            limits=LIMITS,
            audit_only=True,
            dynamics_steps=sum(r["dynamics_steps"] for r in rows),
            automatic_gates_passed=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--controls", type=Path)
    audit(**vars(p.parse_args()))
