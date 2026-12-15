"""An optional two-link tabletop-style planar robot on a pedestal with a rotary hook.

This is an experimental learner, separate from all scene and reference geometry.
"""

import xml.etree.ElementTree as ET
from math import acos, atan2, cos, sin
from pathlib import Path

import mujoco as mj
import numpy as np

from ego_sim.worlds.builder import Body

from .fridge import HINGE_X, HINGE_Y

BASE = np.array([-0.76, -1.01])
L1, L2 = 0.70, 0.66
BLUE = "#167683"
DARK = "#293444"
ORANGE = "#ffa52a"
CLOUD = "#cddbe2"


def install(scene):
    tree = ET.parse(scene).getroot()
    for tex in tree.findall("asset/texture"):
        tex.set("file", str((scene.parent / tex.get("file")).resolve()))
    kitchen = tree.find(".//body[@name='fridge_case']")
    root = Body(
        ET.SubElement(
            tree.find("worldbody"), "body", name="platform", pos=kitchen.get("pos"), euler=kitchen.get("euler")
        )
    )
    base = root.body("base", (*BASE, 0))
    base.cyl("plate", (0, 0, 0.025), 0.138, 0.05, DARK)
    base.cyl("column", (0, 0, 0.365), 0.069, 0.63, CLOUD)
    base.cyl("shoulder", (0, 0, 0.693), 0.088, 0.064, BLUE)
    arm = base.body("upper", (0, 0, 0.765))
    arm.hinge("pan", limits=(-3.13, 3.13), damping=4, friction=0.01)
    arm.box("arm_1", (L1 / 2, 0, 0), (L1, 0.079, 0.069), BLUE, mass=1.35)
    arm.cyl("motor_1", (0, 0, 0), 0.065, 0.079, DARK, mass=0.49)
    link = arm.body("lower", (L1, 0, 0))
    link.hinge("elbow", limits=(-2.9, 2.9), damping=2, friction=0.01)
    link.cyl("motor_2", (0, 0, 0), 0.059, 0.113, DARK, mass=0.41)
    link.box("arm_2", (L2 / 2, 0, 0), (L2, 0.059, 0.058), CLOUD, mass=0.84)
    tool = link.body("end_effector", (L2, 0, 0))
    tool.hinge("wrist", limits=(-3.14, 3.14), damping=0.3, friction=0.01)
    tool.cyl("wrist_housing", (0, 0, 0), 0.036, 0.069, BLUE, mass=0.24)
    tool.box("hook_shank", (0, 0.058, 0), (0.019, 0.12, 0.022), DARK, mass=0.079)
    tool.box("hook", (0.037, 0.116, 0), (0.089, 0.016, 0.022), ORANGE, mass=0.085)
    actuators = ET.SubElement(tree, "actuator")
    for name, torque in zip(["pan", "elbow", "wrist"], [45, 32, 9], strict=True):
        ET.SubElement(
            actuators, "motor", name=name + "_drive", joint=name, ctrllimited="true", ctrlrange=f"{-torque} {torque}"
        )
    return tree


def solution(step):
    # Insert from the open side before following the estimated arc of the handle.
    u = np.clip((step - 34) / 134, 0, 1)
    angle = 1.52 * (3 * u * u - 2 * u * u * u)
    c, s = cos(angle), sin(angle)
    pivot = np.array([HINGE_X, HINGE_Y])
    xy = pivot + np.array([[c, -s], [s, c]]) @ (
        np.array(
            [
                -0.296 + 0.046 * np.clip((step - 19) / 13, 0, 1),
                -0.50 + 0.088 * min(step / 18, 1) - 0.013 * min(max(step - 32, 0) / 10, 1),
            ]
        )
        - pivot
    )
    x, y = xy - BASE
    q2 = acos((x * x + y * y - L1**2 - L2**2) / (2 * L1 * L2))
    q1 = atan2(y, x) - atan2(L2 * sin(q2), L1 + L2 * cos(q2))
    return np.array([q1, q2, angle - q1 - q2])


class ArmTask:
    def __init__(self, scene):
        self.model = mj.MjModel.from_xml_string(ET.tostring(install(Path(scene)), encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.hinge = self.data.joint("fridge_hinge")
        self.contact = {self.model.geom(x + "__collision").id for x in ("hook", "fridge_handle")}
        self.strikes = set()
        self.moving = set(
            np.flatnonzero(self.model.body_rootid[self.model.geom_bodyid] == self.model.body("platform").id)
        )
        self.reset()

    def reset(self, seed=0):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[-3:] = solution(0) + np.random.default_rng(seed).uniform(-0.002, 0.002, 3)
        self.count = self.steps = 0
        self.strikes.clear()
        mj.mj_forward(self.model, self.data)
        return self.obs()

    def obs(self):
        return np.r_[self.data.qpos[-3:], self.data.qvel[-3:], self.hinge.qpos, self.hinge.qvel]

    def step(self, target):
        a, d = self.model, self.data
        goal = np.asarray(target, dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("expected three finite joint targets")
        previous = self.hinge.qpos[0]
        hit = False
        for _ in range(20):
            d.ctrl[:] = [1120, 810, 122] * (goal - d.qpos[-3:]) - [61, 28, 1.9] * d.qvel[-3:]
            mj.mj_step(a, d)
            for con in d.contact:
                if set(con.geom) == self.contact:
                    hit = True
                elif self.moving.intersection(con.geom):
                    self.strikes.add(tuple(sorted(a.geom(j).name for j in con.geom)))
        self.count += int(hit)
        self.steps += 1
        angle = self.hinge.qpos[0]
        success = bool(self.count > 0 and angle >= 1.35 and not self.strikes)
        return (
            self.obs(),
            float(angle - previous),
            success,
            self.steps >= 200,
            dict(contacts=self.count, other=sorted(self.strikes)),
        )
