"""A planar contact probe for learning to pull a passive handle. No robot grasp claims."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .fridge import HINGE_X, HINGE_Y


class HandleTask:
    """Local target position actions (m), 25 Hz. The probe starts beside the handle slot."""

    def __init__(self, scene):
        scene = Path(scene)
        xml = ET.parse(scene).getroot()
        for tex in xml.findall("asset/texture"):
            tex.set("file", str((scene.parent / tex.get("file")).resolve()))
        case = xml.find(".//body[@name='fridge_case']")
        hand = ET.SubElement(xml.find("worldbody"), "body", name="probe", pos=case.get("pos"), euler=case.get("euler"))
        for i in range(2):
            ET.SubElement(
                hand, "joint", name="probe_" + "xy"[i], type="slide", axis="1 0 0" if i == 0 else "0 1 0", damping="16"
            )
        ET.SubElement(
            hand, "geom", name="tip", type="sphere", size=".012", mass=".12", pos="0 0 .765", rgba=".99 .47 .09 1"
        )
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.joints = [self.data.joint("probe_" + s) for s in "xy"]
        self.hinge = self.data.joint("fridge_hinge")
        self.handle = self.model.geom("fridge_handle__collision").id
        self.tip = self.model.geom("tip").id
        self.substeps = round(0.04 / self.model.opt.timestep)
        self.reset()

    def observation(self):
        return np.array(
            [
                *(j.qpos[0] for j in self.joints),
                *(j.qvel[0] for j in self.joints),
                self.hinge.qpos[0],
                self.hinge.qvel[0],
                float(self.touching),
            ]
        )

    def reset(self, seed=0):
        rng = np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        for j, v in zip(self.joints, [-0.313, -0.296] + rng.uniform(-0.003, 0.003, 2), strict=True):
            j.qpos[:] = v
        self.touching = False
        self.touches = 0
        self.steps = 0
        mj.mj_forward(self.model, self.data)
        return self.observation()

    def step(self, target_xy):
        action = np.asarray(target_xy, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("expected two finite local target coordinates")
        target = np.clip(action, [-0.38, -0.79], [0.39, -0.2])
        before = self.hinge.qpos[0]
        self.touching = False
        for _ in range(self.substeps):
            for j, goal in zip(self.joints, target, strict=True):
                j.qfrc_applied[0] = np.clip(1100 * (goal - j.qpos[0]), -15, 15)
            mj.mj_step(self.model, self.data)
            if any(self.tip in c.geom and self.handle in c.geom for c in self.data.contact):
                self.touching = True
        self.touches += int(self.touching)
        self.steps += 1
        angle = self.hinge.qpos[0]
        success = bool(self.touches > 0 and angle >= 1.35)
        return self.observation(), float(angle - before), success, self.steps >= 160, {"contact_steps": self.touches}


def command(step):
    if step < 25:
        return np.array([-0.313 + 0.13 * (step + 1) / 25, -0.296])
    t = np.clip((step - 25) / 94, 0, 1)
    theta = 1.53 * (3 * t**2 - 2 * t**3)
    c, s = np.cos(theta), np.sin(theta)
    return [HINGE_X, HINGE_Y] + np.array([[c, -s], [s, c]]) @ [-0.183 - HINGE_X, -0.306 - HINGE_Y]
