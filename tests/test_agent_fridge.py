"""MuJoCo contact and clearance checks for the compact fridge."""

import importlib.util
import math
import unittest

from ego_sim.worlds import World
from examples.agent037.fridge import BOTTLE_CENTER, build


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
class TestFridge(unittest.TestCase):
    def setUp(self):
        import mujoco as mj

        world = World()
        # Rotate and translate the case to catch incorrect free-body placement.
        build(world, -0.7, 0.2, 0.47)
        self.model = mj.MjModel.from_xml_string(world.xml())
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)

    def _drive(self, angle, travel=0):
        """Apply bounded torques and forces at the door and drawer joints."""
        import mujoco as mj
        import numpy as np

        model, data = self.model, self.data
        hinge = data.joint("fridge_hinge")
        drawer = data.joint("fridge_slide")
        for _ in range(round(2.5 / model.opt.timestep)):
            hinge.qfrc_applied[:] = np.clip(10 * (angle - hinge.qpos) - 4 * hinge.qvel, -2.2, 2.2)
            drawer.qfrc_applied[:] = np.clip(80 * (travel - drawer.qpos) - 30 * drawer.qvel, -9, 9)
            mj.mj_step(model, data)
            for contact in data.contact:
                self.assertEqual(
                    {model.geom(i).name for i in contact.geom},
                    {"fridge_pet__collision", "fridge_water_floor__collision"},
                )

    def test_fridge_open_close_and_free_settling(self):
        import mujoco as mj
        import numpy as np

        model, data = self.model, self.data
        case = data.body("fridge_case")
        bottle = data.body("fridge_bottle")
        transform = case.xmat.reshape(3, 3).T
        np.testing.assert_allclose(transform @ (bottle.xpos - case.xpos), BOTTLE_CENTER, atol=1e-7)
        self.assertTrue(0 < model.geom("fridge_water_floor").rgba[3] < 1)
        self.assertEqual(data.ncon, 0)
        mj.mj_step(model, data, nstep=250)
        self.assertGreater(data.ncon, 0)
        self.assertAlmostEqual(bottle.xpos[2], 0.598, delta=0.001)
        self._drive(1.58, 0.27)
        self.assertGreater(data.joint("fridge_hinge").qpos[0], 1.53)
        self.assertGreater(data.joint("fridge_slide").qpos[0], 0.25)
        self.assertGreater(data.ncon, 0)
        self._drive(0)
        self.assertLess(abs(data.joint("fridge_hinge").qpos[0]), 0.025)
        self.assertLess(abs(data.joint("fridge_slide").qpos[0]), 0.016)
        np.testing.assert_allclose(transform @ (bottle.xpos - case.xpos), BOTTLE_CENTER, atol=0.012)
        self.assertGreater(bottle.xmat[8], 0.999)

    def test_bottle_clearance_under_external_force(self):
        """Check withdrawal clearance independently of any robot or grasp."""
        import mujoco as mj
        import numpy as np

        model, data = self.model, self.data
        self._drive(math.pi / 2)
        bottle = data.body("fridge_bottle")
        mass = model.body("fridge_bottle").mass[0]
        origin = bottle.xpos.copy()
        outward = data.body("fridge_door").xmat.reshape(3, 3)[:, 1].copy()
        release_time = data.time + 0.05
        # Push at the centre of mass, allowing unconstrained translation and rotation.
        for offset in (np.array([0, 0, 0.117]), outward * 0.23 + [0, 0, 0.117]):
            for _ in range(round(1 / model.opt.timestep)):
                delta = origin + offset - bottle.xpos
                velocity = data.joint("fridge_bottle_free").qvel[:3]
                bottle.xfrc_applied[:3] = mass * (144 * delta - 24 * velocity - model.opt.gravity)
                mj.mj_step(model, data)
                if data.time > release_time:
                    self.assertEqual(data.ncon, 0)
            np.testing.assert_allclose(bottle.xpos, origin + offset, atol=0.001)
