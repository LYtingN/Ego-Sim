"""Independent motor and contact checks for the open-door pinch example."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ego_sim.worlds import World
from examples.agent037.fridge import build


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
class TestPickup(unittest.TestCase):
    def setUp(self):
        from examples.agent037.pickup import install

        case = World()
        build(case, 1.614, 3.355, -math.pi / 2)
        with tempfile.TemporaryDirectory() as temp:
            scene = Path(temp) / "scene.xml"
            scene.write_text(case.xml())
            self.model, self.anchor = install(scene)
            self.assertEqual(scene.read_text(), case.xml())

    def test_pinch_and_lift(self):
        import numpy as np

        from examples.agent037.pickup import run

        m = self.model
        self.assertEqual(m.neq, 0)
        self.assertEqual([m.joint(i).name for i in m.actuator_trnid[:, 0]], ["reach", "lift", "close0", "close1"])
        result, trace = run(m, self.anchor, seed=348)
        self.assertTrue(result["success"])
        self.assertEqual(result["strikes"], [])
        tail = trace["stats"][-500:]
        self.assertTrue(np.all(tail[:, 1] >= 0.10))
        self.assertTrue(np.all(tail[:, 2:4] > 0))
        self.assertFalse(np.any(tail[:, 4]))
        self.assertTrue(np.all(np.abs(trace["stats"][:, 8:]) <= [35.0, 45.0, 9.0, 9.0]))

    def test_passive_bottle_cannot_pass_lift(self):
        from examples.agent037 import pickup

        baseline, _ = pickup.run(self.model, self.anchor, idle=True)
        self.assertTrue(baseline["success"])
        self.assertEqual(baseline["rack_steps"], 500)
        self.assertLessEqual(baseline["max_displacement_m"], 0.005)
        # Reuse idle action under the positive trial gate.
        command = pickup._command
        with patch.object(pickup, "_command", lambda t, d, idle: command(t, d, True)):
            prohibited, _ = pickup.run(self.model, self.anchor)
        self.assertFalse(prohibited["success"])
        self.assertEqual(prohibited["min_pad_normal_N"], [0.0, 0.0])
