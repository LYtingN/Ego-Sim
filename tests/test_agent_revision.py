"""Portable regression fixtures for the Aura route, independent of private runs."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ego_sim.worlds import World
from ego_sim.worlds.palette import correction

SIM = all(importlib.util.find_spec(dep) for dep in ("mujoco", "scipy", "cv2"))


class TestDiffuse(unittest.TestCase):
    def test_consensus_and_outlier_bound(self):
        self.assertIsNone(correction([[1, 1, 1], [1, 1, 1]]))
        np.testing.assert_allclose(correction([[80, 10, 0], [80, 10, 0], [-200, 40, 50]]), [35.7, 8.5, 0])
        self.assertLess(correction([[10, 0, 0], [45, 0, 0], [80, 0, 0]])[0], 20)


@unittest.skipUnless(SIM, "requires native world dependencies")
class TestRoute(unittest.TestCase):
    def test_slerp_obeys_timestamps(self):
        from examples.agent037.stride import sample

        a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        b = [2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]
        dense, frames = sample({"x": [a, b]}, [{"door": 0.0}, {"door": 1.0}], 4)
        self.assertEqual(len(frames), 5)
        self.assertEqual(frames[2]["door"], 0.5)
        np.testing.assert_allclose(
            dense["x"][2], [1.0, 0.0, 0.0, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5), 1.0, 1.0, 1.0]
        )

    def test_projection_uses_native_camera_coordinates(self):
        from examples.agent037.textile import OUTLINE, projection

        view = dict(pos=[0, 0, 1], quat=[1, 0, 0, 0], fovy=90)
        uv = projection(view, [0, 0, 0], np.eye(3), [1, 1, 1])
        np.testing.assert_allclose(uv[:, 1], 216)
        np.testing.assert_allclose(uv[:, 0], 384 + 216 * OUTLINE[:, 0] / (1 - OUTLINE[:, 2]))

    def test_foot_spacing_at_rest(self):
        from examples.agent037.stride import steps

        hip = np.tile([1.0, 2.0, 0.86], (25, 1))
        side = np.tile([1.0, 0.0, 0.0], (25, 1))
        for j in (-1, 1):
            p = steps(hip, side, j)
            np.testing.assert_allclose(p, np.tile([1.0 + 0.095 * j, 2.0, 0.089], (25, 1)), atol=1e-8)

    def test_collision_lattice_detours(self):
        from examples.agent037.stride import path

        w = World()
        w.box("parcel", (0, 3, 0.25), (0.16, 0.16, 0.5), "#fffaaa")
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder) / "scene.xml"
            scene.write_text(w.xml())
            desired = np.column_stack([np.linspace(-1, 1, 15), np.full(15, 3.0), np.full(15, 0.9)])
            route = path(Path(folder), desired)
        self.assertGreater(np.min(np.linalg.norm(route - [0, 3], axis=1)), 0.27)
        np.testing.assert_allclose(route[[0, -1]], desired[[0, -1], :2], atol=0.12)

    def test_cloth_mask_rejects_small_blips(self):
        from examples.agent037.textile import mask

        image = np.zeros((200, 200, 3), np.uint8)
        image[0:10, :10] = [130, 90, 170]
        self.assertIsNone(mask(image))
        image[50:150, 50:150] = [130, 90, 170]
        m = mask(image)
        self.assertEqual(int(m.sum()), 10000)

    def test_combined_control_and_missing_pinch(self):
        from examples.agent037 import arm_policy, fridge, scara, sequence

        w = World()
        fridge.build(w, 1.614, 3.355, -math.pi / 2)
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder) / "scene.xml"
            scene.write_text(w.xml())
            inputs, targets = arm_policy.learn(scara.ArmTask(scene))
            m, anchor = sequence.install(scene)
            self.assertEqual(scene.read_text(), w.xml())
        policy = dict(inputs=inputs, targets=targets)
        success, trace = sequence.run(m, anchor, policy)
        self.assertTrue(success["success"], success)
        self.assertGreater(success["hook_contacts"], 0)
        self.assertGreaterEqual(success["min_lift_m"], 0.1)
        self.assertEqual(trace["stats"].shape, (6200, 18))
        self.assertEqual(trace["qpos"].shape, (310, m.nq))
        self.assertEqual(m.neq, 0)
        control = sequence._control
        with patch.object(sequence, "_control", lambda d, arm, offset, k, lift: control(d, arm, offset, k, False)):
            missed, _ = sequence.run(m, anchor, policy)
        self.assertTrue(missed["opening_gate_passed"])
        self.assertFalse(missed["success"])
        self.assertEqual(missed["rack_steps"], 500)
