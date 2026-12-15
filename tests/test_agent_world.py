"""Small regression checks for programmatic authoring and candidate integrity."""

import importlib.util
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ego_sim.worlds import World
from ego_sim.worlds.cli import build, check_split, digest, verify


class TestWorldAuthoring(unittest.TestCase):
    def test_visuals_are_massless_and_collision_is_separate(self):
        w = World()
        obj = w.body("crate")
        obj.box("shell", (0, 0, 0.5), (1, 0.5, 1), "#ff000080", mass=2)
        obj.sphere("tag", (0, 0, 0.9), 0.1, "#ffff00", collision=False)
        root = ET.fromstring(w.xml())
        geoms = {g.get("name"): g.attrib for g in root.iter("geom")}
        self.assertEqual(set(geoms), {"shell", "shell__collision", "tag"})
        self.assertEqual(geoms["shell"]["size"], "0.5 0.25 0.5")
        self.assertEqual(geoms["shell"]["contype"], "0")
        self.assertEqual(geoms["shell"]["mass"], "0")
        self.assertEqual(geoms["shell"]["rgba"].split()[:3], ["1", "0", "0"])
        self.assertEqual(geoms["shell__collision"]["mass"], "2")
        self.assertEqual(geoms["shell__collision"]["group"], "3")

    def test_invalid_geometry(self):
        w = World()
        with self.assertRaises(ValueError):
            w.sphere("bad", (0, 0, 0), -1, "#abcdef")
        with self.assertRaises(ValueError):
            w.hinge("bad", limits=(1, 0))
        with self.assertRaises(ValueError):
            w.box("bad", (0, float("nan"), 0), (1, 1, 1), "#abcdef")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.fit = self.root / "fit"
        self.fit.mkdir()
        self.file = self.fit / "sample"
        self.file.write_bytes(b"frame")
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps({"sample": [digest(self.file), "fit"], "held": ["00", "test"]}))

    def test_inputs_detect_leak_and_mutation(self):
        check_split(self.root)
        self.file.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            check_split(self.root)
        self.file.write_bytes(b"frame")
        (self.fit / "held").write_bytes(b"held")
        with self.assertRaises(ValueError):
            check_split(self.root)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
    def test_build_then_freeze(self):
        def author(w, source, out):
            w.box("table", (1, 2, 3), (1, 1, 0.1), "#ffffff")
            return dict(observations=["sample"], priors=["scale"])

        obj = SimpleNamespace(author=author, __file__=__file__)
        out = self.root / "candidate"
        import mujoco

        self.assertIsNotNone(mujoco)
        with patch("ego_sim.worlds.cli.importlib.import_module", return_value=obj):
            recorded = build("dummy", self.root, out)
            self.assertEqual(verify(out), recorded)
            with self.assertRaises(FileExistsError):
                build("dummy", self.root, out)
        (out / "scene.xml").write_text("changed")
        with self.assertRaises(ValueError):
            verify(out)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
    def test_cross_assembly_clearance(self):
        import mujoco

        from ego_sim.worlds.clearance import audit

        w = World()
        for i in range(2):
            body = w.body(f"a{i}", pos=(i * 0.98, 0, 0))
            body.box(f"b{i}", (0, 0, 0), (1, 1, 1), "#abcdef")
        issues = audit(mujoco.MjModel.from_xml_string(w.xml()))
        self.assertEqual(len(issues), 1)
        self.assertAlmostEqual(issues[0]["penetration_m"], 0.02)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
    def test_passive_hinge_contact(self):
        from examples.agent037.fridge import build as fridge
        from examples.agent037.task import HandleTask, command

        w = World()
        fridge(w, 0, 0, 0.24)
        scene = self.root / "scene.xml"
        scene.write_text(w.xml())
        env = HandleTask(scene)
        for _ in range(50):
            state, *_ = env.step([-0.313, -0.296])
        self.assertLess(abs(state[4]), 0.001)
        env.reset(seed=2)
        for i in range(120):
            obs, _, done, _, info = env.step(command(i))
            self.assertEqual(float(env.hinge.qfrc_applied[0]), 0)
            if done:
                break
        self.assertTrue(done)
        self.assertGreater(info["contact_steps"], 0)
        self.assertGreaterEqual(obs[4], 1.35)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo required")
    def test_articulated_arm_only_uses_motor_torques(self):
        import numpy as np

        from examples.agent037.fridge import build as fridge
        from examples.agent037.scara import ArmTask, solution

        w = World()
        fridge(w, 0.6, 0.8, -1.57)
        scene = self.root / "arm.xml"
        scene.write_text(w.xml())
        task = ArmTask(scene)
        self.assertEqual(task.model.nu, 3)
        for step in range(175):
            state, _, _, _, info = task.step(solution(step))
            self.assertEqual(float(task.hinge.qfrc_applied[0]), 0)
        self.assertTrue(np.isfinite(state).all())
        self.assertGreater(state[6], 1.35)
        self.assertGreater(info["contacts"], 0)
        self.assertFalse(info["other"])
