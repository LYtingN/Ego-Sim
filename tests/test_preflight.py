"""Verify that preflight reports only relevant stage dependencies."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ego_sim import ROOT
from ego_sim.workflow.preflight import check
from ego_sim.workflow.runtime import probe


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ROOT / "configs/model-stack.json"

    def test_cpu_probe_uses_active_python_without_neural_weights(self):
        with patch("ego_sim.workflow.preflight.probe") as probe_mock:
            probe_mock.return_value = dict(runtimes=[dict(roles=["sim_python"], errors=["missing mjlab"])])
            row = check("synthetic", self.cfg.with_name("absent.json"))["stages"][0]
        self.assertEqual(row["python"], sys.executable)
        self.assertEqual(row["models"], [])
        self.assertFalse(row["ready"])
        self.assertTrue(row["actions"])

    def test_missing_roles_and_gated_models_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            path.write_text("{}")
            report = check("own", self.cfg, path, "sam3")
            self.assertFalse(report["ready"])
            rows = {x["stage"]: x for x in report["stages"]}
            self.assertIn("SAM 3", rows["segmentation"]["models"])
            self.assertIn("sam3", rows["segmentation"]["access"][0])
            self.assertIn("Missing runtime key motion_python", rows["motion"]["errors"])
            self.assertTrue(rows["surface contact"]["access"])

    def test_public_does_not_require_photo_or_motion_inference(self):
        with (
            patch("ego_sim.workflow.preflight.public_inputs", return_value=(["absent.tar"], "terms")),
            patch("ego_sim.workflow.preflight.probe", return_value={"runtimes": []}),
        ):
            rows = check("public", self.cfg)["stages"]
        self.assertIn("absent.tar", rows[0]["errors"])
        self.assertIn("contact,captures", rows[0]["actions"][0])
        self.assertFalse(any(r["role"] in ("photo_python", "motion_python") for r in rows))

    def test_torch_import_precedes_native_extensions(self):
        with patch("ego_sim.workflow.runtime.subprocess.run") as run:
            run.return_value.returncode = 1
            run.return_value.stderr = "unavailable"
            probe({"sim_python": sys.executable}, modules_by_role={"sim_python": ["coacd", "torch"]})
        self.assertEqual(json.loads(run.call_args.args[0][-1]), ["torch", "coacd"])
