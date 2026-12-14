import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ego_sim import ROOT
from ego_sim.geometry.generation import load_model


class Sam3dRuntimeTests(unittest.TestCase):
    def test_missing_or_conflicting_environment_fails_before_upstream_import(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "run_sam3d.sh"):
            load_model({})
        with (
            patch.dict(os.environ, dict(CONDA_PREFIX="/one", CUDA_HOME="/two"), clear=True),
            self.assertRaisesRegex(RuntimeError, "overwrite CUDA_HOME"),
        ):
            load_model({})

    def test_launcher_sets_child_toolkit_without_changing_parent_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "cuda kit"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "include").mkdir()
            (prefix / "bin/nvcc").touch()
            (prefix / "bin/nvcc").chmod(0o755)
            (prefix / "include/cuda.h").touch()
            env = dict(os.environ, CONDA_PREFIX="/original/conda", CUDA_HOME="/different/cuda")
            code = "import os,sys; print(os.environ['CONDA_PREFIX']);print(os.environ['CUDA_HOME']);sys.exit(7)"
            result = subprocess.run(
                ["bash", str(ROOT / "scripts/run_sam3d.sh"), sys.executable, str(prefix), "-c", code],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 7)
            self.assertEqual(result.stdout.splitlines(), [str(prefix)] * 2)
            self.assertEqual(env["CONDA_PREFIX"], "/original/conda")
            self.assertIn("CUDA_HOME=CONDA_PREFIX", result.stderr)

    def test_launcher_rejects_missing_toolkit_before_starting_python(self):
        result = subprocess.run(
            [
                "bash",
                str(ROOT / "scripts/run_sam3d.sh"),
                sys.executable,
                "/missing/toolkit",
                "-c",
                "raise AssertionError()",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("installed CUDA toolkit", result.stderr)
        self.assertNotIn("AssertionError", result.stderr)
