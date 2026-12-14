"""Contracts for pre-capture diagnostics. No model, GPU or real video is required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ego_sim.io import read_npz, sha256, write_json
from ego_sim.motion.visual_guidance import static_interval_fit
from ego_sim.scene_workflow import verify_sources
from ego_sim.validation import dynamics, pose_error


class BeforeCaptureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_free_motion_limits_are_independent(self):
        actual = np.zeros((4, 3))
        actual[1, 1] = 0.005
        reference = actual.copy()
        reference[2, 2] = 0.05
        reference[3, 0] = 0.05
        angle = np.array([0.0, 5.0, 0.0, 10.0])
        clock = np.arange(4)

        def gates(support=True):
            row = dynamics.score(actual, reference, angle, clock < 2, clock == 2, support)
            return row["rest"], row["lift"], row["place"]

        self.assertEqual(gates(), (True, True, True))
        self.assertEqual(gates(False), (True, True, False))
        actual[1, 1] += 0.0001
        reference[2, 2] += 0.0001
        angle[-1] += 0.1
        self.assertEqual(gates(), (False, False, False))

    def test_failed_pinch_prevents_any_reference_execution(self):
        request = self.root / "request.json"
        write_json(request, dict(baseline_scene=str(self.root / "scene"), dynamics_audit={}, videos=[dict(id="v")]))
        write_json(self.root / "controls.json", dict(passed=False))
        with patch.object(dynamics, "evaluate") as simulate:
            with self.assertRaisesRegex(ValueError, "Controls did not pass"):
                dynamics.audit(request, self.root / "new", self.root)
            simulate.assert_not_called()

    def test_pose_split_and_rejection_of_truth(self):
        source = self.root / "obs.npz"
        arrays = {k: np.ones(1) for k in pose_error.FIELDS}
        np.savez(source, **arrays, object=np.eye(4), joints=np.zeros(3))
        pose_error.split(source, self.root)
        self.assertEqual(
            set(read_npz(self.root / "inputs.npz")), {"frame_index", "camera", "intrinsics", "amodal_masks"}
        )
        with self.assertRaisesRegex(ValueError, "Only camera"):
            list(pose_error.rows(read_npz(source)))

    def test_camera_relative_ray_errors(self):
        camera = np.eye(4)[None]
        camera[0, :3, 3] = [1.0, 2.0, 3.0]
        truth = camera.copy()
        truth[0, 0, 3] += 2
        pose = truth.copy()
        pose[0, :3, 3] += [-0.01, 0.003, 0.004]
        along, cross = pose_error.translation_errors(pose, truth, camera, np.zeros(3))
        np.testing.assert_allclose(along, [-0.01])
        np.testing.assert_allclose(cross, [0.005])
        with self.assertRaisesRegex(ValueError, "Undefined"):
            pose_error.translation_errors(pose, camera, camera, np.zeros(3))

    def test_relocation_is_missing_only_and_hash_bound(self):
        archive = self.root / "archive"
        archive.mkdir()
        (self.root / "source-snapshot").mkdir()
        (self.root / "request.json").write_text("{}")
        live = self.root / "runs" / "input"
        backup = archive / "input"
        backup.write_text("original")
        state = dict(
            request_sha256=sha256(self.root / "request.json"), code_sha256={}, source_sha256={str(live): sha256(backup)}
        )
        with patch("ego_sim.scene_workflow.ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                verify_sources(self.root, state)
            verify_sources(self.root, state, archive)
            backup.write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                verify_sources(self.root, state, archive)
            backup.write_text("original")
            live.parent.mkdir()
            live.write_text("new live content")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                verify_sources(self.root, state, archive)

    def test_static_support_uses_only_interval_and_rejects_weak_views(self):
        valid = np.ones((81, 81), bool)
        target = np.zeros_like(valid)
        target[30:51, 40:61] = True
        views = [
            dict(
                frame=i,
                time=i,
                camera=np.eye(4),
                valid=valid,
                K=np.array([[100.0, 0, 40], [0, 100, 40], [0, 0, 1]]),
                target=target if i in (1, 2) else valid,
            )
            for i in range(4)
        ]
        vertices = np.array([[x, y, 0.0] for x in [-0.1, 0.1] for y in [-0.1, 0.1]])
        evidence = dict(views=views, vertices=vertices, minimum=0.72)

        def fit(span):
            geometry = SimpleNamespace(
                horizontal=np.eye(3)[:, :2], up=np.array([0.0, 0.0, 1.0]), rest=lambda xyz, q, *args: (xyz, q)
            )
            return static_interval_fit(
                evidence, span, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), geometry, None, None, 0.001
            )

        p, _, result = fit([1, 2])
        self.assertTrue(result["supported"])
        self.assertEqual(result["frames"], [1, 2])
        np.testing.assert_allclose(p, [0.1, 0, 1])
        self.assertEqual(fit([1, 1])[2]["reason"], "insufficient_static_views")
        target[:] = True
        p, _, result = fit([1, 2])
        self.assertEqual(result["reason"], "silhouette_gate")
        np.testing.assert_allclose(p, [0, 0, 1])
