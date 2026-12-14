"""Evidence partitioning and geometric restrictions on visual task priors."""

import unittest
from unittest.mock import patch

import numpy as np

from ego_sim.motion.task import PoseCurve
from ego_sim.motion.visual_guidance import carry_prior, refine_translation, training_indices, visible_iou


class VisualGuidanceTests(unittest.TestCase):
    def test_subset_uses_original_holdouts_and_exact_times(self):
        hand = dict(source_frame=np.arange(10) * 10, source_t=np.arange(10.0))
        frames = np.array([0, 20, 25, 30, 70, 80])
        cfg = dict(validation_stride=5, evaluation_source_frames={"a": [30]})
        self.assertEqual(training_indices(cfg, "a", hand, frames, frames / 10), [0, 2, 5])
        with self.assertRaisesRegex(ValueError, "original frame"):
            training_indices(cfg, "a", hand, frames, frames / 10 + 0.01)
        with self.assertRaisesRegex(ValueError, "original frame"):
            training_indices(cfg, "a", hand, frames[::-1], frames[::-1] / 10)

    def test_transverse_fit_preserves_depth_and_rejects_weak_alignment(self):
        target = np.zeros((81, 81), bool)
        target[30:51, 40:61] = True
        view = dict(
            frame=1,
            camera=np.eye(4),
            K=np.array([[100.0, 0, 40], [0, 100, 40], [0, 0, 1]]),
            valid=np.ones_like(target),
            target=target,
        )
        points = np.array([[x, y, 0.0] for x in [-0.1, 0.1] for y in [-0.1, 0.1]])
        p = np.array([0.0, 0.0, 1.0])
        result, row = refine_translation([view], points, p, np.eye(3)[:, :2], 0.72)
        self.assertTrue(row["supported"])
        np.testing.assert_allclose(result, [0.1, 0, 1])
        self.assertEqual(visible_iou(view, points + result), 1)
        view["target"][:] = True
        result, row = refine_translation([view], points, p, np.eye(3)[:, :2], 0.72)
        self.assertFalse(row["supported"])
        np.testing.assert_array_equal(result, p)

    def test_carry_never_extends_outside_motion_or_across_evidence_gap(self):
        t = np.arange(15.0) / 4
        poses = PoseCurve(t, np.zeros((len(t), 3)), np.tile([1.0, 0, 0, 0], (len(t), 1)), np.ones(len(t), bool), 0.5)
        views = [dict(time=t[i], frame=i, camera=np.eye(4)) for i in [0, 1, 2, 3, 10, 11, 12, 13, 14]]
        evidence = dict(views=views, vertices=np.eye(3), minimum=0.72)
        weight = np.ones(len(t))
        weight[[0, -1]] = 0
        with patch("ego_sim.motion.visual_guidance.refine_translation", return_value=(np.array([0.02, 0, 0]), {})):
            delta, _ = carry_prior(evidence, poses, t, weight, 0.5)
        np.testing.assert_array_equal(np.flatnonzero(delta[:, 0]), [2, 11, 12])
        np.testing.assert_array_equal(delta[:, 1:], 0)

    def test_planning_cannot_silently_skip_requested_guidance(self):
        from test_planner_anchors import fixture

        from ego_sim.motion.planning import plan
        from ego_sim.motion.task import TaskCurve

        ref, event, cfg, geo = fixture()
        cfg["planning"]["visual_guidance"] = {}
        with self.assertRaisesRegex(ValueError, "must agree"):
            plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
