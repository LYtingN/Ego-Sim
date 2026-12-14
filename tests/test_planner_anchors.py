"""Opt-in support anchors: preserved defaults, evidence gaps and camera rays."""

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.motion.planning import (
    NativeClearance,
    SupportPatch,
    anchor_provenance,
    anchor_samples,
    bearing_anchor,
    plan,
    project_anchor_samples,
    ray_chord_grasp,
)
from ego_sim.motion.task import PoseCurve, TaskCurve, event_schedule


def fixture():
    t = np.arange(0.0, 6.01, 0.25)
    n = len(t)
    q = np.tile([1.0, 0, 0, 0], (n, 1))
    p = np.column_stack([np.where(t <= 1, 0, np.where(t >= 5.25, 1, 0.4)), np.zeros(n), np.full(n, 0.2)])
    event = dict(
        acting_hand="right",
        source_interval_s=[0.0, 6.0],
        events={
            k: dict(time_interval_s=v)
            for k, v in dict(
                first_contact=[1.0, 1.5], lift_off=[2.0, 2.5], set_down=[4.0, 4.5], release=[5.0, 5.25]
            ).items()
        },
    )
    schedule = event_schedule(event, t)
    ref = dict(
        source_time_s=t,
        object_pos=p,
        object_quat_wxyz=q,
        object_valid=np.ones(n, bool),
        human_joints=np.tile((p + [0.1, 0, 0.1])[:, None, None, :], (1, 2, 21, 1)),
        palm_quat_wxyz=np.tile(q[:, None, :], (1, 2, 1)),
        wrist_valid=np.ones((n, 2), bool),
        palm_valid=np.ones((n, 2), bool),
        acting_side=1,
        contact_certain=schedule["contact_certain"],
        camera_pos=np.tile([0.0, 0, 1.0], (n, 1)),
        camera_valid=np.ones(n, bool),
        source_t=t,
        source_object_state=np.where((t <= 1) | (t >= 5.25), "stationary_multiview_fit", "interpolated"),
    )
    settings = dict(
        max_gap_s=0.5,
        grasp_center_joints=[4, 8],
        hand_smooth_window=1,
        planning=dict(
            pick_support_geom="table",
            place_support_geom="table",
            rest_object_axis=[0, 0, 1],
            clearance_m=0.001,
            airborne_clearance_m=0.03,
            max_object_lift_m=0.25,
            max_task_lift_m=0.65,
            smoothing_window_s=0.12,
        ),
    )
    geometry = NativeClearance.__new__(NativeClearance)
    geometry.up = np.array([0.0, 0, 1.0])
    geometry.horizontal = np.eye(3)[:, :2]
    geometry.object_vertices = np.array([[x, y, z] for x in [-0.05, 0.05] for y in [-0.05, 0.05] for z in [-0.1, 0.1]])
    geometry.supports = {"table": SupportPatch(np.array([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]]))}
    geometry.penetration = lambda *args: 0.0
    geometry.required_lift = lambda p, q, kind, c, m, minimum_lift=None: (
        np.zeros(len(p)) if minimum_lift is None else minimum_lift,
        [],
    )
    return ref, event, settings, geometry


class PlannerAnchorTests(unittest.TestCase):
    def test_bearing_fit_ignores_depth_and_unsupported_views(self):
        ref, event, cfg, geo = fixture()
        target = np.array([0.2, 0.3, 0.101])
        cameras = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.2]])
        positions = cameras + np.array([0.4, 1.2, 0.8])[:, None] * (target - cameras)
        positions[2] = np.nan
        rest = np.array([0.0, 0.0, target[2]])
        np.testing.assert_allclose(
            bearing_anchor(geo, positions, cameras, [None, None, "camera_invalid"], rest), target
        )
        with self.assertRaisesRegex(ValueError, "multiple"):
            bearing_anchor(geo, positions, cameras, [None, "ray_parallel_to_support", "camera_invalid"], rest)

    def test_bearing_fit_preserves_static_support(self):
        ref, event, cfg, geo = fixture()
        cfg["planning"].update(anchor_source="untouched", support_projection="bearing_fit")
        ref["camera_valid"][0] = False
        result, report = plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
        self.assertEqual(len(report["anchors"][0]["excluded_ray_samples"]), 1)
        for anchor in report["anchors"]:
            self.assertAlmostEqual(anchor["support_gap_m"], 0.001)
        np.testing.assert_allclose(result["object_position"][result["object_static_prior"], 2], 0.101)

    def test_depth_bias_only_changes_grasp_prior(self):
        ref, event, cfg, geo = fixture()
        geo.single_convex_mesh = True
        cfg["planning"].update(anchor_source="untouched", grasp_center_source="ray_chord")
        ref["object_pos"][:] = [0.0, 0.0, 0.101]
        ref["human_joints"][:] = [0.0, 0.0, 0.421]
        joints = ref["human_joints"].copy()
        result, report = plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
        self.assertAlmostEqual(report["grasp_center"]["raw_offset_m"][2], 0.32)
        np.testing.assert_allclose(result["task_position_in_object_m"], 0, atol=1e-10)
        np.testing.assert_array_equal(joints, ref["human_joints"])
        use = ref["contact_certain"]
        np.testing.assert_allclose(result["task_position"][use], result["object_position"][use], atol=1e-10)

    def test_ray_chord_in_local_coordinates_rejects_misses_behind_and_invalid(self):
        ref, event, cfg, geo = fixture()
        geo.single_convex_mesh = True
        rot = Rotation.from_euler("y", 0.6)
        ref["object_quat_wxyz"][:] = rot.as_quat(scalar_first=True)
        p = ref["object_pos"]
        ref["camera_pos"][:] = p + rot.apply([0.025, 0, 1])
        ref["human_joints"][:] = (p + rot.apply([0.025, 0, 0.4]))[:, None, None, :]
        ids = np.flatnonzero(ref["contact_certain"])
        for index, local in zip(ids, [[0.3, 0, 0.4], [0.025, 0, 1.5], [0.025, 0, 1.0]], strict=False):
            ref["human_joints"][index] = p[index] + rot.apply(local)
        ref["camera_valid"][ids[3]] = False
        offset, report = ray_chord_grasp(TaskCurve(ref, event, cfg), ref, cfg, geo)
        np.testing.assert_allclose(offset, [0.025, 0, 0], atol=1e-10)
        self.assertEqual(report["miss_times_s"], ref["source_time_s"][ids[:3]].tolist())
        self.assertEqual(report["intersecting_samples"], len(ids) - 4)
        np.testing.assert_allclose(report["signed_depth_shifts_m"], 0.4)

    def test_grasp_requires_supported_rays_and_single_mesh(self):
        ref, event, cfg, geo = fixture()
        curve = TaskCurve(ref, event, cfg)
        geo.single_convex_mesh = False
        with self.assertRaisesRegex(ValueError, "single convex"):
            ray_chord_grasp(curve, ref, cfg, geo)
        geo.single_convex_mesh = True
        ref["human_joints"][:] = [0.0, 0.0, 2.0]
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            ray_chord_grasp(curve, ref, cfg, geo)
        ref["camera_valid"][:] = False
        with self.assertRaisesRegex(ValueError, "No valid camera"):
            ray_chord_grasp(curve, ref, cfg, geo)

    def test_default_arrays_and_report_match_pre_change_fixture_exactly(self):
        root = Path(__file__).parent / "fixtures"
        for explicit in [False, True]:
            ref, event, cfg, geo = fixture()
            if explicit:
                cfg["planning"].update(anchor_source="contact", support_projection="vertical")
            actual, report = plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
            with np.load(root / "planner-default.npz", allow_pickle=False) as expected:
                self.assertEqual(set(actual), set(expected.files))
                for key in expected.files:
                    self.assertEqual(actual[key].dtype, expected[key].dtype)
                    self.assertEqual(actual[key].tobytes(), expected[key].tobytes(), key)
            self.assertEqual(report, json.loads((root / "planner-default.json").read_text()))

    def test_untouched_ignores_contact_drift_and_reports_support(self):
        ref, event, cfg, geo = fixture()
        cfg["planning"]["anchor_source"] = "untouched"
        result, report = plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
        self.assertEqual(report["anchors"][0]["source_position"][0], 0.0)
        self.assertEqual(report["anchors"][1]["source_position"][0], 1.0)
        for a in report["anchors"]:
            self.assertIsNone(a["anchor_fallback"])
            self.assertAlmostEqual(a["support_gap_m"], 0.001)
            self.assertEqual(a["sample_count"], a["sample_provenance"]["support_constrained_samples"])
            self.assertEqual(a["max_sample_deviation_m"], 0.0)
        np.testing.assert_array_equal(result["object_position"][ref["source_time_s"] <= 2, 0], 0.0)

    def test_empty_untouched_interval_falls_back_without_filling_gaps(self):
        ref, event, cfg, geo = fixture()
        ref["object_valid"][ref["source_time_s"] <= 1] = False
        curve = SimpleNamespace(
            object=PoseCurve(ref["source_time_s"], ref["object_pos"], ref["object_quat_wxyz"], ref["object_valid"], 0.5)
        )
        values = anchor_samples(curve, ref, event, "pick", [1.5, 2.0], "untouched")
        self.assertEqual(values[-1], "no_valid_untouched_samples")
        np.testing.assert_array_equal(values[0], [1.5, 1.75, 2.0])
        self.assertTrue(np.all(values[1][:, 0] == 0.4))

    def test_missing_release_falls_back_only_for_place(self):
        ref, event, cfg, geo = fixture()
        event["events"]["release"]["time_interval_s"] = None
        curve = SimpleNamespace(
            object=PoseCurve(ref["source_time_s"], ref["object_pos"], ref["object_quat_wxyz"], ref["object_valid"], 0.5)
        )
        self.assertEqual(anchor_samples(curve, ref, event, "place", [4.5, 6.0], "untouched")[-1], "release_unobserved")
        self.assertIsNone(anchor_samples(curve, ref, event, "pick", [1.5, 2.0], "untouched")[-1])

    def test_ray_preserves_direction_and_support_for_rotated_gravity(self):
        for rotation in [Rotation.identity(), Rotation.from_euler("xyz", [0.3, 0.7, -0.5])]:
            ref, event, cfg, geo = fixture()
            geo.up = rotation.apply(geo.up)
            geo.object_vertices = rotation.apply(geo.object_vertices)
            p = rotation.apply([[0.2, 0.1, 0.3], [0.7, 0.2, 0.5]])
            c = rotation.apply([[0.0, 0, 1.0], [0.1, 0, 1.2]])
            axis = rotation.apply([0.0, 0, 1.0])
            q = np.tile([1.0, 0, 0, 0], (2, 1))
            projected, reasons = project_anchor_samples(geo, p, q, c, [True, True], "table", axis, 0.001)
            self.assertEqual(reasons, [None, None])
            np.testing.assert_allclose(np.cross(projected - c, p - c), 0, atol=1e-15)
            np.testing.assert_allclose(projected @ geo.up, 0.101, atol=1e-15)

    def test_invalid_parallel_and_behind_camera_fall_back_vertically(self):
        ref, event, cfg, geo = fixture()
        p = np.tile([0.2, 0.1, 0.3], (3, 1))
        c = np.array([[np.nan, 0, 1], [0, 0, 0.3], [0, 0, 0.2]])
        projected, reasons = project_anchor_samples(
            geo, p, np.tile([1.0, 0, 0, 0], (3, 1)), c, [False, True, True], "table", [0, 0, 1], 0.001
        )
        self.assertEqual(reasons, ["camera_invalid", "ray_parallel_to_support", "intersection_behind_camera"])
        np.testing.assert_array_equal(projected[:, :2], p[:, :2])
        np.testing.assert_allclose(projected[:, 2], 0.101)

    def test_invalid_camera_gap_is_not_interpolated_and_edge_limits_remain(self):
        ref, event, cfg, geo = fixture()
        cfg["planning"].update(anchor_source="untouched", support_projection="camera_ray")
        ref["camera_valid"][ref["source_time_s"] <= 1] = False
        result, report = plan(TaskCurve(ref, event, cfg), ref["source_time_s"], ref, event, cfg, geo)
        self.assertEqual(len(report["anchors"][0]["projection_fallbacks"]), 5)
        self.assertTrue(all(x["reason"] == "camera_invalid" for x in report["anchors"][0]["projection_fallbacks"]))
        geo.supports["table"] = SupportPatch(np.array([[-0.2, -0.2, 0], [0.2, -0.2, 0], [0.2, 0.2, 0], [-0.2, 0.2, 0]]))
        p, q = geo.rest([1, 0, 0.101], [1, 0, 0, 0], "table", [0, 0, 1], 0.001)
        self.assertLess(p[0], 0.2)
        self.assertAlmostEqual(p[2], 0.101)

    def test_provenance_does_not_call_mixed_brackets_support_constrained(self):
        ref, event, cfg, geo = fixture()
        counts = anchor_provenance(ref, [0.5, 1.125, 2.0])
        self.assertEqual(counts, dict(support_constrained_samples=1, interpolated_samples=2, other_samples=0))

    def test_request_rejects_unknown_modes_and_does_not_insert_defaults(self):
        from ego_sim.scene_workflow import normalize_request

        root = Path(__file__).resolve().parents[1] / "examples/contact-pipeline"
        request = root / "task.json"
        base = json.loads(request.read_text())
        base["baseline_scene"] = "/tmp/scene"
        result = normalize_request(request, copy.deepcopy(base))
        self.assertNotIn("planning", result["task_trajectory"])
        for key in ["anchor_source", "support_projection", "grasp_center_source"]:
            cfg = copy.deepcopy(base)
            cfg["task_trajectory"]["planning"] = {key: "typo"}
            with self.assertRaisesRegex(ValueError, key):
                normalize_request(request, cfg)


if __name__ == "__main__":
    unittest.main()
