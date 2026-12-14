"""CPU checks for task-space reference geometry; no private scenes or robot runtimes."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz, sha256, write_json
from ego_sim.motion.retarget import (
    DEX3_GRIP_OFFSET,
    PALM_TO_WRIST,
    SCHEMA,
    audit,
    export,
    robot_targets,
    status,
    wrist_from_grasp,
)


def example(side=1):
    t = np.linspace(10.0, 12.0, 101)
    n = len(t)
    palm = Rotation.from_euler("xyz", np.column_stack((0.3 * np.sin(t), 0.2 * np.cos(t), t - 10))).as_quat(
        scalar_first=True
    )
    reference = dict(
        source_time_s=t,
        head_pos=np.column_stack((t - 10, np.zeros(n), np.full(n, 1.7))),
        head_valid=np.ones(n, bool),
        head_yaw=np.zeros(n),
        heading_valid=np.ones(n, bool),
        human_wrist_pos=np.repeat(np.array([[[0.3, 0.2, 0.9], [0.3, -0.2, 0.9]]]), n, axis=0),
        wrist_valid=np.ones((n, 2), bool),
        palm_quat_wxyz=np.repeat(palm[:, None], 2, axis=1),
        palm_valid=np.ones((n, 2), bool),
        acting_side=np.array(side),
    )
    pos = np.column_stack((0.1 * (t - 10), np.full(n, -0.2), 1.4 + 0.2 * np.sin(np.pi * (t - 10) / 2)))
    task = dict(
        source_time_s=t.copy(),
        task_position=pos,
        task_quat_wxyz=palm,
        task_valid=np.ones(n, bool),
        object_position=pos + [0.02, 0.01, -0.03],
        object_quat_wxyz=palm.copy(),
        object_valid=np.ones(n, bool),
        source_hand_supported=np.ones(n, bool),
        source_object_supported=np.ones(n, bool),
        contact_weight=np.zeros(n),
        contact_certain=np.zeros(n, bool),
        playback_time_s=3 * (t - 10),
    )
    return reference, task


class RetargetTests(unittest.TestCase):
    def test_hand_reference_does_not_require_head_measurements(self):
        reference, task = example()
        original = robot_targets(reference, task)
        for key in ("head_pos", "head_valid", "head_yaw", "heading_valid"):
            del reference[key]
        result = robot_targets(reference, task, include_head=False)
        np.testing.assert_array_equal(result["poses"][:, 1:], original["poses"][:, 1:])
        np.testing.assert_array_equal(result["object_pose"], original["object_pose"])
        self.assertFalse(result["visible"][:, 0].any())
        self.assertFalse(result["source_supported"][:, 0].any())
        self.assertTrue(np.isnan(result["poses"][:, 0]).all())
        self.assertTrue(np.isnan(result["source_head_pos"]).all())
        report = audit(result)
        self.assertLess(report["grasp_centre_max_error_m"], 1e-14)
        self.assertFalse(report["head_requested"])
        self.assertFalse(report["hand_contact_verified"])
        self.assertEqual(report["validation_scope"], "grasp_center_alignment")

    def test_rotating_grasp_centres_and_objects_are_preserved_for_both_hands(self):
        for side in (0, 1):
            reference, task = example(side)
            before = {k: v.copy() for k, v in task.items()}
            result = robot_targets(reference, task)
            wrist = result["poses"][:, side + 1]
            expected_rotation = Rotation.from_quat(task["task_quat_wxyz"], scalar_first=True) * Rotation.from_quat(
                PALM_TO_WRIST, scalar_first=True
            )
            np.testing.assert_allclose(
                Rotation.from_quat(wrist[:, 3:], scalar_first=True).as_matrix(),
                expected_rotation.as_matrix(),
                atol=1e-14,
            )
            centre = wrist[:, :3] + expected_rotation.apply(DEX3_GRIP_OFFSET[side])
            np.testing.assert_allclose(centre, task["task_position"], atol=1e-14)
            np.testing.assert_array_equal(result["object_pose"][:, :3], task["object_position"])
            np.testing.assert_array_equal(result["object_pose"][:, 3:], task["object_quat_wxyz"])
            np.testing.assert_array_equal(result["source_time_s"], task["source_time_s"])
            np.testing.assert_array_equal(result["playback_time_s"], task["playback_time_s"])
            self.assertGreater(result["task_position"][:, 2].max(), result["poses"][:, 0, 2].max())
            self.assertLess(audit(result)["grasp_centre_max_error_m"], 1e-14)
            for key in task:
                np.testing.assert_array_equal(task[key], before[key])

    def test_head_height_changes_do_not_move_hands(self):
        reference, task = example()
        a = robot_targets(reference, task)
        reference["head_pos"][:, 2] *= 1.3
        b = robot_targets(reference, task, head_standing_height_m=1.1, head_height_offset_m=0.03)
        np.testing.assert_array_equal(a["poses"][:, 1:], b["poses"][:, 1:])
        np.testing.assert_array_equal(b["poses"][:, 1, :3], reference["human_wrist_pos"][:, 0])
        self.assertNotEqual(a["poses"][0, 0, 2], b["poses"][0, 0, 2])

    def test_nonzero_floor_keeps_world_frame_and_head_height_above_floor(self):
        reference, task = example()
        original = robot_targets(reference, task)
        dz = -0.755
        reference["head_pos"][:, 2] += dz
        reference["human_wrist_pos"][:, :, 2] += dz
        task["task_position"][:, 2] += dz
        task["object_position"][:, 2] += dz
        translated = robot_targets(reference, task, floor_height_m=dz)
        expected = original["poses"].copy()
        expected[:, :, 2] += dz
        np.testing.assert_allclose(translated["poses"], expected, atol=1e-14)
        self.assertAlmostEqual(translated["poses"][0, 0, 2] - dz, 1.234)

    def test_missing_task_stays_missing_and_inferred_contact_is_not_observed(self):
        reference, task = example()
        task["task_valid"][20:30] = False
        task["task_position"][20:30] = np.nan
        task["task_quat_wxyz"][20:30] = np.nan
        reference["wrist_valid"][40:50, 1] = False
        reference["palm_valid"][40:50, 1] = False
        task["source_hand_supported"][40:50] = False
        result = robot_targets(reference, task)
        self.assertFalse(result["visible"][20:30, 2].any())
        self.assertTrue(np.isnan(result["poses"][20:30, 2]).all())
        self.assertTrue(result["visible"][40:50, 2].all())
        self.assertFalse(result["source_supported"][40:50, 2].any())

    def test_different_sample_rates_use_source_time_and_preserve_gaps(self):
        reference, task = example()
        for key in list(reference):
            if reference[key].ndim and len(reference[key]) == 101:
                reference[key] = reference[key][::2]
        reference["wrist_valid"][10:20, 0] = False
        result = robot_targets(reference, task)
        self.assertEqual(result["poses"].shape, (101, 3, 7))
        self.assertFalse(result["visible"][20:40, 1].any())
        np.testing.assert_allclose(result["poses"][:, 0, 0], task["source_time_s"] - 10, atol=1e-14)
        np.testing.assert_allclose(result["task_position"], task["task_position"], atol=0)

    def test_heading_crosses_pi_without_a_spurious_spin(self):
        reference, task = example()
        reference["head_yaw"] = (np.linspace(3.0, 3.3, 101) + np.pi) % (2 * np.pi) - np.pi
        result = robot_targets(reference, task)
        q = result["poses"][:, 0, 3:]
        self.assertGreater(np.abs(np.sum(q[1:] * q[:-1], axis=1)).min(), 0.999)

    def test_invalid_or_already_retargeted_inputs_are_rejected(self):
        for key, value in [("task_position", np.nan), ("task_quat_wxyz", 0.0)]:
            reference, task = example()
            task[key][10] = value
            with self.assertRaises(ValueError):
                robot_targets(reference, task)
        reference, task = example()
        with self.assertRaises(ValueError):
            robot_targets(reference, task, max_reference_gap_s=0)
        reference["acting_side"] = np.array(0.5)
        with self.assertRaises(ValueError):
            robot_targets(reference, task)
        reference, task = example()
        task["target_convention"] = np.array(SCHEMA)
        with self.assertRaisesRegex(ValueError, "already retargeted"):
            robot_targets(reference, task)

    def test_identity_grasp_offset_has_correct_left_right_sign(self):
        for side in (0, 1):
            p = np.array([[1.0, 2.0, 3.0]])
            wrist = wrist_from_grasp(p, np.array([[1.0, 0.0, 0.0, 0.0]]), side)
            np.testing.assert_allclose(wrist, p - DEX3_GRIP_OFFSET[side], atol=1e-15)

    def test_export_is_separate_hash_bound_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            reference, task = example()
            for name, values in [("reference", reference), ("task", task)]:
                np.savez(source / f"{name}.npz", **values)
            before = {p.name: sha256(p) for p in source.iterdir()}
            request = root / "request.json"
            write_json(request, dict(reference_npz="source/reference.npz", task_npz="source/task.npz"))
            out = root / "robot"
            export(request, out)
            self.assertTrue(status(out)["complete"])
            self.assertEqual(str(read_npz(out / "g1-reference.npz")["target_convention"]), SCHEMA)
            self.assertEqual(before, {p.name: sha256(p) for p in source.iterdir()})
            with self.assertRaisesRegex(ValueError, "fresh output"):
                export(request, out)
            with self.assertRaisesRegex(ValueError, "fresh output"):
                export(request, source / "robot")
            (out / "validation.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                status(out)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is optional")
class RobotGeometryTests(unittest.TestCase):
    def test_named_target_is_excluded_from_scene_obstacles(self):
        import mujoco

        from ego_sim.validation.robot import ReferenceGeometry

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom name="right/palm/collision" type="sphere" size=".1" group="3"/>
          <geom name="object/collision_0" type="sphere" size=".1" pos="1 0 0" group="3"/>
          <geom name="actor_0/collision_0" type="sphere" size=".1" pos=".21 0 0" group="3"/>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        probe = ReferenceGeometry(model, "right", target_prefix="actor_0")
        probe.sample(data, 0, 0.0, True, True, True)
        report = probe.report()
        self.assertAlmostEqual(report["contact_gap_p90_m"], 0.01)
        self.assertEqual(report["deepest_object_pair"]["geoms"][1], "actor_0/collision_0")
        self.assertEqual(report["deepest_scene_pair"]["geoms"][1], "object/collision_0")

    def test_inconsistent_native_distances_remain_unmeasured(self):
        from unittest.mock import patch

        import mujoco

        from ego_sim.validation.robot import ReferenceGeometry

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <geom name="right/palm/collision" type="sphere" size=".1" group="3"/>
          <geom name="object/collision_0" type="sphere" size=".1" pos="1 0 0" group="3"/>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        def inconsistent(model, data, first, second, limit, segment):
            segment[:] = [0, 0, 0, 1, 0, 0]
            return 0.0

        probe = ReferenceGeometry(model, "right")
        probe.sample(data, 0, 0.0, True, True, True)
        with patch("mujoco.mj_geomDistance", inconsistent):
            probe.sample(data, 1, 1.0, True, True, True)
        report = probe.report()
        self.assertEqual(report["distance_error_frames"], 1)
        self.assertIsNone(report["contact_gap_p90_m"])
        self.assertIsNone(report["max_penetration_m"]["object"])
        self.assertEqual(report["measured_contact_frames"], 1)

    def test_donor_primitive_colliders_are_retained_but_hidden(self):
        from ego_sim.viewer.retarget_video import hand_spec

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hand.xml"
            path.write_text("""<mujoco><compiler angle="radian"/><asset/><worldbody>
              <body name="right_wrist_yaw_link"><joint name="wrist"/>
                <geom type="box" size=".02 .02 .02" contype="0" conaffinity="0"/>
                <geom type="box" size=".01 .01 .01"/>
                <body name="right_hand_thumb_1_link"><joint name="finger" range="-1 1"/>
                  <geom type="sphere" size=".01" contype="0" conaffinity="0"/>
                  <geom type="box" size=".008 .008 .008"/>
                </body>
              </body></worldbody></mujoco>""")
            spec, paths = hand_spec(path, "right")
            model = spec.compile()
            self.assertEqual(paths, [])
            self.assertEqual(model.njnt, 1)
            self.assertEqual(list(model.geom_group), [1, 3, 1, 3])
            self.assertEqual(list(model.geom_contype), [0, 1, 0, 1])
            self.assertFalse(model.geom_conaffinity.any())
            tinted = hand_spec(path, "right", visual_rgb=[0.1, 0.7, 0.6])[0].compile()
            np.testing.assert_allclose(tinted.geom_rgba[[0, 2]], [[0.1, 0.7, 0.6, 1]] * 2)
            np.testing.assert_array_equal(tinted.geom_rgba[[1, 3]], model.geom_rgba[[1, 3]])
            np.testing.assert_array_equal(tinted.geom_contype, model.geom_contype)
            with self.assertRaisesRegex(ValueError, "hand_rgb"):
                hand_spec(path, "right", visual_rgb=[1, float("nan"), 0])

    def test_distances_use_colliders_and_preserve_missing_frames(self):
        import mujoco

        from ego_sim.validation.robot import ReferenceGeometry

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="hand" mocap="true">
            <geom name="right/palm/collision" type="sphere" size="1" group="3" contype="0" conaffinity="0"/>
            <geom name="right/palm/visual" type="sphere" size="10" contype="0" conaffinity="0"/>
          </body>
          <geom name="object/collision_0" type="sphere" size="1" pos="3 0 0" group="3" contype="0" conaffinity="0"/>
          <geom name="obstacle" type="sphere" size="1" pos="0 3 0" group="3" contype="0" conaffinity="0"/>
        </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        probe = ReferenceGeometry(model, "right")
        for i, (position, valid) in enumerate([([0, 0, 0], True), ([1.5, 0, 0], True), ([0, 1.5, 0], False)]):
            data.mocap_pos[0] = position
            mujoco.mj_kinematics(model, data)
            probe.sample(data, i, i / 30, True, valid, True)
        report = probe.report()
        self.assertAlmostEqual(report["samples"][0]["object"]["signed_distance_m"], 1.0)
        self.assertAlmostEqual(report["deepest_object_pair"]["signed_distance_m"], -0.5)
        self.assertAlmostEqual(report["deepest_scene_pair"]["signed_distance_m"], -0.5)
        self.assertEqual(report["deepest_object_pair"]["index"], 1)
        self.assertEqual(report["contact_frames"], 3)
        self.assertEqual(report["measured_contact_frames"], 2)
        self.assertIsNone(report["samples"][2]["object"])
        self.assertFalse(report["hand_contact_verified"])
        empty = ReferenceGeometry(model, "left", ["unmodeled table"])
        empty.sample(data, 0, 0.0, False, True, True)
        self.assertIsNone(empty.report()["contact_gap_p90_m"])
        self.assertIn("left hand collision geometry", empty.report()["missing_collision_assets"])

    def test_separate_convex_parts_do_not_fill_the_grasp_opening(self):
        import mujoco
        from scipy.spatial import ConvexHull

        from ego_sim.validation.robot import ReferenceGeometry, add_colliders

        vertices = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.1, 0.1)])
        faces = ConvexHull(vertices).simplices
        asset = {
            f"collision_{kind}_{i}": value
            for i, x in enumerate((-1.0, 1.0))
            for kind, value in [("vertices", vertices + [x, 0, 0]), ("faces", faces)]
        }
        spec = mujoco.MjSpec()
        self.assertEqual(add_colliders(spec, spec.worldbody, "object", asset), 2)
        spec.worldbody.add_geom(
            name="right/palm/collision",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.1, 0, 0],
            group=3,
            contype=0,
            conaffinity=0,
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        self.assertTrue((model.mesh_graphadr >= 0).all())
        mujoco.mj_kinematics(model, data)
        probe = ReferenceGeometry(model, "right")
        probe.sample(data, 0, 0.0, True, True, True)
        self.assertAlmostEqual(probe.report()["contact_gap_p90_m"], 0.8, places=6)
        visual = mujoco.MjSpec()
        add_colliders(visual, visual.worldbody, "object", asset)
        for geom in visual.geoms:
            geom.contype = 0
        with self.assertRaisesRegex(ValueError, "compiled convex collision"):
            ReferenceGeometry(visual.compile(), "right")


if __name__ == "__main__":
    unittest.main()
