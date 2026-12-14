import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.geometry.assembly import resolve_pose
from ego_sim.geometry.registration import flow_matches
from ego_sim.motion.playback import TaskPlayback
from ego_sim.motion.rigid import fit_mesh, mask_contour, mesh_mask
from ego_sim.motion.task import TaskCurve, event_schedule
from ego_sim.workflow.plan import continuation


class ContactPipelineTests(unittest.TestCase):
    def test_contact_temporal_penalties_follow_physical_time_and_contact_intervals(self):
        import importlib.util

        if not importlib.util.find_spec("torch"):
            self.skipTest("Optional contact runtime")
        import torch

        from ego_sim.contact.objective import temporal_penalties

        t = torch.tensor([0.0, 0.5, 2.0, 3.0], dtype=torch.float64)
        acceleration = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
        vertices = (0.5 * t[:, None, None].square() * acceleration).requires_grad_()
        patch = t[:, None, None] * torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64)
        patch[-1] = 1000.0
        patch.requires_grad_()
        contact = torch.tensor([True, True, True, False])
        smooth, slip = temporal_penalties(vertices, patch, contact, torch.diff(t))
        self.assertAlmostEqual(smooth.item(), 56 / 3)
        self.assertAlmostEqual(slip.item(), 3.0)
        slow = temporal_penalties(vertices, patch, contact, torch.diff(2 * t))
        self.assertAlmostEqual(slow[0].item(), smooth.item() / 16)
        self.assertAlmostEqual(slow[1].item(), slip.item() / 4)
        shifted = temporal_penalties(vertices, patch, contact, torch.diff(t + 1000000))
        for a, b in zip((smooth, slip), shifted, strict=False):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        (smooth + slip).backward()
        self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertTrue(torch.isfinite(patch.grad).all())
        torch.testing.assert_close(patch.grad[-1], torch.zeros_like(patch.grad[-1]))
        empty = temporal_penalties(vertices[:2], patch[:2], contact[:2] & False, torch.diff(t[:2]))
        for value in empty:
            self.assertEqual(value.item(), 0.0)
            self.assertTrue(value.requires_grad)

    def test_contact_fit_rejects_invalid_playback_before_loading_geometry(self):
        import importlib.util
        from pathlib import Path
        from unittest.mock import patch

        if not all(importlib.util.find_spec(x) for x in ["torch", "smplx"]):
            self.skipTest("Optional contact runtime")
        from ego_sim.contact.fit import optimize

        with (
            patch("ego_sim.contact.fit.read_npz") as read,
            patch("ego_sim.contact.geometry.TriangleSurface.collision") as collision,
        ):
            for playback in [
                [0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 2.0, 1.0],
                [0.0, np.nan, 2.0],
                [0.0, 1.0, np.inf],
                [[0.0, 1.0, 2.0]],
            ]:
                read.side_effect = [dict(t=np.array([0.0, 1.0, 2.0]), playback_time_s=np.array(playback)), {}]
                with self.assertRaisesRegex(ValueError, "Contact playback timestamps"):
                    optimize(Path("unused"), dict(threads=1))
            collision.assert_not_called()

    def test_missing_object_and_hand_gaps_fail_before_native_contact_preparation(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from ego_sim.contact.fit import check_inputs, initial_reference, prepare
        from ego_sim.io import read_json, write_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "scene/clip/mjlab"
            folder.mkdir(parents=True)
            t = np.linspace(0, 1, 5)
            poses = np.tile(np.eye(4), (5, 1, 1))
            poses[:, 2, 3] = 10
            data = dict(t=t, object=poses)
            hand = dict(
                t=t,
                joints_world=np.ones((5, 2, 21, 3)),
                wrist_rotmat=np.tile(np.eye(3), (5, 2, 1, 1)),
                inherited_scale=1.0,
            )
            hand["joints_world"][2, 1] = np.nan
            np.savez(folder / "episode.npz", **data)
            np.savez(folder / "full-hand.npz", **hand)
            write_json(folder / "scene.json", dict(object=dict(shape="none")))
            event = dict(
                id="clip",
                acting_hand="right",
                source_interval_s=[0, 1],
                events={"first_contact": dict(time_interval_s=[0, 0]), "release": dict(time_interval_s=[1, 1])},
                contact_certain_interval_s=[0, 1],
            )
            write_json(root / "events.json", dict(episodes=[event]))
            video = dict(id="clip")
            settings = dict(
                events=str(root / "events.json"),
                episodes=["clip"],
                sample_hz=20,
                initialization="source",
                grasp_center_joints=[4, 8],
                preserve_grasp_center=True,
            )
            cfg = dict(baseline_scene=str(root / "scene"), videos=[video], surface_contact=settings)
            request = root / "request.json"
            write_json(request, cfg)
            with patch("ego_sim.contact.fit.native_geometry") as native:
                with self.assertRaisesRegex(ValueError, "input-check.json"):
                    prepare(request, root / "failed")
                native.assert_not_called()
            report = read_json(root / "failed/input-check.json")
            self.assertFalse(report["ready"])
            self.assertEqual(
                [i["code"] for i in report["issues"]], ["missing_contact_object", "contact_reference_unavailable"]
            )
            self.assertIn("source intervals", report["issues"][1]["action"])
            self.assertFalse((root / "failed/clip").exists())
            write_json(folder / "scene.json", dict(object=dict(shape="box")))
            video["optimization_interval_s"] = [0.75, 1.0]
            self.assertTrue(check_inputs(cfg)["ready"])
            sample, ref = initial_reference(folder, data, hand, event, video, settings)
            np.testing.assert_array_equal(sample, np.linspace(0.75, 1, 6))
            np.testing.assert_array_equal(ref["task_position"], np.ones((6, 3)))
            self.assertTrue(np.isnan(hand["joints_world"][2, 1]).all())
            write_json(root / "events.json", dict(episodes=[dict(event, events={})]))
            self.assertEqual(check_inputs(cfg)["issues"][0]["code"], "contact_event_schedule_invalid")
            event["contact_certain_interval_s"] = None
            write_json(root / "events.json", dict(episodes=[event]))
            self.assertEqual(check_inputs(cfg)["issues"][0]["code"], "contact_interval_unobserved")

    def test_contact_uses_acting_hand_scale_and_keeps_scalar_compatibility(self):
        from ego_sim.contact.fit import hand_scale

        for side in [0, 1]:
            self.assertEqual(hand_scale(dict(inherited_scale=0.7), side), 0.7)
        source = dict(inherited_scale=np.array([0.677, 0.690]))
        self.assertEqual(hand_scale(source, 0), 0.677)
        self.assertEqual(hand_scale(source, 1), 0.690)
        np.testing.assert_array_equal(source["inherited_scale"], [0.677, 0.690])
        for scale in [[0.7], [[0.6, 0.7]], [0.6, np.nan], [-0.6, 0.7], 0]:
            with self.assertRaises(ValueError):
                hand_scale(dict(inherited_scale=scale), 1)

    def test_fresh_observations_apply_requested_occlusion_repair(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from ego_sim.io import read_npz, sha256, write_json
        from ego_sim.motion.rigid import cached_observations

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "request.json"
            target = np.array([[[False, True], [False, False]]])
            human = ~target

            def observe(request, output):
                output.mkdir(parents=True)
                np.savez(output / "masks.npz", masks=target, human=human)

            def refine(request, source, output):
                old = read_npz(source / "masks.npz")
                output.mkdir()
                np.savez(output / "masks.npz", masks=old["masks"], human=np.zeros_like(old["human"]))

            with (
                patch("ego_sim.motion.observations.observe", side_effect=observe),
                patch("ego_sim.motion.occlusion.refine", side_effect=refine) as repair,
            ):
                write_json(request, dict(rigid_motion={}))
                cached_observations(request, root / "plain")
                repair.assert_not_called()
                write_json(request, dict(rigid_motion=dict(occlusion_refinement={"episodes": ["clip"]})))
                cached_observations(request, root / "repaired")
                repair.assert_called_once()
                raw = root / "repaired/raw/masks.npz"
                out = root / "repaired/data/masks.npz"
                np.testing.assert_array_equal(read_npz(out)["masks"], target)
                self.assertFalse(read_npz(out)["human"].any())
                self.assertEqual(sha256(raw), sha256(root / "plain/data/masks.npz"))
                repair.side_effect = ValueError("Source image changed")
                with self.assertRaisesRegex(ValueError, "Source image changed"):
                    cached_observations(request, root / "failed")
                self.assertTrue((root / "failed/raw/masks.npz").exists())
                self.assertFalse((root / "failed/data").exists())

    def test_dense_convex_review_matches_box_depth(self):
        from ego_sim.validation.contact import convex_penetration

        points = np.random.default_rng(7).uniform(-0.4, 0.4, (250, 1000, 3))
        points[0, 0] = [2, 0, 0]
        planes = np.column_stack([np.r_[np.eye(3), -np.eye(3)], np.full(6, -0.5)])
        expected = np.maximum(0, 0.5 - np.abs(points).max(-1))
        np.testing.assert_allclose(
            convex_penetration(points, planes, np.array([[-0.5] * 3, [0.5] * 3])), expected, atol=1e-12
        )

    def test_native_scene_obstacles_include_floor_without_tracking_hands(self):
        import importlib.util
        import tempfile
        from pathlib import Path

        from ego_sim.io import read_json, read_npz, write_json

        root = Path(__file__).resolve().parents[1] / "third_party/DexAgent"
        if not importlib.util.find_spec("mjlab") or not (root / "tool_library/common/meshexport.py").is_file():
            self.skipTest("Optional native geometry runtime")
        import torch

        from ego_sim.contact.fit import native_geometry
        from ego_sim.contact.geometry import scene_penetration

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            poses = np.repeat(np.eye(4)[None], 2, axis=0)
            poses[:, 2, 3] = 1
            np.savez(
                folder / "episode.npz",
                t=[0.0, 1.0],
                object=poses,
                camera=poses,
                head=poses,
                hands=np.full((2, 2, 21, 3), np.nan),
                top_rgb=np.zeros((256, 256, 3), np.uint8),
                image_size=[256, 256],
                intrinsics=[[200, 0, 128], [0, 200, 128], [0, 0, 1]],
            )
            write_json(
                folder / "scene.json",
                dict(
                    object=dict(shape="box", size_m=[0.1, 0.1, 0.1], mass_kg=1, friction=0.5),
                    support=dict(size_m=[1, 1]),
                    physical_scene=dict(floor_z_m=0),
                    hand_tracking=True,
                ),
            )
            geometry = native_geometry(folder, None, root)
            self.assertEqual(len(geometry["scene_bounds"]), 1)
            self.assertEqual(geometry["scene_motion_index"].tolist(), [-1])
            points = torch.tensor([[[100.0, 100.0, -0.1], [0.0, 0.0, 0.2]]], dtype=torch.float64, requires_grad=True)
            depths = scene_penetration(
                points, [torch.tensor(geometry["scene_planes_0"])], torch.tensor(geometry["scene_bounds"])
            )
            np.testing.assert_allclose(depths.detach(), [[0.1, 0]], atol=1e-12)
            depths.sum().backward()
            np.testing.assert_allclose(points.grad[0, 0], [0, 0, -1])
            self.assertEqual(len(native_geometry(folder, [], root)["scene_bounds"]), 0)
            data = read_npz(folder / "episode.npz")
            data["object_pose_obstacle"] = poses.copy()
            np.savez(folder / "episode.npz", **data)
            model = read_json(folder / "scene.json")
            model["physical_scene"]["moving_objects"] = [
                dict(
                    name="obstacle",
                    shape="box",
                    size_m=[0.2] * 3,
                    mass_kg=1,
                    friction=0.5,
                    trajectory="object_pose_obstacle",
                )
            ]
            write_json(folder / "scene.json", model)
            geometry = native_geometry(folder, ["old-static-name/"], root)
            self.assertEqual(len(geometry["scene_bounds"]), 1)
            self.assertEqual(geometry["scene_motion_index"].tolist(), [0])
            np.testing.assert_array_equal(geometry["scene_motion_poses"][:, 0], poses)
            selected = native_geometry(folder, ["old-static-name/"], root, target="obstacle")
            np.testing.assert_allclose(np.ptp(selected["object_vertices"], axis=0), [0.2] * 3, atol=1e-6)
            self.assertEqual(len(selected["scene_bounds"]), 1)
            np.testing.assert_allclose(np.ptp(selected["scene_bounds"][0], axis=0), [0.1] * 3, atol=1e-6)
            np.testing.assert_array_equal(selected["scene_motion_poses"][:, 0], data["object"])

            import mujoco

            from ego_sim.contact.geometry import scene_motion_at
            from ego_sim.motion.playback import actor_poses, hinge_poses
            from ego_sim.viewer.simulation import RigidEpisode

            h = dict(
                rest_pose=poses[0].tolist(),
                pivot=[0.4, 0, 0],
                axis=[0, 0, 1],
                range_rad=[0, 2],
                angle_key="object_angle_obstacle",
            )
            actor = model["physical_scene"]["moving_objects"][0]
            actor["hinge"] = h
            data[h["angle_key"]] = np.array([0.0, np.pi / 2])
            data[actor["trajectory"]] = hinge_poses(h, data[h["angle_key"]])
            write_json(folder / "scene.json", model)
            np.savez(folder / "episode.npz", **data)
            geometry = native_geometry(folder, ["old-static-name/"], root)
            expected = actor_poses(data, actor, [0.5])[0]
            np.testing.assert_allclose(scene_motion_at(geometry, [0.5])[0, 0], expected, atol=1e-12)
            demo = RigidEpisode(folder)
            try:
                demo.set_tracking(0, reference=True, time=0.5)
                demo.sim.forward()
                m = demo.sim.mj_model
                native = mujoco.MjData(m)
                native.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
                mujoco.mj_forward(m, native)
                body = m.body("obstacle/rigid").id
                np.testing.assert_allclose(native.xpos[body], expected[:3, 3], atol=1e-6)
                np.testing.assert_allclose(native.xmat[body].reshape(3, 3), expected[:3, :3], atol=1e-6)
            finally:
                demo.env.close()

    def test_hinged_obstacle_keeps_pivot_and_off_grid_collision(self):
        import json

        from ego_sim.contact.geometry import scene_motion_at
        from ego_sim.motion.playback import hinge_poses
        from ego_sim.validation.contact import convex_penetration

        h = dict(
            rest_pose=np.eye(4).tolist(),
            pivot=[0.4, 0, 0],
            axis=[0, 0, 1],
            range_rad=[0, 2],
            angle_key="object_angle_door",
        )
        angles = np.array([0.0, np.pi / 2])
        poses = hinge_poses(h, angles)
        old = dict(scene_motion_t=np.array([0.0, 1.0]), scene_motion_poses=poses[:, None])
        geometry = dict(old, scene_hinge_0=np.array(json.dumps(h)), scene_angles_0=angles)
        motion = scene_motion_at(geometry, [0, 0.5, 1])[:, 0]
        np.testing.assert_allclose(motion, hinge_poses(h, [0, np.pi / 4, np.pi / 2]), atol=1e-12)
        pivot = np.einsum("nij,j->ni", motion[:, :3, :3], h["pivot"]) + motion[:, :3, 3]
        np.testing.assert_allclose(pivot, np.tile(h["pivot"], (3, 1)), atol=1e-12)
        point = hinge_poses(h, [np.pi / 4])[0, :3, 3]
        planes = np.column_stack([np.r_[np.eye(3), -np.eye(3)], np.full(6, -0.03)])
        for sample, depth in [(motion[1], 0.03), (scene_motion_at(old, [0.5])[0, 0], 0.0)]:
            local = (point - sample[:3, 3]) @ sample[:3, :3]
            self.assertAlmostEqual(float(convex_penetration(local[None], planes)[0]), depth)
        damaged = dict(geometry, scene_angles_0=angles + 0.1)
        with self.assertRaisesRegex(ValueError, "disagree"):
            scene_motion_at(damaged, [0.5])

    def test_moving_obstacle_penetration_uses_synchronized_rigid_poses(self):
        import importlib.util

        if not importlib.util.find_spec("torch"):
            self.skipTest("Optional contact runtime")
        import torch

        from ego_sim.contact.geometry import scene_motion_at, scene_penetration

        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, 0, 3] = [-2, 2]
        poses[1, :3, :3] = Rotation.from_euler("z", np.pi).as_matrix()
        geometry = dict(scene_motion_t=np.array([0.0, 2.0]), scene_motion_poses=poses[:, None])
        motion = torch.tensor(scene_motion_at(geometry, [0.0, 1.0, 2.0]), dtype=torch.float64)
        half = np.array([0.2, 0.5, 0.5])
        planes = np.column_stack([np.r_[np.eye(3), -np.eye(3)], -np.tile(half, 2)])
        bounds = torch.tensor(np.stack([-half, half])[None])
        planes = [torch.tensor(planes)]
        points = torch.tensor([[[0.4, 0.0, 0.0]]] * 3, dtype=torch.float64, requires_grad=True)
        depth = scene_penetration(points, planes, bounds, motion, np.array([0]))
        np.testing.assert_allclose(depth.detach().numpy().ravel(), [0, 0.1, 0], atol=1e-12)
        depth.sum().backward()
        np.testing.assert_allclose(points.grad[1, 0].numpy(), [-1, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(scene_penetration(points, planes, bounds).detach().numpy(), np.zeros((3, 1)))

    def test_contact_sampling_keeps_exact_source_end_and_source_anchors(self):
        from ego_sim.contact.fit import contact_times

        source = np.array([1999990965, 2033320265, 4966678226], dtype=np.int64) / 1e9
        t = contact_times(source[0], source[-1], 20, source)
        self.assertEqual(t[0], source[0])
        self.assertEqual(t[-1], source[-1])
        self.assertTrue(np.isin(source, t).all())
        self.assertTrue((np.diff(t) > 0).all())
        self.assertLessEqual(np.diff(t).max(), 1 / 20 + 1e-12)
        event = self.event()
        event["source_interval_s"] = [0.0, source[-1]]
        for k in ["lift_off", "set_down"]:
            event["events"][k]["time_interval_s"] = None
        event["events"]["first_contact"]["time_interval_s"] = [1.5, source[0]]
        schedule = event_schedule(event, t)
        self.assertTrue(schedule["contact_certain"].all())
        np.testing.assert_array_equal(schedule["contact_weight"], np.ones(len(t)))
        np.testing.assert_array_equal(contact_times(0, 1, 20), np.linspace(0, 1, 21))

    def test_cached_contact_review_uses_captured_rgb_without_object_masks(self):
        import tempfile
        from pathlib import Path

        from PIL import Image

        from ego_sim.io import write_json
        from ego_sim.validation.contact import source_rgb

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "clip/mjlab"
            folder.mkdir(parents=True)
            images = folder.parent / "capture/images"
            images.mkdir(parents=True)
            Image.new("RGB", (32, 32), (100, 150, 200)).save(images / "000000.jpg")
            np.savez(folder / "episode.npz", image_size=[64, 32])
            write_json(folder / "scene.json", dict(replay=dict(source_preprocessing="resize_pad")))
            inp = dict(obs_t=np.array([2.0]))
            obs = dict(t=np.array([2.0]))
            rgb = source_rgb(folder, {}, inp, obs, 0, dict(hand_evidence="cached_full_hand"))
            self.assertEqual(rgb.shape, (32, 64, 3))
            self.assertTrue((rgb[:, 0] == 0).all())
            np.testing.assert_allclose(rgb[16, 32], [100, 150, 200], atol=2)

    def test_reviewed_occlusion_prompts_bind_source_and_preserve_target(self):
        import tempfile
        from pathlib import Path

        from PIL import Image

        from ego_sim.io import sha256, write_json
        from ego_sim.motion.occlusion import choose_mask, reviewed_prompts

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "clip/capture/images/000000.jpg"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (32, 24)).save(image)
            prompts = root / "prompts.json"
            row = dict(
                episode="clip",
                index=0,
                side=1,
                image_sha256=sha256(image),
                points=[[12, 10], [20, 10]],
                labels=[1, 0],
                box_xyxy=[5, 5, 28, 22],
            )
            write_json(prompts, [row])
            cfg = dict(
                rigid_motion=dict(
                    registration=str(root), occlusion_refinement=dict(episodes=["clip"], prompts=str(prompts))
                )
            )
            points, labels, box = reviewed_prompts(cfg)[("clip", 0, 1)]
            target = np.zeros((24, 32), bool)
            target[:, 18:] = True
            before = target.copy()
            mask, report = choose_mask(np.ones((1, 24, 32), bool), [0.9], points, labels, box, target)
            self.assertTrue(report["supported"])
            self.assertFalse((mask & target).any())
            np.testing.assert_array_equal(target, before)
            row["image_sha256"] = "stale"
            write_json(prompts, [row])
            with self.assertRaisesRegex(ValueError, "source image changed"):
                reviewed_prompts(cfg)

    def test_mesh_tracking_initializes_from_pixels_when_world_seed_is_far_away(self):
        import cv2
        import trimesh

        shape = trimesh.creation.box([0.12, 0.08, 0.10])
        mesh = dict(vertices=shape.vertices, faces=shape.faces)
        row = dict(
            camera=np.eye(4),
            K=np.array([[320.0, 0, 160], [0, 320, 120], [0, 0, 1]]),
            mask=np.zeros((240, 320), bool),
            human=np.zeros((240, 320), bool),
            outside_image_penalty=60,
        )
        truth = np.eye(4)
        truth[:3, 3] = [0.17, 0.05, 1.2]
        row["mask"] = mesh_mask(row, truth, mesh)
        contour = mask_contour(row["mask"])
        row.update(
            contour=contour.astype(float),
            contour_unoccluded=np.ones(len(contour), bool),
            extent=float(np.ptp(contour, axis=0).max()),
            distance=cv2.distanceTransform((~row["mask"]).astype("uint8"), cv2.DIST_L2, 5),
        )
        seed = np.eye(4)
        seed[:3, 3] = [0, 0, 10]
        before = seed.copy()
        fitted, iou = fit_mesh(row, mesh, seed, settings={"max_evaluations": 35})
        self.assertGreater(iou, 0.9)
        self.assertLess(np.linalg.norm(fitted[:3, 3] - truth[:3, 3]), 0.1)
        np.testing.assert_array_equal(seed, before)
        np.testing.assert_array_equal(row["camera"], np.eye(4))

    def test_fit_resume_requires_matching_inputs_code_and_artifacts(self):
        import tempfile
        from pathlib import Path

        from ego_sim.contact.fit import fit_binding, resume_episode
        from ego_sim.io import sha256, write_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "request.json"
            prepared = root / "prepared"
            identity = "clip"
            write_json(request, {})
            write_json(root / "workflow.json", dict(code_sha256={"fit.py": "code-v1"}))
            (prepared / identity).mkdir(parents=True)
            for name in ["input.npz", "geometry.npz"]:
                (prepared / identity / name).write_bytes(b"input")
            previous = root / "fit/000/scene" / identity / "mjlab"
            previous.mkdir(parents=True)
            output = root / "fit/001"
            dest = output / "scene" / identity / "mjlab"
            dest.mkdir(parents=True)
            for name in ["scene.json", "hand-object-trajectory.npz"]:
                (previous / name).write_bytes(b"result")
            write_json(
                previous / "fit-report.json",
                dict(
                    binding=fit_binding(request, prepared, identity),
                    artifacts={name: sha256(previous / name) for name in ["scene.json", "hand-object-trajectory.npz"]},
                ),
            )
            self.assertTrue(resume_episode(request, prepared, output, identity))
            write_json(root / "workflow.json", dict(code_sha256={"fit.py": "code-v2"}))
            self.assertFalse(resume_episode(request, prepared, output, identity))
            write_json(root / "workflow.json", dict(code_sha256={"fit.py": "code-v1"}))
            (prepared / identity / "input.npz").write_bytes(b"changed")
            self.assertFalse(resume_episode(request, prepared, output, identity))
            (prepared / identity / "input.npz").write_bytes(b"input")
            (previous / "hand-object-trajectory.npz").write_bytes(b"corrupt")
            self.assertFalse(resume_episode(request, prepared, output, identity))

    def test_grasp_anchor_preserves_world_path_and_rigid_hand_geometry(self):
        from ego_sim.contact.geometry import anchor_grasp

        rng = np.random.default_rng(19)
        joints = rng.normal(size=(3, 21, 3))
        vertices = rng.normal(size=(3, 778, 3))
        wrists = joints[:, 0].copy()
        target = rng.normal(size=(3, 3))
        ids = [4, 8]
        fixed, skin, wrist = anchor_grasp(joints, vertices, wrists, target, ids)
        np.testing.assert_allclose(fixed[:, ids].mean(1), target, atol=1e-12)
        np.testing.assert_allclose(skin - wrist[:, None], vertices - wrists[:, None], atol=1e-12)
        np.testing.assert_allclose(fixed - wrist[:, None], joints - wrists[:, None], atol=1e-12)
        np.testing.assert_allclose(((fixed[0] + fixed[1]) / 2)[ids].mean(0), target[:2].mean(0), atol=1e-12)

    def test_contact_playback_keeps_source_before_and_after_repair(self):
        import tempfile
        from pathlib import Path

        from ego_sim.viewer.gallery import ReferenceState

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            poses = np.repeat(np.eye(4)[None], 4, axis=0)
            data = dict(
                t=np.arange(4.0), object=poses, hands=np.zeros((4, 2, 21, 3)), hand_vertices=np.zeros((4, 2, 778, 3))
            )
            np.savez(
                folder / "hand-object-trajectory.npz",
                t=[1.0, 2.0],
                side=1,
                contact=[True, True],
                joints=np.ones((2, 21, 3)),
                vertices=np.ones((2, 778, 3)),
                wrist=np.ones((2, 3)),
                object_position=np.ones((2, 3)),
                object_rotation=poses[:2, :3, :3],
            )
            sample = ReferenceState(folder, data)
            for stamp in [0.5, 2.5]:
                _, pose, visual = sample.sample(stamp)
                np.testing.assert_equal(pose, np.eye(4))
                np.testing.assert_equal(visual["hands"], 0)
            _, pose, visual = sample.sample(1.5)
            np.testing.assert_equal(pose[:3, 3], 1)
            np.testing.assert_equal(visual["hands"][0, 1], 1)
            np.testing.assert_equal(data["hands"], 0)

    def test_prior_sampling_preserves_rotation_and_missing_linear_values(self):
        from ego_sim.motion.playback import camera_at_times, linear_at, rotations_at

        t = np.array([0.0, 1.0, 2.0])
        angles = np.array([[0.0], [0.5], [1.0]])
        r = Rotation.from_euler("z", angles).as_matrix()
        r[1] = np.nan
        query = np.array([-1.0, 1.0, 3.0])
        np.testing.assert_allclose(rotations_at(t, r, query), Rotation.from_euler("z", angles).as_matrix(), atol=1e-12)
        values = np.array([[0.0, np.nan], [2.0, np.nan], [4.0, np.nan]])
        sampled = linear_at(t, values, query)
        np.testing.assert_allclose(sampled[:, 0], [0.0, 2.0, 4.0])
        self.assertTrue(np.isnan(sampled[:, 1]).all())
        # Observation playback must still reject extrapolation, unlike a prior.
        with self.assertRaisesRegex(ValueError, "cover"):
            camera_at_times(t, np.repeat(np.eye(4)[None], 3, axis=0), query)

    def event(self):
        return dict(
            acting_hand="left",
            contact_at_clip_end=True,
            source_interval_s=[0.0, 4.0],
            events={
                k: dict(time_interval_s=v)
                for k, v in dict(
                    first_contact=[0.0, 1.0], lift_off=[1.0, 2.0], set_down=[3.0, 4.0], release=None
                ).items()
            },
        )

    def test_contact_does_not_invent_hidden_support_events(self):
        event = self.event()
        event["contact_at_clip_end"] = False
        event["events"]["set_down"]["time_interval_s"] = None
        event["events"]["release"]["time_interval_s"] = [3.0, 4.0]
        t = np.linspace(0, 4, 17)
        schedule = event_schedule(event, t)
        self.assertTrue(schedule["contact_certain"][4:13].all())
        self.assertFalse(schedule["airborne_certain"].any())
        self.assertEqual(schedule["contact_weight"][-1], 0)
        self.assertIsNone(schedule["intervals"]["set_down"])

    def test_contact_window_keeps_events_outside_the_optimization_window(self):
        event = self.event()
        t = np.linspace(0, 4, 17)
        full = event_schedule(event, t)
        window = event_schedule(event, t[6:13])
        for key in ["contact_weight", "contact_certain", "airborne_certain"]:
            np.testing.assert_array_equal(window[key], full[key][6:13])
        with self.assertRaisesRegex(ValueError, "query.*source"):
            event_schedule(event, np.array([5.0]))
        event["events"]["first_contact"]["time_interval_s"] = [-1.0, 1.0]
        with self.assertRaisesRegex(ValueError, "bracket.*source"):
            event_schedule(event, t[6:13])

    def test_rotating_handle_offset_survives_missing_hand_and_playback(self):
        t = np.arange(5.0)
        r = Rotation.from_euler("z", (t * 0.4)[:, None])
        q = r.as_quat(scalar_first=True)
        p = np.stack([t * 0.02, t * 0, t * 0], 1)
        offset = np.array([0.08, 0, 0.03])
        center = p + r.apply(offset)
        hands = np.repeat(center[:, None, None], 2, axis=1)
        hands = np.repeat(hands, 21, axis=2)
        valid = np.ones((5, 2), bool)
        valid[2, 0] = False
        ref = dict(
            source_time_s=t,
            acting_side=0,
            human_joints=hands,
            palm_quat_wxyz=np.repeat(q[:, None], 2, axis=1),
            wrist_valid=valid,
            palm_valid=valid,
            object_valid=np.ones(5, bool),
            contact_certain=t >= 1,
            object_pos=p,
            object_quat_wxyz=q,
        )
        curve = TaskCurve(ref, self.event(), dict(grasp_center_joints=[4, 8], max_gap_s=1.1, hand_smooth_window=1))
        bundle = curve.sample(t)
        bundle["playback_time_s"] = t
        np.testing.assert_allclose(bundle["task_position"][1:], center[1:], atol=1e-10)
        self.assertTrue(bundle["task_inferred_from_object"][2])
        sample = TaskPlayback(bundle).sample([1.5, 2.5, 3.5])
        rot = Rotation.from_quat(sample["object_quat_wxyz"], scalar_first=True)
        np.testing.assert_allclose(sample["task_position"], sample["object_position"] + rot.apply(offset), atol=1e-10)
        self.assertGreater(np.min(np.linalg.norm(sample["task_position"] - sample["object_position"], axis=1)), 0.08)
        bundle.pop("task_position_in_object_m")
        legacy = TaskPlayback(bundle).sample([2.0])
        np.testing.assert_allclose(legacy["task_position"], legacy["object_position"])

    def test_unobserved_release_keeps_contact_without_inventing_event(self):
        event = self.event()
        sample = event_schedule(event, np.arange(5.0))
        self.assertEqual(sample["contact_weight"][-1], 1.0)
        self.assertTrue(sample["contact_certain"][-1])
        self.assertIsNone(sample["intervals"]["release"])
        event.pop("contact_at_clip_end")
        with self.assertRaisesRegex(ValueError, "observed events"):
            event_schedule(event, np.arange(5.0))

    def test_placement_uses_asset_point_and_rejects_invalid_rays(self):
        data = dict(t=np.array([0.0]), camera=np.eye(4)[None], intrinsics=np.eye(3), image_size=np.array([100, 100]))
        item = dict(
            pose=np.eye(4).tolist(),
            image_placement=dict(
                frame=0,
                pixel=[2.0, 3.0],
                plane_normal_world=[0, 0, 1],
                plane_point_world=[0, 0, 2],
                asset_point_local=[0, 0, 0.5],
            ),
        )
        pose = resolve_pose(item, data)
        np.testing.assert_allclose(pose[:3, 3], [4.0, 6.0, 1.5])
        item["image_placement"]["plane_point_world"] = [0, 0, -2]
        with self.assertRaisesRegex(ValueError, "behind"):
            resolve_pose(item, data)

    def test_triangle_rasterization_preserves_openings_and_overlap(self):
        vertices = []
        faces = []
        for x0, y0, x1, y1 in [(2, 2, 5, 18), (15, 2, 18, 18), (5, 2, 15, 5), (5, 15, 15, 18)]:
            i = len(vertices)
            vertices.extend([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]])
            faces.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
        faces.append(faces[0])
        row = dict(camera=np.eye(4), K=np.eye(3), mask=np.zeros((22, 22), bool))
        mask = mesh_mask(row, np.eye(4), dict(vertices=np.array(vertices), faces=np.array(faces)))
        self.assertFalse(mask[10, 10])
        self.assertTrue(mask[3, 3])
        self.assertTrue(mask[17, 10])

    def test_flow_rejects_textureless_and_masks_dynamic_region(self):
        import cv2

        rng = np.random.default_rng(8)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (96, 128), dtype=np.uint8), (3, 3), 0)
        y, x = np.mgrid[16:80:8, 16:112:8]
        uv = np.stack([x.ravel(), y.ravel()], 1).astype(float)
        feature = dict(points=np.c_[uv, np.ones(len(uv))], pixels=uv, view_ids=np.zeros(len(uv), int), image_0=gray)
        shifted = cv2.warpAffine(gray, np.array([[1, 0, 3], [0, 1, 2]], np.float32), (128, 96))
        allowed = np.zeros((96, 128), np.uint8)
        allowed[:, :64] = 255
        points, pixels, _ = flow_matches(np.repeat(shifted[..., None], 3, 2), feature, allowed)
        self.assertGreater(len(points), 10)
        self.assertTrue((pixels[:, 0] < 64).all())
        np.testing.assert_allclose(np.median(pixels - points[:, :2], axis=0), [3, 2], atol=0.3)
        feature["image_0"] = np.full_like(gray, 100)
        points, _, _ = flow_matches(np.full((96, 128, 3), 100, np.uint8), feature)
        self.assertEqual(len(points), 0)

    def test_candidate_delivery_cannot_end_unaccepted_or_missing_episode_task(self):
        row = dict(id="scene", state="executed_unaccepted", ready_for_use=False, coverage=dict(reported=["fit"]))
        report = continuation([row], ["fit", "validation"], dict(complete=True), True)
        self.assertFalse(report["task_complete"])
        self.assertEqual(report["missing_episodes"], ["validation"])
        row.update(ready_for_use=True)
        row["coverage"]["reported"].append("validation")
        delivery = dict(complete=True, episodes=[dict(id="fit")])
        report = continuation([row], ["fit", "validation"], delivery, True)
        self.assertFalse(report["task_complete"])
        self.assertTrue(report["delivery_pending"])
        self.assertEqual(report["delivery_coverage"]["missing"], ["validation"])
        delivery["episodes"].append(dict(id="validation"))
        self.assertTrue(continuation([row], ["fit", "validation"], delivery, True)["task_complete"])
        delivery["episodes"].append(dict(id="fit"))
        self.assertFalse(continuation([row], ["fit", "validation"], delivery, True)["task_complete"])
        self.assertTrue(continuation([row], ["fit", "validation"], None, False)["task_complete"])

    def test_support_planning_is_equivariant_to_world_rotation(self):
        from ego_sim.motion.planning import SupportPatch, align_up

        vertices = np.array([[x, y, z] for x in [-1, 1] for y in [-0.5, 0.5] for z in [-0.1, 0]])
        turn = Rotation.from_rotvec([0.8, -0.4, 0.3])
        matrix = turn.as_matrix()
        original = SupportPatch(vertices)
        rotated = SupportPatch(turn.apply(vertices), matrix[:, 2], matrix[:, :2])
        self.assertAlmostEqual(rotated.height, original.height)
        np.testing.assert_allclose(rotated.inside([2.0, 0.7], 0.1), original.inside([2.0, 0.7], 0.1), atol=1e-7)
        q = Rotation.from_rotvec([0.2, 0.3, 0.1])
        up = np.array([0.0, 0.0, 1.0])
        axis = np.array([0.0, 0.0, 1.0])
        a = align_up(q.as_quat(scalar_first=True), axis, up)
        b = align_up((turn * q).as_quat(scalar_first=True), axis, turn.apply(up))
        np.testing.assert_allclose(b.as_matrix(), (turn * a).as_matrix(), atol=1e-7)

    def test_rotated_separating_plane_cannot_hide_overlap(self):
        from ego_sim.motion.planning import separated_on_axes

        a = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-0.1, 0.1]])
        turn = Rotation.from_rotvec([0.8, -0.4, 0.3])
        axes = turn.as_matrix()
        self.assertTrue(separated_on_axes(turn.apply(a), turn.apply(a + [0, 0, 0.3]), axes))
        self.assertFalse(separated_on_axes(turn.apply(a), turn.apply(a + [0, 0, 0.1]), axes))

    def test_overlapping_colliders_have_union_occupancy(self):
        import importlib.util

        if not all(importlib.util.find_spec(name) for name in ["open3d", "manifold3d"]):
            self.skipTest("Optional contact geometry runtime")
        import trimesh

        from ego_sim.contact.geometry import TriangleSurface

        a = trimesh.creation.box([2, 2, 2])
        b = a.copy()
        b.apply_translation([1, 0, 0])
        surface = TriangleSurface(np.concatenate([a.triangles, b.triangles]))
        distances = surface.distance(np.array([[0.5, 0, 0], [2.1, 0, 0]], np.float32))
        self.assertLess(distances[0], -0.9)  # overlap is solid, with no internal x=0 or x=1 wall
        self.assertAlmostEqual(float(distances[1]), 0.1, places=5)

    def test_open_visual_surface_keeps_contact_distance_without_signed_claim(self):
        import importlib.util

        if not importlib.util.find_spec("open3d"):
            self.skipTest("Optional contact geometry runtime")
        import trimesh

        from ego_sim.contact.geometry import TriangleSurface
        from ego_sim.validation.contact import evaluate

        box = trimesh.creation.box([0.1, 0.1, 0.1])
        open_triangles = box.triangles[:-1]
        with self.assertRaisesRegex(ValueError, "closed mesh"):
            TriangleSurface(open_triangles)
        surface = TriangleSurface(open_triangles, require_closed=False)
        self.assertFalse(surface.closed)
        with self.assertRaisesRegex(ValueError, "undefined"):
            surface.distance(np.zeros((1, 3)))
        self.assertTrue(np.isfinite(surface.unsigned_distance(np.zeros((1, 3)))).all())
        points = np.tile([0, 0, 1.051], (2, 778, 1))
        positions = np.tile([0, 0, 1.0], (2, 1))
        rot = np.tile(np.eye(3), (2, 1, 1))
        bundle = dict(
            t=np.array([0.0, 1.0]),
            playback_time_s=np.array([0.0, 1.0]),
            contact=np.ones(2, bool),
            side=1,
            vertices=points,
            joints=points[:, :21],
            wrist=points[:, 0],
            object_position=positions,
            object_rotation=rot,
            object_original_position=positions,
            object_original_rotation=rot,
            contact_patch_indices=np.array([[0], [1]]),
            contact_patch_weights=np.ones((2, 2, 1)),
        )
        inp = dict(
            obs_t=np.array([0.5]),
            obs_camera=np.eye(4)[None],
            obs_intrinsics=np.eye(3)[None],
            obs_valid=np.array([True]),
            obs_fit=np.array([False]),
            obs_uv=np.zeros((1, 21, 2)),
            obs_object_valid=np.array([True]),
            obs_object_mask=np.ones((1, 4, 4), bool),
            obs_human_mask=np.zeros((1, 4, 4), bool),
        )
        gates = dict(
            contact_gap_p90_m=0.015,
            penetration_m=0.003,
            skin_speed_m_s=1.5,
            slip_p90_m_s=0.06,
            heldout_image_median_px=20.0,
            contact_normal_opposition_p10=0.2,
            heldout_object_iou_median=0.65,
            object_iou_regression=0.02,
        )
        metrics, checks, _ = evaluate(
            bundle, inp, dict(object_triangles=box.triangles, visual_triangles=open_triangles), gates
        )
        self.assertTrue(checks["visual_contact"])
        self.assertFalse(checks["visual_penetration"])
        self.assertTrue(metrics["visual_contact_distance_available"])
        self.assertFalse(metrics["visual_signed_distance_available"])
        self.assertIsNone(metrics["max_visual_skin_penetration_m"])
        self.assertEqual(metrics["heldout_object_images"], 1)

    def test_convex_collision_sign_preserves_handle_hole_despite_ray_parity_error(self):
        import importlib.util

        if not all(importlib.util.find_spec(name) for name in ["open3d", "manifold3d"]):
            self.skipTest("Optional contact geometry runtime")
        import trimesh

        from ego_sim.contact.geometry import TriangleSurface

        parts = []
        for size, position in [
            ([0.02, 0.1, 0.02], [-0.04, 0, 0]),
            ([0.02, 0.1, 0.02], [0.04, 0, 0]),
            ([0.06, 0.02, 0.02], [0, -0.04, 0]),
            ([0.06, 0.02, 0.02], [0, 0.04, 0]),
        ]:
            mesh = trimesh.creation.box(size)
            mesh.apply_translation(position)
            parts.append(mesh.triangles)
        surface = TriangleSurface.from_parts(parts)
        native = surface.scene

        class FaultyParity:
            def compute_distance(self, *args, **kwargs):
                return native.compute_distance(*args, **kwargs)

            def compute_signed_distance(self, *args, **kwargs):
                raise AssertionError("Convex collision occupancy must not depend on ray parity")

        surface.scene = FaultyParity()
        points = np.array([[0, 0, 0], [0.04, 0, 0], [0.15, 0, 0], [0, 0, 0.04]], np.float32)
        expected = np.array([0.03, -0.01, 0.10, np.sqrt(0.03**2 + 0.03**2)])
        np.testing.assert_allclose(surface.distance(points), expected, atol=1e-7)
        repeated = np.broadcast_to(points, (3, 4, 3)).copy()
        np.testing.assert_allclose(surface.distance(repeated), np.broadcast_to(expected, (3, 4)), atol=1e-7)

    def test_collision_union_preserves_indices_at_touching_part_boundaries(self):
        import importlib.util

        if not all(importlib.util.find_spec(name) for name in ["open3d", "manifold3d"]):
            self.skipTest("Optional contact geometry runtime")
        import trimesh

        from ego_sim.contact.geometry import TriangleSurface

        a = trimesh.creation.box([2, 2, 2])
        b = a.copy()
        b.apply_translation([2, 2, 0])
        parts = [a.triangles, b.triangles]
        triangles = np.concatenate(parts)
        with self.assertRaisesRegex(ValueError, "closed mesh"):
            TriangleSurface(triangles)
        surface = TriangleSurface.from_parts(parts)
        restored = TriangleSurface.collision(
            dict(
                object_triangles=triangles,
                object_vertices=surface.vertices,
                object_faces=surface.faces,
                object_component_lengths=np.array([len(p) for p in parts]),
            )
        )
        self.assertTrue(restored.closed)
        self.assertEqual(len(restored.components), 2)
        np.testing.assert_allclose(
            restored.distance(np.array([[0, 0, 0], [2, 2, 0], [0, 2, 0]], np.float32)), [-1, -1, 1], atol=1e-6
        )

    def test_box_grasp_anchors_follow_observed_line_instead_of_snapping_to_corners(self):
        import importlib.util

        if not all(importlib.util.find_spec(name) for name in ["open3d", "manifold3d"]):
            self.skipTest("Optional contact geometry runtime")
        import trimesh

        from ego_sim.contact.geometry import TriangleSurface
        from ego_sim.contact.objective import opposed_anchors

        surface = TriangleSurface(trimesh.creation.box([0.02, 0.02, 0.08]).triangles)
        joints = np.zeros((1, 21, 3))
        joints[:, [3, 4]] = [0.01, 0.02, 0]
        joints[:, [11, 12]] = [-0.01, -0.02, 0]
        anchors = opposed_anchors(surface, joints, np.eye(3)[None], [0, 0, 1])
        np.testing.assert_allclose(anchors[0, 0], [0.005, 0.01, 0], atol=1e-7)
        np.testing.assert_allclose(anchors[0, 1], [-0.005, -0.01, 0], atol=1e-7)
        _, normal = surface.closest(anchors)
        np.testing.assert_allclose((normal[:, :1] * normal[:, 1:]).sum(-1), -1.0, atol=1e-7)
        turn = Rotation.from_rotvec([0.5, -0.3, 0.2]).as_matrix()
        rotated = opposed_anchors(surface, joints @ turn.T + np.array([0.1, 0.2, 0.3]), turn[None], [0, 0, 1])
        np.testing.assert_allclose(rotated, anchors, atol=1e-7)
        with self.assertRaisesRegex(ValueError, "miss"):
            surface.ray_intersections(np.array([[0.1, 0.2, 0.3]]), np.array([[0.0, 0.0, 1.0]]))


if __name__ == "__main__":
    unittest.main()
