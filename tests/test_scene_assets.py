import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.geometry.assembly import assemble, fit_pose
from ego_sim.geometry.parametric import build, mesh_summary
from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.scene_workflow import ASSEMBLY_CATALOG, catalog_for, initialize, normalize_request, source_inputs
from ego_sim.validation.assembly import mask_metrics, source_image


def asset():
    return dict(
        id="cup",
        kind="compound",
        provenance="completion_prior",
        evidence="synthetic box",
        parts=[
            dict(name="body", shape="box", position=[0, 0, 0], rotation=[0, 0, 0], size=[0.1, 0.1, 0.1], collision=True)
        ],
    )


class SceneAssetsTests(unittest.TestCase):
    def test_static_asset_fit_uses_verified_extra_views_in_the_same_world(self):
        from unittest.mock import patch

        from scipy.spatial.transform import Rotation

        from ego_sim.geometry.assembly import registered_landmarks

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            flow = root / "cameras"
            folders = {op: flow / op for op in ["views.prepare", "masks.segment", "camera.register"]}
            for folder in folders.values():
                folder.mkdir(parents=True)
            video = dict(id="clip", path=str(root / "source.mp4"), split="fit", source_sequence="capture")
            photo = str(root / "photos")
            W = np.eye(4)
            W[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
            W[:3, 3] = [0.1, 0.2, 0.3]
            params = read_json(base / "parameters.json")
            params.update(world_from_photo=W.tolist(), background=dict(photo_reference=photo))
            write_json(base / "parameters.json", params)
            write_json(flow / "request.json", dict(photo_reference=photo, videos=[video]))
            write_json(
                flow / "workflow.json",
                dict(pipeline="background", steps={op: [dict(output=op, status="complete")] for op in folders}),
            )
            cameras = np.repeat(np.eye(4)[None], 3, axis=0)
            cameras[2, :3, 3] = [0.25, 0.1, 0]
            K = np.array([[400.0, 0, 384], [0, 400, 216], [0, 0, 1]])
            np.savez(
                folders["camera.register"] / "camera.npz",
                camera_to_world=cameras,
                intrinsics=[K] * 3,
                accepted=[True, False, True],
                split=["fit"] * 3,
            )
            samples = []
            rows = []
            T = W.copy()
            T[:3, 3] += W[:3, :3] @ np.array([0, 0, 2.0])
            points = np.array([[-0.05, -0.05, 0.05], [0.05, -0.05, 0.05], [0.05, 0.05, 0.05], [-0.05, 0.05, 0.05]])
            for i, C in enumerate(W @ cameras):
                image = folders["views.prepare"] / f"{i}.png"
                Image.new("RGB", (768, 432)).save(image)
                samples.append(dict(image=image.name, split="fit", episode="clip", time_s=10 + i))
                q = (points @ T[:3, :3].T + T[:3, 3] - C[:3, 3]) @ C[:3, :3] @ K.T
                if i != 1:
                    rows.append(dict(view=i, points_local=points.tolist(), pixels=(q[:, :2] / q[:, 2:]).tolist()))
            write_json(folders["views.prepare"] / "sampling.json", dict(rows=samples))
            cfg = dict(
                baseline_scene=str(base),
                videos=[video],
                assembly=dict(
                    camera_run=str(flow),
                    assets=[asset()],
                    episodes={"clip": dict(static=[dict(name="new", asset="cup", pose_landmarks=rows)])},
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            state = dict(steps=[dict(operation=op, status="complete") for op in folders])
            with patch("ego_sim.scene_workflow.inspect", return_value=state):
                assemble(request, root / "assembled")
                registered = registered_landmarks(cfg)
                out = root / "assembled/scene/clip/mjlab"
                placed = read_json(out / "scene.json")["physical_scene"]["static_objects"][-1]
                np.testing.assert_allclose(placed["position"], T[:3, 3], atol=1e-7)
                np.testing.assert_allclose(
                    Rotation.from_quat(placed["quaternion"], scalar_first=True).as_matrix(), T[:3, :3], atol=1e-7
                )
                result = read_npz(out / "episode.npz")
                for key in data:
                    np.testing.assert_array_equal(
                        result[key][: len(data[key])] if key == "static_box_textures" else result[key], data[key]
                    )
                report = read_json(root / "assembled/assembly.json")["pose_fits"][0]
                self.assertEqual([r["view"] for r in report["views"]], [0, 2])
                self.assertTrue(all(r["rms_px"] < 1e-7 for r in report["views"]))
                rejected = [dict(rows[0], view=1), rows[1]]
                with self.assertRaisesRegex(ValueError, "accepted fitting view"):
                    fit_pose(rejected, out, data, {}, registered)
                registered[0]["split"] = "validation"
                with self.assertRaisesRegex(ValueError, "accepted fitting view"):
                    fit_pose(rows, out, data, {}, registered)
                cfg["photo_reference"] = str(root / "other-photos")
                with self.assertRaisesRegex(ValueError, "same photo reference"):
                    registered_landmarks(cfg)
                cfg.pop("photo_reference")
                cfg["videos"] = [dict(video, path=str(root / "other.mp4"))]
                with self.assertRaisesRegex(ValueError, "Source identity"):
                    registered_landmarks(cfg)
            with patch("ego_sim.scene_workflow.inspect", return_value=dict(steps=[])):
                with self.assertRaisesRegex(ValueError, "verified background"):
                    registered_landmarks(cfg)

    def test_source_landmarks_fit_hinge_without_changing_existing_motion(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.geometry.assembly import fit_hinge
        from ego_sim.motion.playback import hinge_poses
        from ego_sim.perception.texture import source_camera_transform

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            src = base / "clip/mjlab"
            images = src.parent / "capture/images"
            images.mkdir(parents=True)
            K = np.array([[260.0, 0, 192], [0, 260, 112], [0, 0, 1]])
            cameras = data["camera"]
            cameras[1, :3, 3] = [0.3, -0.2, 0.1]
            rest = np.eye(4)
            rest[:3, :3] = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_matrix()
            rest[:3, 3] = [0.1, -0.1, 2]
            pivot = [0, 0.15, 0]
            axis = [-1, 0, 0]
            expected = dict(rest_pose=rest.tolist(), pivot=pivot, axis=axis, range_rad=[0, 1.5])
            points = np.array([[-0.2, -0.15, 0], [0.2, -0.15, 0], [0.2, 0.15, 0], [-0.2, 0.15, 0]])
            data.update(image_size=np.array([384, 224]), intrinsics=K, intrinsics_per_frame=np.array([K, K * 1.1]))
            data["intrinsics_per_frame"][:, 2, 2] = 1
            np.savez(src / "episode.npz", **data)
            model = read_json(src / "scene.json")
            model["replay"] = {"source_preprocessing": "resize_pad"}
            write_json(src / "scene.json", model)
            A = source_camera_transform((768, 432), (384, 224), "resize_pad")
            rows = []
            angles = [0.3, 1.2]
            for i, (C, T) in enumerate(zip(cameras, hinge_poses(expected, angles), strict=False)):
                Image.new("RGB", (768, 432)).save(images / f"{i:06d}.jpg")
                q = (
                    (points @ T[:3, :3].T + T[:3, 3] - C[:3, 3])
                    @ C[:3, :3]
                    @ np.linalg.solve(A, data["intrinsics_per_frame"][i]).T
                )
                rows.append(dict(frame=i, points_local=points.tolist(), pixels=(q[:, :2] / q[:, 2:]).tolist()))
            parent_rest = rest.copy()
            parent_rest[2, 3] += 1
            parent_pivot = parent_rest[:3, :3] @ pivot + parent_rest[:3, 3]
            hinge = dict(
                parent="floor",
                rest_pose=parent_rest.tolist(),
                pivot=parent_pivot.tolist(),
                axis=(parent_rest[:3, :3] @ axis).tolist(),
                range_rad=[0, 1.5],
                landmarks=rows,
            )
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(
                    assets=[asset()], episodes={"clip": dict(moving=[dict(name="lid", asset="cup", hinge=hinge)])}
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "out")
            folder = root / "out/scene/clip/mjlab"
            out = read_npz(folder / "episode.npz")
            for key in data:
                np.testing.assert_array_equal(out[key], data[key])
            np.testing.assert_allclose(out["object_angle_lid"], angles, atol=1e-7)
            np.testing.assert_allclose(out["object_pose_lid"], hinge_poses(expected, angles), atol=1e-7)
            fitted = read_json(folder / "scene.json")["physical_scene"]["moving_objects"][0]["hinge"]["angle_fit"]
            self.assertTrue(all(v["rms_px"] < 1e-6 and not v["at_joint_limit"] for v in fitted["views"]))
            self.assertEqual(fitted["views"][1]["image_sha256"], sha256(images / "000001.jpg"))
            bounded = dict(expected, range_rad=[0, 0.8])
            keys, report = fit_hinge(rows, bounded, src, data, model)
            self.assertAlmostEqual(keys[1]["angle_rad"], 0.8)
            self.assertTrue(report["views"][1]["at_joint_limit"])
            self.assertGreater(report["views"][1]["rms_px"], 1.0)
            hinge["keyframes"] = [dict(time_s=0, angle_rad=0.3)]
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "duplicate times"):
                assemble(request, root / "duplicate")
            data["source_capture_t"] = np.array([0.0, 0.9])
            np.savez(src / "episode.npz", **data)
            with self.assertRaisesRegex(ValueError, "captured frame"):
                fit_hinge(rows, expected, src, data, model)

    def test_hinge_reference_and_passive_dynamics_share_the_same_pivot(self):
        import importlib.util

        if not importlib.util.find_spec("mjlab"):
            self.skipTest("Native simulation runtime required")
        import mujoco
        from scipy.spatial.transform import Rotation

        from ego_sim.motion.playback import actor_poses
        from ego_sim.viewer.simulation import RigidEpisode

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            src = base / "clip/mjlab"
            data.update(
                head=data["camera"].copy(),
                top_rgb=np.zeros((256, 256, 3), np.uint8),
                image_size=[64, 64],
                intrinsics=np.array([[50.0, 0, 32], [0, 50, 32], [0, 0, 1]]),
            )
            np.savez(src / "episode.npz", **data)
            model = read_json(src / "scene.json")
            model.update(hand_tracking=False, support=dict(size_m=[1, 1]))
            model["object"]["size_m"] = [0.1] * 3
            model["physical_scene"]["static_objects"][0]["quaternion"] = (
                Rotation.from_euler("z", 0.3).as_quat(scalar_first=True).tolist()
            )
            write_json(src / "scene.json", model)
            rest = np.eye(4)
            rest[:3, 3] = [0.2, -0.3, 1.2]
            hinge = dict(
                parent="floor",
                pivot=[0.2, -0.25, 1.2],
                axis=[-1, 0, 0],
                rest_pose=rest.tolist(),
                range_rad=[0, 1.5],
                keyframes=[dict(time_s=0, angle_rad=0.2), dict(time_s=1, angle_rad=1.2)],
            )
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(
                    assets=[asset()], episodes={"clip": dict(moving=[dict(name="lid", asset="cup", hinge=hinge)])}
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "out")
            folder = root / "out/scene/clip/mjlab"
            out = read_npz(folder / "episode.npz")
            for key in data:
                np.testing.assert_array_equal(out[key], data[key])
            demo = RigidEpisode(folder)
            try:
                actor = demo.moving["lid"]
                h = actor["hinge"]
                expected = actor_poses(out, actor, 0.37)[0]
                demo.set_tracking(0, reference=True, time=0.37)
                demo.sim.forward()
                m = demo.sim.mj_model
                native = mujoco.MjData(m)
                body = m.body("lid/rigid").id
                joint = m.joint("lid/hinge").id
                address = m.jnt_qposadr[joint]
                self.assertEqual(m.jnt_type[joint], mujoco.mjtJoint.mjJNT_HINGE)
                native.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
                mujoco.mj_forward(m, native)
                np.testing.assert_allclose(native.xpos[body], expected[:3, 3], atol=1e-6)
                np.testing.assert_allclose(native.xmat[body].reshape(3, 3), expected[:3, :3], atol=1e-6)
                before = float(native.qpos[address])
                demo.set_tracking(1, reference=False)
                self.assertAlmostEqual(float(demo.sim.data.qpos[0, address]), before)
                for _ in range(20):
                    demo.step()
                native.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
                mujoco.mj_forward(m, native)
                self.assertGreater(abs(float(native.qpos[address]) - before), 1e-6)
                rest_world = np.asarray(h["rest_pose"])
                pivot = np.asarray(h["pivot"])
                actual_pivot = native.xpos[body] + native.xmat[body].reshape(3, 3) @ pivot
                np.testing.assert_allclose(actual_pivot, rest_world[:3, 3] + rest_world[:3, :3] @ pivot, atol=1e-6)
                damaged = dict(out, object_angle_lid=out["object_angle_lid"] + 0.1)
                with self.assertRaisesRegex(ValueError, "disagree"):
                    actor_poses(damaged, actor, 0.37)
            finally:
                demo.env.close()

    def test_separate_occluder_masks_preserve_pixel_scope(self):
        from ego_sim.validation.assembly import ignore_masks, mask_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index, column in enumerate([0, 2]):
                mask = np.zeros((3, 4), np.uint8)
                mask[:, column] = 255
                path = root / f"{index}.png"
                Image.fromarray(mask).save(path)
                paths.append(str(path))
            ignored = ignore_masks(mask_paths(paths), (3, 4))
            observed = np.ones((3, 4), bool)
            predicted = observed.copy()
            predicted[:, 0] = False
            self.assertEqual(mask_metrics(predicted, observed, ignored)["iou"], 1.0)
            self.assertEqual(mask_metrics(predicted, observed, ignored)["observed_pixels"], 6)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                ignore_masks(mask_paths(paths), (4, 3))

    def test_moving_asset_keeps_its_source_motion_and_survives_scene_copy(self):
        from ego_sim.io import clone_config, scene_assets
        from ego_sim.motion.playback import moving_poses, poses_at
        from ego_sim.motion.reference import motion_digest
        from ego_sim.validation.assembly import observation_coverage
        from ego_sim.viewer.bundle import asset_fields

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            track = np.repeat(np.eye(4)[None], 2, axis=0)
            track[1, :3, 3] = [1, 2, 3]
            data["object_pose_vessel"] = track
            np.savez(base / "clip/mjlab/episode.npz", **data)
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(
                    assets=[asset()],
                    episodes={"clip": dict(moving=[dict(name="vessel", asset="cup", trajectory="object_pose_vessel")])},
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "out")
            folder = root / "out/scene/clip/mjlab"
            model = read_json(folder / "scene.json")
            out = read_npz(folder / "episode.npz")
            self.assertEqual(model["physical_scene"]["moving_objects"][0]["name"], "vessel")
            self.assertEqual(model["physical_scene"]["static_objects"][0]["name"], "floor")
            for k in data:
                np.testing.assert_array_equal(out[k], data[k])
            np.testing.assert_allclose(
                poses_at(data["t"], moving_poses(data, "object_pose_vessel"), [0.5])[0, :3, 3], [0.5, 1, 1.5]
            )
            copied = clone_config(folder, root / "copy", [])
            self.assertTrue(all(Path(obj[field]).is_absolute() for obj, field in asset_fields(copied)))
            self.assertIn("vessel", [a.get("name") for a in scene_assets(copied)])
            self.assertFalse(observation_coverage(cfg, [])["complete"])
            self.assertTrue(observation_coverage(cfg, [dict(episode="clip", instance="vessel")])["complete"])
            digest = motion_digest(data)
            data["object_pose_vessel"][0, 0, 3] = 2
            self.assertNotEqual(digest, motion_digest(data))
            data["object_pose_vessel"][0] = np.nan
            with self.assertRaisesRegex(ValueError, "cover every"):
                moving_poses(data, "object_pose_vessel")

    def test_landmark_pose_uses_fixed_cameras_and_source_pixel_transform(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.perception.texture import source_camera_transform

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "clip/mjlab"
            folder.mkdir(parents=True)
            images = folder.parent / "capture/images"
            images.mkdir(parents=True)
            K = np.array([[260.0, 0, 192], [0, 260, 112], [0, 0, 1]])
            cameras = np.repeat(np.eye(4)[None], 2, axis=0)
            cameras[1, :3, 3] = [0.3, -0.2, 0.1]
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.1]).as_matrix()
            T[:3, 3] = [0.1, -0.1, 2]
            local = np.array([[-0.2, -0.15, 0], [0.2, -0.15, 0], [0.2, 0.15, 0], [-0.2, 0.15, 0]])
            data = dict(t=np.array([0.0, 1.0]), camera=cameras, intrinsics=K, image_size=np.array([384, 224]))
            np.savez(folder / "episode.npz", **data)
            before = cameras.copy()
            rows = []
            A = source_camera_transform((768, 432), (384, 224), "resize_pad")
            source_K = np.linalg.solve(A, K)
            for i, C in enumerate(cameras):
                Image.new("RGB", (768, 432)).save(images / f"{i:06d}.jpg")
                q = (local @ T[:3, :3].T + T[:3, 3] - C[:3, 3]) @ C[:3, :3] @ source_K.T
                rows.append(dict(frame=i, points_local=local.tolist(), pixels=(q[:, :2] / q[:, 2:]).tolist()))
            fitted, report = fit_pose(rows, folder, data, dict(replay={"source_preprocessing": "resize_pad"}))
            np.testing.assert_allclose(fitted, T, atol=1e-6)
            np.testing.assert_array_equal(cameras, before)
            self.assertLess(max(r["maximum_px"] for r in report["views"]), 1e-5)
            model = dict(
                object={"shape": "none"},
                appearance="baked_rgb",
                viewer={"distance": 2},
                replay={"source_preprocessing": "resize_pad"},
            )
            write_json(folder / "scene.json", model)
            write_json(root / "parameters.json", dict(episodes=[dict(id="clip")]))
            cfg = dict(
                baseline_scene=str(root),
                videos=[dict(id="clip")],
                assembly=dict(
                    assets=[asset()],
                    episodes={"clip": dict(static=[dict(name="support", asset="cup", pose_landmarks=rows)])},
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "assembled")
            out = root / "assembled/scene/clip/mjlab"
            placed = read_json(out / "scene.json")
            self.assertEqual(placed["appearance"], "baked_rgb")
            self.assertEqual(placed["viewer"], model["viewer"])
            np.testing.assert_allclose(placed["physical_scene"]["static_objects"][0]["position"], T[:3, 3], atol=1e-6)
            for key, value in data.items():
                np.testing.assert_array_equal(read_npz(out / "episode.npz")[key], value)
            with self.assertRaisesRegex(ValueError, "two captured"):
                fit_pose(rows[:1], folder, data, {})
            data["source_capture_t"] = np.array([0.0, 0.9])
            np.savez(folder / "episode.npz", **data)
            with self.assertRaisesRegex(ValueError, "captured frame"):
                fit_pose(rows, folder, data, dict(replay={"source_preprocessing": "resize_pad"}))

    def test_unchecked_task_objects_cannot_pass_assembly_review(self):
        from ego_sim.validation.assembly import observation_coverage

        cfg = dict(
            videos=[dict(id="clip")],
            assembly=dict(
                episodes={"clip": dict(static=[dict(name="table"), dict(name="bin")], object={"asset": "carton"})}
            ),
        )
        checked = [dict(episode="clip", instance="table")]
        result = observation_coverage(cfg, checked)
        self.assertFalse(result["complete"])
        self.assertEqual({r["instance"] for r in result["missing"]}, {"bin", "object"})
        checked.extend(dict(episode="clip", instance=k) for k in ["bin", "object"])
        self.assertTrue(observation_coverage(cfg, checked)["complete"])
        self.assertFalse(observation_coverage(cfg, [])["complete"])

    def baseline(self, root):
        base = root / "base"
        folder = base / "clip/mjlab"
        folder.mkdir(parents=True)
        data = dict(
            t=np.array([0.0, 1.0]),
            object=np.repeat(np.eye(4)[None], 2, axis=0),
            camera=np.repeat(np.eye(4)[None], 2, axis=0),
            hands=np.arange(252).reshape(2, 2, 21, 3).astype(float),
        )
        data["object"][1, :3, 3] = [0.2, 0.3, 0.4]
        data["static_box_textures"] = np.arange(192, dtype=np.uint8).reshape(1, 8, 8, 3)
        np.savez(folder / "episode.npz", **data)
        write_json(
            folder / "scene.json",
            dict(
                object={"shape": "none"},
                object_motion="video_silhouette_estimate",
                physical_scene={
                    "static_objects": [dict(name="floor", shape="box", position=[0, 0, -1], size_m=[2, 2, 0.1])]
                },
            ),
        )
        write_json(base / "parameters.json", dict(episodes=[dict(id="clip")]))
        return base, data

    def test_reusable_asset_import_preserves_local_geometry_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(dict(assets=[asset()]), root / "built")
            source = root / "built/assets/cup.npz"
            imported = dict(asset(), kind="mesh", source=str(source))
            imported.pop("parts")
            report = build(dict(assets=[imported]), root / "imported")
            self.assertEqual(sha256(source), sha256(root / "imported/assets/cup.npz"))
            self.assertEqual(report["assets"][0]["collision_parts"], 1)
            self.assertFalse((root / "built/scene").exists())

    def test_plain_mesh_import_does_not_require_fabricated_texture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build(dict(assets=[asset()]), root / "built")
            data = read_npz(root / "built/assets/cup.npz")
            data.pop("uv")
            data.pop("texture")
            source = root / "plain.npz"
            np.savez(source, **data)
            imported = dict(asset(), kind="mesh", source=str(source))
            imported.pop("parts")
            report = build(dict(assets=[imported]), root / "imported")
            self.assertFalse(report["assets"][0]["textured"])
            self.assertEqual(sha256(source), sha256(root / "imported/assets/cup.npz"))
            np.savez(source, **data, uv=np.zeros((len(data["vertices"]), 2)))
            with self.assertRaisesRegex(ValueError, "both UVs"):
                mesh_summary(source)

    def test_geometry_replacement_preserves_motion_static_instances_and_task_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            sidecar = base / "clip/mjlab/task-trajectory.npz"
            np.savez(sidecar, task_position=[[1, 2, 3]])
            motion = base / "clip/mjlab/object-motion.npz"
            np.savez(motion, source_t=[0, 1])
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(
                    assets=[asset()], viewer={}, episodes={"clip": dict(object=dict(name="cup_0", asset="cup"))}
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            build(cfg, root / "assets")
            assemble(request, root / "out", root / "assets")
            folder = root / "out/scene/clip/mjlab"
            for key, value in data.items():
                np.testing.assert_array_equal(read_npz(folder / "episode.npz")[key], value)
            self.assertEqual(sha256(folder / "task-trajectory.npz"), sha256(sidecar))
            self.assertEqual(sha256(folder / "object-motion.npz"), sha256(motion))
            scene = read_json(folder / "scene.json")
            self.assertEqual(scene["object_motion"], "video_silhouette_estimate")
            self.assertEqual(scene["physical_scene"]["static_objects"][0]["name"], "floor")
            cfg["assembly"]["episodes"]["clip"]["object"]["pose"] = np.eye(4).tolist()
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "derived contact/task"):
                assemble(request, root / "bad", root / "assets")

    def test_static_removal_is_explicit_and_unknown_names_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _ = self.baseline(root)
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(assets=[asset()], viewer={}, episodes={"clip": dict(remove_static=["floor"])}),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "out")
            self.assertEqual(
                read_json(root / "out/scene/clip/mjlab/scene.json")["physical_scene"]["static_objects"], []
            )
            cfg["assembly"]["episodes"]["clip"]["remove_static"] = ["typo"]
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "unknown static"):
                assemble(request, root / "bad")

    def test_concave_collision_is_not_silently_filled(self):
        import trimesh

        with tempfile.TemporaryDirectory() as tmp:
            mesh = trimesh.creation.torus(1, 0.2)
            p = Path(tmp) / "torus.npz"
            np.savez(
                p,
                vertices=mesh.vertices,
                faces=mesh.faces,
                uv=np.zeros((len(mesh.vertices), 2)),
                texture=np.zeros((2, 2, 3), np.uint8),
                collision_vertices_0=mesh.vertices,
                collision_faces_0=mesh.faces,
            )
            with self.assertRaisesRegex(ValueError, "closed and convex"):
                mesh_summary(p)

    def test_asset_changes_invalidate_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _ = self.baseline(root)
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip")],
                assembly=dict(assets=[asset()], viewer={}, episodes={"clip": {}}),
            )
            request = root / "request.json"
            write_json(request, cfg)
            build(cfg, root / "assets")
            cfg["assembly"]["assets"][0]["parts"][0]["size"][0] = 0.2
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "definitions changed"):
                assemble(request, root / "out", root / "assets")

    def test_mask_checks_expose_wrong_placement_and_empty_evidence(self):
        target = np.zeros((10, 10), bool)
        target[2:5, 2:5] = True
        self.assertEqual(mask_metrics(target, target)["iou"], 1)
        self.assertEqual(mask_metrics(np.roll(target, 5, axis=1), target)["iou"], 0)
        with self.assertRaisesRegex(ValueError, "No visible"):
            mask_metrics(target, target, np.ones_like(target))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            mask_metrics(target, target[:5])

    def test_image_checks_do_not_substitute_neighboring_capture_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, data = self.baseline(root)
            folder = base / "clip/mjlab"
            np.savez(folder / "episode.npz", **data, source_capture_t=[0.0, 0.8])
            self.assertEqual(source_image(folder, 0).name, "000000.jpg")
            with self.assertRaisesRegex(ValueError, "captured frame"):
                source_image(folder, 1)

    def test_scene_endpoint_does_not_require_hand_reconstruction(self):
        from ego_sim.workflow.plan import status

        with tempfile.TemporaryDirectory() as tmp:
            request = Path(tmp) / "plan.json"
            cfg = dict(
                schema="ego_sim.end_to_end.v1",
                scene_id="scene",
                endpoint="scene",
                scope="scene only",
                episodes=["clip"],
                stages=[
                    dict(id="scene", pipeline="assembly", request="missing-request.json", run="run", episodes=["clip"])
                ],
            )
            write_json(request, cfg)
            report = status(request)
            self.assertEqual(report["endpoint"], "scene")
            self.assertEqual(report["stages"][0]["state"], "request_missing")
            cfg["stages"][0]["pipeline"] = "robot_policy"
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "robot embodiment"):
                status(request)

    def test_workflow_freezes_asset_sources_and_keeps_legacy_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _ = self.baseline(root)
            photo = root / "photo"
            photo.mkdir()
            for name, value in [("inputs.json", []), ("inference.json", {})]:
                write_json(photo / name, value)
            np.savez(photo / "predictions.npz", x=[1])
            video = root / "video.mp4"
            video.write_bytes(b"synthetic video identity")
            images = base / "clip/capture/images"
            images.mkdir(parents=True)
            Image.new("RGB", (10, 10)).save(images / "000000.jpg")
            Image.new("RGB", (10, 10)).save(images / "000001.jpg")
            mask = root / "mask.png"
            Image.new("L", (10, 10), 255).save(mask)
            ignored = root / "ignored.png"
            Image.new("L", (10, 10), 0).save(ignored)
            build(dict(assets=[asset()]), root / "built")
            mesh = root / "built/assets/cup.npz"
            imported = dict(id="cup", kind="mesh", source=str(mesh), provenance="observed_fit", evidence="test")
            cfg = dict(
                schema="ego_sim.scene_workflow.v1",
                pipeline="assembly",
                scene_id="test",
                baseline_scene=str(base),
                photo_reference=str(photo),
                videos=[dict(id="clip", path=str(video), split="fit")],
                runtimes={"vision_python": sys.executable},
                assembly=dict(
                    assets=[imported],
                    episodes={
                        "clip": dict(
                            static=[dict(name="cup", asset="cup", pose_landmarks=[dict(frame=0), dict(frame=1)])]
                        )
                    },
                    observations=[
                        dict(
                            episode="clip",
                            instance="object",
                            frame=0,
                            mask="mask.png",
                            ignore_mask=["ignored.png"],
                            min_iou=0.8,
                        )
                    ],
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            normalized = normalize_request(request)
            sources = source_inputs(normalized)
            self.assertIn(str(mesh), sources)
            self.assertIn(str(mask), sources)
            self.assertIn(str(images / "000000.jpg"), sources)
            self.assertIn(str(ignored), sources)
            self.assertIn(str(images / "000001.jpg"), sources)
            initialize(request, root / "run")
            state = read_json(root / "run/workflow.json")
            self.assertEqual(catalog_for(state), ASSEMBLY_CATALOG)
            self.assertTrue((root / "run/source-snapshot/scripts/build_parametric_blender.py").exists())
            del state["catalog"]
            legacy = catalog_for(state)
            self.assertEqual(list(legacy), ["scene.assemble", "assembly.review"])
            self.assertEqual(legacy["scene.assemble"]["depends"], [])


if __name__ == "__main__":
    unittest.main()
