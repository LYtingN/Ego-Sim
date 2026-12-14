import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from ego_sim.io import read_json, sha256, validate_video_splits, write_json
from ego_sim.perception.egohsi3r import timestamped_frames
from ego_sim.perception.video import inventory
from ego_sim.workflow.bootstrap import bootstrap, check, inspection_view
from ego_sim.workflow.runtime import probe, resolve_runtimes


def make_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as writer:
        stream = writer.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 7, "uint8"), format="rgb24")
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)


def masked_photo_scene(root):
    from ego_sim.perception.fusion_views import compose_masks
    from ego_sim.perception.photos import prepare
    from ego_sim.perception.texture import resize_transform

    source = root / "photos"
    source.mkdir()
    pixels = np.full((64, 64, 3), 180, np.uint8)
    pixels[20:44, 20:44] = [255, 0, 0]
    for i in range(2):
        Image.fromarray(pixels).save(source / f"{i}.png")
    profile = root / "profile.json"
    write_json(profile, dict(mesh_min_views=2))
    scene = root / "scene"
    rows = prepare(source, scene, profile)
    y, x = np.indices((32, 32))
    K = np.array([[32.0, 0, 15.5], [0, 32.0, 15.5], [0, 0, 1.0]])
    points = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
    pred = dict(
        pts3d=np.repeat(points[None], 2, 0),
        depth_z=np.ones((2, 32, 32, 1)),
        mask=np.ones((2, 32, 32, 1), bool),
        img_no_norm=np.repeat(np.asarray(Image.fromarray(pixels).resize((32, 32)))[None] / 255, 2, 0),
        intrinsics=np.repeat(K[None], 2, 0),
        camera_poses=np.repeat(np.eye(4)[None], 2, 0),
        image_transforms=np.repeat(np.eye(3)[None], 2, 0),
        source_to_prediction_pixels=np.repeat(resize_transform((64, 64), (32, 32))[None], 2, 0),
    )
    np.savez(scene / "predictions.npz", **pred)
    folder = scene / "segmentation"
    folder.mkdir()
    write_json(folder / "sampling.json", dict(rows=rows, photo_inputs_sha256=sha256(scene / "inputs.json")))
    write_json(
        folder / "detections.json",
        dict(manual_corrections=True, views=[dict(instances=[dict(id="moving", label="object")])] * 2),
    )
    masks = np.zeros((2, 1, 64, 64), bool)
    masks[:, :, 20:44, 20:44] = True
    np.savez(folder / "instance_masks.npz", masks=masks, ids=["moving"])
    request = root / "masks.json"
    write_json(
        request,
        dict(
            segmentation=dict(
                labels=["object"], registration_exclude=["object"], fusion_exclude=["object"], dilation_px=0
            )
        ),
    )
    compose_masks(request, folder, folder)
    return scene, pred


class PublicInputsTests(unittest.TestCase):
    def test_annotated_objects_share_scene_transform_and_require_pose_coverage(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.validation.adt import object_tracks

        world = np.eye(4)
        world[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        world[:3, 3] = [1, 2, 3]
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, 3] = [0.2, 0.3, 0.4]
        poses[1, :3, :3] = Rotation.from_euler("y", 60, degrees=True).as_matrix()
        frames = [dict(t=i, object_ids=np.array([17]), object_poses=poses[i : i + 1]) for i in range(2)]
        query = np.array([0, 0.5, 1])
        objects = [dict(name="object", instance_id=17)]
        tracks = object_tracks(frames, objects, world, query)["object"]
        np.testing.assert_allclose(tracks[[0, 2]], world @ poses, atol=1e-15)
        np.testing.assert_allclose(tracks[1, :3, 3], (world @ poses)[:, :3, 3].mean(0))
        np.testing.assert_allclose(
            world[:3, :3].T @ tracks[1, :3, :3], Rotation.from_euler("y", 30, degrees=True).as_matrix(), atol=1e-15
        )
        np.testing.assert_array_equal(query, [0, 0.5, 1])
        with self.assertRaisesRegex(ValueError, "extrapolation"):
            object_tracks(frames, objects, world, [-0.1, 1])
        with self.assertRaisesRegex(ValueError, "instance"):
            object_tracks(frames, [dict(name="object", instance_id=18)], world, query)
        frames[1]["object_poses"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite rigid"):
            object_tracks(frames, objects, world, query)

    def test_adt_photo_selection_binds_source_and_selected_frame_order(self):
        from ego_sim.validation.adt import photo_selection

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            raw = root / "raw"
            raw.write_bytes(b"source")
            rows = []
            for i in range(3):
                image = capture / f"{i}.jpg"
                frame = capture / f"{i}.npz"
                image.write_bytes(bytes([i]))
                frame.write_bytes(bytes([i + 1]))
                rows.append(
                    dict(image=image.name, image_sha256=sha256(image), frame=frame.name, frame_sha256=sha256(frame))
                )
            write_json(
                capture / "capture.json",
                dict(
                    schema="ego_sim.adt_capture_output.v1",
                    rows=rows,
                    instances={"17": {}},
                    units="metres",
                    coordinate_frame="test",
                    depth_kind="publisher truth",
                    source_sha256={str(raw): sha256(raw)},
                    code_snapshot_sha256={},
                ),
            )
            request = root / "request.json"
            write_json(
                request,
                dict(schema="ego_sim.adt_photos.v1", capture="capture", frames=[2, 0], exclude_instance_ids=[17]),
            )
            selected = root / "selected.json"
            photo_selection(request, selected)
            cfg = read_json(selected)
            self.assertEqual([r["source"] for r in cfg["images"]], ["capture/2.jpg", "capture/0.jpg"])
            self.assertEqual(cfg["calibration"]["exclude_instance_ids"], [17])
            self.assertIn("raw", [r["source"] for r in cfg["calibration"]["evidence"]])
            raw.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Capture evidence changed"):
                photo_selection(request, root / "changed.json")
            self.assertFalse((root / "changed.json").exists())

    def test_calibrated_import_preserves_geometry_and_rejects_changed_depth(self):
        from ego_sim.perception.calibrated import import_views, world_transform
        from ego_sim.workflow.bootstrap import export_photo_baseline

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = []
            cameras = []
            K = np.array([[8.0, 0, 3.5], [0, 8.0, 2.5], [0, 0, 1.0]])
            for i in range(2):
                image = root / f"{i}.png"
                frame = root / f"{i}.npz"
                Image.new("RGB", (8, 6), "white").save(image)
                C = np.eye(4)
                C[:3, 3] = [i * 0.2, 1, 2]
                cameras.append(C)
                labels = np.zeros((6, 8), np.int64)
                labels[1:3, 2:4] = 17
                np.savez(
                    frame,
                    depth_z=np.full((6, 8), 2.0),
                    camera=C,
                    intrinsics=K,
                    gravity_world=[0, -9.81, 0],
                    instance_labels=labels,
                )
                images.append(
                    dict(
                        source=image.name,
                        sha256=sha256(image),
                        calibration=dict(source=frame.name, sha256=sha256(frame)),
                    )
                )
            source = root / "input.json"
            profile = root / "profile.json"
            write_json(profile, dict(mesh_min_views=2))
            write_json(
                source,
                dict(
                    schema="ego_sim.photo_inputs.v1",
                    images=images,
                    calibration=dict(
                        units="metres",
                        coordinate_frame="test world",
                        depth_kind="synthetic fixture",
                        exclude_instance_ids=[17],
                    ),
                ),
            )
            scene = root / "scene"
            import_views(source, scene, profile)
            with np.load(scene / "predictions.npz") as pred:
                np.testing.assert_array_equal(pred["camera_poses"], cameras)
                self.assertFalse(pred["mask"][:, 1:3, 2:4].any())
                self.assertTrue(pred["mask"][:, :, 0].all())
                W = world_transform(pred)
                np.testing.assert_allclose(W[:3, :3] @ [0, -9.81, 0], [0, 0, -9.81])
                np.testing.assert_allclose(pred["pts3d"][1] - pred["pts3d"][0], np.broadcast_to([0.2, 0, 0], (6, 8, 3)))
                points = pred["pts3d"][0].reshape(-1, 3)
            (scene / "mesh").mkdir()
            np.savez(scene / "mesh/surface.npz", bg_xyz=points)
            export_photo_baseline(scene, root / "baseline")
            with np.load(root / "baseline/photo-inspection/mjlab/episode.npz") as episode:
                np.testing.assert_allclose(episode["camera"], W @ np.asarray(cameras))
                self.assertTrue(np.isnan(episode["hands"]).all())
            self.assertTrue(read_json(root / "baseline/parameters.json")["metric_scale"])
            with (root / "0.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Calibrated frame changed"):
                import_views(source, root / "changed", profile)
            self.assertFalse((root / "changed").exists())
            np.testing.assert_array_equal(world_transform({})[:3, :3], [[1, 0, 0], [0, 0, 1], [0, -1, 0]])

    def test_calibrated_depth_uses_optical_z_in_the_world_frame(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.perception.calibrated import pointmap
        from ego_sim.perception.photos import validate_predictions

        K = np.array([[80.0, 0, 5], [0, 75.0, 4], [0, 0, 1.0]])
        y, x = np.indices((9, 11))
        rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
        rows = []
        for i in range(2):
            C = np.eye(4)
            C[:3, :3] = Rotation.from_euler("xy", [20, -15], degrees=True).as_matrix()
            C[:3, 3] = [1 + i * 0.1, 2, 3]
            world_rays = rays @ C[:3, :3].T
            depth = (5 - C[2, 3]) / world_rays[..., 2]
            points = pointmap(depth, C, K)
            np.testing.assert_allclose(points[..., 2], 5, atol=1e-12)
            rows.append(
                dict(
                    pts3d=points,
                    depth_z=depth[..., None],
                    intrinsics=K,
                    camera_poses=C,
                    mask=np.ones((*depth.shape, 1), bool),
                    img_no_norm=np.ones((*depth.shape, 3)),
                )
            )
        result = validate_predictions({k: np.stack([r[k] for r in rows]) for k in rows[0]})
        self.assertTrue(all(r["reprojection_p95_px"] < 1e-10 for r in result["views"]))

    def test_temporal_camera_repair_without_table_keeps_explicit_support_checks(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.geometry.camera_consistency import register, review_episode

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            write_json(base / "parameters.json", {})
            source = root / "source"
            folder = source / "clip"
            (folder / "capture").mkdir(parents=True)
            inference = root / "inference"
            frames = inference / "clip/geometry/frames"
            frames.mkdir(parents=True)
            video = root / "video.mp4"
            video.write_bytes(b"synthetic source identity")
            truth = np.repeat(np.eye(4)[None], 3, 0)
            truth[:, 0, 3] = [0, 0.1, 0.2]
            seed = truth.copy()
            seed[1, :3, :3] = Rotation.from_rotvec([0.02, -0.03, 0.04]).as_matrix()
            K = np.array([[320.0, 0, 320], [0, 320.0, 240], [0, 0, 1.0]])
            raw = dict(
                t=np.arange(3.0),
                camera=seed,
                anchor_valid=[True, False, True],
                intrinsics=[K] * 3,
                hands_camera=np.tile([0.0, 0.0, 1.0], (3, 2, 21, 1)),
                hand_scale=1.0,
                hand_valid=np.ones((3, 2), bool),
            )
            np.savez(folder / "registered.npz", **raw)
            write_json(source / "registration.json", dict(episodes=[dict(id="clip")]))
            rng = np.random.default_rng(11)
            points = rng.uniform([-0.6, -0.4, 2.0], [0.6, 0.4, 3.0], (300, 3))
            uv = []
            for i, C in enumerate(truth):
                q = (points - C[:3, 3]) @ C[:3, :3] @ K.T
                uv.append(q[:, :2] / q[:, 2:])
                np.savez(frames / f"{i:06d}.npz", t=float(i))
            audit = root / "audit"
            audit.mkdir()
            rows = []
            for a, b in [(0, 1), (1, 2), (0, 2)]:
                path = audit / f"{a}-{b}.npz"
                np.savez(path, pixels_a=uv[a], pixels_b=uv[b], K_a=K, K_b=K)
                rows.append(
                    dict(
                        episode="clip",
                        source_indices=[a, b],
                        source_times_s=[a, b],
                        correspondences=str(path),
                        correspondences_sha256=sha256(path),
                        matches=dict(source_video_sha256=sha256(video)),
                    )
                )
            write_json(audit / "review.json", dict(rows=rows))
            settings = dict(
                registration=str(source),
                evidence=str(audit),
                episodes=["clip"],
                heldout_every=5,
                track_link_px=2.0,
                split_seed=61,
                pair_weight=1000.0,
                epipolar_px=2.0,
                rotation_prior_rad=1.0,
                temporal_prior_rad=1.0,
                max_rotation_rad=0.15,
                max_seconds=10,
                max_evaluations=100,
                min_matches=30,
                min_fraction=0.8,
                min_pair_coverage=1.0,
                min_consistent_pairs=1.0,
                max_support_regression=0.02,
            )
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="clip", path=str(video), split="fit")],
                motion=dict(temporal_camera_refinement=settings, static_surface_registration=dict(enabled=False)),
            )
            output = root / "result"
            register(cfg, inference, output)
            report = review_episode(output, "clip", settings, cfg)
            self.assertTrue(report["automatic_checks_passed"])
            self.assertFalse(report["support_enabled"])
            self.assertIsNone(report["max_held_support_regression"])
            self.assertGreater(report["consistent"], report["before_consistent"])
            recovered = np.load(output / "clip/registered.npz")["camera"]
            np.testing.assert_array_equal(recovered[[0, 2]], seed[[0, 2]])
            np.testing.assert_array_equal(recovered[:, :3, 3], seed[:, :3, 3])
            np.testing.assert_array_equal(np.load(folder / "registered.npz")["camera"], seed)
            proof = read_json(output / "temporal-camera-report.json")
            for legacy in [False, True]:
                if legacy:
                    proof["episodes"][0].pop("support_enabled")
                else:
                    proof["episodes"][0]["support_enabled"] = True
                write_json(output / "temporal-camera-report.json", proof)
                report = review_episode(output, "clip", settings)
                self.assertTrue(report["support_enabled"])
                self.assertFalse(report["automatic_checks_passed"])
            cfg["motion"]["static_surface_registration"]["enabled"] = True
            with self.assertRaisesRegex(ValueError, "No planar support assets"):
                register(cfg, inference, root / "missing-table")

    def test_camera_refit_recovers_bad_epnp_seed_without_using_holdout_pixels(self):
        import cv2

        from ego_sim.geometry.registration import RegistrationConfig, solve_camera

        rng = np.random.default_rng(12)
        points = np.c_[rng.uniform(-1, 1, 100), rng.uniform(-0.6, 0.6, 100), rng.uniform(-0.001, 0.001, 100)]
        K = np.array([[400.0, 0, 400], [0, 400, 300], [0, 0, 1]])
        pixels = cv2.projectPoints(points, np.zeros(3), np.array([0.0, 0, 2]), K, None)[0][:, 0]
        held = np.arange(len(points)) % 5 == 0
        bad = (
            True,
            np.array([[0.5], [0.2], [0.1]]),
            np.array([[0.2], [0.3], [2.0]]),
            np.arange((~held).sum())[:, None],
        )
        with (
            patch("cv2.solvePnPRansac", return_value=bad),
            patch("cv2.solvePnPRefineLM", side_effect=lambda p, u, K, d, r, t: (r, t)),
        ):
            camera, report = solve_camera(points, pixels, K, np.arange(100) % 2, (800, 600), RegistrationConfig())
            self.assertTrue(report["accepted"])
            self.assertEqual(report["pose_refit"]["method"], "sqpnp_lm")
            expected = np.eye(4)
            expected[2, 3] = -2
            np.testing.assert_allclose(camera, expected, atol=1e-7)
            changed = pixels.copy()
            changed[held] += 100
            camera, failed = solve_camera(points, changed, K, np.arange(100) % 2, (800, 600), RegistrationConfig())
            self.assertIsNone(camera)
            self.assertIn("held_out_reprojection", failed["reason"])
            self.assertEqual(report["pose_refit"], failed["pose_refit"])
        with patch("cv2.solvePnP", side_effect=cv2.error("synthetic optional refit failure")):
            camera, report = solve_camera(points, pixels, K, np.arange(100) % 2, (800, 600), RegistrationConfig())
        self.assertTrue(report["accepted"])
        self.assertEqual(report["pose_refit"]["method"], "epnp_lm")
        self.assertIn("optional refit failure", report["pose_refit"]["error"])

    def test_capture_rejects_mixed_point_cloud_and_debug_mesh(self):
        import importlib.util

        if not importlib.util.find_spec("plyfile"):
            self.skipTest("Optional PLY input dependency")
        from ego_sim.validation.xperience import colored_surface

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.ply"

            def write(extra):
                path.write_text(
                    "ply\nformat ascii 1.0\nelement vertex " + str(3 + bool(extra)) + "\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                    "0 0 1 255 0 0\n1 0 1 0 255 0\n0 1 1 0 0 255\n" + extra + "3 0 1 2\n"
                )

            write("")
            mesh = colored_surface(path)
            self.assertEqual(len(mesh["bg_tri"]), 1)
            write("9 9 9 128 128 128\n")
            with self.assertRaisesRegex(ValueError, "1/4 vertices have no surface faces"):
                colored_surface(path)

    def test_capture_time_matching_keeps_missing_observations(self):
        from ego_sim.validation.xperience import matched_indices

        origin = 1787887790399999000
        times = origin + np.array([0, 33333333, 100000000], np.int64)
        queries = origin + np.array([-66666666, 0, 33334333, 66666666, 100000001], np.int64)
        indices, valid = matched_indices(times, queries)
        np.testing.assert_array_equal(indices, [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(valid, [False, True, True, False, True])
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            matched_indices(times[[0, 0]], queries)

    def test_camera_local_hand_registration_preserves_shape_and_projection(self):
        from scipy.spatial.transform import Rotation

        from ego_sim.validation.xperience import register_hand, sensor_from_body

        E = np.eye(4)
        E[:3, :3] = Rotation.from_euler("xyz", [0.1, -0.2, 0.4]).as_matrix()
        E[:3, 3] = [0.03, 0.01, 0.02]
        next_sensor = np.eye(4)
        next_sensor[:3, 3] = [0.14, 0, 0]
        sensor = sensor_from_body(dict(cam0=dict(T_c_b=E), cam1=dict(T_cn_cnm1=next_sensor)), "cam1")
        np.testing.assert_allclose(sensor, next_sensor @ E)
        camera = np.eye(4)
        camera[:3, :3] = Rotation.from_euler("xyz", [-0.2, 0.3, -0.6]).as_matrix()
        camera[:3, 3] = [3, -2, 1]
        points = np.random.default_rng(4).uniform([-0.1, -0.1, 1], [0.1, 0.1, 1.2], (21, 3))
        vertices = np.repeat(points, 2, axis=0)
        rotation = Rotation.from_euler("xyz", [0.2, 0.3, 0.1]).as_matrix()
        world, mesh, wrist, observed = register_hand(points, vertices, rotation, camera, sensor)
        projected = (world - camera[:3, 3]) @ camera[:3, :3]
        np.testing.assert_allclose(projected, observed, atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(world - world[0], axis=1), np.linalg.norm(points - points[0], axis=1), atol=1e-12
        )
        np.testing.assert_allclose(mesh[::2], world)
        np.testing.assert_allclose(wrist, camera[:3, :3] @ sensor[:3, :3] @ rotation)
        with self.assertRaisesRegex(ValueError, "rigid"):
            sensor_from_body(dict(cam0=dict(T_c_b=np.diag([2, 1, 1, 1]))), "cam0")

    def test_photo_selection_preserves_order_and_rejects_stale_sources(self):
        from ego_sim.perception.photos import input_manifest, prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "a.png", root / "b.png"]
            for p, color in zip(paths, ["red", "blue"], strict=False):
                Image.new("RGB", (16, 12), color).save(p)
            selection = root / "selection.json"
            settings = dict(
                schema="ego_sim.photo_inputs.v1",
                images=[dict(source=p.name, sha256=sha256(p)) for p in reversed(paths)],
            )
            write_json(selection, settings)
            profile = root / "profile.json"
            write_json(profile, {})
            before = {p.name: sha256(p) for p in paths}
            rows = prepare(selection, root / "prepared", profile)
            self.assertEqual([r["source"] for r in rows], [str(p) for p in reversed(paths)])
            with Image.open(root / "prepared/images/000000.png") as im:
                self.assertEqual(im.getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(before, {p.name: sha256(p) for p in paths})
            settings["images"].append(settings["images"][0])
            write_json(selection, settings)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                input_manifest(selection)
            settings["images"].pop()
            write_json(selection, settings)
            Image.new("RGB", (16, 12), "green").save(paths[0])
            with self.assertRaisesRegex(ValueError, "photo changed"):
                input_manifest(selection)

    def test_photo_export_checks_evidence_and_keeps_dependency_closure(self):
        from ego_sim.perception.photos import export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene, pred = masked_photo_scene(root)
            (scene / "mesh").mkdir()
            np.savez(
                scene / "mesh/surface.npz",
                bg_xyz=np.array([[0.0, 0, 1], [1.0, 0, 1], [0.0, 1, 1]]),
                bg_faces=np.array([[0, 1, 2]]),
                bg_rgb=np.ones((3, 3)),
            )
            (scene / "mesh/scene.glb").write_bytes(b"visual fixture")
            write_json(scene / "inference.json", dict(status="complete"))
            snapshot = root / "source-snapshot"
            snapshot.mkdir()
            (snapshot / "decoder.py").write_text("fixture")
            rows = read_json(scene / "inputs.json")
            state = dict(
                status="complete",
                inputs=[{k: r[k] for k in ("source", "sha256", "size")} for r in rows],
                code_sha256={"decoder.py": sha256(snapshot / "decoder.py")},
                profile_sha256=sha256(root / "profile.json"),
                artifacts={
                    f"scene/{p}": sha256(scene / p) for p in ["predictions.npz", "mesh/surface.npz", "mesh/scene.glb"]
                },
            )
            write_json(root / "pipeline.json", state)
            export(scene, root / "baseline")
            dependencies = read_json(root / "baseline/parameters.json")["source_sha256"]
            self.assertIn(str(snapshot / "decoder.py"), dependencies)
            self.assertIn(str(root / "pipeline.json"), dependencies)
            with np.load(root / "baseline/photo-inspection/mjlab/episode.npz") as data:
                self.assertEqual(len(data["t"]), 2)
                self.assertTrue(np.isnan(data["hands"]).all())
            (snapshot / "decoder.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                export(scene, root / "other")
            self.assertFalse((root / "other").exists())

    def test_calibrated_masks_keep_visible_scope_and_continuous_hand_bounds(self):
        from ego_sim.validation.hot3d import annotation_masks

        amodal = dict(height=2, width=3, rle=[1, 2])
        visible = dict(height=2, width=3, rle=[1, 1])
        objects = {"8": [dict(masks_amodal={"rgb": amodal}, masks_modal={"rgb": visible})]}
        mapping = np.array([[[0.0, 0.0], [1.0, 0.0], [1.2, 1.0], [1.4, 1.0]]], np.float32)
        hands = {"left": dict(boxes_amodal={"rgb": [1.3, 0.8, 2.0, 1.2]})}
        masks, foreground = annotation_masks(objects, hands, "rgb", mapping)
        np.testing.assert_array_equal(masks["8"][0], [[True, True, False, False]])
        np.testing.assert_array_equal(masks["8"][1], [[False, True, False, False]])
        np.testing.assert_array_equal(foreground, [[True, True, False, True]])

    def test_portable_event_evidence_binds_frames_and_selected_source(self):
        from ego_sim.contact.events import source_evidence
        from ego_sim.motion.task import source_files as task_sources

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = root / "frame.jpg"
            frame.write_bytes(b"observed source frame")
            path = root / "events.json"
            video = dict(id="clip", source_sequence="recording-a")
            write_json(
                path,
                dict(
                    episodes=[
                        dict(
                            id="clip",
                            source_sequence="recording-a",
                            events=dict(first_contact=dict(evidence=[dict(source="frame.jpg", sha256=sha256(frame))])),
                        )
                    ]
                ),
            )
            self.assertEqual(source_evidence(path, [video]), {path, frame})
            cfg = dict(task_trajectory=dict(events=str(path)), videos=[video])
            self.assertEqual(task_sources(cfg), {path, frame})
            with self.assertRaisesRegex(ValueError, "another source sequence"):
                source_evidence(path, [dict(video, source_sequence="recording-b")])
            frame.write_bytes(b"different frame")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                source_evidence(path, [video])
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                task_sources(cfg)

    def test_segmentation_rejects_stale_pixels_before_loading_model(self):
        from ego_sim.perception.segmentation import segment

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "images").mkdir()
            Image.new("RGB", (8, 8)).save(folder / "images/0.png")
            prompts = dict(
                image_sha256=["stale"], views=[dict(instances=[dict(id="table", points=[[2, 2]], labels=[1])])]
            )
            with self.assertRaisesRegex(ValueError, "different source images"):
                segment(folder, prompts, folder / "missing-checkpoint")

    def test_calibrated_scene_export_preserves_pose_time_and_missing_hand(self):
        from ego_sim.io import read_npz
        from ego_sim.motion.playback import hand_surface
        from ego_sim.motion.reference import ReferenceState
        from ego_sim.validation.hot3d import export_scene, snapshot_code

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root / "audit"
            images = audit / "images"
            images.mkdir(parents=True)
            n = 3
            rng = np.random.default_rng(4)
            indices = np.arange(40, 43)
            rows = []
            for i in indices:
                p = images / f"{i:06d}.jpg"
                Image.new("RGB", (32, 32)).save(p)
                rows.append(dict(index=int(i), sequence_id="source-recording", image_sha256=sha256(p)))
            C = np.repeat(np.eye(4)[None], n, 0)
            C[:, 0, 3] = [1.0, 2.0, 3.0]
            obj = C.copy()
            obj[:, 2, 3] = 4
            source = dict(
                frame_index=indices,
                timestamp_ns=np.array([100000000000, 100033333333, 100066666666]),
                camera=C,
                object=obj,
                intrinsics=np.repeat(np.eye(3)[None], n, 0),
                image_size=[32, 32],
                betas=np.zeros(10),
                joints=rng.normal(size=(n, 21, 3)).astype("float32"),
                vertices=rng.normal(size=(n, 778, 3)).astype("float32"),
                joints_camera=rng.normal(size=(n, 21, 3)).astype("float32"),
                faces=np.array([[0, 1, 2]]),
                rotations=np.tile(np.eye(3), (n, 16, 1, 1)),
                amodal_masks=np.ones((n, 32, 32), bool),
            )
            np.savez(audit / "observations.npz", **source)
            code = root / "decoder.py"
            code.write_text("version = 1\n")
            code_hash = sha256(code)
            snapshot = snapshot_code([code], audit / "source-snapshot")
            code.write_text("version = 2\n")
            write_json(
                audit / "audit.json",
                dict(
                    observations_sha256=sha256(audit / "observations.npz"),
                    source_sha256={},
                    frames=rows,
                    code_sha256={str(code): code_hash},
                    code_snapshot_sha256=snapshot,
                ),
            )
            export_scene(audit, root / "scene")
            folder = root / "scene/clip/mjlab"
            data = read_npz(folder / "episode.npz")
            hand = read_npz(folder / "full-hand.npz")
            for key in ["camera", "object"]:
                np.testing.assert_array_equal(data[key], source[key])
            np.testing.assert_array_equal(data["source_timestamp_ns"], source["timestamp_ns"])
            np.testing.assert_allclose(data["t"], [0, 1 / 30, 2 / 30], atol=1e-9)
            np.testing.assert_array_equal(data["hands"][:, 1], source["joints"])
            self.assertTrue(np.isnan(data["hands"][:, 0]).all())
            self.assertFalse(hand["source_valid"][:, 0].any())
            np.testing.assert_array_equal(hand["source_frame"], indices)
            self.assertEqual(str(hand["evidence_kind"]), "dataset_annotation")
            self.assertIsNone(ReferenceState(folder).surface)
            data["visual_left_vertices"] = rng.normal(size=(n, 788, 3)).astype("float32")
            data["visual_left_faces"] = np.array([[0, 1, 2]])
            np.savez(folder / "episode.npz", **data)
            _, _, sampled = ReferenceState(folder).sample(data["t"][1] / 2)
            vertices, faces = hand_surface(sampled, 0)
            self.assertEqual(vertices.shape, (1, 788, 3))
            self.assertEqual(hand_surface(sampled, 1)[0].shape, (1, 778, 3))
            np.testing.assert_allclose(vertices[0], data["visual_left_vertices"][:2].mean(0), atol=2e-7)
            self.assertTrue(np.isnan(sampled["hands"][:, 0]).all())
            sampled["hand_vertices"][:, 0] = 0
            with self.assertRaisesRegex(ValueError, "must not replace"):
                hand_surface(sampled, 0)
            self.assertNotIn(str(code), read_json(root / "scene/parameters.json")["source_sha256"])
            Image.new("RGB", (32, 32), "red").save(images / "000040.jpg")
            with self.assertRaisesRegex(ValueError, "source image changed"):
                export_scene(audit, root / "changed")
            Path(next(iter(snapshot))).write_text("changed snapshot")
            with self.assertRaisesRegex(ValueError, "audit inputs changed"):
                export_scene(audit, root / "stale")
            self.assertFalse((root / "stale").exists())

    def test_hot3d_masks_keep_one_based_runs_and_reject_out_of_bounds(self):
        from ego_sim.validation.hot3d import decode_mask

        np.testing.assert_array_equal(decode_mask(dict(height=2, width=3, rle=[1, 2, 6, 1])), [[1, 1, 0], [0, 0, 1]])
        for runs in [[0, 1], [6, 2], [1]]:
            with self.assertRaises(ValueError):
                decode_mask(dict(height=2, width=3, rle=runs))

    def test_calibrated_rectification_preserves_pixel_centers(self):
        from ego_sim.validation.hot3d import rectification

        class Pinhole:
            width, height = 8, 6
            f, c = (10.0, 10.0), (3.5, 2.5)

            def eye_to_window(self, p):
                return p[:, :2] / p[:, 2:] * self.f + self.c

        K, mapping = rectification(Pinhole(), 4)
        np.testing.assert_allclose(K, [[5, 0, 1.5], [0, 5, 1.0], [0, 0, 1]])
        y, x = np.indices((3, 4))
        np.testing.assert_allclose(mapping, np.stack([2 * x + 0.5, 2 * y + 0.5], -1))

    def test_photo_exclusions_share_source_pixels_with_camera_registration(self):
        from ego_sim.geometry.fusion_registration import reference_map
        from ego_sim.geometry.registration import RegistrationConfig
        from ego_sim.perception.photos import photo_exclusions

        with tempfile.TemporaryDirectory() as tmp:
            scene, pred = masked_photo_scene(Path(tmp))
            excluded, evidence = photo_exclusions(scene, pred)
            expected = np.zeros((2, 32, 32), bool)
            expected[:, 10:22, 10:22] = True
            np.testing.assert_array_equal(excluded, expected)
            self.assertTrue(evidence["reviewed_prompts"])
            with patch(
                "ego_sim.geometry.fusion_registration.build_map", return_value={"points": np.zeros((1, 3))}
            ) as build:
                reference_map(dict(photo_reference=str(scene)), RegistrationConfig())
            np.testing.assert_array_equal(build.call_args.kwargs["excluded"], expected)
            (scene / "segmentation/exclusion_masks.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "masks changed"):
                photo_exclusions(scene, pred)

    def test_photo_meshing_removes_foreground_without_changing_predictions(self):
        import importlib.util

        if not importlib.util.find_spec("open3d"):
            self.skipTest("Run photo meshing in the geometry runtime")
        from ego_sim.io import read_npz
        from ego_sim.perception.photos import mesh

        with tempfile.TemporaryDirectory() as tmp:
            scene, _ = masked_photo_scene(Path(tmp))
            before = sha256(scene / "predictions.npz")
            mesh(scene, texture_max_size=64)
            surface = read_npz(scene / "mesh/surface.npz")
            centers = surface["bg_xyz"][surface["bg_tri"]].mean(1)
            self.assertGreater(len(centers), 100)
            self.assertFalse(np.any((np.abs(centers[:, :2]) < 0.12).all(1)))
            self.assertEqual(before, sha256(scene / "predictions.npz"))
            self.assertTrue(read_json(scene / "mesh/mesh.json")["photo_exclusions"]["reviewed_prompts"])

    def test_motion_export_carries_model_pixels_into_source_rgb_playback(self):
        from ego_sim.io import read_npz
        from ego_sim.motion.three_point import export
        from ego_sim.perception.texture import source_camera_transform

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            folder = base / "clip/mjlab"
            folder.mkdir(parents=True)
            write_json(base / "parameters.json", dict(episodes=[dict(id="clip")]))
            write_json(
                folder / "scene.json",
                dict(
                    physical_scene={"static_objects": []},
                    background_asset_npz="background.npz",
                    replay={"source_preprocessing": "resize"},
                    provenance={},
                ),
            )
            np.savez(folder / "episode.npz", top_rgb=[0, 0, 0], static_box_textures=[])
            registration = root / "registered"
            (registration / "clip").mkdir(parents=True)
            write_json(registration / "registration.json", dict(episodes=[dict(id="clip", status="registered")]))
            filtered = root / "filtered"
            (filtered / "clip").mkdir(parents=True)
            t = np.array([48.0, 48.5])
            camera = np.repeat(np.eye(4)[None], 2, axis=0)
            xyz = np.zeros((2, 3, 3))
            xyz[:, :, 2] = 1.0
            np.savez(
                filtered / "clip/three-point.npz", t=t, camera=camera, xyz=xyz, hand_status=np.full((2, 2), "observed")
            )
            (filtered / "clip/three-point.csv").write_text("t_s\n48\n48.5\n")
            K = np.repeat(np.array([[240.0, 0, 192.0], [0, 240.0, 112.0], [0, 0, 1.0]])[None], 2, axis=0)
            request = root / "request.json"
            write_json(
                request,
                dict(
                    baseline_scene=str(base),
                    videos=[dict(id="clip", path="source.mp4", split="fit")],
                    motion={"object_mode": "omit"},
                ),
            )
            for refined in [False, True]:
                np.savez(
                    registration / "clip/registered.npz",
                    t=t,
                    intrinsics=K,
                    image_size=[384, 224],
                    intrinsics_refined=refined,
                )
                output = root / f"export-{refined}"
                export(request, registration, filtered, output)
                scene = read_json(output / "clip/mjlab/scene.json")
                data = read_npz(output / "clip/mjlab/episode.npz")
                A = source_camera_transform((1280, 720), data["image_size"], scene["replay"]["source_preprocessing"])
                np.testing.assert_allclose(A @ np.array([639.5, 359.5, 1.0]), [191.5, 111.5, 1.0])
                np.testing.assert_array_equal(data["camera"], camera)
                np.testing.assert_array_equal(data["intrinsics_per_frame"], K)
                np.testing.assert_array_equal(data["three_point_xyz"], xyz)

    def test_full_hand_review_reaches_gallery_and_rejects_changed_evidence(self):
        from ego_sim.viewer.gallery import prepare, write_page

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            folder = scene / "clip/mjlab"
            folder.mkdir(parents=True)
            write_json(scene / "parameters.json", dict(episodes=[dict(id="clip")]))
            write_json(folder / "scene.json", dict(object={"shape": "none"}, physical_scene={"static_objects": []}))
            np.savez(folder / "episode.npz", t=[0.0, 1.0], object=np.repeat(np.eye(4)[None], 2, axis=0))
            np.savez(folder / "full-hand.npz", t=[0.0, 1.0])
            review = root / "review"
            (review / "clip").mkdir(parents=True)
            comparison = review / "clip/native-comparison.jpg"
            Image.new("RGB", (64, 64)).save(comparison)
            write_json(
                review / "review.json",
                dict(
                    schema="ego_sim.full_hand_review.v1",
                    episodes=[
                        dict(
                            id="clip",
                            sha256=sha256(folder / "full-hand.npz"),
                            comparison_sha256=sha256(comparison),
                            automatic_checks_passed=True,
                        )
                    ],
                ),
            )
            request = root / "gallery.json"
            write_json(
                request,
                dict(schema="ego_sim.reference_gallery.v1", scene=str(scene), review=str(review / "review.json")),
            )
            prepare(request, root / "preview")
            row = read_json(root / "preview/gallery.json")["episodes"][0]
            self.assertEqual(row["reference_kind"], "full_hand")
            self.assertFalse(row["full_hand_corrected"])
            self.assertEqual(row["review_scope"], "ego_sim.full_hand_review.v1")
            (root / "preview/movies").mkdir()
            write_json(root / "preview/movies/clip.json", {})
            write_page(root / "preview")
            self.assertIn("未执行手物接触修复", (root / "preview/index.html").read_text())
            comparison.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "comparison changed"):
                prepare(request, root / "invalid")
            self.assertFalse((root / "invalid").exists())

    def test_photo_overview_stays_on_the_observed_side_of_the_surface(self):
        from scipy.spatial.transform import Rotation

        try:
            import mujoco
        except ImportError:
            self.skipTest("Run this native camera check in the simulation runtime")
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        scene = mujoco.MjvScene(model, maxgeom=10)
        native = mujoco.MjvCamera()
        native.type = mujoco.mjtCamera.mjCAMERA_FREE
        points = np.array([[-1.0, -1.0, 2.0], [1.0, 1.0, 2.0]])
        for angles in [[0, 0, 0], [70, 110, -20], [-40, 50, 140]]:
            R = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            camera = np.eye(4)
            camera[:3, :3] = R
            camera[:3, 3] = [3.0, -2.0, 1.0]
            transformed = points @ R.T + camera[:3, 3]
            view = inspection_view(transformed, camera)
            for key, value in view.items():
                setattr(native, key, value)
            mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, native, mujoco.mjtCatBit.mjCAT_ALL, scene)
            direction = np.mean([c.pos for c in scene.camera], axis=0) - view["lookat"]
            direction /= np.linalg.norm(direction)
            expected = camera[:3, 3] - view["lookat"]
            expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(direction, expected, atol=1e-6)

    def test_native_source_projection_ignores_smoothed_head_and_honors_mount(self):
        import importlib.util

        if not importlib.util.find_spec("mjlab"):
            self.skipTest("Run this native camera check in the simulation runtime")
        from dataclasses import replace

        import mujoco
        from mjlab.viewer.offscreen_renderer import OffscreenRenderer
        from scipy.spatial.transform import Rotation

        from ego_sim.viewer.rendering import update_camera
        from ego_sim.viewer.simulation import RigidEpisode

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cameras = np.repeat(np.eye(4)[None], 2, axis=0)
            cameras[1, :3, :3] = Rotation.from_euler("xyz", [0.3, -0.5, 0.7]).as_matrix()
            cameras[1, :3, 3] = [0.8, -0.3, 1.2]
            head = cameras.copy()
            head[:, :3, 3] += [0.2, -0.1, 0.05]
            mount = np.eye(4)
            mount[:3, :3] = Rotation.from_euler("xyz", [-0.2, 0.3, 0.1]).as_matrix()
            mount[:3, 3] = [0.07, 0.03, -0.04]
            K = np.array([[[160, 0, 92], [0, 145, 55], [0, 0, 1]], [[170, 0, 108], [0, 155, 63], [0, 0, 1]]], float)
            np.savez(
                root / "episode.npz",
                t=[0.0, 1.0],
                camera=cameras,
                head=head,
                object=cameras,
                hands=np.full((2, 2, 21, 3), np.nan),
                top_rgb=np.zeros((256, 256, 3), np.uint8),
                image_size=[240, 120],
                intrinsics=K[0],
                intrinsics_per_frame=K,
            )
            write_json(
                root / "scene.json",
                dict(
                    object=dict(shape="none", size_m=[0.1] * 3),
                    support=dict(size_m=[1, 1]),
                    hand_tracking=False,
                    physical_scene=dict(floor_z_m=0),
                    calibrated_render_camera=True,
                    camera_from_head=mount.tolist(),
                ),
            )
            demo = RigidEpisode(root)
            renderer = None
            try:
                cfg = replace(demo.env.cfg.viewer, width=240, height=120, geom_group=(0,) * 6, site_group=(0,) * 6)
                renderer = OffscreenRenderer(demo.sim.mj_model, cfg, demo.scene)
                renderer.initialize()
                pixels = np.array([[40, 32], [130, 85], [190, 25]])
                for i, C in enumerate(cameras):
                    demo.set_tracking(i, reference=True)
                    demo.set_camera(C)
                    demo.sim.forward()
                    update_camera(renderer, demo.episode, i)
                    renderer.update(demo.sim.data, camera="head/ego")
                    from ego_sim.viewer.splats import camera_parameters

                    gs_pose, gs_K = camera_parameters(
                        mujoco.mjv_averageCamera(*renderer._renderer.scene.camera), 240, 120
                    )
                    np.testing.assert_allclose(gs_pose, C, atol=1e-6)
                    np.testing.assert_allclose(gs_K, K[i], atol=1e-4)
                    points = np.c_[pixels, np.ones(3)] @ np.linalg.inv(K[i]).T * 1.5
                    points = points @ C[:3, :3].T + C[:3, 3]
                    native = renderer._renderer.scene
                    for point, color in zip(points, np.eye(3), strict=False):
                        mujoco.mjv_initGeom(
                            native.geoms[native.ngeom],
                            mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, 0.025),
                            point,
                            np.eye(3).ravel(),
                            np.r_[color, 1.0],
                        )
                        native.ngeom += 1
                    rgb = renderer.render().astype(float)
                    for channel, pixel in enumerate(pixels):
                        mask = (rgb[..., channel] > 50) & (
                            rgb[..., channel] > 2 * np.max(np.delete(rgb, channel, axis=2), axis=2)
                        )
                        self.assertGreater(mask.sum(), 5)
                        y, x = np.nonzero(mask)
                        np.testing.assert_allclose([x.mean() + 0.5, y.mean() + 0.5], pixel, atol=1.0)
                renderer.close()
                renderer = None
                from ego_sim.geometry.camera_consistency import render_comparison

                registration = root / "registration"
                images = registration / "clip/capture/images"
                images.mkdir(parents=True)
                for i in range(2):
                    Image.new("RGB", (240, 120)).save(images / f"{i:06d}.jpg")
                after = cameras.copy()
                after[:, :3, 3] += [0.02, -0.01, 0.03]
                np.savez(registration / "clip/registered.npz", t=[0.0, 1.0], image_size=[240, 120], intrinsics=K)
                np.savez(
                    registration / "clip/temporal-camera.npz",
                    pair_indices=[[0, 1]],
                    camera_before=cameras,
                    camera_after=after,
                    intrinsics_before=K,
                    intrinsics_after=K,
                )
                observed = []
                render = OffscreenRenderer.render

                def checked_render(view):
                    pose, _ = camera_parameters(mujoco.mjv_averageCamera(*view._renderer.scene.camera), 384, 216)
                    observed.append(pose)
                    return render(view)

                with patch.object(OffscreenRenderer, "render", checked_render):
                    render_comparison(demo, registration, "clip", root / "comparison.jpg")
                np.testing.assert_allclose(observed, np.stack([cameras, after], axis=1).reshape(4, 4, 4), atol=1e-6)
                np.testing.assert_array_equal(demo.episode["head"], head)
                np.testing.assert_array_equal(demo.episode["camera"], cameras)
            finally:
                if renderer is not None:
                    renderer.close()
                demo.env.close()

    def test_nested_inventory_and_single_file_keep_distinct_source_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["left", "right"]:
                make_video(root / "videos" / name / "episode.mp4")
            result = inventory(root / "videos", root / "nested", count=3, max_size=96)
            self.assertEqual([v["file"] for v in result["videos"]], ["left/episode.mp4", "right/episode.mp4"])
            self.assertEqual(len({v["id"] for v in result["videos"]}), 2)
            result = inventory(root / "videos/left/episode.mp4", root / "single", count=3, max_size=96)
            self.assertEqual(result["videos"][0]["decoded_frames"], 30)

    def test_interval_preserves_original_timestamps_and_source_frame_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "video.mp4"
            make_video(video)
            selected, fps, stamps = timestamped_frames(video, root, 2, interval=[1.0, 1.7])
            self.assertEqual([i for i, _ in selected], [10, 12, 14, 16])
            self.assertEqual(fps, 5)
            np.testing.assert_allclose(list(stamps.values()), [1.0, 1.2, 1.4, 1.6])
            self.assertEqual(len(timestamped_frames(video, root, 10)[0]), 3)
            for interval in [[2, 1], [-1, 2], [0, float("inf")], [0, float("nan")]]:
                with self.assertRaisesRegex(ValueError, "interval_s"):
                    timestamped_frames(video, root, 2, interval=interval)

    def test_shared_runtime_is_relative_to_profile_and_preserves_venv_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            (root / "venv/bin").mkdir(parents=True)
            interpreter = root / "venv/bin/python"
            interpreter.symlink_to(sys.executable)
            profile = root / "config/runtimes.json"
            write_json(profile, {"vision_python": "../venv/bin/python"})
            cfg = {"runtimes": "config/runtimes.json"}
            actual = resolve_runtimes(cfg, root)
            self.assertEqual(actual["vision_python"], str(interpreter))
            self.assertEqual(cfg["runtime_profile"], str(profile))
            self.assertEqual(resolve_runtimes(cfg, root / "elsewhere"), actual)

    def test_split_crops_of_one_recording_are_not_independent(self):
        videos = [
            dict(path="a.mp4", split="fit", source_sequence="recording"),
            dict(path="b.mp4", split="validation", source_sequence="recording"),
        ]
        with self.assertRaisesRegex(ValueError, "source sequence"):
            validate_video_splits(videos)
        videos[1]["source_sequence"] = "independent-recording"
        validate_video_splits(videos)

    def test_runtime_probe_reports_import_failure_and_cuda_separately(self):
        imports = {"torch": {"ok": True}, "flex_gemm": {"ok": False, "error": "missing backend"}}
        reply = "EGO_RUNTIME_JSON=" + json.dumps(dict(imports=imports, cuda_available=False))
        import subprocess

        with patch(
            "ego_sim.workflow.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 0, reply, "")
        ):
            result = probe({"photo_python": "/missing/python"})
        self.assertFalse(result["ready"])
        self.assertEqual(len(result["runtimes"][0]["errors"]), 2)
        self.assertFalse(result["models_loaded"])

    def test_bootstrap_rejects_insufficient_sources_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photos").mkdir()
            (root / "video.mp4").write_bytes(b"one recording")
            for i in range(2):
                Image.new("RGB", (64, 64)).save(root / f"photos/{i}.png")
            for name in ["profile.json", "checkpoint", "segmentation", "depth"]:
                (root / name).write_text("{}")
            cfg = dict(
                schema="ego_sim.scene_bootstrap.v1",
                photos="photos",
                videos=[dict(id="only", path="video.mp4", split="fit")],
                photo=dict(profile="profile.json", checkpoint="checkpoint", repo="."),
                fusion=dict(segmentation={"checkpoint": "segmentation"}, depth={"checkpoint": "depth"}),
                runtimes={
                    key: sys.executable for key in ["vision_python", "photo_python", "sim_python", "depth_python"]
                },
            )
            request = root / "request.json"
            write_json(request, cfg)
            with patch("ego_sim.workflow.bootstrap.probe", return_value=dict(ready=True, runtimes=[])):
                result = check(request)
                self.assertFalse(result["ready"])
                self.assertTrue(any("independent validation" in x for x in result["errors"]))
                with self.assertRaisesRegex(ValueError, "preflight"):
                    bootstrap(request, root / "run")
            self.assertFalse((root / "run").exists())
            self.assertEqual(read_json(request), cfg)

    def test_candidate_bootstrap_keeps_source_split_and_inference_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "photos").mkdir()
            (root / "cache").mkdir()
            for i in range(2):
                Image.new("RGB", (32, 32)).save(root / f"photos/{i}.png")
            for name in ["profile.json", "segmentation", "depth"]:
                (root / name).write_text("{}")
            (root / "a.mp4").write_bytes(b"one recording")
            (root / "b.mp4").write_bytes(b"another recording")
            cfg = dict(
                schema="ego_sim.scene_bootstrap.v1",
                mode="candidate",
                photos="photos",
                videos=[dict(id="a", path="a.mp4", split="fit", source_sequence="a")],
                photo=dict(profile="profile.json", reuse_reference="cache"),
                fusion=dict(segmentation={"checkpoint": "segmentation"}, depth={"checkpoint": "depth"}),
                runtimes={key: sys.executable for key in ["vision_python", "sim_python", "depth_python"]},
            )
            request = root / "request.json"

            def preflight(value):
                write_json(request, value)
                with patch("ego_sim.workflow.bootstrap.probe", return_value=dict(ready=True, runtimes=[])):
                    return check(request)

            result = preflight(cfg)
            self.assertTrue(result["ready"], result["errors"])
            self.assertFalse(result["validation"]["independent_validation"])
            for change, message in [
                (dict(mode="validated"), "independent validation"),
                (dict(mode="unknown"), "mode"),
                (dict(fusion=dict(cfg["fusion"], mode="validated")), "modes must agree"),
                (dict(videos=[dict(cfg["videos"][0], split="validation")]), "fitting video"),
                (
                    dict(videos=cfg["videos"] + [dict(id="b", path="b.mp4", split="validation", source_sequence="a")]),
                    "source sequence",
                ),
                (
                    dict(videos=cfg["videos"] + [dict(id="b", path="a.mp4", split="fit", source_sequence="b")]),
                    "contents must be unique",
                ),
                (dict(photo=dict(profile="profile.json", repo=".")), "photo_python"),
            ]:
                with self.subTest(change=change):
                    result = preflight(dict(cfg, **change))
                    self.assertFalse(result["ready"])
                    self.assertTrue(any(message in e for e in result["errors"]), result["errors"])
            inherited = dict(cfg)
            inherited.pop("mode")
            inherited["fusion"] = dict(cfg["fusion"], mode="candidate")
            self.assertTrue(preflight(inherited)["ready"])

    def test_calibrated_bootstrap_reaches_candidate_workflow_without_photo_runtime(self):
        import subprocess

        from ego_sim.perception.calibrated import import_views
        from ego_sim.scene_workflow import handle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_video(root / "video.mp4")
            images = []
            K = np.array([[64.0, 0, 31.5], [0, 64.0, 31.5], [0, 0, 1.0]])
            for i in range(2):
                image = root / f"{i}.png"
                frame = root / f"{i}.npz"
                Image.new("RGB", (64, 64), "white").save(image)
                C = np.eye(4)
                C[0, 3] = i * 0.2
                np.savez(frame, depth_z=np.ones((64, 64)), camera=C, intrinsics=K, gravity_world=[0, 0, -9.81])
                images.append(
                    dict(
                        source=image.name,
                        sha256=sha256(image),
                        calibration=dict(source=frame.name, sha256=sha256(frame)),
                    )
                )
            write_json(
                root / "photos.json",
                dict(
                    schema="ego_sim.photo_inputs.v1",
                    images=images,
                    calibration=dict(units="metres", coordinate_frame="test", depth_kind="synthetic fixture"),
                ),
            )
            write_json(root / "profile.json", dict(mesh_min_views=2))
            for name in ["segmentation", "depth"]:
                (root / name).write_text("fixture")
            cfg = dict(
                schema="ego_sim.scene_bootstrap.v1",
                scene_id="test",
                mode="candidate",
                photos="photos.json",
                inventory_samples=4,
                photo=dict(backend="calibrated", profile="profile.json"),
                videos=[dict(id="clip", path="video.mp4", split="fit", background_intervals_s=[[0, 3]])],
                fusion=dict(segmentation={"checkpoint": "segmentation"}, depth={"checkpoint": "depth"}),
                runtimes={key: sys.executable for key in ["vision_python", "sim_python", "depth_python"]},
            )
            cfg["runtimes"].update(photo_python="unused-photo-python", motion_python="unused-motion-python")
            request = root / "request.json"
            write_json(request, cfg)

            def run(cmd, **kwargs):
                if cmd[2] == "ego_sim.perception.photos":
                    self.assertEqual(cmd[cmd.index("--inference-python") + 1], sys.executable)
                    scene = Path(cmd[4]) / "scene"
                    import_views(Path(cmd[3]), scene, root / "profile.json")
                    with np.load(scene / "predictions.npz") as pred:
                        points = pred["pts3d"][0].reshape(-1, 3)
                    (scene / "mesh").mkdir()
                    np.savez(scene / "mesh/surface.npz", bg_xyz=points)
                else:
                    self.assertEqual(cmd[2:4], ["ego_sim.scene_workflow", "init"])
                    handle(dict(action="init", request=cmd[5], run=cmd[7]))
                return subprocess.CompletedProcess(cmd, 0)

            with (
                patch("ego_sim.workflow.bootstrap.probe", return_value=dict(ready=True, runtimes=[])) as probe_mock,
                patch("ego_sim.workflow.bootstrap.subprocess.run", side_effect=run),
            ):
                result = bootstrap(request, root / "run")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(set(probe_mock.call_args.args[0]), {"vision_python", "depth_python", "sim_python"})
            frozen = read_json(root / "run/workflow/request.json")
            self.assertEqual(frozen["mode"], "candidate")
            self.assertEqual(frozen["videos"][0]["path"], str(root / "video.mp4"))
            state = handle(dict(action="status", run=str(root / "run/workflow")))
            self.assertEqual(state["next"], ["views.prepare"])
            self.assertFalse(any(state["delivery_claims"].values()))
            sampled = read_json(root / "run/inventory/000/sampling.json")
            np.testing.assert_allclose([r["time_s"] for r in sampled["rows"]], [0, 1, 2])
            with np.load(root / "run/baseline/photo-inspection/mjlab/episode.npz") as episode:
                np.testing.assert_allclose(episode["camera"][:, 0, 3], [0, 0.2])
                self.assertTrue(np.isnan(episode["hands"]).all())
            self.assertEqual(read_json(request), cfg)


if __name__ == "__main__":
    unittest.main()
