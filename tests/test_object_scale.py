import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.geometry.generation import geometry_digest, validate_generated_import
from ego_sim.geometry.object_scale import prepare_rows, scale_mesh, support_pose
from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion.rigid import fit_mesh, mask_contour, mesh_iou, mesh_mask


class ObjectScaleTests(unittest.TestCase):
    def fixture(self, root):
        mesh = trimesh.creation.box(extents=[0.8, 0.6, 1.2])
        raw = root / "raw.glb"
        mesh.export(raw)
        receipt = root / "raw.generation.json"
        write_json(
            receipt,
            dict(
                id="object",
                status="complete",
                units="model_units",
                provenance="completion_prior",
                mesh_sha256=sha256(raw),
                raw_geometry_sha256=geometry_digest(mesh.vertices, mesh.faces),
                reconstruction_accepted=False,
            ),
        )

        def bind(p):
            return dict(path=str(p), sha256=sha256(p))

        cfg = dict(
            schema="ego_sim.object_scale.v1",
            raw_mesh=bind(raw),
            raw_generation=bind(receipt),
            baseline_scene=str(root / "baseline"),
            videos=[],
            scale_fit=dict(
                support_plane=dict(normal_world=[0, 0, 1], offset_m=0.0),
                upright_rotation=np.eye(3).tolist(),
                observations=[],
                optimizer=dict(scale_grid_points=7, pose_maxiter=15),
            ),
        )
        K = np.array([[150.0, 0, 64], [0, 150, 64], [0, 0, 1]])
        for i, position in enumerate([[0.35, -0.65, 0.5], [-0.35, -0.75, 0.55]]):
            identity = f"fit-{i}"
            folder = root / "baseline" / identity / "mjlab"
            folder.mkdir(parents=True)
            C = np.eye(4)
            C[:3, 3] = position
            forward = np.array([0, 0, 0.06]) - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            C[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
            np.savez(folder / "episode.npz", t=[0.0, 1.0, 2.0], camera=[C] * 3, intrinsics=K, image_size=[128, 128])
            np.savez(folder / "full-hand.npz", source_t=[0.0, 1.0, 2.0], source_frame=[0, 30, 60])
            write_json(folder / "scene.json", dict(object=dict(size_m=[0.064, 0.048, 0.096])))
            video = root / f"{identity}.mp4"
            video.write_bytes(identity.encode())
            cfg["videos"].append(dict(id=identity, split="fit", **bind(video)))
            row = dict(camera=C, K=K, mask=np.zeros((128, 128), bool))
            pose = support_pose(
                mesh.vertices, 0.1, np.eye(3), cfg["scale_fit"]["support_plane"], [0.025, 0.04], 0.3 + i * 0.2
            )
            mask = mesh_mask(row, pose, dict(vertices=mesh.vertices * 0.1, faces=mesh.faces))
            mask_path = root / f"{identity}.png"
            Image.fromarray(mask.astype("uint8") * 255).save(mask_path)
            image = root / f"{identity}-rgb.png"
            Image.fromarray(np.repeat((mask * 255).astype("uint8")[..., None], 3, axis=2)).save(image)
            cfg["scale_fit"]["observations"].append(
                dict(
                    episode=identity,
                    source_frame=0,
                    time=0.0,
                    stationary_group="rest",
                    held_out=False,
                    stationary_on_support=True,
                    image=bind(image),
                    mask=bind(mask_path),
                )
            )
        return cfg, raw

    def test_scale_recovery_and_metric_asset_receipt_without_rerunning_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, raw = self.fixture(root)
            request = root / "request.json"
            write_json(request, cfg)
            before = sha256(raw)
            result = scale_mesh(request, root / "metric")
            report = read_json(root / "metric/object.scale.json")
            self.assertAlmostEqual(report["metres_per_unit"], 0.1, delta=0.005)
            self.assertGreater(report["mean_iou"], 0.9)
            self.assertAlmostEqual(report["initial_metres_per_unit"], 0.08, places=6)
            self.assertTrue(all(abs(r["support_gap_m"]) < 1e-10 for r in report["observations"]))
            self.assertEqual(len(report["observations"]), 2)
            self.assertFalse(report["metric_scale_measured"])
            self.assertEqual(sha256(raw), before)
            self.assertEqual(result["provenance"], "completion_prior")
            validate_generated_import(root / "metric/object.glb", dict(provenance="completion_prior"))
            raw.write_bytes(b"changed original mesh")
            with self.assertRaisesRegex(ValueError, "source evidence changed"):
                validate_generated_import(root / "metric/object.glb", dict(provenance="completion_prior"))

    def test_validation_holdout_alias_recordings_and_timestamp_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = self.fixture(root)
            for change in ["validation", "heldout", "stride", "alias", "time"]:
                bad = copy.deepcopy(cfg)
                row = bad["scale_fit"]["observations"][0]
                if change == "validation":
                    bad["videos"][0]["split"] = "validation"
                elif change == "heldout":
                    row["held_out"] = True
                elif change == "stride":
                    row.update(source_frame=60, time=2.0)
                elif change == "alias":
                    bad["videos"][1].update(
                        path=bad["videos"][0]["path"],
                        sha256=bad["videos"][0]["sha256"],
                        source_sequence="pretend-different",
                    )
                else:
                    row["time"] = 0.001
                with self.subTest(change=change), self.assertRaises(ValueError):
                    prepare_rows(bad, root)
            write_json(
                root / "baseline/parameters.json",
                dict(episodes=[dict(id="fit-0", split="validation"), dict(id="fit-1", split="fit")]),
            )
            with self.assertRaisesRegex(ValueError, "cannot be relabeled"):
                prepare_rows(cfg, root)

    def test_upright_rotation_and_tilted_plane_preserve_bottom_contact(self):
        vertices = trimesh.creation.box(extents=[1.0, 2.0, 3.0]).vertices
        upright = Rotation.from_euler("x", 0.5).as_matrix()
        normal = Rotation.from_euler("y", 0.3).apply([0.0, 0, 1])
        plane = dict(normal_world=normal.tolist(), offset_m=-0.7)
        pose = support_pose(vertices, 0.04, upright, plane, [0.1, -0.2], 0.8)
        world = vertices * 0.04 @ pose[:3, :3].T + pose[:3, 3]
        self.assertAlmostEqual(np.min(world @ normal + plane["offset_m"]), 0, places=12)

    def test_y_up_offset_mesh_exports_centered_z_up_and_preserves_world_poses(self):
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, raw = self.fixture(root)
            # The same shape in an offset y-up generator frame.
            upright = Rotation.from_euler("x", np.pi / 2).as_matrix()
            mesh = trimesh.creation.box(extents=[0.8, 0.6, 1.2])
            mesh.vertices = mesh.vertices @ upright + [2.0, 3.0, -1.0]
            mesh.export(raw)
            receipt = root / "raw.generation.json"
            generation = read_json(receipt)
            generation.update(mesh_sha256=sha256(raw), raw_geometry_sha256=geometry_digest(mesh.vertices, mesh.faces))
            write_json(receipt, generation)
            cfg["raw_mesh"]["sha256"] = sha256(raw)
            cfg["raw_generation"]["sha256"] = sha256(receipt)
            cfg["scale_fit"]["upright_rotation"] = upright.tolist()
            request = root / "request.json"
            write_json(request, cfg)
            result = scale_mesh(request, root / "metric")
            report = read_json(root / "metric/object.scale.json")
            asset = trimesh.load(root / "metric/object.glb", force="mesh", process=False)
            np.testing.assert_allclose(asset.bounds.mean(0), 0, atol=1e-7)
            np.testing.assert_allclose(asset.extents, [0.08, 0.06, 0.12], rtol=0.05)
            self.assertEqual(result["raw_geometry_sha256"], generation["raw_geometry_sha256"])
            original = trimesh.load(raw, force="mesh", process=False)
            S = np.asarray(report["raw_to_asset"]["matrix"])
            np.testing.assert_allclose(asset.vertices, original.vertices @ S[:3, :3].T + S[:3, 3], atol=1e-7)
            rows, _, _ = prepare_rows(cfg, root)
            data = dict(vertices=asset.vertices, faces=asset.faces)
            for row, fitted in zip(rows, report["observations"], strict=False):
                pose = np.asarray(fitted["object_to_world"])
                self.assertAlmostEqual(mesh_iou(row, pose, data), fitted["silhouette_iou"], delta=0.01)
            # A baseline centered z-up pose remains a usable original seed.
            row = rows[0]
            baseline = support_pose(
                trimesh.creation.box(extents=[0.08, 0.06, 0.12]).vertices,
                1.0,
                np.eye(3),
                cfg["scale_fit"]["support_plane"],
                [0.025, 0.04],
                0.3,
            )
            contour = mask_contour(row["mask"])
            allow = cv2.dilate(row["mask"].astype("uint8"), np.ones((3, 3), np.uint8))
            row.update(
                contour=contour,
                contour_unoccluded=np.ones(len(contour), bool),
                distance=cv2.distanceTransform(1 - allow, cv2.DIST_L2, 5),
                extent=float(np.ptp(contour, axis=0).max()),
                outside_image_penalty=60,
            )
            self.assertGreater(mesh_iou(row, baseline, data), 0.9)
            _, iou = fit_mesh(row, data, baseline, settings=dict(max_evaluations=1))
            self.assertGreater(iou, 0.9)

    def test_failed_scale_gate_never_exports_metric_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = self.fixture(root)
            cfg["rigid_motion"] = dict(min_silhouette_iou=0.72)
            request = root / "request.json"
            write_json(request, cfg)
            for name, bound, scores in [("boundary", True, [0.99, 0.99]), ("weak-view", False, [0.99, 0.71])]:
                with (
                    self.subTest(name=name),
                    patch(
                        "ego_sim.geometry.object_scale.fit_uniform_scale",
                        return_value=dict(
                            metres_per_unit=0.1,
                            scale_at_bound=bound,
                            observations=[dict(silhouette_iou=s) for s in scores],
                        ),
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "Scale fit rejected"):
                        scale_mesh(request, root / name)
                    report = read_json(root / name / "object.scale.json")
                    self.assertEqual(report["status"], "failed")
                    self.assertEqual(report["min_silhouette_iou"], 0.72)
                    self.assertFalse((root / name / "object.glb").exists())
                    self.assertFalse((root / name / "object.generation.json").exists())

    def test_source_frame_holdout_survives_middle_sample_removal(self):
        from ego_sim.motion.frozen_sources import samples

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = self.fixture(root)
            cfg["rigid_motion"] = dict(
                source_mode="frozen_baseline",
                observation_image_size=[128, 128],
                source_sample_indices={"fit-0": [0, 2]},
                evaluation_source_frames={"fit-0": [30]},
            )
            folder = root / "baseline/fit-0/mjlab"
            np.savez(
                folder / "full-hand.npz",
                source_t=[0.0, 1.0, 2.0],
                source_frame=[0, 30, 60],
                source_camera_status=["fixed"] * 3,
                source_valid=np.ones((3, 2), bool),
                source_joints_world=np.ones((3, 2, 21, 3)),
            )
            raw = samples(cfg, "fit-0")
            np.testing.assert_array_equal(raw["source_frame"], [0, 60])
            np.testing.assert_array_equal(raw["held_out"], [False, True])
            cfg["scale_fit"]["observations"][0].update(source_frame=60, time=2.0)
            with self.assertRaisesRegex(ValueError, "Held-out"):
                prepare_rows(cfg, root)
            cfg["scale_fit"]["observations"][0].update(source_frame=30, time=1.0)
            with self.assertRaisesRegex(ValueError, "Held-out"):
                prepare_rows(cfg, root)
