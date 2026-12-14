import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion import pose_initialization as pose
from ego_sim.perception.texture import source_camera_transform
from ego_sim.scene_workflow import RIGID_CATALOG, RIGID_POSE_CATALOG, catalog_for, handle


class PoseInitializationTests(unittest.TestCase):
    def test_plane_alignment_recovers_scale_and_excludes_object_and_hand(self):
        K = np.array([[40.0, 0, 32], [0, 40, 24], [0, 0, 1]])
        C = np.eye(4)
        C[:3, :3] = Rotation.from_euler("y", 0.2).as_matrix()
        C[:3, 3] = [0.1, -0.2, 0.3]
        plane = dict(normal_world=[0, 0, 1], offset_m=-2)
        truth = pose.plane_depth((48, 64), K, C, plane)
        predicted = truth / 3.2
        excluded = np.zeros_like(truth, bool)
        excluded[15:35, 20:40] = True
        predicted[excluded] = 1000
        aligned, valid, report = pose.align_depth(
            predicted, np.ones_like(truth, bool), K, C, plane, np.ones_like(truth, bool), excluded, 64
        )
        self.assertAlmostEqual(report["scale"], 3.2)
        np.testing.assert_allclose(aligned[~excluded], truth[~excluded], rtol=1e-6)
        self.assertLess(report["residual_p90_m"], 1e-12)
        self.assertFalse(report["scale_measured"])

    def test_missing_support_does_not_borrow_a_scale_or_keep_depth(self):
        shape = (4, 6)
        K = np.array([[4.0, 0, 3], [0, 4, 2], [0, 0, 1]])
        aligned, valid, report = pose.align_depth(
            np.ones(shape),
            np.ones(shape, bool),
            K,
            np.eye(4),
            dict(normal_world=[0, 0, 1], offset_m=-2),
            np.zeros(shape, bool),
            np.zeros(shape, bool),
            3,
        )
        self.assertFalse(report["available"])
        self.assertNotIn("scale", report)
        self.assertFalse(valid.any())
        self.assertFalse(aligned.any())

    def test_fitted_support_projection_preserves_mesh_bounds_and_plane(self):
        from ego_sim.geometry.support_plane import project, regions

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plane = dict(normal_world=[0, 0, 1], offset_m=-2, asset_names=["table"])
            vertices = np.array([[-1.0, -1, 0], [1, -1, 0], [-1, 1, 0]])
            np.savez(root / "table.npz", vertices=vertices, faces=[[0, 1, 2]])
            scene = dict(
                physical_scene=dict(
                    static_objects=[dict(name="table", shape="mesh", asset_npz="table.npz", position=[0, 0, 2])]
                )
            )
            polygons, bindings = regions(plane, scene, root)
            self.assertEqual(bindings[str(root / "table.npz")], sha256(root / "table.npz"))
            K = np.array([[20.0, 0, 20], [0, 20, 20], [0, 0, 1]])
            mask = project((40, 40), K, np.eye(4), plane, polygons)
            self.assertTrue(mask[12, 12])
            self.assertFalse(mask[28, 28])
            self.assertFalse(mask[5, 5])
            camera = np.eye(4)
            camera[2, 3] = 3
            self.assertFalse(project((40, 40), K, camera, plane, polygons).any())
            with self.assertRaisesRegex(ValueError, "No mesh faces"):
                regions(dict(plane, offset_m=-1), scene, root)

    def test_automatic_support_covers_unlisted_frames_with_manual_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request, episode, reg, obs = self.fixture(root)
            options = cfg["rigid_motion"]["depth"]
            options["support_plane"]["polygon_world"] = [[-3, -3, 2], [3, -3, 2], [3, 3, 2], [-3, 3, 2]]
            blank = root / "blank.png"
            Image.new("L", (64, 48), 0).save(blank)
            options["support_masks"] = {"clip": [dict(index=0, mask=str(blank), sha256=sha256(blank))]}
            write_json(request, cfg)

            def frames(*a):
                return iter([(i, np.zeros((48, 64, 3), np.uint8), float(i / 20)) for i in [0, 10, 20]])

            with patch.object(pose, "source_frames", frames), patch("ego_sim.perception.depth.infer", self.fake_infer):
                report = pose.depth(request, obs, root / "depth")
            self.assertEqual([r["available"] for r in report["rows"]], [False, True, True])
            self.assertEqual(report["rows"][0]["support_source"], "manual_override")
            self.assertEqual(report["rows"][1]["support_source"], "declared_bounds_projection")
            self.assertEqual(report["rows"][1]["scale"], 2)

    def test_world_pose_and_pixel_transform_roundtrip(self):
        C = np.eye(4)
        C[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.4]).as_matrix()
        C[:3, 3] = [1, 2, 3]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", [-0.2, 0.5, 0.1]).as_matrix()
        T[:3, 3] = [1.2, 2.1, 4]
        np.testing.assert_allclose(pose.world_pose(C, np.linalg.inv(C) @ T), T, atol=1e-12)
        K = np.array([[1100.0, 0, 930], [0, 1080, 550], [0, 0, 1]])
        A = source_camera_transform((1920, 1080), (384, 224), "resize_pad")
        np.testing.assert_allclose(np.linalg.solve(A, A @ K), K, atol=1e-12)
        reflected = np.eye(4)
        reflected[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "rigid"):
            pose.world_pose(C, reflected)

    def test_catalog_is_opt_in_and_does_not_mutate_legacy_dependencies(self):
        self.assertIs(catalog_for({"pipeline": "rigid_motion"}), RIGID_CATALOG)
        selected = catalog_for({"pipeline": "rigid_motion", "rigid_motion": {"pose_fitter": "foundationpose"}})
        self.assertEqual(
            list(selected), ["rigid.observe", "rigid.depth", "rigid.track", "rigid.fit", "rigid.export", "rigid.review"]
        )
        self.assertEqual(selected["rigid.fit"]["depends"], ["rigid.observe", "rigid.track"])
        self.assertEqual(RIGID_CATALOG["rigid.fit"]["depends"], ["rigid.observe"])
        self.assertIs(catalog_for({"catalog": RIGID_CATALOG}), RIGID_CATALOG)
        with tempfile.TemporaryDirectory() as tmp:
            request = Path(tmp) / "request.json"
            write_json(request, dict(pipeline="rigid_motion", rigid_motion=dict(pose_fitter="foundationpose")))
            self.assertEqual(handle(dict(action="catalog", request=str(request))), RIGID_POSE_CATALOG)

    def test_optional_model_inventory_does_not_claim_empty_manifests_are_ready(self):
        from ego_sim.workflow.models import status

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / "present").touch()
            config = root / "configs/models.json"
            write_json(
                config,
                dict(
                    schema="ego_sim.model_stack.v1",
                    components=[
                        dict(name="default", role="test", neural=True, required_files=["present"]),
                        dict(name="optional", role="test", neural=True, required_files=[], optional=True),
                    ],
                ),
            )
            report = status(config)
            self.assertTrue(report["ready"])
            self.assertFalse(report["optional_ready"])
            self.assertTrue(report["components"][1]["inventory_pending"])

    def fixture(self, root):
        episode = root / "baseline/clip/mjlab"
        episode.mkdir(parents=True)
        reg = root / "registered/clip"
        reg.mkdir(parents=True)
        obs = root / "observations/clip"
        obs.mkdir(parents=True)
        images = reg / "capture/images"
        images.mkdir(parents=True)
        K = np.array([[40.0, 0, 32], [0, 40, 24], [0, 0, 1]])
        cameras = np.tile(np.eye(4), (3, 1, 1))
        cameras[:, 0, 3] = [0, 0.1, 0.2]
        t = np.array([0.0, 0.5, 1.0])
        frames = np.array([0, 10, 20])
        objects = cameras.copy()
        objects[:, 2, 3] = 2
        np.savez(
            episode / "episode.npz",
            t=t,
            camera=cameras,
            intrinsics=K,
            intrinsics_per_frame=[K] * 3,
            object=objects,
            image_size=[64, 48],
        )
        mesh = trimesh.creation.box(extents=[0.4, 0.4, 0.4])
        np.savez(episode / "object.npz", vertices=mesh.vertices, faces=mesh.faces)
        write_json(
            episode / "scene.json",
            dict(
                object=dict(asset_npz="object.npz", size_m=[0.4, 0.4, 0.4]),
                replay=dict(source_preprocessing="resize_pad"),
            ),
        )
        np.savez(
            reg / "registered.npz",
            t=t,
            source_frame=frames,
            intrinsics=[K] * 3,
            image_size=[64, 48],
            camera_status=["fixed"] * 3,
        )
        masks = np.zeros((3, 48, 64), bool)
        masks[:, 20:29, 28:37] = True
        np.savez(obs / "masks.npz", masks=masks, human=np.zeros_like(masks), t=t, source_frame=frames)
        write_json(
            obs.parent / "observations.json",
            dict(status="complete", episodes=[dict(id="clip", masks_sha256=sha256(obs / "masks.npz"))]),
        )
        video = root / "video.mp4"
        video.write_bytes(b"fake video")
        cp = root / "moge.pt"
        cp.write_bytes(b"fake weights")
        support = root / "support.png"
        Image.fromarray(np.full((48, 64), 255, np.uint8)).save(support)
        for i in range(3):
            Image.new("RGB", (64, 48)).save(images / f"{i:06d}.jpg")
        settings = dict(
            pose_fitter="foundationpose",
            shape_backend="mesh",
            registration=str(reg.parent),
            evaluation_indices={"clip": [1]},
            depth=dict(
                checkpoint=str(cp),
                device="cpu",
                min_support_pixels=64,
                support_plane=dict(normal_world=[0, 0, 1], offset_m=-2),
                support_masks={"clip": [dict(index=i, mask=str(support), sha256=sha256(support)) for i in range(3)]},
            ),
            foundationpose=dict(repo="unused", revision="fake", noncommercial_research_confirmed=False),
        )
        cfg = dict(
            baseline_scene=str(episode.parent.parent),
            videos=[dict(id="clip", path=str(video), sha256=sha256(video), split="fit")],
            rigid_motion=settings,
        )
        request = root / "request.json"
        write_json(request, cfg)
        return cfg, request, episode, reg, obs.parent

    def fake_infer(self, folder, output, checkpoint, **kwargs):
        output.mkdir()
        rows = []
        for row in read_json(folder / "sampling.json")["rows"]:
            p = output / f"{row['sample_index']:06d}.npz"
            np.savez(p, depth=np.ones((48, 64), np.float32), valid=np.ones((48, 64), bool))
            rows.append(dict(sample_index=row["sample_index"], file=p.name, sha256=sha256(p)))
        write_json(output / "depth.json", dict(status="complete", rows=rows))

    def test_depth_track_and_fit_contract_with_fake_models_preserves_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request, episode, reg, obs = self.fixture(root)

            def frames(*a):
                return iter([(i, np.zeros((48, 64, 3), np.uint8), float(i / 20)) for i in [0, 10, 20]])

            with patch.object(pose, "source_frames", frames), patch("ego_sim.perception.depth.infer", self.fake_infer):
                report = pose.depth(request, obs, root / "depth")
            self.assertEqual([r["held_out"] for r in report["rows"]], [False, True, True])
            self.assertTrue(all(r["scale"] == 2 for r in report["rows"]))
            calls = []

            class Estimator:
                def register(self, **kw):
                    calls.append(kw)
                    self.scores = np.array([0.85])
                    T = np.eye(4)
                    T[2, 3] = 2
                    return T

            with (
                patch.object(pose, "foundationpose_binding", return_value={"fake": True}),
                patch.object(pose, "make_estimator", return_value=Estimator()),
            ):
                pose.track(request, root / "depth", root / "tracked")
            self.assertEqual(len(calls), 1)
            seeds = pose.load_initializations(
                root / "tracked",
                request,
                obs,
                "clip",
                read_npz(reg / "registered.npz"),
                episode / "episode.npz",
                episode / "object.npz",
            )
            self.assertEqual(seeds[0, 2, 3], 2)
            self.assertTrue(np.isnan(seeds[1:]).all())
            self.assertEqual(read_json(root / "tracked/poses.json")["episodes"][0]["rows"][0]["score"], 0.85)
            # A modified mask cannot reuse a pose even if the pose file is unchanged.
            write_json(obs / "observations.json", dict(status="changed"))
            with self.assertRaisesRegex(ValueError, "different fitting inputs"):
                pose.load_initializations(
                    root / "tracked",
                    request,
                    obs,
                    "clip",
                    read_npz(reg / "registered.npz"),
                    episode / "episode.npz",
                    episode / "object.npz",
                )

    def test_license_gate_precedes_importing_foundationpose(self):
        with self.assertRaisesRegex(ValueError, "non-commercial research"):
            pose.make_estimator({"noncommercial_research_confirmed": False}, {}, Path("/tmp/not-created"))

    def test_mesh_refinement_can_select_true_pose_from_additional_seed(self):
        from ego_sim.motion.rigid import fit_mesh, mask_contour, mesh_iou

        mesh = trimesh.creation.box(extents=[0.4, 0.4, 0.4])
        K = np.array([[60.0, 0, 48], [0, 60, 48], [0, 0, 1]])
        T = np.eye(4)
        T[2, 3] = 2
        points = mesh.vertices + T[:3, 3]
        pixels = points @ K.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        mask = np.zeros((96, 96), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(pixels).astype("int32")), 1)
        contour = mask_contour(mask.astype(bool))
        allow = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        row = dict(
            mask=mask.astype(bool),
            human=np.zeros_like(mask, bool),
            camera=np.eye(4),
            K=K,
            contour=contour,
            contour_unoccluded=np.ones(len(contour), bool),
            distance=cv2.distanceTransform(1 - allow, cv2.DIST_L2, 5),
            extent=float(np.ptp(contour, axis=0).max()),
            outside_image_penalty=60,
        )
        data = dict(vertices=mesh.vertices, faces=mesh.faces)
        bad = T.copy()
        bad[0, 3] = 0.5
        _, baseline = fit_mesh(row, data, bad, settings={"max_evaluations": 1})
        fitted, iou = fit_mesh(row, data, bad, settings={"max_evaluations": 1}, extra_seeds=[T])
        self.assertGreaterEqual(iou, baseline)
        self.assertGreaterEqual(iou, mesh_iou(row, T, data))
        self.assertTrue(np.isfinite(fitted).all())


if __name__ == "__main__":
    unittest.main()
