import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion import frozen_sources as frozen
from ego_sim.motion.rigid import observation_rows


class FrozenSourceTests(unittest.TestCase):
    def fixture(self, root):
        folder = root / "clip/mjlab"
        folder.mkdir(parents=True)
        K = np.array([[40.0, 0, 32], [0, 40, 24], [0, 0, 1]])
        cameras = np.tile(np.eye(4), (3, 1, 1))
        cameras[:, 0, 3] = [0, 0.1, 0.2]
        np.savez(folder / "episode.npz", t=[0.0, 0.5, 1.0], camera=cameras, intrinsics=K, image_size=[64, 48])
        joints = np.zeros((2, 2, 21, 3))
        joints[:, :, :, 2] = 2
        joints[:, :, :, 0] = np.linspace(-0.3, 0.3, 21)
        joints[:, :, :, 1] = np.linspace(-0.2, 0.2, 21)
        np.savez(
            folder / "full-hand.npz",
            source_t=[0.25, 0.75],
            source_frame=[10, 30],
            source_valid=[[True, False]] * 2,
            source_joints_world=joints,
            source_camera_status=["fixed"] * 2,
        )
        write_json(folder / "scene.json", dict(replay=dict(source_preprocessing="resize_pad")))
        cfg = dict(
            baseline_scene=str(root),
            videos=[dict(id="clip", path="fake.mp4")],
            rigid_motion=dict(source_mode="frozen_baseline", observation_image_size=[64, 48]),
        )
        return cfg, folder

    def test_frozen_camera_and_hand_projection_without_inference_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, folder = self.fixture(Path(temp))
            before = {str(p): sha256(p) for p in folder.iterdir()}
            raw = frozen.samples(cfg, "clip")
            np.testing.assert_allclose(raw["camera"][:, 0, 3], [0.05, 0.15])
            np.testing.assert_array_equal(raw["source_frame"], [10, 30])
            box = frozen.hand_boxes(raw, 0)
            self.assertEqual(len(box), 1)
            np.testing.assert_allclose(box[0], [25, 20, 37, 28])
            obs = Path(temp) / "observations/clip"
            obs.mkdir(parents=True)
            masks = np.zeros((2, 48, 64), bool)
            masks[:, 20:30, 20:40] = True
            np.savez(
                obs / "masks.npz", masks=masks, human=np.zeros_like(masks), t=raw["t"], source_frame=raw["source_frame"]
            )
            rows, _, _ = observation_rows(cfg, "clip", obs.parent)
            np.testing.assert_allclose(rows[0]["K"], raw["intrinsics"][0])
            self.assertTrue(rows[0]["image"].endswith("clip/images/000000.jpg"))
            self.assertEqual(before, {str(p): sha256(p) for p in folder.iterdir()})

    def test_exact_decoded_ordinals_and_pts_remain_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, _ = self.fixture(root)
            output = root / "output"
            output.mkdir()

            def frames(path, indices):
                self.assertEqual(list(indices), [10, 30])
                for i in indices:
                    yield i, np.full((96, 128, 3), i, np.uint8), float(i) / 30

            with patch("ego_sim.motion.pose_initialization.source_frames", frames):
                result = frozen.prepare_images(cfg, output)
            rows = read_json(result / "images.json")["rows"]
            self.assertEqual(rows[0]["time"], 0.25)
            self.assertAlmostEqual(rows[0]["decoded_pts_s"], 1 / 3)
            self.assertEqual(rows[0]["sha256"], sha256(output / rows[0]["file"]))

    def test_outside_camera_support_requires_explicit_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, folder = self.fixture(Path(temp))
            from ego_sim.io import read_npz

            hand = read_npz(folder / "full-hand.npz")
            hand["source_t"][1] = 1.01
            np.savez(folder / "full-hand.npz", **hand)
            with self.assertRaisesRegex(ValueError, "inside camera support"):
                frozen.samples(cfg, "clip")
            cfg["rigid_motion"]["source_sample_indices"] = {"clip": [0]}
            self.assertEqual(len(frozen.samples(cfg, "clip")["t"]), 1)
            cfg["rigid_motion"]["source_sample_indices"] = {"clip": [0, 0]}
            with self.assertRaisesRegex(ValueError, "unique"):
                frozen.samples(cfg, "clip")

    def test_extra_real_frames_preserve_anchors_and_interpolate_prompt_only(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, folder = self.fixture(Path(temp))
            before = {str(p): sha256(p) for p in folder.iterdir()}
            original = frozen.samples(cfg, "clip")
            cfg["rigid_motion"]["source_frame_ordinals"] = {"clip": [10, 20, 30]}
            raw = frozen.samples(cfg, "clip")
            np.testing.assert_allclose(raw["t"], [0.25, 0.5, 0.75])
            np.testing.assert_allclose(raw["camera"][:, 0, 3], [0.05, 0.1, 0.15])
            np.testing.assert_array_equal(raw["source_sample_index"], [0, -1, 1])
            np.testing.assert_array_equal(raw["source_sample_brackets"], [[0, 0], [0, 1], [1, 1]])
            for key in ["t", "camera", "intrinsics", "hand_joints_world", "hand_valid"]:
                np.testing.assert_array_equal(raw[key][[0, 2]], original[key])
            self.assertEqual(raw["camera_status"][1], "interpolated_frozen_camera")
            self.assertFalse(raw["hand_valid"][1, 1])
            self.assertTrue(np.isnan(raw["hand_joints_world"][1, 1]).all())
            self.assertEqual(before, {str(p): sha256(p) for p in folder.iterdir()})

    def test_extra_frames_do_not_reindex_holdouts_and_bridge_existing_gap_bound(self):
        from ego_sim.motion.rigid import interpolate_objects

        with tempfile.TemporaryDirectory() as temp:
            cfg, folder = self.fixture(Path(temp))
            from ego_sim.io import read_npz

            ep = read_npz(folder / "episode.npz")
            ep["t"] = np.array([0.0, 1.0, 2.0])
            np.savez(folder / "episode.npz", **ep)
            hand = read_npz(folder / "full-hand.npz")
            hand.update(
                source_t=np.arange(6) / 3,
                source_frame=np.arange(6) * 10,
                source_valid=np.tile(hand["source_valid"][0], (6, 1)),
                source_joints_world=np.tile(hand["source_joints_world"][0], (6, 1, 1, 1)),
                source_camera_status=np.array(["fixed"] * 6),
            )
            np.savez(folder / "full-hand.npz", **hand)
            sparse = frozen.samples(cfg, "clip")
            cfg["rigid_motion"]["source_frame_ordinals"] = {"clip": [0, 10, 15, 20, 30, 40, 50]}
            dense = frozen.samples(cfg, "clip")
            for raw, available in [(sparse, False), (dense, True)]:
                np.testing.assert_array_equal(raw["source_frame"][raw["held_out"]], [20])
                poses = np.tile(np.eye(4), (len(raw["t"]), 1, 1))
                poses[raw["held_out"]] = np.nan
                result, _, _ = interpolate_objects(raw["t"], poses, np.array([2 / 3]), max_gap=0.65, sigma=0)
                self.assertEqual(bool(np.isfinite(result).all()), available)

    def test_extra_frames_reject_extrapolation_duplicates_and_ambiguous_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, _ = self.fixture(Path(temp))
            for values in [[9, 20], [10, 31], [20, 20], [20, 10], [10.0, 20.0], []]:
                cfg["rigid_motion"]["source_frame_ordinals"] = {"clip": values}
                with self.assertRaises(ValueError):
                    frozen.samples(cfg, "clip")
            cfg["rigid_motion"]["source_frame_ordinals"] = {"clip": [10, 20, 30]}
            cfg["rigid_motion"]["source_sample_indices"] = {"clip": [0, 1]}
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                frozen.samples(cfg, "clip")
            del cfg["rigid_motion"]["source_sample_indices"]
            cfg["rigid_motion"]["evaluation_indices"] = {"clip": [1]}
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                frozen.samples(cfg, "clip")

    def test_missing_hand_support_does_not_create_interpolated_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, folder = self.fixture(Path(temp))
            from ego_sim.io import read_npz

            hand = read_npz(folder / "full-hand.npz")
            hand["source_valid"][1, 0] = False
            np.savez(folder / "full-hand.npz", **hand)
            cfg["rigid_motion"]["source_frame_ordinals"] = {"clip": [10, 20, 30]}
            raw = frozen.samples(cfg, "clip")
            self.assertFalse(raw["hand_valid"][1].any())
            self.assertEqual(frozen.hand_boxes(raw, 1), [])

    def test_observe_frozen_bundle_with_mock_sam3_and_no_old_caches(self):
        import importlib.util

        if not importlib.util.find_spec("torch"):
            self.skipTest("torch not installed")
        from ego_sim.motion.observations import observe
        from ego_sim.io import read_npz

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, folder = self.fixture(root)
            video = root / "source.mp4"
            video.write_bytes(b"mock video")
            cfg["videos"][0]["path"] = str(video)
            weight = root / "sam3.pt"
            weight.write_bytes(b"mock checkpoint")
            cfg["segmentation"] = dict(backend="sam3", checkpoint=str(weight), device="cpu")
            cfg["rigid_motion"].update(
                target_label="object",
                seeds={"clip": dict(index=0, box_xyxy=[20, 15, 40, 35], observation="reviewed synthetic target")},
            )
            request = root / "request.json"
            write_json(request, cfg)
            mask = np.zeros((48, 64), bool)
            mask[15:35, 20:40] = True

            class ImageModel:
                def set_image(self, rgb):
                    pass

                def predict(self, **kwargs):
                    return mask[None], np.array([1.0]), None

            class VideoModel:
                closed = False

                def shutdown(self):
                    self.closed = True

            video_model = VideoModel()
            frames = lambda *args: iter(
                [(10, np.zeros((48, 64, 3), np.uint8), 0.3), (30, np.zeros((48, 64, 3), np.uint8), 0.9)]
            )
            before = {str(p): sha256(p) for p in folder.iterdir()}
            with (
                patch("ego_sim.motion.pose_initialization.source_frames", frames),
                patch("ego_sim.perception.segmentation.image_predictor", return_value=ImageModel()),
                patch("ego_sim.perception.sam3.video_predictor", return_value=video_model),
                patch("ego_sim.perception.sam3.track", return_value=np.stack([mask, mask])),
            ):
                report = observe(request, root / "observed")
            self.assertEqual(report["status"], "complete")
            self.assertTrue(video_model.closed)
            self.assertEqual(len(report["episodes"][0]["rgb_sha256"]), 2)
            data = read_npz(root / "observed/clip/masks.npz")
            np.testing.assert_array_equal(data["source_frame"], [10, 30])
            self.assertEqual(before, {str(p): sha256(p) for p in folder.iterdir()})
