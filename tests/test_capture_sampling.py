import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import clone_config, clone_episode, read_npz, replace_episode, sha256, write_json
from ego_sim.workflow.capture_sampling import apply, sample_arrays, validate


class CaptureSamplingTests(unittest.TestCase):
    def arrays(self):
        pose = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
        pose[:, :3, :3] = Rotation.from_euler("z", [[0], [90], [180]], degrees=True).as_matrix()
        pose[:, 0, 3] = [0, 2, 4]
        return dict(
            t=np.array([0.0, 1.0, 2.0]),
            camera=pose,
            object=pose.copy(),
            hand_valid=np.array([[True, True], [True, False], [True, True]]),
            object_observed=np.ones(3, bool),
            intrinsics=np.eye(3),
            wrist_quat_wxyz=Rotation.from_matrix(pose[:, :3, :3]).as_quat(scalar_first=True),
            hands=np.zeros((3, 2, 21, 3)),
            image_size=np.array([16, 16]),
        )

    def test_pose_rotation_and_static_intrinsics_are_not_elementwise_mixed(self):
        raw = self.arrays()
        result = sample_arrays(raw, [0.5, 1.0, 1.5])
        np.testing.assert_allclose(result["camera"][:, 0, 3], [1, 2, 3])
        expected = Rotation.from_euler("z", [[45], [90], [135]], degrees=True).as_matrix()
        np.testing.assert_allclose(result["camera"][:, :3, :3], expected, atol=1e-14)
        np.testing.assert_allclose(
            Rotation.from_quat(result["wrist_quat_wxyz"], scalar_first=True).as_matrix(), expected, atol=1e-14
        )
        np.testing.assert_array_equal(result["intrinsics"], raw["intrinsics"])
        np.testing.assert_array_equal(result["object_observed"], [False, True, False])
        np.testing.assert_array_equal(result["hand_valid"][:, 1], [False, False, False])
        np.testing.assert_array_equal(raw["t"], [0.0, 1.0, 2.0])

    def test_missing_pose_is_not_filled_and_exact_samples_remain_exact(self):
        raw = self.arrays()
        raw["object"][1] = np.nan
        result = sample_arrays(raw, [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertTrue(np.isnan(result["object"][1:4]).all())
        np.testing.assert_array_equal(result["object"][[0, 4]], raw["object"][[0, 2]])
        for query in [[-0.001, 0.0], [1.0, 2.001], [1.0, 1.0], [np.nan]]:
            with self.assertRaises(ValueError):
                sample_arrays(raw, query)

    def fixture(self, root):
        source = root / "source/mjlab"
        source.mkdir(parents=True)
        np.savez(source / "episode.npz", **self.arrays())
        np.savez(source / "full-hand.npz", source_t=[0.5, 1.5, 2.1], source_frame=[5, 15, 21])
        write_json(source / "scene.json", dict(object={"shape": "none"}))
        images = source.parent / "capture/images"
        images.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (16, 16), "red").save(images / f"{i:06d}.jpg")
        override = root / "source-frame.png"
        Image.new("RGB", (32, 32), "blue").save(override)
        spec = dict(
            indices=[0, 1],
            images=[dict(capture_index=1, source_frame=15, source=str(override), sha256=sha256(override))],
        )
        return source, spec

    def test_clone_detaches_trajectory_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = self.fixture(root)
            original = source / "episode.npz"
            before = sha256(original), original.stat().st_mtime_ns
            dest = root / "clone/mjlab"
            clone_episode(source, dest)
            self.assertTrue((dest / "full-hand.npz").samefile(source / "full-hand.npz"))
            self.assertTrue((dest.parent / "capture").samefile(source.parent / "capture"))
            replace_episode(dest, {"t": np.array([42.0])})
            self.assertFalse((dest / "episode.npz").is_symlink())
            with self.assertRaises(ValueError):
                replace_episode(dest, self.arrays())
            np.testing.assert_array_equal(read_npz(dest / "episode.npz")["t"], [42.0])
            self.assertEqual(before, (sha256(original), original.stat().st_mtime_ns))

    def test_clone_can_omit_inherited_files_for_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = self.fixture(root)
            dest = root / "resampled/mjlab"
            clone_episode(source, dest, references=(), capture=False)
            self.assertFalse((dest / "full-hand.npz").exists())
            self.assertFalse((dest.parent / "capture").exists())
            with self.assertRaises(ValueError):
                clone_episode(source, root / "other/mjlab", references=["../source-frame.png"])

    def test_fresh_copy_preserves_source_and_passes_existing_timestamp_gate(self):
        from ego_sim.validation.assembly import source_image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, spec = self.fixture(root)
            before = sha256(source / "episode.npz")
            dest = root / "copy/mjlab"
            clone_config(source, dest, [])
            report = apply(source, dest, spec, root)
            self.assertEqual(sha256(source / "episode.npz"), before)
            self.assertFalse((dest / "episode.npz").is_symlink())
            np.testing.assert_array_equal(read_npz(dest / "episode.npz")["t"], [0.5, 1.5])
            with Image.open(source_image(dest, 1)) as image:
                self.assertEqual(image.size, (32, 32))
            self.assertTrue(source_image(dest, 0).is_symlink())
            self.assertEqual(report["source_episode_sha256"], before)
            with self.assertRaisesRegex(ValueError, "fresh clone"):
                apply(source, dest, spec, root)

    def test_rejects_outside_support_wrong_source_frame_and_changed_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, spec = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "no extrapolation"):
                validate(source, dict(indices=[0, 2]), root)
            spec["images"][0]["source_frame"] = 16
            with self.assertRaisesRegex(ValueError, "source frame differs"):
                validate(source, spec, root)
            spec["images"][0]["source_frame"] = 15
            Path(spec["images"][0]["source"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                validate(source, spec, root)


if __name__ == "__main__":
    unittest.main()
