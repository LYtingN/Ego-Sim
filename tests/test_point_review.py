"""Regression checks for sparse observations, reference playback and scene review."""

import csv
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ego_sim.motion.landmarks import Landmarks, captures, from_episode, nearest
from ego_sim.viewer.point_gallery import gallery


class TimelineTests(unittest.TestCase):
    def test_capture_times_are_independent_of_dense_indices(self):
        data = dict(
            t=np.arange(7) / 30,
            source_capture_index=np.array([3, 3, 3, 4, 4, 4, 4]),
            source_capture_t=np.array([0.0, 0.0, 0.0, 0.168, 0.168, 0.168, 0.168]),
        )
        keys, times, indices = captures(data)
        np.testing.assert_array_equal(keys, [3, 4])
        np.testing.assert_allclose(times, [0, 0.168])
        np.testing.assert_array_equal(indices, [0, 5])
        data["source_capture_t"][-1] = 0.19
        with self.assertRaises(ValueError):
            captures(data)

    def test_nearest(self):
        np.testing.assert_array_equal(nearest([0, 2, 3], [-1, 1, 2.2, 5]), [0, 0, 1, 2])
        for stamps in [[1, 1], [2, 1], [0, np.nan], []]:
            with self.assertRaises(ValueError):
                nearest(stamps, 1)

    def test_world_and_missing_palms(self):
        world = np.eye(4)
        world[:3, 3] = [1, 2, 3]
        joints = np.zeros((2, 2, 21, 3))
        joints[:, :, [5, 9, 13, 17], 1] = 2
        joints[1, 1, 13, 1] = np.nan
        points = from_episode(
            dict(
                t=np.arange(2),
                camera=np.stack([np.eye(4)] * 2),
                hands=joints,
                hand_valid=np.array([[False, True], [True, True]]),
            ),
            world,
        )
        np.testing.assert_equal(points.xyz[0, 0], [1, 2, 3])
        np.testing.assert_equal(points.xyz[0, 2], [1, 3, 3])
        np.testing.assert_equal(points.valid, [[True, False, True], [True, True, False]])
        self.assertEqual(points.summary()["right"]["missing"], 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.csv"
            points.write_csv(path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["left_x_m"], "")
            self.assertEqual(rows[1]["right_source"], "missing")
            with self.assertRaises(FileExistsError):
                points.write_csv(path)

    def test_inconsistent_missing(self):
        with self.assertRaises(ValueError):
            Landmarks([1], np.zeros((1, 3, 3)), [["camera", "missing", "observed"]])

    def test_gallery_escapes_labels(self):
        with TemporaryDirectory() as tmp:
            points = {s: dict(valid=1) for s in ("left", "right")}
            gallery(
                Path(tmp),
                [
                    dict(
                        path="test/path",
                        label="<img src=x>",
                        points=points,
                        video_frames=0,
                        samples=3,
                        captures=1,
                        coverage=0.5,
                    )
                ],
            )
            page = (Path(tmp) / "index.html").read_text()
            self.assertIn("&lt;img src=x&gt;", page)
            self.assertNotIn("<img src=x>", page)


@unittest.skipUnless(all(find_spec(k) for k in ["mujoco", "cv2", "imageio_ffmpeg"]), "requires worlds extra")
class ComparisonTests(unittest.TestCase):
    def test_world_depth(self):
        from ego_sim.worlds.episode_depth import estimate, unproject

        pose = np.eye(4)
        pose[1, 3] = 1
        d = np.array([[0.0, 2.0]])
        np.testing.assert_allclose(unproject(d, d > 0, np.eye(3), pose), [[2, 1, 2]])
        z, checks = estimate([np.ones((2, 3, 3), np.uint8)], np.array([pose]), np.eye(3))
        self.assertFalse(np.any(z) or np.any(checks))

    def test_never_mix_splits(self):
        from ego_sim.worlds.episode_depth import fit_ids

        rows = [dict(episode="aa", split="fit"), dict(episode="bb", split="validation")]
        self.assertEqual(fit_ids(dict(frames=rows)), {"aa"})
        with self.assertRaises(ValueError):
            fit_ids(dict(frames=rows + [dict(episode="aa", split="validation")]))

    def test_no_trail_over_gap_or_behind(self):
        from ego_sim.viewer.point_review import project, trails

        pts = np.full((3, 3, 3), np.nan)
        pts[0, 0] = [-0.8, 0, -1]
        pts[2, 0] = [0.8, 0, -1]
        pts[2, 1] = [0, 0, 1]
        screen = project(pts, np.zeros(3), np.eye(3), 90, 100, 100)
        self.assertTrue(np.isnan(screen[2, 1]).all())
        frame = np.zeros((100, 100, 3), np.uint8)
        trails(frame, screen)
        self.assertFalse(frame[50, 50].any())
        self.assertTrue(frame[50, 90].any())

    def test_review_guards(self):
        from ego_sim.io import write_json
        from ego_sim.viewer.point_review import review

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            doc = folder / "request.json"
            for identity, output in [("../escape", folder / "outside"), ("ok", folder / "bundle/inside")]:
                write_json(doc, [dict(id=identity, bundle="bundle")])
                with self.assertRaises(ValueError):
                    review(doc, output)
                self.assertFalse(output.exists())

    def test_environment_snapshot_and_camera_guard(self):
        from ego_sim.io import write_json
        from ego_sim.viewer.point_review import snapshot
        from ego_sim.viewer.point_scene import PointScene

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            scene = base / "episode/mjlab"
            scene.mkdir(parents=True)
            env = base / "env"
            env.mkdir()
            view = dict(scene="episode/mjlab", environment="env")
            write_json(scene / "scene.json", dict())
            np.savez(
                scene / "episode.npz", image_size=[4, 3], intrinsics_per_frame=[np.eye(3)], t=[0.0], camera=[np.eye(4)]
            )
            np.savez(env / "reference.npz", world_from_source=np.eye(4), t=[0.0], camera_gl=[np.eye(4)])
            before = snapshot(base, view)
            with self.assertRaisesRegex(ValueError, "Camera binding"):
                PointScene(scene, env)
            self.assertEqual(before, snapshot(base, view))
            (env / "scene.xml").write_text("<mujoco/>")
            self.assertNotEqual(before, snapshot(base, view))
