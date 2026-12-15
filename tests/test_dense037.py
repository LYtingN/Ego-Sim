"""Synthetic checks without depending on the private reconstruction directory."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ego_sim.worlds.cli import digest

CV = importlib.util.find_spec("cv2") is not None
SIM = CV and all(importlib.util.find_spec(key) for key in ("mujoco", "scipy", "imageio_ffmpeg"))


@unittest.skipUnless(CV, "requires OpenCV")
class TestStereo(unittest.TestCase):
    def test_ignore_missing_and_outlier(self):
        from ego_sim.worlds.stereo import consensus

        planes = np.array([[[1, 1, 1]], [[1.01, 0, 3]], [[4, 0, 4]]], dtype="f")
        depth, count = consensus(planes)
        np.testing.assert_allclose(depth, [[1.005, 0, 0]], atol=1e-6)
        np.testing.assert_array_equal(count, [[2, 0, 0]])

    def test_neighbors_exclude_rotation_and_forward_baseline(self):
        from ego_sim.worlds.stereo import neighbors

        c = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0, 0.22], [0, 0.24, 0], [0, 0.242, 0]])
        r = np.tile(np.eye(3), (len(c), 1, 1))
        self.assertEqual(set(neighbors(c, r, 0)), {1, 3})

    def test_rectified_stereo_on_textured_plane(self):
        from ego_sim.worlds.stereo import pair

        a = np.random.default_rng(4).integers(10, 245, (432, 768), dtype=np.uint8)
        b = np.roll(a, -43, axis=1)
        k = np.array([[430.0, 0, 384], [0, 430, 216], [0, 0, 1]])
        c = np.array([[0, 0, 0], [0.2, 0, 0]])
        z = pair(a, b, c, np.tile(np.eye(3), (2, 1, 1)), k, 0, 1)
        self.assertGreater((z > 0).mean(), 0.60)
        self.assertAlmostEqual(np.median(z[z > 0]), 2.0, places=2)

    def test_projection_and_free_space_veto(self):
        from ego_sim.worlds.sweep import filter_views, plane_homography

        k = np.diag([100.0, 100, 1])
        c = np.array([[0, 0, 0], [0.1, 0, 0]])
        r = np.tile(np.eye(3), (2, 1, 1))
        rot, t = plane_homography(c, r, k, 0, 1)
        np.testing.assert_allclose(rot @ [8, 1, 1] + t / 2, [3, 1, 1])
        z = np.full((2, 3, 10), 2.0, dtype="f")
        z[1, 1, 3] = 1
        n = filter_views(z, c, r, k, 0, [1])
        self.assertEqual((n[1, 8], n[0, 8], n[0, 3]), (0, 1, 0))

    def test_untextured_plane_has_no_sweep_vote(self):
        from ego_sim.worlds.sweep import sweep

        images = [np.full((18, 34), 128, "uint8") for _ in range(3)]
        c = np.zeros((3, 3))
        z = sweep(images, c, np.tile(np.eye(3), (3, 1, 1)), np.eye(3), 0, [1, 2], 16)
        self.assertFalse(z.any())


@unittest.skipUnless(SIM, "requires the world extras")
class TestTracks(unittest.TestCase):
    def test_no_palm_swap_or_mirrored_vertical(self):
        from examples.agent037.triplet import constrain

        c = np.zeros((5, 3))
        prior = c + [0, 0, -0.7]
        r = np.tile(np.eye(3), (5, 1, 1))
        for sign in (-1, 1):
            p = constrain(prior, c, r, 180, {"2": [144 + sign * 40, 40]})
            self.assertGreater(sign * p[2, 0], 0.08)
            self.assertGreater(p[2, 1], 0.08)
            self.assertLess(p[2, 2], 0)

    def test_view_balanced_plane(self):
        from examples.agent037.surfaces import surface

        ids = np.repeat(np.arange(5), [20, 20, 20, 20, 400])
        xyz = np.zeros((len(ids), 3))
        xyz[:, 2] = np.where(ids == 4, 0.813, 0.8)
        fit = surface(xyz, ids, 2, [-1, -1, 0.6], [1, 1, 1])
        self.assertAlmostEqual(fit["estimate"], 0.8)
        with self.assertRaises(ValueError):
            surface(xyz, ids * 0, 2, [-1, -1, 0.6], [1, 1, 1])

    def test_paths_bound_and_endpoint_preserved(self):
        from examples.agent037.trails import paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scene.xml").write_text("example")
            (root / "provenance.json").write_text("{}")
            (root / "cameras.json").write_text(json.dumps({f"{i:05d}.png": dict(door=i) for i in range(3)}))
            binding = {p.name: digest(p) for p in root.iterdir()}
            (root / "artifacts.json").write_text(json.dumps(binding))
            a = np.tile([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], (3, 1))
            xyz = np.arange(27).reshape(3, 3, 3)
            np.savez(root / "tracks.npz", xyz=xyz, fridge_bottle=a, henley=a, rolls=a, redpen=a)
            meta = dict(
                scene=binding["scene.xml"], cameras=binding["cameras.json"], tracks=digest(root / "tracks.npz"), fps=5
            )
            (root / "tracks.json").write_text(json.dumps(meta))
            times, interpolated, _ = paths(root, root)
            self.assertEqual(times[-1], 0.4)
            np.testing.assert_allclose(interpolated[::4], xyz)
            (root / "tracks.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                paths(root, root)

    def test_shared_viewer_assembly(self):
        from examples.agent037.exhibit import write_page

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("module", "core"):
                (root / f"three.{name}.min.js").write_text("")
            for name in ("viewer.html", "paths.html"):
                dest = root / name
                write_page({"text": "</script>"}, root, dest, name)
                html = dest.read_text()
                self.assertEqual(html.count("const renderer="), 1)
                self.assertEqual(html.count("</script>"), 1)
                self.assertNotIn("__DATA__", html)
                self.assertNotIn("__STAGE__", html)
