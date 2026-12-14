import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.geometry.scan import alignment_metrics, colored_surface, gaussian_asset, rigid
from ego_sim.io import write_json


class ScanTests(unittest.TestCase):
    def test_delivery_selects_gaussian_runtime_from_actual_scene(self):
        from ego_sim.workflow.plan import render_runtime

        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            folder = scene / "clip/mjlab"
            folder.mkdir(parents=True)
            path = folder / "scene.json"
            runtimes = dict(sim_python="native", appearance_python="cuda")
            write_json(path, {})
            self.assertEqual(render_runtime(runtimes, scene, ["clip"]), "native")
            write_json(path, dict(gaussian_asset_npz="background.npz"))
            self.assertEqual(render_runtime(runtimes, scene, ["clip"]), "cuda")
            self.assertEqual(
                render_runtime(dict(sim_python="existing-cuda-runtime"), scene, ["clip"]), "existing-cuda-runtime"
            )

    def test_rigid_alignment_exposes_outliers_and_rejects_scaling(self):
        points = np.random.default_rng(5).normal(size=(100, 3))
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.5, 1.0]).as_matrix()
        transform[:3, 3] = [1, 2, -3]
        target = points @ transform[:3, :3].T + transform[:3, 3]
        check = alignment_metrics(points, target, transform, 0.01)
        self.assertEqual(check["inlier_fraction"], 1.0)
        self.assertEqual(check["p90_m"], 0.0)
        noisy = points.copy()
        noisy[:20] += 10
        check = alignment_metrics(noisy, target, transform, 0.01)
        self.assertEqual(check["inlier_fraction"], 0.8)
        self.assertGreater(check["p90_m"], 1)
        for bad in [np.diag([0.8, 0.8, 0.8, 1]), np.diag([-1, 1, 1, 1])]:
            with self.assertRaisesRegex(ValueError, "rigid"):
                rigid(bad)

    def test_color_conversion_preserves_surface_and_rejects_invalid_values(self):
        vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        colors = np.tile([0.1, 0.2, 0.3], (4, 1))
        result = colored_surface(vertices, faces, colors)
        np.testing.assert_array_equal(result["bg_xyz"][result["bg_tri"]], vertices[faces])
        for invalid in [colors * 10, np.full_like(colors, np.nan)]:
            with self.assertRaises(ValueError):
                colored_surface(vertices, faces, invalid)

    def test_gaussian_scan_transform_keeps_shape_opacity_and_color(self):
        if not importlib.util.find_spec("plyfile"):
            self.skipTest("Optional PLY input dependency")
        from plyfile import PlyData, PlyElement

        with tempfile.TemporaryDirectory() as tmp:
            fields = [
                "x",
                "y",
                "z",
                *[f"f_dc_{i}" for i in range(3)],
                "opacity",
                *[f"scale_{i}" for i in range(3)],
                *[f"rot_{i}" for i in range(4)],
            ]
            data = np.zeros(2, dtype=[(k, "f4") for k in fields])
            data["x"] = [1, 2]
            data["rot_0"] = 1
            data["opacity"] = [-2, 1]
            for i in range(3):
                data[f"scale_{i}"] = np.log(0.02 * (i + 1))
            path = Path(tmp) / "scan.ply"
            PlyData([PlyElement.describe(data, "vertex")]).write(path)
            original = gaussian_asset(path, np.eye(4))
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
            T[:3, 3] = [2, 1, -3]
            changed = gaussian_asset(path, T)
            for key in ["scales", "opacities", "colors"]:
                np.testing.assert_array_equal(original[key], changed[key])
            np.testing.assert_allclose(changed["means"], original["means"] @ T[:3, :3].T + T[:3, 3], atol=1e-6)
            np.testing.assert_allclose(
                Rotation.from_quat(changed["quats"], scalar_first=True).as_matrix(),
                np.tile(T[:3, :3], (2, 1, 1)),
                atol=1e-6,
            )

    def test_capture_pixels_are_frozen_workflow_inputs(self):
        from ego_sim.scene_workflow import source_inputs, normalize_request

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "base/clip/mjlab"
            folder.mkdir(parents=True)
            images = folder.parent / "capture/images"
            images.mkdir(parents=True)
            video = root / "source.mp4"
            video.write_bytes(b"source")
            frame = images / "000000.jpg"
            frame.write_bytes(b"original pixels")
            write_json(root / "base/parameters.json", dict(episodes=[dict(id="clip")]))
            write_json(folder / "scene.json", dict(object=dict(shape="none")))
            poses = np.tile(np.eye(4), (2, 1, 1))
            np.savez(
                folder / "episode.npz",
                t=[0.0, 1.0],
                camera=poses,
                head=poses,
                object=poses,
                hands=np.full((2, 2, 21, 3), np.nan),
            )
            cfg = dict(
                schema="ego_sim.scene_workflow.v1",
                scene_id="test",
                pipeline="scan_registration",
                mode="candidate",
                baseline_scene=str(root / "base"),
                runtimes={},
                videos=[dict(id="clip", path=str(video), split="fit")],
                scan_registration={},
            )
            normalize_request(root / "request.json", cfg)
            before = source_inputs(cfg)
            self.assertIn(str(frame), before)
            frame.write_bytes(b"changed comparison pixels")
            after = source_inputs(cfg)
            self.assertNotEqual(before[str(frame)], after[str(frame)])


if __name__ == "__main__":
    unittest.main()
