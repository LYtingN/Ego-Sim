from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.geometry.object_reconstruction import carve, load_views, source_files
from ego_sim.geometry.parametric import build
from ego_sim.geometry.assembly import assemble
from ego_sim.validation.assembly import render_silhouette
from ego_sim.io import read_json, read_npz, write_json


class ObjectReconstructionTests(unittest.TestCase):
    def example(self, root):
        import trimesh

        base = root / "base"
        folder = base / "clip/mjlab"
        folder.mkdir(parents=True)
        images = folder.parent / "capture/images"
        images.mkdir(parents=True)
        truth = trimesh.creation.box(extents=[0.4, 0.3, 0.5])
        prior = trimesh.creation.box(extents=[0.6] * 3)
        source = root / "prior.npz"
        np.savez(
            source,
            vertices=prior.vertices,
            faces=prior.faces,
            collision_vertices_0=prior.vertices,
            collision_faces_0=prior.faces,
        )
        K = np.array([[90.0, 0, 48], [0, 90, 48], [0, 0, 1]])
        cameras = []
        poses = []
        observations = []
        local = []
        for i, position in enumerate([[0, 0, -2], [2, 0, 0], [0, 0, 2], [-2, 0, 0]]):
            C = np.eye(4)
            C[:3, 3] = position
            forward = -np.array(position, dtype=float)
            forward /= np.linalg.norm(forward)
            right = np.cross([0, 1, 0], forward)
            C[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
            local.append(C)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("z", i * 0.2).as_matrix()
            T[:3, 3] = [i * 0.1, 0, 0]
            cameras.append(T @ C)
            poses.append(T)
            mask = render_silhouette(truth.vertices, truth.faces, K, C, np.eye(4), (96, 96))
            ignore = np.zeros((96, 96), bool)
            ignore[42:48, 42:48] = True
            rgb = np.full((96, 96, 3), [30, 180, 60], np.uint8)
            rgb[ignore] = [255, 0, 0]
            Image.fromarray(rgb).save(images / f"{i:06d}.jpg", quality=100, subsampling=0)
            maskfile = root / f"mask-{i}.png"
            ignored = root / f"ignore-{i}.png"
            Image.fromarray(mask.astype("uint8") * 255).save(maskfile)
            Image.fromarray(ignore.astype("uint8") * 255).save(ignored)
            observations.append(dict(episode="clip", frame=i, mask=str(maskfile), ignore_mask=str(ignored)))
        data = dict(
            t=np.arange(4, dtype=float),
            object=np.array(poses),
            camera=np.array(cameras),
            hands=np.zeros((4, 2, 21, 3)),
            image_size=np.array([96, 96]),
            intrinsics=K,
        )
        np.savez(folder / "episode.npz", **data)
        write_json(folder / "scene.json", dict(object=dict(shape="mesh", asset_npz=str(source))))
        write_json(base / "parameters.json", dict(episodes=[dict(id="clip")]))
        asset = dict(
            id="item",
            kind="reconstruction",
            source=str(source),
            provenance="observed_fit",
            evidence="synthetic moving object",
            reconstruction=dict(resolution=24, observations=observations),
        )
        cfg = dict(
            baseline_scene=str(base),
            videos=[dict(id="clip", split="fit")],
            assembly=dict(assets=[asset], episodes={"clip": dict(object=dict(name="item", asset="item"))}),
        )
        return cfg, np.array(local), data

    def test_build_and_assemble_fit_object_frame_and_preserve_motion_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, local, data = self.example(root)
            asset = cfg["assembly"]["assets"][0]
            views = load_views(cfg, asset)
            np.testing.assert_allclose([v["C"] for v in views], local, atol=1e-12)
            build(cfg, root / "built")
            result = read_npz(root / "built/assets/item.npz")
            prior = read_npz(asset["source"])
            self.assertLess(np.ptp(result["vertices"], axis=0).prod(), np.ptp(prior["vertices"], axis=0).prod())
            for key in ["collision_vertices_0", "collision_faces_0"]:
                np.testing.assert_array_equal(result[key], prior[key])
            self.assertGreater(result["texture_observed"].sum(), 0)
            rgb = result["texture"][result["texture_observed"]]
            self.assertTrue(np.all(rgb[:, 1] > rgb[:, 0]), "Occluding red pixels must not be baked")
            columns = int(np.ceil(np.sqrt(len(result["faces"]))))
            for face in np.flatnonzero(result["texture_source_view"] >= 0):
                x, y = (face % columns) * 10, (face // columns) * 10
                if result["texture_observed"][y : y + 10, x : x + 10].any():
                    self.assertGreater(
                        result["texture"][y, x, 1],
                        result["texture"][y, x, 0],
                        "Atlas gutters must extend observed color, not gray padding",
                    )
                    break
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "assembled", root / "built")
            out = read_npz(root / "assembled/scene/clip/mjlab/episode.npz")
            for key in data:
                np.testing.assert_array_equal(out[key], data[key])
            self.assertEqual(read_json(root / "built/build.json")["assets"][0]["backend"], "object_reconstruction")

    def test_rejects_validation_duplicates_and_non_capture_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, data = self.example(root)
            asset = cfg["assembly"]["assets"][0]
            cfg["videos"][0]["split"] = "validation"
            with self.assertRaisesRegex(ValueError, "fitting episodes"):
                load_views(cfg, asset)
            cfg["videos"][0]["split"] = "fit"
            asset["reconstruction"]["observations"][1]["frame"] = 0
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_views(cfg, asset)
            asset["reconstruction"]["observations"][1]["frame"] = 1
            data["source_capture_t"] = data["t"] + 0.1
            np.savez(root / "base/clip/mjlab/episode.npz", **data)
            with self.assertRaisesRegex(ValueError, "captured frame"):
                load_views(cfg, asset)

    def test_masks_and_images_are_frozen_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _, _ = self.example(Path(tmp))
            asset = cfg["assembly"]["assets"][0]
            paths = source_files(cfg, asset)
            self.assertEqual(len(paths), 14)
            self.assertIn(Path(cfg["baseline_scene"]) / "clip/mjlab/episode.npz", paths)
            self.assertIn(Path(asset["reconstruction"]["observations"][0]["ignore_mask"]), paths)

    def test_carving_requires_two_visible_supports(self):
        v = dict(
            C=np.eye(4),
            K=np.array([[10.0, 0, 10], [0, 10, 10], [0, 0, 1]]),
            mask=np.ones((20, 20), bool),
            valid=np.ones((20, 20), bool),
        )
        with self.assertRaisesRegex(ValueError, "no supported visual hull"):
            carve([[-0.1, -0.1, 1], [0.1, 0.1, 1.2]], [v, dict(v, valid=np.zeros((20, 20), bool))], 16)


if __name__ == "__main__":
    unittest.main()
