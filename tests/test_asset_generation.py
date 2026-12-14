import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image

from ego_sim.geometry.generation import generate, geometry_digest, validate_generated_import
from ego_sim.io import read_json, sha256, write_json


class AssetGenerationTests(unittest.TestCase):
    def fixture(self, root):
        image = root / "rgb.png"
        mask = root / "mask.png"
        video = root / "source.mp4"
        Image.new("RGB", (12, 8), "white").save(image)
        Image.fromarray(np.full((8, 12), 255, np.uint8)).save(mask)
        video.write_bytes(b"video")

        def bind(p):
            return dict(path=str(p), sha256=sha256(p))

        cfg = dict(
            schema="ego_sim.asset_generation.v1",
            videos=[dict(bind(video), id="fit-a", split="fit")],
            generation=dict(
                id="object",
                seed=4,
                image=dict(bind(image), episode="fit-a", source_frame=10),
                mask=bind(mask),
                model={},
            ),
        )
        request = root / "request.json"
        write_json(request, cfg)
        return cfg, request

    def prediction(self):
        return {
            "glb": trimesh.creation.box(extents=[1, 2, 3]),
            "scale": np.array([[0.5, 0.5, 0.5]]),
            "rotation": np.array([[1, 0, 0, 0]]),
            "translation": np.array([[1, 2, 3]]),
        }

    def run_fake(self, request, out, inference=None):
        binding = dict(repo="external", revision="a" * 40, weights_sha256={}, entrypoint_sha256="b" * 64)
        with (
            patch("ego_sim.geometry.generation.model_binding", return_value=binding),
            patch(
                "ego_sim.geometry.generation.load_model", return_value=inference or (lambda *a, **kw: self.prediction())
            ),
        ):
            return generate(request, out)

    def test_raw_generation_retains_scale_and_provenance_but_cannot_be_metric_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request = self.fixture(root)
            report = self.run_fake(request, root / "generated")
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["units"], "model_units")
            self.assertEqual(report["provenance"], "completion_prior")
            self.assertEqual(report["raw_size"], [1, 2, 3])
            self.assertEqual(report["predicted_layout"]["scale"], [[0.5, 0.5, 0.5]])
            self.assertFalse(report["collision_geometry_generated"])
            self.assertEqual(report["mesh_sha256"], sha256(root / "generated/object.glb"))
            with self.assertRaisesRegex(ValueError, "uniform scale"):
                validate_generated_import(root / "generated/object.glb", {"provenance": "completion_prior"})

    def test_validation_and_evaluation_frames_cannot_generate_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request = self.fixture(root)
            for kind in ["validation", "held_out"]:
                changed = copy.deepcopy(cfg)
                if kind == "validation":
                    changed["videos"][0]["split"] = "validation"
                else:
                    changed["generation"]["image"]["held_out"] = True
                write_json(request, changed)
                with self.assertRaisesRegex(ValueError, "fitting, non-evaluation"):
                    self.run_fake(request, root / kind)
                self.assertFalse((root / kind).exists())

    def test_binary_source_pixel_masks_and_hashes_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request = self.fixture(root)
            Image.new("L", (12, 8), 128).save(root / "mask.png")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                self.run_fake(request, root / "bad-hash")
            cfg["generation"]["mask"]["sha256"] = sha256(root / "mask.png")
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "binary mask"):
                self.run_fake(request, root / "gray-mask")

    def test_generation_failure_has_a_failed_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "no exportable"):
                self.run_fake(request, root / "failed", lambda *a, **kw: {"gs": "gaussian only"})
            report = read_json(root / "failed/object.generation.json")
            self.assertEqual(report["status"], "failed")
            self.assertNotIn("mesh_sha256", report)

    def test_uniform_scale_requires_two_fit_recordings_and_exact_raw_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, request = self.fixture(root)
            b = root / "b.mp4"
            b.write_bytes(b"different recording")
            cfg["videos"].append(dict(id="fit-b", path=str(b), sha256=sha256(b), split="fit"))
            mesh = self.prediction()["glb"]
            report = dict(
                schema="ego_sim.object_scale_fit.v1",
                metres_per_unit=0.04,
                raw_geometry_sha256=geometry_digest(mesh.vertices, mesh.faces),
                observations=[
                    dict(episode=ep, source_frame=12, stationary_on_support=True, residual_m=0.002)
                    for ep in ["fit-a", "fit-b"]
                ],
            )
            scale = root / "scale.json"
            write_json(scale, report)
            cfg["generation"]["scale_fit"] = dict(path=str(scale), sha256=sha256(scale))
            write_json(request, cfg)
            result = self.run_fake(request, root / "metric")
            np.testing.assert_allclose(result["size"], [0.04, 0.08, 0.12])
            validate_generated_import(root / "metric/object.glb", {"provenance": "completion_prior"})
            with self.assertRaisesRegex(ValueError, "completion_prior"):
                validate_generated_import(root / "metric/object.glb", {"provenance": "observed_fit"})
            report["raw_geometry_sha256"] = "0" * 64
            write_json(scale, report)
            cfg["generation"]["scale_fit"]["sha256"] = sha256(scale)
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "different generated geometry"):
                self.run_fake(request, root / "wrong-geometry")
            cfg["videos"][1]["split"] = "validation"
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "Only fitting frames"):
                self.run_fake(request, root / "validation-scale")


if __name__ == "__main__":
    unittest.main()
