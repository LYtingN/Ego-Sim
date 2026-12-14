import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import trimesh

from ego_sim.geometry.collision import prepare, visual_mesh
from ego_sim.geometry.parametric import mesh_summary
from ego_sim.io import read_npz
from ego_sim.motion.pose_initialization import make_estimator


class MeshAppearanceTests(unittest.TestCase):
    def mesh(self):
        mesh = trimesh.creation.icosphere(subdivisions=0, radius=0.1)
        colors = np.zeros((len(mesh.vertices), 4), np.uint8)
        colors[:, 0] = np.arange(len(colors)) * 17
        colors[:, 1] = 91
        colors[:, 2] = 207
        colors[:, 3] = 255
        return dict(vertices=mesh.vertices, faces=mesh.faces, vertex_colors=colors)

    def coacd(self):
        return SimpleNamespace(
            set_log_level=lambda _: None,
            Mesh=lambda v, f: SimpleNamespace(vertices=v.copy(), faces=f.copy()),
            run_coacd=lambda m, **_: [(m.vertices, m.faces)],
        )

    def test_glb_import_retains_vertex_colors_and_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "colored.glb", root / "prepared.npz"
            visual_mesh(self.mesh()).export(source)
            original = trimesh.load(source, force="mesh", process=False)
            with patch.dict(sys.modules, coacd=self.coacd()):
                receipt = prepare(source, output)
            actual = read_npz(output)
            np.testing.assert_array_equal(actual["vertices"], np.asarray(original.vertices, np.float32))
            np.testing.assert_array_equal(actual["faces"], original.faces)
            np.testing.assert_array_equal(actual["vertex_colors"], original.visual.vertex_colors)
            self.assertTrue(receipt["vertex_colored"])
            self.assertFalse(receipt["textured"])
            self.assertTrue(mesh_summary(output)["vertex_colored"])

    def test_npz_repreparation_preserves_colors_and_uv_texture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = self.mesh()
            data.update(
                uv=np.linspace(0, 1, len(data["vertices"]) * 2).reshape(-1, 2),
                texture=np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3),
            )
            source, output = root / "source.npz", root / "prepared.npz"
            np.savez(source, **data)
            with patch.dict(sys.modules, coacd=self.coacd()):
                prepare(source, output, scale=2)
            actual = read_npz(output)
            for name in ["uv", "texture", "vertex_colors"]:
                np.testing.assert_array_equal(actual[name], data[name])
            np.testing.assert_array_equal(actual["vertices"], (data["vertices"] * 2).astype(np.float32))
            np.testing.assert_array_equal(actual["faces"], data["faces"])

    def test_foundationpose_receives_original_colors_or_texture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            received = []
            module = SimpleNamespace(
                __file__=str(root / "estimater.py"),
                FoundationPose=lambda **kw: received.append(kw) or kw,
                ScorePredictor=object,
                PoseRefinePredictor=object,
                dr=SimpleNamespace(RasterizeCudaContext=object),
            )
            colored = self.mesh()
            textured = {k: v for k, v in colored.items() if k != "vertex_colors"}
            textured.update(
                uv=np.linspace(0, 1, len(textured["vertices"]) * 2).reshape(-1, 2),
                texture=np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3),
            )
            options = dict(repo=str(root), noncommercial_research_confirmed=True)
            with (
                patch.object(sys, "path", list(sys.path)),
                patch("ego_sim.motion.pose_initialization.importlib.import_module", return_value=module),
            ):
                for data in [colored, textured]:
                    make_estimator(options, data, root / "debug")
            np.testing.assert_array_equal(received[0]["mesh"].visual.vertex_colors, colored["vertex_colors"])
            np.testing.assert_array_equal(received[1]["mesh"].visual.uv, textured["uv"])
            np.testing.assert_array_equal(np.asarray(received[1]["mesh"].visual.material.image), textured["texture"])
            for actual, expected in zip(received, [colored, textured], strict=False):
                np.testing.assert_array_equal(actual["model_pts"], expected["vertices"])
                np.testing.assert_array_equal(actual["mesh"].faces, expected["faces"])

    def test_invalid_appearance_is_rejected_instead_of_silently_discarded(self):
        data = self.mesh()
        with self.assertRaisesRegex(ValueError, "Vertex colors"):
            visual_mesh(dict(data, vertex_colors=data["vertex_colors"][:-1]))
        with self.assertRaisesRegex(ValueError, "Vertex colors"):
            visual_mesh(dict(data, vertex_colors=data["vertex_colors"].astype(float)))
        with self.assertRaisesRegex(ValueError, "both UVs"):
            visual_mesh(dict(data, uv=np.zeros((len(data["vertices"]), 2))))
        with self.assertRaisesRegex(ValueError, "finite vertex UVs"):
            visual_mesh(
                dict(data, uv=np.full((len(data["vertices"]), 2), np.nan), texture=np.zeros((2, 2, 3), np.uint8))
            )


if __name__ == "__main__":
    unittest.main()
