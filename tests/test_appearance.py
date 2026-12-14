import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ego_sim.geometry.appearance import depth_gaussians, reconstructs, supported_gaussians, surface_gaussians
from ego_sim.io import clone_config, write_json
from ego_sim.viewer.splats import SceneAppearance, validate_asset


class AppearanceTests(unittest.TestCase):
    def test_depth_seeding_rejects_occlusion_and_never_uses_validation(self):
        view = dict(
            pose=np.eye(4),
            K=np.array([[20.0, 0, 8], [0, 20, 8], [0, 0, 1]]),
            rgb=np.full((16, 16, 3), 0.4),
            mask=np.ones((16, 16), bool),
            depth=np.full((16, 16), 2.0),
            split="fit",
        )
        data = depth_gaussians([view, view])
        validate_asset(data)
        np.testing.assert_allclose(data["means"][:, 2], 2.0)
        other = dict(view, depth=np.full((16, 16), 1.0))
        with self.assertRaisesRegex(ValueError, "two unmasked"):
            depth_gaussians([view, other])
        with self.assertRaisesRegex(ValueError, "two unmasked"):
            depth_gaussians([view, dict(view, split="validation")])
        withheld = dict(other, split="validation", rgb=np.ones((16, 16, 3)))
        unchanged = depth_gaussians([view, view, withheld])
        for key in data:
            np.testing.assert_array_equal(data[key], unchanged[key])
        masked = dict(view, mask=np.zeros((16, 16), bool))
        with self.assertRaisesRegex(ValueError, "two unmasked"):
            depth_gaussians([view, masked])

    def test_reconstruction_is_explicit_and_legacy_default_is_unchanged(self):
        self.assertFalse(reconstructs({}))
        self.assertTrue(reconstructs(dict(mode="reconstruction")))
        with self.assertRaisesRegex(ValueError, "mode"):
            reconstructs(dict(mode="unknown"))

    def test_reconstruction_optimizes_geometry_without_mutating_input(self):
        if not importlib.util.find_spec("gsplat") or not importlib.util.find_spec("torch"):
            self.skipTest("Optional Gaussian runtime")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA Gaussian runtime required")
        from ego_sim.geometry.appearance import fit_reconstruction

        view = dict(
            pose=np.eye(4),
            K=np.array([[20.0, 0, 8], [0, 20, 8], [0, 0, 1]]),
            rgb=np.full((16, 16, 3), 0.4),
            mask=np.ones((16, 16), bool),
            depth=np.full((16, 16), 2.0),
            split="fit",
        )
        initial = depth_gaussians([view, view])
        initial["means"][:, 2] += 0.2
        original = initial["means"].copy()
        result, history = fit_reconstruction(initial, [view, view], 100)
        validate_asset(result)
        np.testing.assert_array_equal(initial["means"], original)
        self.assertLess(np.abs(result["means"][:, 2] - 2).mean(), np.abs(original[:, 2] - 2).mean())
        self.assertTrue(np.isfinite(history[-1]["loss"]))

    def test_importable_cpu_runtime_cannot_claim_gaussian_readiness(self):
        import json
        import subprocess

        from ego_sim.workflow.runtime import probe

        reply = "EGO_RUNTIME_JSON=" + json.dumps(dict(imports={"gsplat": dict(ok=True)}, cuda_available=False))
        with patch(
            "ego_sim.workflow.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 0, reply, "")
        ):
            result = probe({"appearance_python": "/runtime/python"}, require_photo_cuda=False)
        self.assertFalse(result["ready"])
        self.assertIn("CUDA", result["runtimes"][0]["errors"][0])

    def test_surface_anchors_require_two_unmasked_fit_views(self):
        mesh = dict(
            bg_xyz=np.array([[-0.1, -0.1, 2], [0.1, -0.1, 2], [0, 0.2, 2]]),
            bg_tri=np.array([[0, 1, 2]]),
            bg_uv=np.full((3, 2), 0.5),
            bg_rgb=np.full((2, 2, 3), 128, np.uint8),
        )
        data = surface_gaussians(mesh)
        validate_asset(data)
        np.testing.assert_allclose(data["means"], [[0, 0, 2]], atol=1e-12)
        view = dict(
            pose=np.eye(4),
            K=np.array([[10.0, 0, 10], [0, 10, 10], [0, 0, 1]]),
            mask=np.ones((20, 20), bool),
            split="fit",
        )
        with self.assertRaisesRegex(ValueError, "two unmasked"):
            supported_gaussians(data, [view, dict(view, split="validation")])
        with self.assertRaisesRegex(ValueError, "two unmasked"):
            supported_gaussians(data, [view, dict(view, mask=np.zeros((20, 20), bool))])
        out = supported_gaussians(data, [view, view])
        for key in data:
            np.testing.assert_array_equal(data[key], out[key])
        with self.assertRaisesRegex(ValueError, "scale"):
            validate_asset(dict(data, scales=-data["scales"]))

    def test_gaussian_asset_is_a_scene_copy_and_bundle_dependency(self):
        from ego_sim.viewer.bundle import asset_fields

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            np.savez(source / "episode.npz", t=[0.0, 1.0])
            np.savez(source / "gaussians.npz", means=[[0, 0, 1]])
            write_json(source / "scene.json", dict(object=dict(shape="none"), gaussian_asset_npz="gaussians.npz"))
            copied = clone_config(source, root / "copy", [])
            self.assertEqual(copied["gaussian_asset_npz"], str(source / "gaussians.npz"))
            self.assertEqual(
                [(field, obj[field]) for obj, field in asset_fields(copied)],
                [("gaussian_asset_npz", str(source / "gaussians.npz"))],
            )

    def test_single_recording_cannot_accept_appearance_despite_a_forged_pass(self):
        from ego_sim.scene_workflow import APPEARANCE_CATALOG, normalize_request, submit_component_review

        cfg = dict(
            schema="ego_sim.scene_workflow.v1",
            scene_id="test",
            pipeline="appearance",
            mode="candidate",
            baseline_scene="/tmp/scene",
            photo_reference="/tmp/photos",
            videos=[dict(id="clip", path="/tmp/video.mp4", split="fit")],
            appearance=dict(background_run="/tmp/background"),
            runtimes={},
        )
        self.assertEqual(normalize_request(Path("/tmp/request.json"), cfg)["pipeline"], "appearance")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review"
            review.mkdir()
            write_json(root / "request.json", cfg)
            write_json(
                root / "workflow.json",
                dict(
                    pipeline="appearance",
                    catalog=APPEARANCE_CATALOG,
                    steps={"appearance.review": [dict(output="review", status="complete")]},
                ),
            )
            write_json(review / "review.json", dict(automatic_gates_passed=True))
            write_json(
                root / "feedback.json",
                dict(decision="accept_background_appearance", reviewer="test", observations=["test"]),
            )
            with patch(
                "ego_sim.workflow.reviews.inspect",
                return_value=dict(steps=[dict(operation="appearance.review", status="complete")]),
            ):
                with self.assertRaisesRegex(ValueError, "Independent validation"):
                    submit_component_review(root, root / "feedback.json")

    def test_native_task_visibility_survives_gaussian_background(self):
        if not importlib.util.find_spec("gsplat") or not importlib.util.find_spec("torch"):
            self.skipTest("Optional Gaussian runtime")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA Gaussian runtime required")
        import mujoco

        from ego_sim.viewer.splats import GaussianAppearance

        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth = 64
        spec.visual.global_.offheight = 64
        spec.visual.quality.offsamples = 0
        spec.worldbody.add_camera(name="eye", pos=[0, 0, 0], quat=[0, 1, 0, 0], fovy=60)
        spec.worldbody.add_geom(
            name="background", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2, 2, 0.05], pos=[0, 0, 3], group=2
        )
        spec.worldbody.add_geom(
            name="object", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2] * 3, pos=[0, 0, 1.5], rgba=[1, 0, 0, 1], group=1
        )
        model = spec.compile()
        state = mujoco.MjData(model)
        mujoco.mj_forward(model, state)
        renderer = mujoco.Renderer(model, height=64, width=64)
        try:
            renderer.update_scene(state, camera="eye")
            plain = renderer.render().copy()
            appearance = SceneAppearance({}, Path("."))
            np.testing.assert_array_equal(appearance.render(renderer), plain)
            appearance.gaussians = GaussianAppearance(
                dict(
                    means=np.array([[0, 0, 3.0]]),
                    quats=np.array([[1.0, 0, 0, 0]]),
                    scales=np.full((1, 3), 1.0),
                    colors=np.array([[0.0, 0.0, 1.0]]),
                    opacities=np.array([0.99]),
                )
            )
            result = appearance.render(renderer)
            renderer.enable_segmentation_rendering()
            labels = renderer.render()
            renderer.disable_segmentation_rendering()
            foreground = labels[..., 0] == model.geom("object").id
            background = labels[..., 0] == model.geom("background").id
            self.assertTrue(foreground.any())
            np.testing.assert_array_equal(result[foreground], plain[foreground])
            self.assertGreater(float((result[background, 2].astype(float) - plain[background, 2]).mean()), 20)
        finally:
            renderer.close()


if __name__ == "__main__":
    unittest.main()
