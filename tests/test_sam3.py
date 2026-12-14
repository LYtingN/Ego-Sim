import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.perception import sam3, segmentation


class FakeImagePredictor:
    visual_calls = []

    def __init__(self, *args):
        pass

    def set_image(self, image):
        self.shape = np.asarray(image).shape[:2]

    def text(self, label):
        mask = np.zeros((1, *self.shape), bool)
        if label == "absent":
            return mask[:0], np.empty((0, 4)), np.empty(0)
        mask[:, 2:5, 3:6] = True
        return mask, np.array([[3.0, 2.0, 6.0, 5.0]]), np.array([0.8])

    def predict(self, **kwargs):
        self.visual_calls.append(kwargs)
        mask = np.zeros((1, *self.shape), bool)
        mask[:, 1:3, 1:3] = True
        return mask, np.array([0.9]), None


class Sam3Tests(unittest.TestCase):
    def test_real_bfloat16_scores_export_without_changing_mask_dtype(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        scores = torch.tensor([0.25, 0.75], dtype=torch.bfloat16, requires_grad=True)
        exported = sam3.numpy(scores)
        self.assertEqual(exported.dtype, np.float32)
        np.testing.assert_array_equal(exported, [0.25, 0.75])
        mask = sam3.numpy(torch.tensor([[True, False]], dtype=torch.bool))
        self.assertEqual(mask.dtype, np.bool_)
        np.testing.assert_array_equal(mask, [[True, False]])
        self.assertEqual(sam3.numpy(torch.tensor([0.5], dtype=torch.float64)).dtype, np.float64)

    def fixture(self, root):
        (root / "images").mkdir()
        for i in range(2):
            Image.new("RGB", (12, 8), (i * 10, 20, 30)).save(root / "images" / f"{i:06d}.png")
        checkpoint = root / "weights.pt"
        checkpoint.write_bytes(b"fake weights")
        return checkpoint

    def detect(self, root, checkpoint, labels=("can",)):
        with patch.object(sam3, "ImagePredictor", FakeImagePredictor):
            return segmentation.detect(
                root, root / "detections.json", labels=labels, backend="sam3", checkpoint=checkpoint, device="cpu"
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_text_masks_are_preserved_and_exported_without_loading_second_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = self.fixture(root)
            prompts = self.detect(root, checkpoint)
            with patch.object(segmentation, "image_predictor", side_effect=AssertionError("unexpected model")):
                segmentation.segment(root, prompts, checkpoint, backend="sam3")
            masks = read_npz(root / "instance_masks.npz")
            report = read_json(root / "segmentation.json")
            self.assertEqual(masks["masks"].shape, (2, 1, 8, 12))
            self.assertEqual(masks["masks"].sum(), 18)
            self.assertEqual(prompts["views"][0]["instances"][0]["id"], prompts["views"][1]["instances"][0]["id"])
            self.assertEqual(report["backend"], "sam3")
            self.assertEqual(report["checkpoint_sha256"], sha256(checkpoint))
            self.assertEqual(report["images_sha256"], prompts["image_sha256"])
            for row in report["mask_files"]:
                for info in row["instances"].values():
                    self.assertEqual(sha256(root / info["path"]), info["sha256"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_empty_text_detection_keeps_valid_empty_instance_axis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = self.fixture(root)
            prompts = self.detect(root, cp, ("absent",))
            segmentation.segment(root, prompts, cp, backend="sam3")
            self.assertEqual(read_npz(root / "instance_masks.npz")["masks"].shape, (2, 0, 8, 12))
            self.assertFalse(read_npz(root / "dynamic_masks.npz")["masks"].any())

    def test_changed_images_weights_and_cached_masks_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = self.fixture(root)
            prompts = self.detect(root, cp)
            for key in ["image_sha256", "checkpoint_sha256"]:
                changed = copy.deepcopy(prompts)
                changed[key] = ["wrong"] if key == "image_sha256" else "wrong"
                with self.assertRaises(ValueError):
                    segmentation.segment(root, changed, cp, backend="sam3")
            (root / "detection_masks.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "masks changed"):
                segmentation.segment(root, prompts, cp, backend="sam3")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_visual_override_does_not_reuse_text_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = self.fixture(root)
            prompts = self.detect(root, cp)
            prompts["views"][0]["instances"][0].update(points=[[2.0, 2.0]], labels=[1])
            FakeImagePredictor.visual_calls = []
            with patch.object(segmentation, "image_predictor", return_value=FakeImagePredictor()):
                segmentation.segment(root, prompts, cp, backend="sam3")
            values = read_npz(root / "instance_masks.npz")["masks"].sum((1, 2, 3))
            np.testing.assert_array_equal(values, [4, 9])
            np.testing.assert_array_equal(FakeImagePredictor.visual_calls[0]["point_coords"], [[2.0, 2.0]])

    def test_legacy_default_and_unknown_backends(self):
        self.assertEqual(segmentation.settings_for({})["backend"], "grounded_sam2")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            segmentation.settings_for({"segmentation": {"backend": "sam4"}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = self.fixture(root)
            prompts = self.detect(root, cp)
            with self.assertRaisesRegex(ValueError, "backend differs"):
                segmentation.segment(root, prompts, cp)
            with self.assertRaisesRegex(ValueError, "cannot reuse"):
                segmentation.detect(root, root / "d.json", backend="sam3", checkpoint=cp, reuse_checkpoints=root)

    def test_observation_reuse_rejects_backend_switch_even_with_same_weight_bytes(self):
        from ego_sim.motion.observations import verify_segmentation_settings

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cp = self.fixture(root)
            original = {"rigid_motion": {"checkpoint": str(cp)}}
            verify_segmentation_settings(original, original)
            with self.assertRaisesRegex(ValueError, "backend or settings"):
                verify_segmentation_settings(dict(original, segmentation={"backend": "sam3"}), original)

    def video(self, omit_last=False, fail=False):
        seed = np.zeros((8, 12), bool)
        seed[2:5, 3:6] = True
        other = ~seed

        class Video:
            def __init__(self):
                self.requests = []

            def handle_request(self, request):
                self.requests.append(request)
                if request["type"] == "start_session":
                    return {"session_id": "session"}
                if request["type"] == "add_mask":
                    return {"outputs": {"out_obj_ids": np.array([91, 1]), "out_binary_masks": np.array([other, seed])}}
                return {}

            def handle_stream_request(self, request):
                self.requests.append(request)
                if fail:
                    raise RuntimeError("GPU error")
                for frame in range(2 if omit_last else 3):
                    # Order changes; an absent target must not turn into ID 91.
                    ids = [1, 91] if frame != 2 else [91]
                    masks = [seed, other] if frame != 2 else [other]
                    yield dict(
                        frame_index=frame, outputs=dict(out_obj_ids=np.array(ids), out_binary_masks=np.array(masks))
                    )

        return Video(), seed

    def test_video_keeps_identity_and_missing_masks_and_closes_session(self):
        predictor, seed = self.video()
        result = sam3.track(predictor, Path("images"), 3, 1, seed, "can")
        np.testing.assert_array_equal(result[:2], [seed, seed])
        self.assertFalse(result[2].any())
        self.assertEqual(predictor.requests[-1]["type"], "close_session")
        self.assertEqual(predictor.requests[2]["propagation_direction"], "both")
        self.assertEqual(predictor.requests[1]["type"], "add_mask")
        self.assertEqual(predictor.requests[1]["obj_id"], 1)
        np.testing.assert_array_equal(predictor.requests[1]["mask"], seed)

    def test_video_rejects_wrong_initialized_identity_even_if_mask_overlaps(self):
        predictor, seed = self.video()
        original = predictor.handle_request

        def wrong_identity(request):
            result = original(request)
            if request["type"] == "add_mask":
                result["outputs"]["out_obj_ids"] = np.array([91, 7])
            return result

        predictor.handle_request = wrong_identity
        with self.assertRaisesRegex(ValueError, "requested seed identity"):
            sam3.track(predictor, Path("images"), 3, 1, seed, "can")
        self.assertEqual(predictor.requests[-1]["type"], "close_session")

    def test_video_missing_frames_and_inference_failure_are_not_silent(self):
        for kwargs, error in [({"omit_last": True}, ValueError), ({"fail": True}, RuntimeError)]:
            predictor, seed = self.video(**kwargs)
            with self.assertRaises(error):
                sam3.track(predictor, Path("images"), 3, 1, seed, "can")
            self.assertEqual(predictor.requests[-1]["type"], "close_session")

    def test_source_pixel_prompt_api_uses_interactive_branch(self):
        import sys
        import types

        calls = []

        class Model:
            def predict_inst(self, state, **kw):
                calls.append((state, kw))
                return "prediction"

        class Processor:
            def __init__(self, model, **kw):
                pass

            def set_image(self, image):
                self_image = image
                assert isinstance(self_image, Image.Image)
                return {"original_width": image.width, "original_height": image.height}

        builder = types.ModuleType("sam3.model_builder")

        def build(**kw):
            calls.append(kw)
            return Model()

        builder.build_sam3_image_model = build
        processor = types.ModuleType("sam3.model.sam3_image_processor")
        processor.Sam3Processor = Processor
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"sam3.model_builder": builder, "sam3.model.sam3_image_processor": processor}),
        ):
            root = Path(tmp)
            cp = self.fixture(root)
            predictor = sam3.ImagePredictor(cp, "cpu")
            predictor.set_image(np.zeros((8, 12, 3), np.uint8))
            self.assertEqual(predictor.predict(box=[1, 2, 6, 7], multimask_output=False), "prediction")
            self.assertTrue(calls[0]["enable_inst_interactivity"])
            self.assertFalse(calls[0]["load_from_HF"])
            self.assertEqual(calls[1][0]["original_width"], 12)
            self.assertEqual(calls[1][1]["box"], [1, 2, 6, 7])


if __name__ == "__main__":
    unittest.main()
