"""Check chunk coordinates and missing-hand semantics in the raw export."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ego_sim.egohsi3r import export_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/EgoHSI3R/src"))
# Upstream camera and head modules require this import order.
import dust3r.heads  # noqa: E402,F401


class ExportTests(unittest.TestCase):
    def test_reset_composes_pose_once_and_preserves_time_and_missing_hands(self):
        predictions, views = [], []
        for index, reset, translation in [(0, False, 0), (3, True, 1),
                                           (3, False, 0), (6, False, 2)]:
            pose = torch.eye(4)[None]
            pose[0, 0, 3] = translation
            points = torch.zeros(1, 4, 4, 3)
            points[..., 2] = 2
            predictions.append({
                "camera_pose": pose, "pts3d_in_self_view": points,
                "conf_self": torch.ones(1, 4, 4) * 3,
                "mano_transl": torch.tensor([[[.2, 0., 1.], [-.2, 0., 1.]]]),
                "mano_rotmat": torch.eye(3).repeat(1, 2, 16, 1, 1),
                "mano_shape": torch.zeros(1, 2, 10),
                "contact_logits": torch.zeros(1, 2, 778),
            })
            views.append({"reset": torch.tensor([reset]), "img": torch.zeros(1, 3, 4, 4),
                          "mano_mask": torch.tensor([[True, index != 3]]),
                          "source_frame_index": torch.tensor([index]),
                          "bbox": torch.zeros(1, 2, 4)})
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch("dust3r.utils.camera.pose_encoding_to_camera", side_effect=lambda x: x), \
                 patch("dust3r.post_process.estimate_focal_knowing_depth", return_value=torch.tensor([100.])):
                count, visible = export_frames({"pred": predictions, "views": views}, output, 30.,
                                                source_timestamps={0:0.,3:.107,6:.219})
            self.assertEqual(count, 3)
            self.assertEqual(visible, [3, 2])
            with np.load(output / "trajectory.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["source_frame_index"], [0, 3, 6])
                np.testing.assert_allclose(data["t"], [0, .107, .219])
                np.testing.assert_allclose(data["camera_to_world"][:, 0, 3], [0, 1, 3])
                self.assertTrue(np.isnan(data["mano_translation_world"][1, 1]).all())
                np.testing.assert_allclose(data["mano_translation_world"][2, 0], [3.2, 0, 1])
            with np.load(output / "frames/000002.npz", allow_pickle=False) as data:
                np.testing.assert_allclose(data["pts3d_world"][0, 0], [3, 0, 2])
                np.testing.assert_allclose(data["mano_transl"][0], [.2, 0, 1])
                np.testing.assert_allclose(data["contact_probability"], .5)


if __name__ == "__main__":
    unittest.main()
