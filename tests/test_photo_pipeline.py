"""Photo interchange, original-detail texturing and cache safety checks."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ego_sim.dense_mesh import observation_counts
from ego_sim.photo_pipeline import input_manifest, reuse_inference, run
from ego_sim.photo_reconstruction import prepare
from ego_sim.photo_texture import preprocessing_transform, resize_transform, retexture
from ego_sim.photo_validation import validate_predictions


def prediction():
    h, w = 24, 32
    K = np.array([[40., 0., 16.], [0., 40., 12.], [0., 0., 1.]])
    y, x = np.indices((h, w))
    points = np.stack([(x - 16) / 40., (y - 12) / 40., np.ones_like(x)], axis=-1)
    return {'pts3d': np.stack([points, points]), 'depth_z': np.ones((2, h, w, 1)),
            'intrinsics': np.stack([K, K]), 'camera_poses': np.tile(np.eye(4), (2, 1, 1)),
            'mask': np.ones((2, h, w, 1), bool), 'img_no_norm': np.zeros((2, h, w, 3)),
            'source_to_prediction_pixels': np.stack([resize_transform((64, 48), (w, h)),
                                                     resize_transform((80, 60), (w, h))])}


def cached_run(root):
    photos = root / 'photos'
    photos.mkdir()
    Image.new('RGB', (64, 48), (255, 0, 0)).save(photos / 'a.png')
    Image.new('RGB', (80, 60), (0, 255, 0)).save(photos / 'b.png')
    profile = root / 'config.json'
    profile.write_text(json.dumps({'mesh_min_views': 2}))
    cached = root / 'cached'
    prepare(photos, cached, profile)
    (cached / 'inference.json').write_text(json.dumps({'status': 'complete', 'backend': 'Pi4'}))
    np.savez(cached / 'predictions.npz', **prediction())
    return photos, cached, profile


class PhotoPipelineTests(unittest.TestCase):
    def test_pixel_center_transform_handles_anisotropic_resize_and_odd_crop(self):
        # A source boundary (-.5) remains a boundary after resizing.
        transform = resize_transform((101, 70), (32, 24))
        np.testing.assert_allclose(transform @ [-.5, -.5, 1], [-.5, -.5, 1])
        np.testing.assert_allclose(transform @ [100.5, 69.5, 1], [31.5, 23.5, 1])
        # MapAnything resizes 101x70 -> 34x24 and crops one column per side.
        mapped = preprocessing_transform((101, 70), (32, 24), 'MapAnything')
        np.testing.assert_allclose(mapped @ [-.5, -.5, 1], [-1.5, -.5, 1])

    def test_texture_preserves_geometry_and_source_identity_for_mixed_image_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cached, _ = cached_run(Path(tmp))
            pred = prediction()
            tri = pred['pts3d'][0, [6, 6, 16], [6, 20, 6]]
            xyz = np.concatenate([tri, tri])
            surface = {'bg_xyz': xyz, 'bg_tri': np.arange(6).reshape(2, 3),
                       'bg_texture_view': np.array([0, 1])}
            result, report = retexture(cached, pred, surface, max_image_size=100, max_atlas_size=96)
            np.testing.assert_array_equal(result['bg_xyz'], xyz)
            np.testing.assert_array_equal(result['bg_tri'], surface['bg_tri'])
            self.assertLessEqual(max(report['atlas_size']), 96)
            self.assertFalse(report['geometry_changed'])
            uv = result['bg_uv'].reshape(2, 3, 2).mean(axis=1)
            h, w = result['bg_rgb'].shape[:2]
            pixels = np.floor(uv * [w, -h] + [0, h]).astype(int)
            colors = result['bg_rgb'][pixels[:, 1], pixels[:, 0]]
            np.testing.assert_array_equal(colors, [[255, 0, 0], [0, 255, 0]])

    def test_legacy_atlas_keeps_selected_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, cached, _ = cached_run(Path(tmp))
            pred = prediction()
            pixels = np.array([[6., 6.], [20., 6.], [6., 16.]])
            tri = pred['pts3d'][0, pixels[:, 1].astype(int), pixels[:, 0].astype(int)]
            uv = np.empty((6, 2))
            for i in range(2):
                uv[i*3:(i+1)*3, 0] = (pixels[:, 0] + i * 32 + .5) / 128
                uv[i*3:(i+1)*3, 1] = 1 - (pixels[:, 1] + .5) / 24
            surface = {'bg_xyz': np.concatenate([tri, tri]), 'bg_tri': np.arange(6).reshape(2, 3),
                       'bg_uv': uv, 'bg_rgb': np.zeros((24, 128, 3), np.uint8)}
            result, _ = retexture(cached, pred, surface)
            np.testing.assert_array_equal(result['bg_texture_view'], [0, 1])

    def test_prediction_contract_rejects_coordinate_or_camera_corruption(self):
        pred = prediction()
        self.assertEqual(validate_predictions(pred, 2)['status'], 'passed')
        with self.assertRaisesRegex(ValueError, 'view count'):
            validate_predictions(pred, 3)
        pred['camera_poses'][0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'rigid'):
            validate_predictions(pred)
        pred = prediction()
        pred['pts3d'][0, 0, 0, 2] = 3
        with self.assertRaisesRegex(ValueError, 'inconsistent coordinates'):
            validate_predictions(pred)

    def test_cache_reuse_checks_prepared_images_not_only_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos, cached, profile = cached_run(root)
            inputs = input_manifest(photos)
            result = reuse_inference(cached, root / 'ok', inputs, 'pi4', profile)
            self.assertFalse(result['inference_executed_in_this_run'])
            Image.new('RGB', (64, 48), (0, 0, 255)).save(cached / 'images/000000.png')
            with self.assertRaisesRegex(ValueError, 'RGB hash'):
                reuse_inference(cached, root / 'bad', inputs, 'pi4', profile)
            self.assertFalse((root / 'bad').exists())

    def test_cache_rejects_changed_profile_and_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos, cached, profile = cached_run(root)
            profile.write_text('{"mesh_min_views": 1}')
            with self.assertRaisesRegex(ValueError, 'profile'):
                reuse_inference(cached, root / 'bad', input_manifest(photos), 'pi4', profile)
            profile.write_text('{"mesh_min_views": 2}')
            Image.new('RGB', (64, 48), (0, 0, 255)).save(photos / 'a.png')
            with self.assertRaisesRegex(ValueError, 'hashes/order'):
                reuse_inference(cached, root / 'bad', input_manifest(photos), 'pi4', profile)

    def test_failed_stage_is_recorded_and_uses_frozen_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos, cached, profile = cached_run(root)
            args = argparse.Namespace(images=photos, output=root/'output', backend='pi4', profile=profile,
                reuse_inference=cached, texture_max_size=2048, atlas_max_size=8192,
                mesh_python=Path(sys.executable), sim_python=Path(sys.executable),
                inference_python=Path(sys.executable), no_render=True, software_render=True)
            with patch('ego_sim.photo_pipeline.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'mesh')) as call:
                with self.assertRaises(subprocess.CalledProcessError):
                    run(args)
            self.assertEqual(call.call_args.kwargs['cwd'], root/'output/source-snapshot')
            state = json.loads((root/'output/pipeline.json').read_text())
            self.assertEqual(state['status'], 'failed')
            self.assertEqual([s['status'] for s in state['stages']], ['complete', 'failed'])
            self.assertTrue((root/'output/mesh.log').exists())
            with self.assertRaises(FileExistsError):
                run(args)

    def test_view_support_count_does_not_wrap_after_255_views(self):
        n = 260
        depths = np.ones((n, 3, 3))
        K = np.array([[1., 0, 1], [0, 1., 1], [0, 0, 1.]])
        counts = observation_counts(np.array([[0., 0., 1.]]), depths,
            np.tile(np.eye(4), (n, 1, 1)), np.tile(K, (n, 1, 1)), np.ones_like(depths, bool))
        self.assertEqual(counts[0], n)


if __name__ == '__main__':
    unittest.main()
