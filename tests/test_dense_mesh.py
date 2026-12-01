"""Geometry checks independent of model weights and dataset availability."""

import unittest
import importlib.util

import numpy as np

from ego_sim.dense_mesh import grid_triangles, observation_counts, make_dense_mesh


class DenseGeometry(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("open3d"), "Run this integration check in .venv-map")
    def test_tsdf_preserves_calibrated_plane_and_texture_coordinates(self):
        h, w = 48, 64
        K = np.array([[70., 0, 32], [0, 70, 24], [0, 0, 1]])
        y, x = np.mgrid[:h, :w]
        points = np.stack([(x - 32) / 70., (y - 24) / 70., np.ones_like(x)], axis=-1)
        cameras = np.tile(np.eye(4), (2, 1, 1))
        cameras[1, 0, 3] = .03
        pred = {"pts3d": np.stack([points, points + [.03, 0, 0]]),
                "depth_z": np.ones((2, h, w, 1)), "camera_poses": cameras,
                "source_intrinsics": K, "intrinsics": np.stack([K, K]),
                "mask": np.ones((2, h, w, 1), bool),
                "img_no_norm": np.full((2, h, w, 3), .5)}
        mesh, _ = make_dense_mesh(pred, np.zeros((2, h, w), bool))
        self.assertGreater(len(mesh["bg_tri"]), 100)
        np.testing.assert_allclose(mesh["bg_xyz"][:, 2], 1., atol=.008)
        self.assertTrue(((mesh["bg_uv"] >= 0) & (mesh["bg_uv"] <= 1)).all())

    def test_multi_view_depth_rejects_occluder(self):
        K = np.array([[100., 0, 10], [0, 100, 10], [0, 0, 1]])
        cameras = np.tile(np.eye(4), (2, 1, 1))
        cameras[1, 0, 3] = 0.1
        depths = np.full((2, 21, 21), 2.)
        valid = np.ones_like(depths, dtype=bool)
        points = np.array([[0., 0., 2.]])
        args = (cameras, np.stack([K, K]), valid)
        self.assertEqual(observation_counts(points, depths, *args)[0], 2)
        depths[1] = 1.
        self.assertEqual(observation_counts(points, depths, *args)[0], 1)

    def test_mesh_does_not_bridge_holes_or_depth_steps(self):
        y, x = np.mgrid[:6, :6]
        xyz = np.stack([x * .01, y * .01, np.ones_like(x)], axis=-1)
        xyz[:, 3:, 2] += 1.
        valid = np.ones((6, 6), dtype=bool)
        valid[1, 1] = False
        triangles = grid_triangles(xyz, valid)
        self.assertGreater(len(triangles), 0)
        self.assertFalse(np.isin(7, triangles))
        z = xyz.reshape(-1, 3)[triangles, 2]
        np.testing.assert_allclose(np.ptp(z, axis=1), 0.)



if __name__ == "__main__":
    unittest.main()
