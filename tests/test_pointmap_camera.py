import unittest
import numpy as np

from ego_sim.pointmap_camera import calibrate


class PointmapCameraTests(unittest.TestCase):
    def test_recovers_off_center_anisotropic_camera_despite_outliers(self):
        y, x = np.indices((60, 80))
        expected = np.array([[95., 0., 36.], [0., 105., 33.], [0., 0., 1.]])
        depth = 1. + x / 200
        points = np.stack([(x - 36) / 95, (y - 33) / 105, np.ones_like(x)], -1) * depth[..., None]
        points[::8, ::8, 0] += .1
        original = np.array([[100., 0., 40.], [0., 100., 30.], [0., 0., 1.]])
        K, aligned, report = calibrate(points, np.ones(x.shape, bool), original)
        np.testing.assert_allclose(K, expected, atol=.15)
        projection = aligned @ K.T
        np.testing.assert_allclose(projection[..., :2] / projection[..., 2:3], np.stack([x, y], -1), atol=1e-10)
        np.testing.assert_array_equal(aligned[..., 2], points[..., 2])
        self.assertTrue(report['accepted'])

    def test_sparse_map_is_not_invented(self):
        points = np.zeros((4, 4, 3)); points[..., 2] = 1
        K, output, report = calibrate(points, np.ones((4, 4), bool), np.eye(3))
        np.testing.assert_array_equal(output, points)
        self.assertFalse(report['accepted'])


if __name__ == '__main__':
    unittest.main()
