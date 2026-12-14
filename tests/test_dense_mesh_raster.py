import unittest

import cv2
import numpy as np

from ego_sim.motion.rigid import mesh_mask


class DenseMeshRasterTests(unittest.TestCase):
    def check_pixels(self, triangles):
        triangles = np.asarray(triangles, dtype=np.int32)
        expected = np.zeros((64, 80), np.uint8)
        for triangle in triangles:
            cv2.fillConvexPoly(expected, triangle, 1)
        vertices = np.column_stack([triangles.reshape(-1, 2), np.ones(triangles.size // 2)])
        mesh = dict(vertices=vertices, faces=np.arange(len(vertices)).reshape(-1, 3))
        row = dict(camera=np.eye(4), K=np.eye(3), mask=np.zeros_like(expected, dtype=bool))
        np.testing.assert_array_equal(mesh_mask(row, np.eye(4), mesh), expected.astype(bool))

    def test_duplicates_degenerate_edges_and_holes_match_original_pixels(self):
        # Separate small groups prevent a filled union from hiding edge errors.
        rng = np.random.default_rng(42)
        for _ in range(16):
            points = rng.integers(-30, 100, (3, 2), dtype=np.int32)
            for triangle in [points, np.array([points[0], points[1], points[0]]), np.repeat(points[:1], 3, axis=0)]:
                with self.subTest(triangle=triangle.tolist()):
                    self.check_pixels(np.repeat(triangle[None], 5001, axis=0))
        frame = [
            [[4, 4], [20, 4], [4, 60]],
            [[20, 4], [20, 60], [4, 60]],
            [[60, 4], [76, 4], [60, 60]],
            [[76, 4], [76, 60], [60, 60]],
        ]
        self.check_pixels(np.tile(frame, (1500, 1, 1)))

    def test_wide_coordinates_do_not_overflow_packed_keys(self):
        triangles = [
            [[100000, 100000], [99999, 100000], [100000, 99999]],
            [[-100000, -100000], [-99999, -100000], [-100000, -99999]],
            [[10, 10], [16, 10], [10, 20]],
        ]
        self.check_pixels(np.tile(triangles, (1700, 1, 1)))


if __name__ == "__main__":
    unittest.main()
