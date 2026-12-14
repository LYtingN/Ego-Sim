import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.motion.rigid import fitting_vertices, projected_shape_vertices, silhouette


class MeshFitProjectionTests(unittest.TestCase):
    def test_dense_nonconvex_surface_keeps_projected_contour(self):
        rng = np.random.default_rng(19)
        vertices = rng.uniform(-1, 1, (9000, 3))
        # Interior points and disconnected/nonconvex geometry have the same
        # convex objective as before; this does not replace triangle-mask IoU.
        mesh = dict(vertices=vertices)
        full, hull = fitting_vertices(mesh)
        self.assertLess(len(hull), len(full))
        self.assertIs(fitting_vertices(mesh)[0], full)
        row = dict(camera=np.eye(4), K=np.array([[500.0, 0, 320], [0, 520, 240], [0, 0, 1]]))
        for _ in range(20):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            pose[:3, 3] = [0.1, -0.2, 5]
            original = full @ pose[:3, :3].T + pose[:3, 3]
            reduced = projected_shape_vertices(row, pose, full, hull)
            np.testing.assert_allclose(
                silhouette(original, row["camera"], row["K"], 96),
                silhouette(reduced, row["camera"], row["K"], 96),
                atol=1e-5,
                rtol=0,
            )

    def test_depth_clamp_retains_all_vertices(self):
        rng = np.random.default_rng(23)
        full, hull = fitting_vertices(dict(vertices=rng.uniform(-1, 1, (6000, 3))))
        row = dict(camera=np.eye(4), K=np.eye(3))
        pose = np.eye(4)
        pose[2, 3] = 0.9
        np.testing.assert_array_equal(
            projected_shape_vertices(row, pose, full, hull), full @ pose[:3, :3].T + pose[:3, 3]
        )

    def test_planar_mesh_keeps_original_projection_path(self):
        rng = np.random.default_rng(7)
        vertices = np.column_stack([rng.normal(size=(6000, 2)), np.zeros(6000)])
        full, hull = fitting_vertices(dict(vertices=vertices))
        np.testing.assert_array_equal(full, hull)


if __name__ == "__main__":
    unittest.main()
