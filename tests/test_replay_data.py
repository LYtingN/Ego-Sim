import unittest

import numpy as np

from ego_sim.replay_data import extend_tracks, camera_at_times


class ReplayCoordinates(unittest.TestCase):
    def test_full_hands_use_world_camera_without_extending_object(self):
        cameras = np.tile(np.eye(4), (2, 1, 1))
        cameras[:, 0, 3] = [1., 3.]
        hands = np.ones((3, 2, 21, 3))
        hand = {"t": np.array([0., 1., 2.]), "hands_camera": hands,
                "vertices_camera": np.ones((3, 2, 3, 3)),
                "valid": np.array([[True, True], [True, False], [True, True]]),
                "faces": np.array([[[0, 1, 2]], [[0, 2, 1]]])}
        episode = {"t": np.array([0., 1.]), "object": np.tile(np.eye(4), (2, 1, 1))}
        geometry = {"t": np.array([0., 2.]), "camera_poses": cameras}
        tracks = extend_tracks(episode, hand, geometry, hand_scale=2.)
        np.testing.assert_allclose(tracks["hands"][1, 0, 0], [4., 2., 2.])
        self.assertTrue(np.isnan(tracks["hands"][1, 1]).all())
        self.assertTrue(np.isnan(tracks["object"][2]).all())
        np.testing.assert_allclose(tracks["head"][:, 0, 3], [1., 2., 3.])

    def test_replay_does_not_extrapolate_camera(self):
        with self.assertRaisesRegex(ValueError, "cover"):
            camera_at_times(np.array([0., 1.]), np.tile(np.eye(4), (2, 1, 1)), np.array([0., 2.]))
