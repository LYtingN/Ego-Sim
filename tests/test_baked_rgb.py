"""Native renderer regression: photographed RGB must not be lit twice."""

import unittest

import mujoco
import numpy as np

from ego_sim.scene import background


class BakedRGB(unittest.TestCase):
    def test_photo_color_is_preserved_across_view_angles(self):
        spec = mujoco.MjSpec()
        background(spec, {}, {'xyz': np.empty((0, 3)), 'rgb': np.empty((0, 3))},
                   physical_scene={'static_objects': []}, appearance='baked_rgb')
        color = np.array([64, 128, 192], dtype=np.uint8)
        spec.add_texture(name='photo', type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=8, height=8, nchannel=3, data=np.tile(color, 64))
        material = spec.add_material(name='surface', rgba=[1., 1., 1., 1.])
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'photo'
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.5, .5, .02],
                                material='surface')
        for index, angle in enumerate([0., np.pi / 6]):
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, np.array([0., 1., 0.]), angle)
            spec.worldbody.add_camera(name=f'view{index}',
                                      pos=[2 * np.sin(angle), 0., 2 * np.cos(angle)], quat=quat)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=64, width=64) as renderer:
            for index in range(2):
                renderer.update_scene(data, camera=f'view{index}')
                center = renderer.render()[30:34, 30:34].astype(float).mean((0, 1))
                np.testing.assert_allclose(center, color, atol=2.)


if __name__ == '__main__':
    unittest.main()
