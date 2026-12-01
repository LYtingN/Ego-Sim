"""Update a calibrated render camera when a reconstruction predicts varying K."""

import mujoco
import numpy as np


def update_camera(renderer, episode, frame, name="head/ego"):
    if "intrinsics_per_frame" not in episode:
        return
    camera = np.asarray(episode["intrinsics_per_frame"][frame], float)
    if camera.shape != (3, 3) or not np.isfinite(camera).all():
        raise ValueError("Invalid per-frame camera intrinsics")
    if camera[0, 0] <= 0 or camera[1, 1] <= 0 or abs(camera[0, 1]) > 1e-6:
        raise ValueError("Expected positive focal lengths and a rectified camera")
    model = renderer._model
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if index < 0:
        raise ValueError(f"Missing calibrated camera {name}")
    width, height = episode["image_size"]
    scale = model.cam_sensorsize[index] / [width, height]
    model.cam_intrinsic[index] = np.array([camera[0, 0], camera[1, 1],
                                          width / 2 - camera[0, 2], height / 2 - camera[1, 2]]) * np.tile(scale, 2)
