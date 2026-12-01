"""Update visual MANO meshes in the mjlab offscreen renderer.

These meshes are visual reconstructions. Contact continues to use the actuated
fingertip pads, not a falsely rigid collision mesh for the entire hand.
"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def update_hand_meshes(renderer, episode, frame):
    model = renderer._model
    for side, name in enumerate(("left", "right")):
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"mano_{name}")
        if mesh_id < 0:
            continue
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"mano_{name}")
        vertices = episode["hand_vertices"][frame, side]
        valid = np.isfinite(vertices).all()
        model.geom_rgba[geom_id, 3] = float(valid)
        if not valid:
            continue
        rotation = Rotation.from_quat(model.mesh_quat[mesh_id], scalar_first=True).as_matrix()
        local = (vertices - model.mesh_pos[mesh_id]) @ rotation
        start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        model.mesh_vert[start:start+count] = local
        faces = episode["hand_faces"][side]
        normals = np.zeros_like(local)
        cross = np.cross(local[faces[:, 1]] - local[faces[:, 0]], local[faces[:, 2]] - local[faces[:, 0]])
        for j in range(3):
            np.add.at(normals, faces[:, j], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        # MuJoCo may split normals at creases, so use its face-normal mapping.
        face_start = model.mesh_faceadr[mesh_id]
        compiled_faces = model.mesh_face[face_start:face_start+len(faces)]
        normal_ids = model.mesh_facenormal[face_start:face_start+len(faces)]
        normal_start = model.mesh_normaladr[mesh_id]
        model.mesh_normal[normal_start+normal_ids.ravel()] = normals[compiled_faces.ravel()]
        model.geom_rbound[geom_id] = max(2., float(np.linalg.norm(local, axis=1).max()))
        mujoco.mjr_uploadMesh(model, renderer.renderer._mjr_context, mesh_id)
