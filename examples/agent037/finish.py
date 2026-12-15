"""Approximate contact shading from fixed solids. This is a visual prior only."""

import cv2
import mujoco as mj
import numpy as np


def floor_finish(w, out):
    # Compute a soft occlusion footprint only from stationary assemblies.
    model = mj.MjModel.from_xml_string(w.xml(), assets={p.name: p.read_bytes() for p in out.glob("*.png")})
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    floor = model.geom("floor").id
    extent = model.geom_size[floor, :2]
    origin = data.geom_xpos[floor, :2]
    scale = 120
    width, height = (extent * 2 * scale).astype(int)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    src = cv2.imread(str(out / "oak.png"))
    wood = src[(v * 512 // 216) % 512, (u * 512 // 216) % 512].astype("f")
    shadow = np.zeros((height, width), np.float32)
    xyz = data.geom_xpos
    rotation = np.abs(data.geom_xmat.reshape(-1, 3, 3))
    bounds = np.einsum("ijk,ik->ij", rotation, model.geom_aabb[:, 3:])
    for i in np.where((model.geom_group == 3) & (model.body_weldid[model.geom_bodyid] == 0))[0]:
        if model.geom(i).name == "floor__collision":
            continue
        bottom = xyz[i, 2] - bounds[i, 2]
        if bottom > 0.95:
            continue
        center = (xyz[i, :2] - origin + extent) * scale
        a, b = np.maximum(0, (center - (bounds[i, :2] + 0.02) * scale).astype(int))
        c, d = np.maximum(0, (center + (bounds[i, :2] + 0.02) * scale).astype(int))
        region = shadow[b:d, a:c]
        np.maximum(region, 0.31 * np.exp(-bottom * 1.15), out=region)
    occ = 0.6 * cv2.GaussianBlur(shadow, (0, 0), 5) + 0.4 * cv2.GaussianBlur(shadow, (0, 0), 18)
    cv2.imwrite(str(out / "floor.png"), np.clip(wood * (1.09 - occ[..., None]), 0, 255).astype("uint8"))
    w.asset.find("texture[@name='oak_tile']").set("file", "floor.png")
    mat = w.asset.find("material[@name='oak']")
    mat.set("texuniform", "false")
    mat.set("texrepeat", "1 1")
