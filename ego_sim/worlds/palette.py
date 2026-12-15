"""Fit diffuse appearance priors from visible, registered RGB surfaces.

One bounded correction per opaque geom. No view-conditioned material, texture
projection, camera change, or geometry update. Use after authoring, before freeze.
"""

import json
from collections import defaultdict

import numpy as np

from .builder import vec


def correction(samples):
    """Each view has equal weight, regardless of projected size."""
    if len(samples) < 3:
        return None
    estimate = np.median(samples, axis=0)
    # Downweight disagreement due to transient occluders or imperfect silhouettes.
    scatter = np.median(np.abs(np.subtract(samples, estimate)), axis=0)
    return np.clip(estimate, -42, 42) * 0.85 / (1 + (scatter / 25) ** 2)


def calibrate(world, fit, out):
    import cv2
    import mujoco as mj
    from PIL import Image

    assets = {p.name: p.read_bytes() for p in out.glob("*.png")}
    m = mj.MjModel.from_xml_string(world.xml(), assets=assets)
    d = mj.MjData(m)
    poses = json.loads((out / "cameras.json").read_text())
    samples = defaultdict(list)
    frames = []
    with mj.Renderer(m, 216, 384, max_geom=m.ngeom + 1000) as r:
        for path in sorted(fit.glob("*.png")):
            pose = poses.get(path.name)
            if not pose or pose["source"] != "sfm":
                continue
            cam = m.camera("ego")
            cam.pos[:] = pose["pos"]
            cam.quat[:] = pose["quat"]
            cam.fovy[0] = pose["fovy"]
            if "door" in pose:
                d.joint("fridge_hinge").qpos[0] = pose["door"]
            mj.mj_forward(m, d)
            r.update_scene(d, camera="ego")
            native = r.render().astype(float)
            r.enable_segmentation_rendering()
            seg = r.render()
            r.disable_segmentation_rendering()
            with Image.open(path) as im:
                target = np.array(im.convert("RGB").resize((384, 216)))
            frames.append(path.name)
            ids = seg[..., 0].astype(np.float32)
            mask = (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (ids >= 0)
            mask &= cv2.erode(ids, None) == cv2.dilate(ids, None)
            visible = ids[mask].astype(int)
            order = visible.argsort()
            diff = (target - native)[mask]
            for row in np.split(order, np.flatnonzero(np.diff(visible[order])) + 1):
                if len(row) < 16:
                    continue
                i = visible[row[0]]
                if m.geom_matid[i] >= 0 or m.geom_rgba[i, 3] < 0.99 or m.geom_group[i] > 1:
                    continue
                samples[m.geom(i).name].append(np.median(diff[row], axis=0))
    summary = {}
    for element in world.node.iter("geom"):
        key = element.get("name")
        if key not in samples:
            continue
        delta = correction(samples[key])
        if delta is not None:
            color = m.geom(key).rgba.astype(float)
            color[:3] = np.clip(color[:3] + delta / 255, 0.01, 1)
            element.set("rgba", vec(color))
            summary[key] = {"views": len(samples[key]), "rgb_offset": delta.tolist()}
    (out / "appearance.json").write_text(json.dumps({"frames": frames, "corrections": summary}, indent=2))
    return len(summary)
