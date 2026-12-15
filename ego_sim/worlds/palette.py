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


def collect(samples, model, renderer, target, valid=None, *, textured=False):
    """Collect one median RGB residual per visible surface, excluding mixed boundaries."""
    import cv2
    import mujoco as mj

    residual = target.astype(float) - renderer.render()
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ids = seg[..., 0].astype(np.float32)
    mask = (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    mask &= cv2.erode(ids, None) == cv2.dilate(ids, None)
    if valid is not None:
        mask &= valid
    visible = ids[mask].astype(int)
    order = visible.argsort()
    diff = residual[mask]
    for row in np.split(order, np.flatnonzero(np.diff(visible[order])) + 1):
        if len(row) < 16:
            continue
        i = visible[row[0]]
        if model.geom_group[i] > 1 or model.geom_rgba[i, 3] < 0.99:
            continue
        if not textured and model.geom_matid[i] >= 0:
            continue
        samples[model.geom(i).name].append(np.median(diff[row], axis=0))


def apply_colors(world, model, samples, *, texture_dir=None):
    """Apply bounded corrections only to materials owned by this candidate."""
    report = {}
    for node in world.node.iter("geom"):
        key = node.get("name")
        delta = correction(samples.get(key, ()))
        if delta is None:
            continue
        if material := node.get("material"):
            if texture_dir is None or "/" in material:
                continue
            import cv2

            path = texture_dir / (material + ".png")
            if not path.is_file() or path.is_symlink():
                continue
            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            im[:, :, :3] = np.clip(im[:, :, :3] + delta[::-1], 0, 255).astype("uint8")
            if not cv2.imwrite(str(path), im):
                raise OSError(path)
        else:
            rgba = model.geom(key).rgba.copy()
            if texture_dir is None:
                rgba = rgba.astype(float)
            rgba[:3] = np.clip(rgba[:3] + delta / 255, 0.01, 1)
            node.set("rgba", vec(rgba))
        report[key] = dict(views=len(samples[key]), rgb_offset=delta.tolist())
    return report


def calibrate(world, fit, out):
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
            with Image.open(path) as im:
                target = np.array(im.convert("RGB").resize((384, 216)))
            frames.append(path.name)
            collect(samples, m, r, target)
    summary = apply_colors(world, m, samples)
    (out / "appearance.json").write_text(json.dumps({"frames": frames, "corrections": summary}, indent=2))
    return len(summary)
