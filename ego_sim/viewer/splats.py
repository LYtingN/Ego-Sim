"""Gaussian background appearance with native mesh visibility for task assets."""

from pathlib import Path

import numpy as np

from ego_sim.io import read_npz


def camera_parameters(camera, width, height):
    """Derive Gaussian camera parameters for a native view."""
    if camera.orthographic:
        raise ValueError("Gaussian appearance requires a perspective camera")
    forward = np.asarray(camera.forward)
    up = np.asarray(camera.up)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = camera.pos
    near = camera.frustum_near
    top = camera.frustum_top
    bottom = camera.frustum_bottom
    span = 2 * camera.frustum_width if camera.frustum_width else (top - bottom) * width / height
    K = np.array(
        [
            [width * near / span, 0, width * (0.5 - camera.frustum_center / span)],
            [0, height * near / (top - bottom), height * top / (top - bottom)],
            [0, 0, 1],
        ]
    )
    return pose, K


def validate_asset(data):
    """Check the stored Gaussian asset arrays."""
    n = len(data["means"])
    for key, shape in {"means": (n, 3), "quats": (n, 4), "scales": (n, 3), "opacities": (n,), "colors": (n, 3)}.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError("Invalid Gaussian " + key)
    if (
        not n
        or np.any(data["scales"] <= 0)
        or np.any(np.linalg.norm(data["quats"], axis=1) < 1e-8)
        or np.any((data["opacities"] < 0) | (data["opacities"] > 1))
        or np.any((data["colors"] < 0) | (data["colors"] > 1))
    ):
        raise ValueError("Invalid Gaussian scale, rotation, opacity or color")


class GaussianAppearance:
    """Render the registered Gaussian background."""

    def __init__(self, data):
        import torch

        validate_asset(data)
        if not torch.cuda.is_available():
            raise RuntimeError("Gaussian appearance requires a CUDA gsplat runtime")
        self.data = {
            k: torch.as_tensor(data[k], dtype=torch.float32, device="cuda")
            for k in ["means", "quats", "scales", "opacities", "colors"]
        }

    def render(self, pose, K, width, height):
        import torch
        from gsplat import rasterization

        with torch.no_grad():
            color, alpha, _ = rasterization(
                **self.data,
                viewmats=torch.as_tensor(np.linalg.inv(pose)[None], dtype=torch.float32, device="cuda"),
                Ks=torch.as_tensor(K[None], dtype=torch.float32, device="cuda"),
                width=width,
                height=height,
            )
        return color[0].cpu().numpy(), alpha[0].cpu().numpy()


class SceneAppearance:
    """Select the configured appearance renderer."""

    def __init__(self, cfg, folder):
        path = cfg.get("gaussian_asset_npz")
        self.gaussians = GaussianAppearance(read_npz(Path(folder) / path)) if path else None

    def render(self, renderer):
        rgb = renderer.render().copy()
        if self.gaussians is None:
            return rgb
        import mujoco

        native = getattr(renderer, "_renderer", renderer)
        h, w = rgb.shape[:2]
        camera = mujoco.mjv_averageCamera(*native.scene.camera)
        pose, K = camera_parameters(camera, w, h)
        color, alpha = self.gaussians.render(pose, K, w, h)
        native.enable_segmentation_rendering()
        try:
            labels = renderer.render().copy()
        finally:
            native.disable_segmentation_rendering()
        ids = np.flatnonzero(renderer._model.geom_group == 2)
        background = (labels[..., 0] < 0) | (
            np.isin(labels[..., 0], ids) & (labels[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        )
        composite = np.clip(color * 255 + (1 - alpha) * rgb, 0, 255).astype(np.uint8)
        return np.where(background[..., None], composite, rgb)
