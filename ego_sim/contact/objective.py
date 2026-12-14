"""CPF/HOMan-inspired regional contact and silhouette objectives; see docs/contact_workflow.md."""

import numpy as np
from scipy.spatial import ConvexHull


def temporal_penalties(vertices, local_patch, contact, dt):
    """Squared acceleration and contact slip per playback second."""
    import torch

    zero = vertices.sum() * 0
    velocity = torch.diff(vertices, dim=0) / dt[:, None, None]
    acceleration = torch.diff(velocity, dim=0) / ((dt[1:] + dt[:-1]) / 2)[:, None, None]
    stable = contact[1:] & contact[:-1]
    slip = torch.diff(local_patch, dim=0)[stable] / dt[stable, None, None]
    return (
        acceleration.square().mean() if acceleration.numel() else zero,
        slip.square().mean() if slip.numel() else zero,
    )


def object_image_observations(inp):
    """Object evidence has its own timestamps; support older shared-grid runs."""
    return dict(
        t=inp.get("object_obs_t", inp["obs_t"]),
        camera=inp.get("object_obs_camera", inp["obs_camera"]),
        intrinsics=inp.get("object_obs_intrinsics", inp["obs_intrinsics"]),
        fit=inp.get("object_obs_fit", inp["obs_fit"]),
        valid=inp["obs_object_valid"],
        mask=inp["obs_object_mask"],
        human=inp["obs_human_mask"],
    )


def object_evidence(masks, source_t, source_K, episode, model_size, interval, settings):
    """Preserve mask times and interpolate camera/K, never interpolate labels."""
    from ego_sim.geometry.camera_model import projection_intrinsics_at
    from ego_sim.motion.playback import linear_at, rotations_at

    t = np.asarray(masks["t"])
    n = len(t)
    if n < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Object evidence requires increasing finite timestamps")
    if masks["masks"].shape != masks["human"].shape or len(masks["masks"]) != n:
        raise ValueError("Object mask timeline and shapes disagree")
    obj = masks_to_model_grid(masks["masks"], model_size)
    human = masks_to_model_grid(masks["human"], model_size)
    camera = np.tile(np.eye(4), (n, 1, 1))
    camera[:, :3, :3] = rotations_at(episode["t"], episode["camera"][:, :3, :3], t)
    camera[:, :3, 3] = linear_at(episode["t"], episode["camera"][:, :3, 3], t)
    supported = (t >= max(source_t[0], episode["t"][0])) & (t <= min(source_t[-1], episode["t"][-1]))
    K = projection_intrinsics_at(episode, linear_at(source_t, source_K, t), t)
    return dict(
        object_obs_t=t.copy(),
        object_obs_camera=camera,
        object_obs_intrinsics=K,
        object_obs_fit=np.arange(n) % settings["heldout_every"] != settings["heldout_offset"],
        object_obs_supported=supported,
        obs_object_mask=obj,
        obs_human_mask=human,
        obs_object_valid=obj.any((1, 2)) & supported & (t >= interval[0]) & (t <= interval[1]),
    )


def masks_to_model_grid(masks, model_size):
    """Use the same pixel-center resize AND padding as the camera intrinsics."""
    import cv2

    from ego_sim.perception.texture import padded_transform

    source_size = masks.shape[:0:-1]  # batched N,H,W -> W,H
    transform = padded_transform(source_size, model_size)
    return np.array(
        [
            cv2.warpAffine(
                mask.astype(np.uint8),
                transform[:2],
                model_size,
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
            for mask in masks
        ]
    )


def anatomical_patches(weights, probability, contact, count):
    """Stable MANO skin regions; confidence varies over time, identity does not."""
    labels = np.asarray(weights).argmax(-1)
    patches = []
    for bones in [(13, 14, 15), (1, 2, 3), (4, 5, 6)]:
        ids = np.flatnonzero(np.isin(labels, bones))
        score = np.nanmean(probability[contact][:, ids], axis=0)
        patches.append(ids[np.argsort(score)[-count:]])
    patches = np.stack(patches)
    confidence = np.maximum(np.nan_to_num(probability[:, patches]), 1e-4)
    confidence /= confidence.sum(-1, keepdims=True)
    return patches, confidence


def contact_region(surface, bounds=None):
    """Select closed collision components for a labelled handle/affordance."""
    if bounds is None:
        return surface
    from ego_sim.contact.geometry import TriangleSurface

    bounds = np.asarray(bounds, float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("Contact region requires finite increasing local bounds")
    parts = [
        p.triangles
        for p in surface.components
        if np.all(p.bounds[0] >= bounds[0] - 1e-6) and np.all(p.bounds[1] <= bounds[1] + 1e-6)
    ]
    if not parts:
        raise ValueError("Contact region contains no complete closed collision components")
    return TriangleSurface.from_parts(parts)


def opposed_anchors(surface, joints, rotation, axis=None):
    """Observed thumb/finger direction sets a paired surface prior, not a pose label."""
    direction = (joints[:, [3, 4]].mean(1) - joints[:, [11, 12]].mean(1))[:, None] @ rotation
    direction = direction[:, 0]
    if axis is not None:
        axis = np.asarray(axis, float)
        axis /= np.linalg.norm(axis)
        direction -= (direction @ axis)[:, None] * axis
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if np.any(length < 1e-6):
        raise ValueError("Video grasp direction is ambiguous; contact annotations required")
    direction /= length
    vertices = surface.vertices
    center = (vertices.min(0) + vertices.max(0)) / 2
    radius = np.linalg.norm(vertices.max(0) - vertices.min(0))
    # A nearest-point query from far away snaps box-like handles to corners,
    # where multiple face normals disagree. Intersect the observed grasp line
    # with the actual mesh instead of selecting its directional extremum.
    thumb = surface.ray_intersections(center + direction * radius, -direction)
    opposing = surface.ray_intersections(center - direction * radius, direction)
    return np.stack([thumb, opposing, opposing], axis=1)


def project(points, camera, intrinsics):
    """Project geometry for the image alignment term."""
    cam = (points - camera[:, None, :3, 3]) @ camera[:, :3, :3]
    pixel = cam @ intrinsics.transpose(-1, -2)
    return pixel[..., :2] / pixel[..., 2:].clamp_min(0.02)


class SilhouetteObjective:
    """Sample an image ROI, ignoring observed human occlusion in both losses."""

    def __init__(self, masks, human, valid, fit, resolution=48, softness_px=1.0):
        import torch

        self.indices = np.flatnonzero(valid & fit)
        if not len(self.indices):
            raise ValueError("No independent object masks in fitting frames")
        grids, targets, keeps = [], [], []
        for i in self.indices:
            mask = masks[i]
            yy, xx = np.nonzero(mask)
            if not len(xx):
                raise ValueError("Empty valid object mask")
            # Include surrounding evidence so a large projected hull is penalized.
            margin = max(8.0, max(np.ptp(xx), np.ptp(yy)) * 0.75)
            x = np.linspace(max(0, xx.min() - margin), min(mask.shape[1] - 1, xx.max() + margin), resolution)
            y = np.linspace(max(0, yy.min() - margin), min(mask.shape[0] - 1, yy.max() + margin), resolution)
            gx, gy = np.meshgrid(x, y)
            ix = gx.round().astype(int)
            iy = gy.round().astype(int)
            grids.append(np.stack([gx.ravel(), gy.ravel()], -1))
            target = mask[iy, ix].ravel()
            targets.append(target)
            keeps.append(~human[i, iy, ix].ravel() | target)
        self.grid = torch.tensor(np.array(grids), dtype=torch.float32)
        self.target = torch.tensor(np.array(targets), dtype=torch.float32)
        self.keep = torch.tensor(np.array(keeps), dtype=torch.float32)
        self.softness = softness_px
        self.edges = None

    def __call__(self, projected, refresh=False):
        import torch

        pixels = projected[self.indices]
        if refresh or self.edges is None:
            self.edges = []
            for frame in pixels.detach().cpu().numpy():
                ids = ConvexHull(frame).vertices.copy()
                self.edges.append(
                    (
                        torch.as_tensor(ids, device=pixels.device),
                        torch.as_tensor(np.roll(ids, -1).copy(), device=pixels.device),
                    )
                )
        losses = []
        for i, (a, b) in enumerate(self.edges):
            start = pixels[i, a]
            edge = pixels[i, b] - start
            offset = self.grid[i].to(pixels.device)[:, None] - start
            distance = (edge[:, 0] * offset[..., 1] - edge[:, 1] * offset[..., 0]) / edge.norm(dim=-1).clamp_min(1e-6)
            silhouette = torch.sigmoid(distance.min(-1).values / self.softness)
            target = self.target[i].to(pixels.device)
            keep = self.keep[i].to(pixels.device)
            # Normalized by foreground, preventing small objects disappearing in a large ROI.
            losses.append(((silhouette - target).square() * keep).sum() / target.sum().clamp_min(1))
        return torch.stack(losses).mean()


def mask_iou(vertices, faces, camera, intrinsics, mask, human):
    """Hard triangle rasterization, independent of the differentiable convex proxy."""
    import cv2

    points = (vertices - camera[:3, 3]) @ camera[:3, :3]
    if np.any(points[:, 2] <= 0.02):
        return 0.0
    pix = points @ intrinsics.T
    pix = pix[:, :2] / pix[:, 2:]
    rendered = np.zeros(mask.shape, np.uint8)
    # Clamp before integer conversion; offscreen triangles remain safely outside.
    pix = np.clip(pix, -100000, 100000).round().astype(np.int32)
    for face in faces:
        cv2.fillConvexPoly(rendered, pix[face], 1)
    keep = ~human | mask
    visible = rendered.astype(bool) & keep
    union = (visible | mask).sum()
    return float((visible & mask).sum() / union) if union else 0.0
