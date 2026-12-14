"""Surface distance, differentiable MANO geometry and the ContactOpt capsule kernel."""

import json

import numpy as np

from ego_sim.perception.hand_decoder import OPENPOSE, TIPS


class TriangleSurface:
    """Represent a triangular surface for distance queries."""

    def __init__(self, triangles, require_closed=True, *, faces=None):
        import open3d as o3d
        import trimesh

        triangles = np.asarray(triangles, np.float32)
        if not len(triangles) or not np.isfinite(triangles).all():
            raise ValueError("Expected nonempty finite geometry")
        if faces is None:
            if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
                raise ValueError("Expected triangles [N,3,3]")
            mesh = trimesh.Trimesh(
                triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3), process=True
            )
        else:
            mesh = trimesh.Trimesh(triangles, np.asarray(faces), process=False)
        self.closed = bool(mesh.is_watertight)
        if require_closed and not self.closed:
            raise ValueError("Contact SDF requires a closed mesh; repair or declare a closed collision proxy")
        self.components = mesh.split(only_watertight=False, repair=False) if faces is None else [mesh]
        if self.closed and faces is None:
            for part in self.components:
                part.fix_normals()
            mesh = (
                trimesh.boolean.union(self.components, engine="manifold")
                if len(self.components) > 1
                else self.components[0]
            )
            if not mesh.is_watertight:
                raise ValueError("Collision union is not a closed surface")
        self.vertices = np.asarray(mesh.vertices, np.float32)
        self.faces = np.asarray(mesh.faces, np.uint32)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.core.Tensor(self.vertices), o3d.core.Tensor(self.faces))

    @classmethod
    def from_parts(cls, triangles):
        import trimesh

        parts = []
        for values in triangles:
            vertices = np.asarray(values).reshape(-1, 3)
            part = trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=True)
            if not part.is_watertight:
                raise ValueError("Each collision component must be closed")
            part.fix_normals()
            parts.append(part)
        if not parts:
            raise ValueError("Collision components are required")
        mesh = trimesh.boolean.union(parts, engine="manifold") if len(parts) > 1 else parts[0]
        surface = cls(mesh.vertices, faces=mesh.faces)
        surface.components = parts
        return surface

    @classmethod
    def collision(cls, geometry):
        if "object_faces" not in geometry:
            return cls(geometry["object_triangles"])
        import trimesh

        surface = cls(geometry["object_vertices"], faces=geometry["object_faces"])
        if "object_component_lengths" in geometry:
            parts = np.split(geometry["object_triangles"], np.cumsum(geometry["object_component_lengths"])[:-1])
            surface.components = [
                trimesh.Trimesh(p.reshape(-1, 3), np.arange(p.size // 3).reshape(-1, 3), process=True) for p in parts
            ]
        return surface

    def distance(self, points):
        import open3d as o3d

        if not self.closed:
            raise ValueError("Signed distance is undefined for an open visual surface")
        p = np.asarray(points, np.float32)
        if not hasattr(self, "_convex_planes"):
            from scipy.spatial import ConvexHull

            self._convex_planes = []
            for part in self.components:
                hull = ConvexHull(part.vertices)
                if not part.is_watertight or not np.isclose(abs(part.volume), hull.volume, rtol=1e-6, atol=0):
                    self._convex_planes = None
                    break
                self._convex_planes.append((part.bounds, hull.equations))
        if self._convex_planes is None:
            result = self.scene.compute_signed_distance(o3d.core.Tensor(p), nthreads=2, nsamples=5).numpy()
            outside = ((p < self.vertices.min(0)) | (p > self.vertices.max(0))).any(-1)
            result[outside] = abs(result[outside])
            return result
        inside = np.zeros(p.shape[:-1], bool)
        flat = p.reshape(-1, 3)
        for bounds, planes in self._convex_planes:
            selected = ~inside & ((p >= bounds[0]) & (p <= bounds[1])).all(-1)
            ids = np.flatnonzero(selected)
            chunk = max(1, 1048576 // len(planes))
            for start in range(0, len(ids), chunk):
                batch = ids[start : start + chunk]
                inside.flat[batch] = (flat[batch] @ planes[:, :3].T + planes[:, 3]).max(-1) <= 0
        result = self.unsigned_distance(p)
        result[inside] *= -1
        return result

    def unsigned_distance(self, points):
        import open3d as o3d

        return self.scene.compute_distance(o3d.core.Tensor(np.asarray(points, np.float32)), nthreads=2).numpy()

    def closest(self, points):
        import open3d as o3d

        result = self.scene.compute_closest_points(o3d.core.Tensor(np.asarray(points, np.float32)), nthreads=2)
        return result["points"].numpy(), result["primitive_normals"].numpy()

    def ray_intersections(self, origins, directions):
        """First surface hit along each ray; missing contact evidence is an error."""
        import open3d as o3d

        origins = np.asarray(origins, np.float32)
        directions = np.asarray(directions, np.float32)
        rays = np.concatenate([origins, directions], axis=-1)
        hit = self.scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"].numpy()
        if not np.isfinite(hit).all():
            raise ValueError("Grasp rays miss the declared contact surface")
        return origins + hit[..., None] * directions

    def grid(self, resolution=80, margin=0.20):
        lo = self.vertices.min(0) - margin
        hi = self.vertices.max(0) + margin
        axes = [np.linspace(a, b, resolution) for a, b in zip(lo, hi, strict=False)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).astype(np.float32)
        return dict(sdf=self.distance(points), low=lo, high=hi)


def sample_sdf(points, grid, low, high):
    """XYZ lattice to torch's ZYX grid_sample order; outside adds boundary distance."""
    import torch
    from torch.nn.functional import grid_sample

    normalized = (points - low) / (high - low) * 2 - 1
    bounded = normalized.clamp(-1, 1)
    sampled = grid_sample(
        grid,
        bounded[..., [2, 1, 0]].reshape(1, 1, 1, -1, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    extra = torch.linalg.vector_norm((normalized - bounded) * (high - low) / 2, dim=-1)
    return sampled.reshape(points.shape[:-1]) + extra


def mesh_sdf(points, surface, grid, low, high):
    """Use exact signed distance within one grid-cell diagonal; differentiate the selected closest point."""
    import torch

    sampled = sample_sdf(points, grid, low, high)
    spacing = (high - low) / points.new_tensor(grid.shape[-3:]).sub(1)
    with torch.no_grad():
        selected = sampled <= torch.linalg.vector_norm(spacing)
    if not selected.any():
        return sampled
    query = points[selected].detach().cpu().numpy()
    closest, _ = surface.closest(query)
    signed = surface.distance(query)
    target = torch.as_tensor(closest, device=points.device, dtype=points.dtype)
    sign = torch.as_tensor(np.where(signed < 0, -1.0, 1.0), device=points.device, dtype=points.dtype)
    exact = sign * torch.linalg.vector_norm(points[selected] - target, dim=-1)
    result = sampled.clone()
    result[selected] = exact
    return result


def scene_motion_at(geometry, times):
    """Sample scene motion at requested times."""
    from ego_sim.motion.playback import actor_poses, poses_at

    poses = geometry.get("scene_motion_poses")
    if poses is None or poses.shape[1] == 0:
        return None
    t = geometry["scene_motion_t"]
    result = []
    for i in range(poses.shape[1]):
        if f"scene_hinge_{i}" in geometry:
            hinge = json.loads(str(geometry[f"scene_hinge_{i}"]))
            actor = dict(trajectory="object_pose_obstacle", hinge=hinge)
            episode = dict(t=t, object_pose_obstacle=poses[:, i], **{hinge["angle_key"]: geometry[f"scene_angles_{i}"]})
            result.append(actor_poses(episode, actor, times))
        else:
            result.append(poses_at(t, poses[:, i], times))
    return np.stack(result, 1)


def scene_penetration(points, planes, bounds=None, motion=None, motion_index=None):
    """Signed distance inside each declared convex collision component; gaps remain gaps."""
    import torch

    depths = []
    coordinates = {-1: points}
    cloud_bounds = {}
    for i, p in enumerate(planes):
        index = int(motion_index[i]) if motion_index is not None else -1
        if index not in coordinates:
            coordinates[index] = (points - motion[:, index, None, :3, 3]) @ motion[:, index, :3, :3]
        local = coordinates[index]
        if bounds is None:
            depths.append((-(local @ p[:, :3].T + p[:, 3]).amax(-1)).clamp_min(0))
            continue
        # AABBs only cull exterior points; hull planes determine penetration.
        with torch.no_grad():
            if index not in cloud_bounds:
                cloud_bounds[index] = (local.amin(-2), local.amax(-2))
            low, high = cloud_bounds[index]
            frames = ((high >= bounds[i, 0] - 1e-6) & (low <= bounds[i, 1] + 1e-6)).all(-1)
            if not frames.any():
                continue
            selected = torch.zeros(local.shape[:-1], dtype=torch.bool, device=local.device)
            selected[frames] = ((local[frames] >= bounds[i, 0] - 1e-6) & (local[frames] <= bounds[i, 1] + 1e-6)).all(-1)
        if not selected.any():
            continue
        depth = points[..., 0] * 0
        depth[selected] = (-(local[selected] @ p[:, :3].T + p[:, 3]).amax(-1)).clamp_min(0)
        depths.append(depth)
    return torch.stack(depths).amax(0) if depths else points[..., 0] * 0


def rotation_matrix(vector):
    """Convert rotation parameters into matrices."""
    import torch

    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*vector.shape[:-1], 3, 3)
    angle = torch.linalg.vector_norm(vector, dim=-1)[..., None, None]
    eye = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return eye + torch.sinc(angle / torch.pi) * skew + 0.5 * torch.sinc(angle / (2 * torch.pi)) ** 2 * (skew @ skew)


def mano_world(layer, rotations, betas, wrists, scale, side):
    """Transform posed MANO vertices into world coordinates."""
    import torch

    mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=rotations.dtype, device=rotations.device))
    r = mirror @ rotations @ mirror if side == 0 else rotations
    p = layer(global_orient=r[:, :1], hand_pose=r[:, 1:], betas=betas)
    vertices = p.vertices
    joints = torch.cat([p.joints, vertices[:, TIPS]], dim=1)[:, OPENPOSE]
    if side == 0:
        vertices = vertices @ mirror
        joints = joints @ mirror
    root = joints[:, :1]
    return (joints - root) * scale + wrists[:, None], (vertices - root) * scale + wrists[:, None]


def anchor_grasp(joints, vertices, wrists, reference, indices):
    """Compute the grasp anchor in the object frame."""
    shift = reference - joints[:, indices].mean(1)
    return joints + shift[:, None], vertices + shift[:, None], wrists + shift


def finger_regions(vertices, joints):
    """Stable per-pose skin partition, fixed before optimization."""
    closest = np.argmin(np.sum((vertices[:, None] - joints[None]) ** 2, axis=-1), axis=1)
    return (closest >= 1) & (closest <= 4), closest >= 5


def capsule_contact(points, surface, normals, radius=0.001, top=0.0005, bottom=-0.0015):
    """ContactOpt capsule mapping; no DeepContact network or PyTorch3D required.

    Derived from facebookresearch/ContactOpt/contactopt/diffcontact.py (MIT).
    Copyright (c) Facebook, Inc. and its affiliates.
    See licenses/ContactOpt/LICENSE. Signed penetration is checked separately.
    """
    import torch

    if radius <= 0 or top <= bottom:
        raise ValueError("Positive radius and distinct ordered capsule endpoints required")
    end = surface + normals * top
    axis = normals * (bottom - top)
    delta = points - end
    fraction = ((delta * axis).sum(-1) / axis.square().sum(-1).clamp_min(1e-16)).clamp(0, 1)
    distance = torch.linalg.vector_norm(delta - fraction[..., None] * axis, dim=-1) / radius
    return (1 / (distance + 0.0001)).clamp(0, 1)
