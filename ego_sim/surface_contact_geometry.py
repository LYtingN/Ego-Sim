"""Triangle-surface queries and differentiable sampled SDF, in object coordinates."""
import numpy as np


class TriangleSurface:
    def __init__(self, triangles):
        import open3d as o3d
        import trimesh
        triangles = np.asarray(triangles, np.float32)
        mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3), process=True)
        if not mesh.is_watertight:
            raise ValueError('Contact SDF requires a closed mesh; repair or declare a closed collision proxy')
        mesh.fix_normals()
        self.vertices = np.asarray(mesh.vertices, np.float32)
        self.faces = np.asarray(mesh.faces, np.uint32)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.core.Tensor(self.vertices), o3d.core.Tensor(self.faces))

    def distance(self, points):
        import open3d as o3d
        p = np.asarray(points, np.float32)
        # Majority rays avoid a single edge/vertex hit inverting the sign.
        return self.scene.compute_signed_distance(o3d.core.Tensor(p), nthreads=2, nsamples=5).numpy()

    def closest(self, points):
        import open3d as o3d
        result = self.scene.compute_closest_points(o3d.core.Tensor(np.asarray(points, np.float32)), nthreads=2)
        return result['points'].numpy(), result['primitive_normals'].numpy()

    def grid(self, resolution=80, margin=.20):
        lo = self.vertices.min(0) - margin
        hi = self.vertices.max(0) + margin
        axes = [np.linspace(a, b, resolution) for a, b in zip(lo, hi)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).astype(np.float32)
        return dict(sdf=self.distance(points), low=lo, high=hi)


def sample_sdf(points, grid, low, high):
    """XYZ lattice to torch's ZYX grid_sample order; outside adds boundary distance."""
    import torch
    from torch.nn.functional import grid_sample
    normalized = (points-low) / (high-low)*2-1
    bounded = normalized.clamp(-1, 1)
    sampled = grid_sample(grid, bounded[..., [2, 1, 0]].reshape(1, 1, 1, -1, 3),
                          mode='bilinear', padding_mode='border', align_corners=True)
    extra = torch.linalg.vector_norm((normalized-bounded)*(high-low)/2, dim=-1)
    return sampled.reshape(points.shape[:-1]) + extra


def mesh_sdf(points, surface, grid, low, high):
    """Use native signed mesh distance inside and near the zero level set.

    Trilinear SDF error can be comparable to the permitted penetration around
    rims. A cell diagonal bounds the interpolation error of a 1-Lipschitz SDF.
    Query exact closest points there; retain the cheaper grid for distant skin.
    Closest-point selection is discrete, while the selected distance has the
    local gradient of the mesh distance away from medial-axis ties.
    """
    import torch
    sampled=sample_sdf(points,grid,low,high)
    spacing=(high-low)/points.new_tensor(grid.shape[-3:]).sub(1)
    with torch.no_grad():selected=sampled<=torch.linalg.vector_norm(spacing)
    if not selected.any():return sampled
    query=points[selected].detach().cpu().numpy()
    closest,_=surface.closest(query);signed=surface.distance(query)
    target=torch.as_tensor(closest,device=points.device,dtype=points.dtype)
    sign=torch.as_tensor(np.where(signed<0,-1.,1.),device=points.device,dtype=points.dtype)
    exact=sign*torch.linalg.vector_norm(points[selected]-target,dim=-1)
    result=sampled.clone();result[selected]=exact
    return result


def scene_penetration(points, planes, bounds=None):
    """Signed distance inside each declared convex collision component; gaps remain gaps."""
    import torch
    depths = []
    for i,p in enumerate(planes):
        if bounds is None:
            depths.append((-(points @ p[:, :3].T + p[:, 3]).amax(-1)).clamp_min(0))
            continue
        # Outside a convex component's AABB penetration and its gradient are
        # exactly zero. Never exclude points merely because they are distant
        # from a sampled surface, or approximate the object by its AABB.
        with torch.no_grad():
            selected=((points>=bounds[i,0]-1e-6)&(points<=bounds[i,1]+1e-6)).all(-1)
        depth=points[...,0]*0
        if selected.any():
            depth[selected]=(-(points[selected]@p[:,:3].T+p[:,3]).amax(-1)).clamp_min(0)
        depths.append(depth)
    return torch.stack(depths).amax(0) if depths else points[..., 0]*0
