"""Compare frozen contact objectives with native geometry at identical states.

This diagnostic neither fits a pose nor changes acceptance thresholds. Grid
errors, interpolation effects and visual/collision geometry are kept separate.
"""
import numpy as np

from .surface_contact_geometry import TriangleSurface, sample_sdf, mesh_sdf
from .surface_contact_playback import SurfaceContactPlayback


def compare_distances(times, local, surface, resolution):
    import torch
    exact=surface.distance(local)
    lattice=surface.grid(resolution)
    with torch.no_grad():
        sampled=sample_sdf(torch.as_tensor(local,dtype=torch.float32),
            torch.as_tensor(lattice['sdf'])[None,None],torch.as_tensor(lattice['low']),
            torch.as_tensor(lattice['high'])).numpy()
        refined=mesh_sdf(torch.as_tensor(local,dtype=torch.float32),surface,
            torch.as_tensor(lattice['sdf'])[None,None],torch.as_tensor(lattice['low']),
            torch.as_tensor(lattice['high'])).numpy()
    delta=sampled-exact
    i,j=np.unravel_index(np.argmin(exact),exact.shape)
    near=abs(exact)<=.02
    return dict(grid_spacing_m=((lattice['high']-lattice['low'])/(resolution-1)).tolist(),
        grid_resolution=resolution,grid_margin_m=.20,
        native_max_penetration_m=float(max(0.,-exact.min())),
        grid_max_penetration_m=float(max(0.,-sampled.min())),
        mesh_corrected_max_penetration_m=float(max(0.,-refined.min())),
        mesh_corrected_near_surface_error_max_m=float(abs(refined[near]-exact[near]).max()) if near.any() else None,
        near_surface_error_p95_m=float(np.quantile(abs(delta[near]),.95)) if near.any() else None,
        near_surface_error_max_m=float(abs(delta[near]).max()) if near.any() else None,
        native_inside_grid_outside_samples=int(((exact<0)&(sampled>=0)).sum()),
        worst_native=dict(time_s=float(times[i]),vertex_index=int(j),
            point_object=local[i,j].tolist(),native_signed_distance_m=float(exact[i,j]),
            grid_signed_distance_m=float(sampled[i,j]),grid_underestimation_m=float(delta[i,j])))


def audit(bundle,inp,geometry,settings):
    from .joint_contact import mask_iou,object_image_observations
    t=bundle['t'];mid=(t[1:]+t[:-1])/2
    playback=SurfaceContactPlayback(bundle)
    surface=TriangleSurface(geometry['object_triangles'])
    distances={}
    for name,times in [('knots',t),('midpoints',mid)]:
        p=playback.sample(times);local=(p['vertices']-p['object_position'][:,None])@p['object_rotation']
        distances[name]=compare_distances(times,local,surface,settings['sdf_resolution'])
    observation_t=inp['obs_t'];supported=(observation_t>=t[0])&(observation_t<=t[-1])
    rows=[];visual=TriangleSurface(geometry['visual_triangles'])
    object_unsupported=[]
    if 'obs_object_valid' in inp:
        obs=object_image_observations(inp);object_t=obs['t']
        object_supported=(object_t>=t[0])&(object_t<=t[-1])
        object_unsupported=np.flatnonzero(~object_supported&obs['valid']).tolist()
        ids=np.flatnonzero(obs['valid']&object_supported)
        p=playback.sample(object_t[ids])
        collision_vertices=np.unique(geometry['object_triangles'].reshape(-1,3),axis=0)
        world=collision_vertices[None]@bundle['object_rotation'].swapaxes(-1,-2)+bundle['object_position'][:,None]
        for j,i in enumerate(ids):
            right=int(np.clip(np.searchsorted(t,object_t[i]),1,len(t)-1));left=right-1
            a=(object_t[i]-t[left])/(t[right]-t[left])
            old_world=world[left]*(1-a)+world[right]*a
            rigid_world=collision_vertices@p['object_rotation'][j].T+p['object_position'][j]
            values={}
            for name,mesh in [('collision',surface),('visual',visual)]:
                v=mesh.vertices@p['object_rotation'][j].T+p['object_position'][j]
                values[name]=mask_iou(v,mesh.faces,obs['camera'][i],obs['intrinsics'][i],obs['mask'][i],obs['human'][i])
            rows.append(dict(index=int(i),time_s=float(object_t[i]),fit=bool(obs['fit'][i]),
                iou=values,linear_vertex_vs_rigid_interpolation_max_m=float(np.linalg.norm(old_world-rigid_world,axis=-1).max())))
    return dict(distances=distances,image_geometry=rows,
        unsupported_observation_indices=np.flatnonzero(~supported).tolist(),
        unsupported_valid_hand_observation_indices=np.flatnonzero(~supported&inp['obs_valid']).tolist(),
        unsupported_valid_object_observation_indices=object_unsupported,
        scopes=['The final saved state is compared; old optimization logs were sampled before Adam updates and subtract penetration slack.',
                'Grid-only and mesh-corrected distances are reported separately; consult the fit manifest for the backend that produced the trajectory.',
                'Exact knot and midpoint distances are separate; an interpolation failure is not automatically an SDF error.',
                'Collision and visual IoUs share the same rigid pose, source timestamp, camera and masks.',
                'A low grid approximation error does not establish correct scene, hand or object reconstruction.'])
