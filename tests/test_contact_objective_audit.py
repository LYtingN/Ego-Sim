import numpy as np
import pytest


def test_audit_exposes_grid_missing_small_object_interior():
    import trimesh
    from ego_sim.surface_contact_geometry import TriangleSurface
    from ego_sim.contact_objective_audit import compare_distances
    mesh=trimesh.creation.box(extents=[.04,.04,.04])
    surface=TriangleSurface(mesh.vertices[mesh.faces])
    points=np.array([[[0.,0.,0.],[.018,0.,0.],[.03,0.,0.]]])
    report=compare_distances(np.array([2.]),points,surface,10)
    assert report['native_max_penetration_m']==pytest.approx(.02,abs=1e-6)
    assert report['grid_max_penetration_m']==0
    assert report['native_inside_grid_outside_samples']==2
    assert report['worst_native']['time_s']==2.
    assert report['worst_native']['vertex_index']==0
    assert report['worst_native']['grid_underestimation_m']>.02


def test_audit_separates_visual_mesh_and_unsupported_observations():
    import trimesh
    from scipy.spatial.transform import Rotation
    from ego_sim.contact_objective_audit import audit
    small=trimesh.creation.box(extents=[.04,.04,.04])
    large=trimesh.creation.box(extents=[.08,.08,.08])
    bundle=dict(t=np.array([0.,1.]),object_rotation=Rotation.from_euler('z',[[0.],[90.]],degrees=True).as_matrix(),
        object_position=np.array([[0.,0.,1.],[0.,0.,1.]]),contact=np.ones(2,bool))
    for name,shape in [('vertices',(3,3)),('joints',(3,3)),('wrist',(3,))]:
        bundle[name]=np.ones((2,*shape))*.5
    masks=np.zeros((2,40,40),bool);masks[:,15:26,15:26]=True
    inp=dict(obs_t=np.array([.5,1.1]),obs_valid=np.ones(2,bool),obs_object_valid=np.ones(2,bool),
        obs_fit=np.array([True,False]),obs_camera=np.tile(np.eye(4),(2,1,1)),
        obs_intrinsics=np.tile(np.array([[100.,0,20],[0,100.,20],[0,0,1.]]),(2,1,1)),
        obs_object_mask=masks,obs_human_mask=np.zeros_like(masks))
    geometry=dict(object_triangles=small.vertices[small.faces],visual_triangles=large.vertices[large.faces])
    original={k:v.copy() for k,v in bundle.items()}
    report=audit(bundle,inp,geometry,{'sdf_resolution':10})
    assert report['unsupported_valid_object_observation_indices']==[1]
    assert len(report['image_geometry'])==1
    row=report['image_geometry'][0]
    assert row['iou']['visual']>row['iou']['collision']
    assert row['linear_vertex_vs_rigid_interpolation_max_m']>.005
    assert all(np.array_equal(bundle[k],value) for k,value in original.items())
