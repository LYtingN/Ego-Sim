import numpy as np
import pytest


@pytest.mark.parametrize('order',[['right','left'],['left','right']])
def test_raw_contact_hand_identity_is_independent_of_decoded_order(order):
    from ego_sim.surface_contact import source_contact_probability
    # Deliberately asymmetric fields catch the right/left swap that symmetric
    # synthetic exports failed to expose. Vertex indices must also stay intact.
    right=np.linspace(.1,.9,778);left=np.linspace(.4,.2,778)
    fields={'right':right,'left':left}
    frame={'contact_probability':np.stack([fields[name] for name in order])}
    original=frame['contact_probability'].copy()
    for name in ['left','right']:
        assert np.array_equal(source_contact_probability(frame,{'hand_order':order},name),fields[name])
    assert np.array_equal(frame['contact_probability'],original)


def test_raw_contact_hand_order_cannot_be_guessed():
    from ego_sim.surface_contact import source_contact_probability
    for order in [None,['left','left'],['right']]:
        with pytest.raises(ValueError,match='hand_order'):
            source_contact_probability({}, {'hand_order':order},'right')


def test_contact_capsule_surface_and_far_gradient():
    import torch
    from ego_sim.contactopt_kernel import capsule_contact
    p=torch.tensor([[0.,0.,0.],[0.,0.,.02]],requires_grad=True)
    v=capsule_contact(p,torch.zeros_like(p),torch.tensor([[0.,0.,1.]]).expand_as(p))
    assert v[0]==1 and 0<v[1]<.1
    (1-v[1]).backward()
    assert p.grad[1,2]>0  # descent moves towards surface


def test_sdf_axis_order_and_gradient():
    import torch
    from ego_sim.surface_contact_geometry import sample_sdf
    axes=torch.linspace(-1,1,7);x,y,z=torch.meshgrid(axes,axes,axes,indexing='ij')
    grid=(x+2*y+3*z)[None,None]
    points=torch.tensor([[.1,.2,.3]],requires_grad=True)
    val=sample_sdf(points,grid,torch.tensor([-1.,-1.,-1.]),torch.tensor([1.,1.,1.]))
    assert val.item()==pytest.approx(1.4,abs=1e-6)
    val.sum().backward();assert np.allclose(points.grad.numpy(),[[1,2,3]],atol=1e-5)


def test_collision_components_do_not_fill_gap():
    import torch
    from ego_sim.surface_contact_geometry import scene_penetration
    from scipy.spatial import ConvexHull
    import itertools
    boxes=[]
    for cx in [-2.,2.]:
        xyz=np.array(list(itertools.product([-0.5,.5],repeat=3)))+[cx,0,0]
        boxes.append(torch.tensor(ConvexHull(xyz).equations,dtype=torch.float32))
    p=torch.tensor([[0.,0.,0.],[-2.,0.,0.]])
    depth=scene_penetration(p,boxes).numpy()
    assert depth[0]==0 and depth[1]==pytest.approx(.5)


def test_surface_playback_updates_mesh_and_object_together():
    from ego_sim.surface_contact_playback import SurfaceContactPlayback
    d=dict(t=np.array([0.,1.]),object_rotation=np.tile(np.eye(3),(2,1,1)),contact=np.ones(2,bool))
    for k,shape in [('vertices',(778,3)),('joints',(21,3)),('wrist',(3,)),('object_position',(3,))]:
        d[k]=np.stack([np.zeros(shape),np.ones(shape)])
    out=SurfaceContactPlayback(d).sample([.25])
    for k in ['vertices','joints','wrist','object_position']:assert np.allclose(out[k],.25)
    with pytest.raises(ValueError):SurfaceContactPlayback(d).sample([1.1])
    d['contact']=np.array([False,True])
    assert SurfaceContactPlayback(d).sample([.5,1.])['contact'].tolist()==[False,True]


def test_differentiable_collision_samples_match_native_playback_and_short_arcs():
    import torch
    from scipy.spatial.transform import Rotation
    from ego_sim.contact_articulation import rotation_matrix
    from ego_sim.surface_contact_playback import collision_samples,SurfaceContactPlayback,rotation_midpoints
    rng=np.random.default_rng(42)
    # Includes identical rotations and relative angles just below/above pi.
    rotations=Rotation.from_euler('z',[[0.],[0.],[179.999],[-.003]],degrees=True).as_matrix()
    t=np.array([0.,.2,.9,2.]);v=rng.normal(size=(4,7,3));p=rng.normal(size=(4,3))
    bundle=dict(t=t,vertices=v,joints=v,wrist=v[:,0],object_position=p,
                object_rotation=rotations,contact=np.ones(4,bool))
    native=SurfaceContactPlayback(bundle).sample(np.r_[t,(t[:-1]+t[1:])/2])
    actual=collision_samples(torch.tensor(v),torch.tensor(p),torch.tensor(rotations))
    for value,key in zip(actual,['vertices','object_position','object_rotation']):
        assert np.allclose(value.numpy(),native[key],atol=1e-9)
    angles=torch.tensor([[0.,0.,0.],[.3,-.2,.1],[.1,.2,-.4]],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda x:rotation_midpoints(rotation_matrix(x)),(angles,),atol=1e-5)


def test_midpoint_collision_is_detected_when_both_saved_frames_are_clear():
    import torch
    import trimesh
    from ego_sim.surface_contact_playback import collision_samples
    from ego_sim.surface_contact_geometry import TriangleSurface,mesh_sdf
    mesh=trimesh.creation.box(extents=[.04,.04,.04]);surface=TriangleSurface(mesh.vertices[mesh.faces])
    skin=torch.tensor([[[-.03,.005,0.]],[[.03,.005,0.]]],requires_grad=True)
    vertices,pos,rot=collision_samples(skin,torch.zeros((2,3)),torch.eye(3).repeat(2,1,1))
    lattice=surface.grid(10)
    distance=mesh_sdf((vertices-pos[:,None])@rot,surface,torch.tensor(lattice['sdf'])[None,None],
                      torch.tensor(lattice['low']),torch.tensor(lattice['high']))
    assert (surface.distance(skin.detach().numpy())>0).all()
    assert distance[-1].item()==pytest.approx(-.015,abs=1e-7)
    (-distance[-1]).backward()
    assert (skin.grad[:,:,1]<0).all()  # descent moves both endpoints out through +Y


def test_comparison_uses_initial_object_and_hand_at_the_same_source_time():
    from ego_sim.surface_contact_playback import comparison_states
    t=np.array([0.,1.]);d=dict(t=t,contact=np.ones(2,bool),object_rotation=np.tile(np.eye(3),(2,1,1)))
    for key,shape in [('vertices',(5,3)),('joints',(3,3)),('wrist',(3,)),('object_position',(3,))]:
        d[key]=np.stack([np.zeros(shape),np.ones(shape)])
    d['original_vertices']=d['vertices']+2;d['original_joints']=d['joints']+2
    d['object_original_position']=d['object_position']+3
    before,after=comparison_states(d,[.25])
    assert np.allclose(before['vertices'],2.25) and np.allclose(after['vertices'],.25)
    assert np.allclose(before['object_position'],3.25) and np.allclose(after['object_position'],.25)
    assert np.array_equal(before['t'],after['t'])


def test_triangle_surface_sign_is_independent_of_grid():
    import trimesh
    from ego_sim.surface_contact_geometry import TriangleSurface
    mesh=trimesh.creation.box(extents=[2.,2.,2.]);s=TriangleSurface(mesh.vertices[mesh.faces])
    assert np.allclose(s.distance(np.array([[0,0,0],[2,0,0]],np.float32)),[-1,1],atol=1e-6)


def test_mesh_distance_restores_rim_penetration_and_gradient_without_grid_tuning():
    import torch
    import trimesh
    from ego_sim.surface_contact_geometry import TriangleSurface,mesh_sdf
    mesh=trimesh.creation.box(extents=[.04,.04,.04]);surface=TriangleSurface(mesh.vertices[mesh.faces])
    lattice=surface.grid(10)
    points=torch.tensor([[.018,.01,0.],[.025,.025,0.],[.4,.1,0.]],requires_grad=True)
    result=mesh_sdf(points,surface,torch.tensor(lattice['sdf'])[None,None],
                    torch.tensor(lattice['low']),torch.tensor(lattice['high']))
    assert result[0].item()==pytest.approx(-.002,abs=1e-7)
    assert result[1].item()==pytest.approx(np.sqrt(2)*.005,abs=1e-7)
    gradient=torch.autograd.grad(result[:2].sum(),points)[0]
    assert np.allclose(gradient[0].numpy(),[1,0,0],atol=1e-6)
    assert np.allclose(gradient[1].numpy(),[2**-.5,2**-.5,0],atol=1e-6)
    assert torch.isfinite(result).all()


def test_broadphase_preserves_depths_and_gradients():
    import torch
    import trimesh
    from scipy.spatial import ConvexHull
    from ego_sim.surface_contact_geometry import scene_penetration
    mesh=trimesh.creation.icosphere(subdivisions=1,radius=1.)
    planes=[torch.tensor(ConvexHull(mesh.vertices).equations,dtype=torch.float32)]
    bounds=torch.tensor(np.array([[mesh.vertices.min(0),mesh.vertices.max(0)]]),dtype=torch.float32)
    p=torch.tensor([[.2,.1,.1],[.9,.9,0.],[2.,2.,2.]],requires_grad=True)
    a=scene_penetration(p,planes);ga=torch.autograd.grad(a.sum(),p)[0]
    b=scene_penetration(p,planes,bounds);gb=torch.autograd.grad(b.sum(),p)[0]
    assert torch.allclose(a,b) and torch.allclose(ga,gb)


def test_review_cache_cannot_change_inputs_or_gates():
    import copy
    from ego_sim.surface_contact import compatible_review_cache
    original=dict(baseline_scene='/scene',videos=[dict(id='a',split='fit')],surface_contact=dict(iterations=100,gates=dict(penetration_m=.003)))
    new=copy.deepcopy(original);new['surface_contact']['review_existing_run']='/run'
    assert compatible_review_cache(original,new)
    new['surface_contact']['gates']['penetration_m']=.005
    assert not compatible_review_cache(original,new)


def test_refit_does_not_write_through_to_previous_generated_trajectory(tmp_path,monkeypatch):
    import json,shutil
    from ego_sim import surface_contact
    from ego_sim import scene_visibility_probe
    base=tmp_path/'base';src=base/'clip/mjlab';src.mkdir(parents=True)
    (base/'parameters.json').write_text(json.dumps(dict(episodes=[dict(id='clip')])))
    (src/'scene.json').write_text(json.dumps(dict(replay={})))
    for name in ['episode.npz','hand-object-trajectory.npz','fit-report.json']:(src/name).write_bytes(b'previous')
    def clone(source,dest,*args):
        dest.mkdir(parents=True);shutil.copy2(source/'scene.json',dest/'scene.json');shutil.copy2(source/'episode.npz',dest/'episode.npz')
        return dict(replay={})
    monkeypatch.setattr(scene_visibility_probe,'clone_config',clone)
    monkeypatch.setattr(surface_contact,'optimize',lambda *args:({'t':np.array([0.,1.])},{'test':True}))
    events=tmp_path/'events.json';events.write_text('{}')
    req=tmp_path/'request.json';req.write_text(json.dumps(dict(baseline_scene=str(base),surface_contact=dict(episodes=['clip'],events=str(events)))))
    out=tmp_path/'output';surface_contact.fit(req,tmp_path/'prepared',out)
    assert (src/'hand-object-trajectory.npz').read_bytes()==b'previous'
    assert (src/'fit-report.json').read_bytes()==b'previous'
    assert not (out/'scene/clip/mjlab/hand-object-trajectory.npz').is_symlink()
