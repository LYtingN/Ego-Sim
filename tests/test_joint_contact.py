import numpy as np
import torch

from ego_sim.joint_contact import anatomical_patches, SilhouetteObjective, opposed_anchors, mask_iou


def test_independent_object_times_preserve_masks_and_interpolate_only_camera():
    from ego_sim.joint_contact import object_evidence,object_image_observations
    source_t=np.array([0.,1.]);camera=np.tile(np.eye(4),(2,1,1));camera[1,0,3]=2.
    K=np.tile(np.eye(3),(2,1,1));K[:,0,0]=[100.,200.]
    times=np.array([-.1,.25,.75,1.1]);masks=np.zeros((4,10,10),bool)
    for i in range(4):masks[i,2+i,4]=True
    data=dict(masks=masks,human=np.zeros_like(masks),t=times)
    out=object_evidence(data,source_t,K,dict(t=source_t,camera=camera),(10,10),[0.,1.],
                        dict(heldout_every=2,heldout_offset=1))
    assert np.array_equal(out['object_obs_t'],times)
    assert np.array_equal(out['obs_object_mask'],masks)
    assert out['obs_object_valid'].tolist()==[False,True,True,False]
    assert out['object_obs_fit'].tolist()==[True,False,True,False]
    assert np.allclose(out['object_obs_camera'][1:3,0,3],[.5,1.5])
    assert np.allclose(out['object_obs_intrinsics'][1:3,0,0],[125.,175.])
    # Hand arrays remain a different length, and cannot silently overwrite the
    # object time or its independently frozen fit/held-out partition.
    inp=dict(obs_t=source_t,obs_camera=camera,obs_intrinsics=K,obs_fit=np.ones(2,bool),**out)
    view=object_image_observations(inp)
    assert len(view['t'])==4 and np.array_equal(view['fit'],out['object_obs_fit'])


def test_source_masks_match_padded_camera_grid_not_stretched_image():
    from ego_sim.joint_contact import masks_to_model_grid
    mask=np.ones((1,432,768),bool)
    output=masks_to_model_grid(mask,(384,224))
    assert output.shape==(1,224,384)
    assert not output[:,:4].any() and not output[:,-4:].any()
    assert output[:,4:-4].all()
    mask[:]=False;mask[:,100:120,200:220]=True
    output=masks_to_model_grid(mask,(384,224))
    y,x=np.nonzero(output[0])
    assert 53<=y.min()<=54 and 62<=y.max()<=63
    assert 99<=x.min()<=100 and 108<=x.max()<=109


def test_anatomical_contact_keeps_finger_identity_and_time_confidence():
    weights=np.eye(16)[np.repeat(np.arange(16),4)]
    probability=np.ones((3,64)); probability[0,52]=20; probability[2,53]=20
    patch, confidence=anatomical_patches(weights,probability,np.ones(3,bool),8)
    assert np.all(np.isin(weights[patch[0]].argmax(-1),[13,14,15]))
    assert np.all(np.isin(weights[patch[1]].argmax(-1),[1,2,3]))
    assert np.all(np.isin(weights[patch[2]].argmax(-1),[4,5,6]))
    assert np.allclose(confidence.sum(-1),1)
    assert not np.allclose(confidence[0],confidence[2])


def test_silhouette_gradient_moves_object_towards_observation():
    mask=np.zeros((1,40,40),bool);mask[:,12:29,12:29]=True
    objective=SilhouetteObjective(mask,np.zeros_like(mask),np.array([True]),np.array([True]),32,1.)
    square=torch.tensor([[[12.,12.],[28.,12.],[28.,28.],[12.,28.]]])
    shift=torch.tensor([5.,0.],requires_grad=True)
    loss=objective(square+shift,refresh=True);loss.backward()
    assert shift.grad[0]>0 and torch.isfinite(shift.grad).all()
    assert objective(square,refresh=True)<loss


def test_occluded_pixels_do_not_force_silhouette_shrinkage():
    mask=np.zeros((1,40,40),bool);mask[:,12:29,12:21]=True
    human=np.zeros_like(mask);human[:,:,21:]=True
    square=torch.tensor([[[12.,12.],[28.,12.],[28.,28.],[12.,28.]]])
    occluded=SilhouetteObjective(mask,human,np.ones(1,bool),np.ones(1,bool))
    exposed=SilhouetteObjective(mask,np.zeros_like(human),np.ones(1,bool),np.ones(1,bool))
    assert occluded(square)<exposed(square)*.5


def test_contact_anchors_span_real_mesh_and_raster_is_independent():
    import trimesh
    from ego_sim.surface_contact_geometry import TriangleSurface
    mesh=trimesh.creation.box(extents=[.06,.06,.1]);surface=TriangleSurface(mesh.vertices[mesh.faces])
    joints=np.zeros((1,21,3));joints[:,[3,4],0]=.04;joints[:,[11,12],0]=-.04
    anchors=opposed_anchors(surface,joints,np.eye(3)[None],[0,0,1])
    assert anchors[0,0,0]>.029 and np.all(anchors[0,1:,0]<-.029)
    assert np.max(abs(surface.distance(anchors)))<1e-5
    K=np.array([[100,0,20],[0,100,20],[0,0,1.]])
    xyz=np.array([[-.08,-.08,1],[.08,-.08,1],[.08,.08,1],[-.08,.08,1]])
    mask=np.zeros((40,40),bool);mask[12:29,12:29]=True
    faces=np.array([[0,1,2],[0,2,3]])
    assert mask_iou(xyz,faces,np.eye(4),K,mask,np.zeros_like(mask))==1.
    assert mask_iou(xyz+[.1,0,0],faces,np.eye(4),K,mask,np.zeros_like(mask))<.4
