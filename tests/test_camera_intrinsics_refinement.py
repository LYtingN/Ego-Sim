import numpy as np
import pytest
from ego_sim.camera_intrinsics_refinement import (shared_intrinsics,observation_intrinsics,
    preserve_wrist_projection,feasible_pose_scale,projection_intrinsics_at)


def test_hand_seed_preserves_source_wrist_pixels_depth_and_bone_vectors():
    rng=np.random.default_rng(9);hands=rng.normal(0,.02,(3,2,21,3))+[.1,.1,1.]
    source=np.tile(np.array([[220.,0,192],[0,220.,112],[0,0,1]]),(3,1,1));target=shared_intrinsics(source,180.)
    original=hands.copy();changed=preserve_wrist_projection(hands,source,target)
    def pixel(K,h):
        p=np.einsum('tij,thj->thi',K,h[:,:,0]);return p[...,:2]/p[...,2:]
    assert np.allclose(pixel(source,hands),pixel(target,changed),atol=1e-10)
    assert np.allclose(changed-changed[:,:,:1],hands-hands[:,:,:1],atol=1e-12)
    assert np.array_equal(changed[:,:,0,2],hands[:,:,0,2])
    assert np.array_equal(hands,original)


def test_calibration_is_transported_through_capture_padding_grid():
    from ego_sim.motion_reconstruction import padded_transform
    source=np.array([[220.,0,192],[0,220.,112],[0,0,1.]])
    target=shared_intrinsics(source[None],180.)[0];A=padded_transform((768,432),(384,224))
    capture_source=np.linalg.inv(A)@source
    assert np.allclose(observation_intrinsics(capture_source,source,target),np.linalg.inv(A)@target)


def test_feasible_backtrack_prevents_collapse_on_every_edge():
    seed=np.tile(np.eye(4),(3,1,1));seed[:,0,3]=[0,1,2]
    result=seed.copy();result[:,0,3]=[0,.1,-1]
    pairs=[dict(ia=0,ib=1),dict(ia=1,ib=2)]
    alpha=feasible_pose_scale(seed,result,pairs,.25)
    repaired=seed+alpha*(result-seed)
    assert 0<alpha<1
    for p in pairs:assert np.linalg.norm(repaired[p['ia'],:3,3]-repaired[p['ib'],:3,3])>=.25
    assert feasible_pose_scale(seed,seed,pairs,.25)==1.


def test_projection_intrinsics_preserve_observations_and_reject_extrapolation():
    original=np.tile(np.eye(3),(3,1,1));before=original.copy()
    K=original.copy();K[:,0,0]=K[:,1,1]=190.
    ep=dict(intrinsics_refined=True,calibration_source_t=[0.,.5,1.],calibration_intrinsics=K)
    result=projection_intrinsics_at(ep,original,[.1,.3,.9])
    assert np.all(result[:,0,0]==190.) and np.array_equal(original,before)
    assert np.array_equal(projection_intrinsics_at({},original,[.1,.3,.9]),original)
    with pytest.raises(ValueError,match='support'):projection_intrinsics_at(ep,original,[1.1])
