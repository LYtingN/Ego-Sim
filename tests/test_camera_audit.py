import numpy as np
import pytest

from ego_sim.camera_audit import reprojection, consistent, sample_indices
from ego_sim.world_registration import RegistrationConfig


def test_photo_correspondences_detect_lost_anchor_after_depth_correction():
    rng=np.random.default_rng(17)
    points=rng.uniform([-1,-1,2],[1,1,4],(100,3));K=np.diag([500.,500.,1.])
    projected=points@K.T;pixels=projected[:,:2]/projected[:,2:]
    photo=np.eye(4);changed=photo.copy();changed[1,3]=.2
    cfg=RegistrationConfig()
    original,_=reprojection(points,pixels,photo,K,cfg.validation_px)
    corrected,_=reprojection(points,pixels,changed,K,cfg.validation_px)
    assert consistent(original,cfg)
    assert not consistent(corrected,cfg)
    assert corrected['held_median_px']>20


def test_no_matches_and_points_behind_camera_are_not_camera_evidence():
    cfg=RegistrationConfig();K=np.eye(3);camera=np.eye(4)
    empty,_=reprojection(np.empty((0,3)),np.empty((0,2)),camera,K,10)
    assert not consistent(empty,cfg)
    points=np.tile([0.,0.,-2.],(40,1));pixels=np.zeros((40,2))
    wrong,_=reprojection(points,pixels,camera,K,10)
    assert wrong['held_positive_depth_fraction']==0 and not consistent(wrong,cfg)
    assert wrong['held_median_px'] is None


def test_audit_samples_do_not_silently_clamp_to_video_end():
    raw=dict(t=np.arange(10))
    assert sample_indices(dict(camera_samples=[0,3,6]),raw,{})==[0,3,6]
    with pytest.raises(ValueError,match='in-range'):sample_indices(dict(camera_samples=[10]),raw,{})
    with pytest.raises(ValueError,match='unique'):sample_indices(dict(camera_samples=[3,3]),raw,{})


def test_table_outline_cannot_overwrite_a_validated_photo_anchor(monkeypatch):
    import ego_sim.support_registration as support
    poses=np.tile(np.eye(4),(5,1,1));poses[:,0,3]=np.arange(5)*.1
    original=poses.copy();protected=np.array([True,True,False,True,False])
    frame=dict(rgb=np.zeros((20,20,3),np.uint8),intrinsics=np.eye(3))
    monkeypatch.setattr(support,'support_outline',lambda a:[])
    monkeypatch.setattr(support,'table_evidence',lambda *a:dict(depth_filter_applied=False))
    monkeypatch.setattr(support,'overlap',lambda *a:.5)
    def false_fit(polygons,seed,K,e):
        shifted=seed.copy();shifted[2,3]-=.2
        return shifted,dict(iou=.95,evaluations=1)
    monkeypatch.setattr(support,'fit_camera',false_fit)
    result,records,_,_=support.register_sequence(poses,[frame]*5,np.arange(5.),[],protected=protected)
    np.testing.assert_array_equal(result[protected],original[protected])
    np.testing.assert_array_equal(poses,original)
    assert all(records[i]['photo_anchor_preserved'] for i in np.flatnonzero(protected))
    assert result[2,2,3]<0 # The independently unprotected outline fit still runs.


def test_head_smoothing_does_not_move_registered_camera_rays(tmp_path):
    import json
    from ego_sim.motion_reconstruction import smooth
    registration=tmp_path/'registration';folder=registration/'sample';folder.mkdir(parents=True)
    times=np.arange(5)/10;camera=np.tile(np.eye(4),(5,1,1));camera[:,0,3]=[0,.01,.04,.09,.16]
    hands=np.ones((5,2,21,3));hands+=camera[:,None,None,:3,3]
    np.savez(folder/'registered.npz',t=times,camera=camera,hands_raw=hands,
        source_frame=np.arange(5),camera_status=np.array(['photo_anchor']*5))
    request=tmp_path/'request.json';request.write_text(json.dumps(dict(motion=dict(output_fps=10),videos=[dict(id='sample')])))
    output=tmp_path/'filtered';smooth(request,registration,output)
    with np.load(output/'sample/three-point.npz') as data:
        np.testing.assert_allclose(data['camera'],camera,atol=1e-14)
        assert np.max(abs(data['xyz'][:,0]-camera[:,:3,3]))>1e-3
        assert data['head_smoothing_displacement'].max()>1e-3
