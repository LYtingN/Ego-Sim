import cv2
import numpy as np
import pytest

from ego_sim.temporal_camera_audit import fundamental, epipolar_errors, static_matches, pairs_for


def test_camera_epipolar_geometry_is_pixel_correct_and_gauge_invariant():
    rng=np.random.default_rng(4);points=rng.uniform([-1,-.5,2],[1,.5,4],(80,3))
    a=np.eye(4);b=np.eye(4);b[:3,3]=[.15,.02,.05];b[:3,:3]=cv2.Rodrigues(np.array([.02,-.08,.01]))[0]
    K1=np.array([[510,0,320],[0,480,230],[0,0,1.]])
    K2=np.array([[490,0,300],[0,500,240],[0,0,1.]])
    def project(C,K):
        p=((points-C[:3,3])@C[:3,:3])@K.T
        return p[:,:2]/p[:,2:]
    pa,pb=project(a,K1),project(b,K2);F=fundamental(a,b,K1,K2)
    assert np.max(epipolar_errors(pa,pb,F))<1e-10
    wrong=b.copy();wrong[:3,:3]=cv2.Rodrigues(np.array([.08,0,0]))[0]@wrong[:3,:3]
    assert np.median(epipolar_errors(pa,pb,fundamental(a,wrong,K1,K2)))>10
    W=np.eye(4);W[:3,:3]=cv2.Rodrigues(np.array([.3,.5,.1]))[0];W[:3,3]=[2,3,4]
    assert np.max(epipolar_errors(pa,pb,fundamental(W@a,W@b,K1,K2)))<1e-10
    scaled=b.copy();scaled[:3,3]*=3
    assert np.max(epipolar_errors(pa,pb,fundamental(a,scaled,K1,K2)))<1e-10


def test_stationary_camera_is_degenerate_not_perfectly_validated():
    F=fundamental(np.eye(4),np.eye(4),np.eye(3),np.eye(3))
    assert F is None
    assert np.isnan(epipolar_errors(np.zeros((40,2)),np.zeros((40,2)),F)).all()


def test_static_matching_excludes_moving_region_and_confirms_tracks():
    rng=np.random.default_rng(16)
    gray=cv2.GaussianBlur(rng.integers(0,256,(240,320),np.uint8),(3,3),0)
    a=np.repeat(gray[...,None],3,axis=2)
    b=cv2.warpAffine(a,np.array([[1.,0,4],[0,1.,2]]),(320,240))
    exclude=np.zeros((240,320),bool);exclude[70:170,100:220]=True
    pa,pb,report=static_matches(a,b,exclude,exclude,dict(features=1200,ratio=.75,flow_roundtrip_px=1.,flow_match_px=1.5))
    assert len(pa)>30 and report['flow_confirmed']==len(pa)
    assert np.max(np.linalg.norm(pb-pa-[4,2],axis=1))<1.
    for p in [pa,pb]:
        x,y=p.round().astype(int).T
        assert not exclude[y,x].any()


def test_temporal_audit_does_not_read_undeclared_frames():
    assert pairs_for(dict(camera_pairs=[[2,3]]),[2,3])==[[2,3]]
    for pairs in [[[2,4]],[[3,2]],[[2,3],[2,3]]]:
        with pytest.raises(ValueError):pairs_for(dict(camera_pairs=pairs),[2,3])


def test_dense_video_tracks_follow_motion_and_report_original_pixel_grid():
    from ego_sim.temporal_camera_audit import source_video_tracks
    rng=np.random.default_rng(16)
    gray=cv2.GaussianBlur(rng.integers(0,256,(240,320),np.uint8),(3,3),0)
    images=[np.repeat(cv2.warpAffine(gray,np.array([[1.,0,2*i],[0,1.,i]]),(320,240))[...,None],3,axis=2) for i in range(5)]
    exclude=np.zeros((120,160),bool);exclude[30:90,50:110]=True
    pa,pb,report=source_video_tracks(images,exclude,exclude,dict(features=500,flow_roundtrip_px=1.))
    assert report['source_frames']==5 and len(pa)>30
    assert np.quantile(np.linalg.norm(pb-pa-[4,2],axis=1),.9)<.1
    for points in [pa,pb]:
        xy=points.round().astype(int)
        assert not exclude[xy[:,1],xy[:,0]].any()
