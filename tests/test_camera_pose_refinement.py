import numpy as np
from scipy.spatial.transform import Rotation
from ego_sim.camera_consistency import track_partition
from ego_sim.camera_pose_refinement import fit,validate,separate_modalities


def settings():
    return dict(pair_weight=50.,epipolar_px=2.,table_weight=30.,table_px=4.,photo_weight=100.,photo_px=3.,
        rotation_prior_rad=.05,translation_prior_m=.06,temporal_prior_rad=.04,temporal_translation_prior_m=.04,
        max_seconds=20.,max_rotation_rad=.12,max_translation_m=.15,max_evaluations=80,
        anchor_max_rotation_rad=.08,anchor_max_translation_m=.1,min_photo_fit=20,min_baseline_ratio=.25,baseline_weight=50.,
        photo_validation_px=10.,min_photo_held=8,photo_min_fraction=.6,photo_fraction_regression=.05,photo_median_regression_px=1.)


def synthetic():
    rng=np.random.default_rng(11);points=rng.uniform([-1,-.7,2],[1,.7,5],(200,3))
    cameras=np.tile(np.eye(4),(4,1,1));cameras[:,:3,3]=np.c_[np.arange(4)*.15,np.arange(4)*.025,np.zeros(4)]
    K=np.array([[500.,0,320],[0,500.,240],[0,0,1]])
    def pixels(C):
        q=(points-C[:3,3])@C[:3,:3]@K.T
        return q[:,:2]/q[:,2:]
    pairs=[dict(ia=i,ib=i+1,a=pixels(cameras[i]),b=pixels(cameras[i+1]),Ka=K,Kb=K) for i in range(3)]
    for p,(held,groups) in zip(pairs,track_partition(pairs,every=2)):p.update(held=held,groups=groups)
    photos=[dict(index=i,points=points,pixels=pixels(cameras[i]),K=K,held=np.arange(200)%5==0) for i in range(4)]
    separate_modalities(pairs,photos,2.)
    return cameras,pairs,photos


def test_joint_pose_recovers_translation_without_moving_world_gauge():
    cameras,pairs,photos=synthetic();seed=cameras.copy()
    seed[1:,:3,:3]=Rotation.from_rotvec([[.02,-.01,.01],[-.02,.02,.01],[.01,-.02,-.01]]).as_matrix()
    seed[1:,:3,3]+=[[.02,-.015,.025],[-.015,.02,-.02],[.015,.01,.02]]
    anchors=np.ones(4,bool);s=settings()
    # Exact synthetic measurements should dominate the deliberately erroneous
    # seed. Strong real-data priors intentionally retain some seed bias.
    s.update(rotation_prior_rad=.5,translation_prior_m=.5,temporal_prior_rad=.5,temporal_translation_prior_m=.5)
    result,protected,report=fit(seed,anchors,pairs,photos,s,[])
    assert report['world_gauge_index']==0 and np.array_equal(result[0],seed[0])
    assert np.max(np.linalg.norm(result[:,:3,3]-cameras[:,:3,3],axis=1))<.006
    check=validate(seed,result,protected,pairs,photos,anchors,s)
    assert check['automatic_checks_passed']
    assert max(r['after']['median_px'] for r in check['photos'])<.25


def test_cross_evidence_holdouts_remain_separate():
    _,pairs,photos=synthetic()
    for photo in photos:
        assert not (photo['fit']&photo['held']).any()
        for p in pairs:
            if p['ia']==photo['index']:
                assert p['held'][photo['held']].all()
                assert not photo['fit'][p['held']].any()


def test_collapsed_translation_is_rejected_even_with_small_image_error():
    cameras,pairs,photos=synthetic();after=cameras.copy();after[:,:3,3]=cameras[0,:3,3]
    check=validate(cameras,after,np.array([True,False,False,False]),pairs,photos,np.ones(4,bool),settings())
    assert check['min_baseline_ratio']==0 and not check['automatic_checks_passed']


def test_reserved_photo_pixels_cannot_change_the_optimizer_solution():
    import copy
    cameras,pairs,photos=synthetic();seed=cameras.copy();seed[1:,:3,3]+=[.01,.01,.01]
    changed=copy.deepcopy(photos)
    for p in changed:p['pixels'][p['held']]+=[70.,90.]
    a,_,_=fit(seed,np.ones(4,bool),pairs,photos,settings(),[])
    b,protected,_=fit(seed,np.ones(4,bool),pairs,changed,settings(),[])
    assert np.array_equal(a,b)
    assert not validate(seed,b,protected,pairs,changed,np.ones(4,bool),settings())['photo_checks_passed']


def test_shared_focal_estimation_recovers_known_camera_without_editing_pixels():
    cameras,pairs,photos=synthetic();K=np.tile(photos[0]['K'],(len(cameras),1,1))
    for i,f in enumerate([400.,430.,450.,480.]):K[i,0,0]=K[i,1,1]=f
    for p in pairs:p['Ka']=K[p['ia']];p['Kb']=K[p['ib']]
    for p in photos:p['K']=K[p['index']]
    original=[p['pixels'].copy() for p in photos];s=settings()
    s['shared_focal']=dict(relative_bounds=[.6,1.3],log_prior_sigma=5.)
    s['enforce_baseline_feasibility']=True
    result,protected,report=fit(cameras,np.ones(4,bool),pairs,photos,s,[],K)
    assert abs(report['shared_focal']['focal_model_px']-500)<1.
    assert report['world_gauge_preserved'] and not report['intrinsics_unchanged']
    assert all(np.array_equal(p['pixels'],before) for p,before in zip(photos,original))
