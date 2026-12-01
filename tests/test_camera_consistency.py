import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.camera_consistency import track_partition,fit_orientations,pair_metrics


def settings():
    return dict(pair_weight=50.,epipolar_px=2.,table_weight=30.,table_px=4.,
        rotation_prior_rad=.05,temporal_prior_rad=.04,max_seconds=20.,max_rotation_rad=.15,
        max_evaluations=60,min_matches=30,min_fraction=.75)


def test_linked_corners_are_never_in_both_partitions():
    rng=np.random.default_rng(7);a=rng.uniform(0,500,(200,2));b=a+[3,1];c=b+[2,3]
    pairs=[dict(ia=0,ib=1,a=a,b=b),dict(ia=1,ib=2,a=b.copy(),b=c)]
    splits=track_partition(pairs)
    assert np.array_equal(splits[0][0],splits[1][0])
    assert np.array_equal(splits[0][1],splits[1][1])
    assert 20<splits[0][0].sum()<60


def test_camera_solver_improves_unseen_points_and_preserves_centers_anchors():
    rng=np.random.default_rng(91);points=rng.uniform([-1,-.7,2],[1,.7,5],(500,3))
    camera=np.tile(np.eye(4),(4,1,1));camera[:,:3,3]=np.c_[np.arange(4)*.15,np.arange(4)*.02,np.zeros(4)]
    K=np.array([[500.,0,320],[0,510,240],[0,0,1]])
    def project(C):
        q=(points-C[:3,3])@C[:3,:3]@K.T
        return q[:,:2]/q[:,2:]
    pairs=[dict(ia=i,ib=i+1,a=project(camera[i]),b=project(camera[i+1]),Ka=K,Kb=K) for i in range(3)]
    for p,(held,groups) in zip(pairs,track_partition(pairs)):p.update(held=held,groups=groups)
    seed=camera.copy();seed[1:,:3,:3]=Rotation.from_rotvec([[.035,.02,-.02],[-.02,.03,.015],[.03,-.025,.01]]).as_matrix()
    protected=np.array([True,False,False,False]);result,report=fit_orientations(seed,protected,pairs,settings())
    assert np.array_equal(result[protected],seed[protected])
    assert np.array_equal(result[:,:3,3],seed[:,:3,3])
    rows,summary=pair_metrics(pairs,seed,result,settings())
    assert summary['consistent']==3
    assert all(r['after_held']['median_px']<.15 for r in rows)
    assert report['max_rotation_rad']<settings()['max_rotation_rad']


def test_identical_camera_centers_cannot_pass_epipolar_validation():
    pairs=[dict(ia=0,ib=1,a=np.zeros((100,2)),b=np.zeros((100,2)),Ka=np.eye(3),Kb=np.eye(3),held=np.ones(100,bool))]
    camera=np.tile(np.eye(4),(2,1,1))
    _,summary=pair_metrics(pairs,camera,camera,settings())
    assert summary['sufficient']==0 and summary['consistent']==0


def test_fixed_support_visibility_has_no_subpixel_discontinuity():
    from ego_sim.support_registration import static_residual
    from ego_sim.camera_consistency import support_visibility
    K=np.array([[100.,0,50],[0,100,50],[0,0,1]])
    C=np.eye(4);polygons=[np.array([[-1,-1,3],[1,-1,3],[1,1,3],[-1,1,3.]])]
    dense=np.array([[-1.41,0,3],[0,0,3.]])  # First point lies exactly at visibility x=3.
    e=dict(mask=np.ones((100,100),bool),occlusion=np.zeros((100,100),bool),
           points=np.array([[20.,30],[40,50]]),distance=np.full((100,100),20.,np.float32))
    visibility=support_visibility(C,K,e,dense)
    D=C.copy();D[:3,:3]=Rotation.from_rotvec([0,-1e-8,0]).as_matrix()
    a=static_residual(polygons,C,K,e,dense,fixed_visibility=visibility)
    b=static_residual(polygons,D,K,e,dense,fixed_visibility=visibility)
    assert np.max(abs(a-b))<1e-4
    # Demonstrate the historical hard gate was not differentiable here.
    assert np.max(abs(static_residual(polygons,C,K,e,dense)-static_residual(polygons,D,K,e,dense)))>10
