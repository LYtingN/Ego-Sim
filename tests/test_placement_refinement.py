"""World registration and withheld-observation contracts for prop placement."""
import copy
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ego_sim import stationary_bundle as bundle
from ego_sim import refine_placement as placement
from ego_sim.primitive_reconstruction import cylinder, silhouette, mask_contour
from ego_sim.support_registration import (
    clip_near, fit_camera, overlap, raster, support_outline, table_evidence,
)


def scene():
    assets=[dict(id='support',kind='training_table',position=[0,0,0],yaw=.12,
                 parameters=dict(length=1.35,depth=.65))]
    polygons=support_outline(assets)
    camera=np.eye(4);camera[:3,:3]=np.diag([1.,-1.,-1.]);camera[2,3]=1.35
    K=np.array([[280.,0,192],[0,280.,112],[0,0,1.]])
    rgb=np.full((224,384,3),35,np.uint8)
    rgb[raster(polygons,camera,K,(224,384))]=225
    return assets,polygons,camera,K,rgb,table_evidence(rgb)


def test_fixed_edges_recover_camera_without_object_observations():
    _,polygons,truth,K,_,e=scene();seed=truth.copy()
    seed[:3,3]+=[.1,-.07,.06]
    seed[:3,:3]=Rotation.from_rotvec([.03,-.02,.025]).as_matrix()@seed[:3,:3]
    before=overlap(polygons,seed,K,e)
    fitted,report=fit_camera(polygons,seed,K,e)
    assert report['iou']>.97 and report['iou']>before+.1
    np.testing.assert_allclose(fitted[:3,3],truth[:3,3],atol=.03)


def test_depth_filter_cannot_delete_large_part_of_rgb_support():
    *_,rgb,e=scene();pointmap=np.zeros((*rgb.shape[:2],3))
    yy,xx=np.indices(rgb.shape[:2]);pointmap[...,0]=xx*.005;pointmap[...,1]=yy*.005
    pointmap[...,2]=np.where(xx<220,1.,1.3)
    filtered=table_evidence(rgb,pointmap)
    assert not filtered['depth_filter_applied']
    np.testing.assert_array_equal(filtered['mask'],e['mask'])


def test_near_plane_clipping_keeps_crossing_edge_finite():
    poly=np.array([[-1.,-1.,-.2],[1.,-1.,.2],[1.,1.,.2],[-1.,1.,-.2]])
    clipped=clip_near(poly)
    assert len(clipped)==4 and np.isfinite(clipped).all()
    assert (clipped[:,2]>=.02-1e-10).all()
    assert not len(clip_near(poly-np.array([0,0,1.])))


def test_camera_bundle_changes_world_frame_and_preserves_inferred_tail():
    times=np.arange(6.);cameras=np.tile(np.eye(4),(6,1,1));updates=[]
    for t in [2.,3.]:
        C=np.eye(4);C[0,3]=.1
        updates.append(dict(time=t,camera_before=np.eye(4).tolist(),camera_after=C.tolist()))
    corrected=placement.apply_camera_bundles(cameras,times,[dict(accepted=True,camera_updates=updates)])
    np.testing.assert_array_equal(corrected[:2],cameras[:2])
    np.testing.assert_allclose(corrected[2:,0,3],.1)
    np.testing.assert_array_equal(cameras,np.tile(np.eye(4),(6,1,1)))


def test_outside_support_is_rejected_without_mutating_position():
    assets,*_=scene();position=np.array([2.,0,.06]);original=position.copy()
    assert placement.containing_table(position,.04,assets)==(None,None)
    np.testing.assert_array_equal(position,original)


def test_stationary_bundle_excludes_holdout_pose_and_mask_from_optimizer(monkeypatch):
    assets,polygons,C,K,rgb,e=scene();radius,height=.04,.12
    pose=np.eye(4);pose[:3,3]=[.12,.025,height/2]
    mask=np.zeros(rgb.shape[:2],np.uint8)
    poly=silhouette(cylinder(radius,height)+pose[:3,3],C,K,96)
    cv2.fillPoly(mask,[np.rint(poly).astype('int32')],1)
    contour=mask_contour(mask.astype(bool)).astype(float)
    distance=cv2.distanceTransform(1-cv2.dilate(mask,np.ones((3,3),np.uint8)),cv2.DIST_L2,5)
    seed=C.copy();seed[0,3]+=.025
    rows=[dict(time=float(i),camera=seed.copy(),K=K,rgb=rgb,mask=mask.astype(bool),
               human=np.zeros(mask.shape,bool),pose=pose.copy(),distance=distance,
               contour=contour,contour_unoccluded=np.ones(len(contour),bool),extent=float(np.ptp(contour,axis=0).max())) for i in range(3)]
    monkeypatch.setattr(bundle,'camera_at_observation',lambda row,p:(seed.copy(),K,e,{}))
    original=bundle.residual_shape
    def checked(row,points):
        assert row['time']!=1., 'Withheld mask reached training objective'
        return original(row,points)
    monkeypatch.setattr(bundle,'residual_shape',checked)
    first=bundle.bundle_stationary(copy.deepcopy(rows),[0,1,2],radius,height,polygons,assets)
    rows[1]['pose'][:2,3]=[9.,-8.];rows[1]['mask']=np.zeros_like(mask,bool)
    second=bundle.bundle_stationary(rows,[0,1,2],radius,height,polygons,assets)
    np.testing.assert_allclose(first['position'],second['position'],atol=1e-10)
    np.testing.assert_allclose(first['camera_updates'][0]['camera_after'],second['camera_updates'][0]['camera_after'],atol=1e-10)
    assert second['held_out_iou']==0. and not second['accepted']
    assert abs(np.array(first['camera_updates'][0]['camera_after'])[0,3]-seed[0,3])>.005
    assert first['held_out_iou']>.65
