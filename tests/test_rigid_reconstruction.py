import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.rigid_reconstruction import interpolate_objects, fit_cylinder, export, persist_stationary_out_of_view
from ego_sim.rigid_review import unchanged_arrays
from ego_sim.scene_workflow import normalize_request, RIGID_CATALOG
from ego_sim.replay_data import reference_paths
from ego_sim.rigid_observations import hand_supported_candidates


def test_object_gap_and_endpoint_policy_does_not_invent_hidden_motion():
    t=np.array([0.,.25,.5,1.75,2.]);p=np.tile(np.eye(4),(5,1,1));p[:,0,3]=t
    p[1]=np.nan;q=np.arange(-.25,2.51,.25)
    result,state,_=interpolate_objects(t,p,q,max_gap=.6,sigma=0)
    assert np.isnan(result[(q<0)|(q>2)|((q>.5)&(q<1.75))]).all()
    assert state[q==.25].item()=='interpolated'
    np.testing.assert_allclose(result[q==.25,0,3],.25)
    assert state[q==.5].item()=='silhouette_fit'
    missing,_,_=interpolate_objects(t,np.full_like(p,np.nan),q)
    assert np.isnan(missing).all()


def test_cylinder_translation_is_recovered_from_image_not_old_pose():
    # Construct an independent high-resolution silhouette by projecting circles.
    radius,height=.04,.12;C=np.eye(4)
    C[:3,:3]=Rotation.from_euler('x',200,degrees=True).as_matrix();C[:3,3]=[.25,-.3,1.2]
    expected=np.array([.1,.15,.28]);K=np.array([[600,0,320],[0,600,240],[0,0,1.]])
    angles=np.linspace(0,2*np.pi,360)
    points=np.concatenate([np.c_[radius*np.cos(angles),radius*np.sin(angles),np.full(360,z)] for z in [-height/2,height/2]])+expected
    p=(points-C[:3,3])@C[:3,:3]@K.T;uv=p[:,:2]/p[:,2:]
    mask=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(uv).astype('int32')),1)
    contour=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0][:,0][::2]
    y,x=np.nonzero(mask);allowed=cv2.dilate(mask,np.ones((3,3),np.uint8))
    row=dict(camera=C,K=K,mask=mask.astype(bool),human=np.zeros_like(mask,bool),
        distance=cv2.distanceTransform(1-allowed,cv2.DIST_L2,5),contour=contour,
        contour_unoccluded=np.ones(len(contour),bool),extent=float(max(np.ptp(x),np.ptp(y))))
    pose,iou=fit_cylinder(row,radius,height)
    assert iou>.9
    np.testing.assert_allclose(pose[:3,3],expected,atol=.012)


def test_absolute_differences_recover_rotation_gradient_lost_in_float32():
    from ego_sim.rigid_reconstruction import absolute_jacobian
    # Pixel-space changes of a machine-epsilon angle disappear after projection.
    function=lambda x:np.asarray([200.+100.*x[0]],dtype=np.float32).astype(float)
    assert np.array_equal(function(np.array([0.])),function(np.array([1e-8])))
    np.testing.assert_allclose(absolute_jacobian(function,np.array([0.]),[.002]),[[100.]],atol=.01)


def test_tilted_occluded_cylinder_uses_image_evidence_with_fixed_camera():
    from ego_sim.rigid_reconstruction import fit_cylinder_multistart
    radius,height=.035,.14;C=np.eye(4)
    C[:3,:3]=Rotation.from_euler('x',200,degrees=True).as_matrix();C[:3,3]=[.25,-.3,1.2]
    expected=np.array([.1,.15,.28]);K=np.array([[600,0,320],[0,600,240],[0,0,1.]])
    angles=np.linspace(0,2*np.pi,360)
    points=np.concatenate([np.c_[radius*np.cos(angles),radius*np.sin(angles),np.full(360,z)] for z in [-height/2,height/2]])
    points=points@Rotation.from_rotvec([1.0,.45,0]).as_matrix().T+expected
    p=(points-C[:3,3])@C[:3,:3]@K.T;uv=p[:,:2]/p[:,2:]
    full=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(full,cv2.convexHull(np.rint(uv).astype('int32')),1)
    y,x=np.nonzero(full);human=np.zeros_like(full,bool)
    human[int(np.quantile(y,.7)):,:int(np.median(x))]=True
    mask=(full>0)&~human;allow=cv2.dilate((mask|human).astype('uint8'),np.ones((3,3),np.uint8))
    contour=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0][:,0][::2]
    dist=cv2.distanceTransform((~human).astype('uint8'),cv2.DIST_L2,5)
    y,x=np.nonzero(mask)
    row=dict(camera=C,K=K,mask=mask,human=human,distance=cv2.distanceTransform(1-allow,cv2.DIST_L2,5),
        contour=contour,contour_unoccluded=dist[contour[:,1],contour[:,0]]>3,extent=float(max(np.ptp(x),np.ptp(y))))
    pose,iou=fit_cylinder_multistart(row,radius,height,settings=dict(refine_below_iou=1.))
    assert iou>.9
    # Partial silhouettes do not determine exact metric depth. Check the
    # independent image centre, not an unjustified 3-D ground-truth tolerance.
    centers=(np.stack([pose[:3,3],expected])-C[:3,3])@C[:3,:3]@K.T
    uv=centers[:,:2]/centers[:,2:]
    assert np.linalg.norm(uv[0]-uv[1])<3.


def test_export_changes_only_object_motion_and_preserves_original_episodes(tmp_path):
    base=tmp_path/'base';fit=tmp_path/'fit';out=tmp_path/'out';base.mkdir();fit.mkdir()
    t=np.arange(8)/30;pose=np.tile(np.eye(4),(8,1,1));pose[:,0,3]=100
    original=dict(t=t,camera=pose.copy(),head=pose.copy(),hands=np.full((8,2,21,3),np.nan),object=pose,
        object_state=np.full(8,'scene_initialization'),object_observed=np.zeros(8,bool),wrist_status=np.full((8,2),'missing'))
    cfg=dict(object={'shape':'mesh','size_m':[.08,.08,.12]},physical_scene={'static_objects':[]},replay={},provenance={},
             object_motion='scene_initialization',object_initialization={'source':'old'})
    for name in ['old','new']:
        p=base/name/'mjlab';p.mkdir(parents=True);np.savez_compressed(p/'episode.npz',**original)
        (p/'scene.json').write_text(json.dumps(cfg))
        np.savez_compressed(p/'full-hand.npz',t=t)
        (p/'full-hand.csv').write_text('t_s,hand\n')
    (base/'parameters.json').write_text(json.dumps({'episodes':[{'id':'old'},{'id':'new'}]}))
    (base/'hand-trajectories.json').write_text('{"schema":"ego_sim.full_hand.v1"}')
    p=fit/'new';p.mkdir();recovered=pose.copy();recovered[:,0,3]=t
    np.savez_compressed(p/'object-motion.npz',t=t,object=recovered,object_state=np.full(8,'interpolated'),object_observed=np.zeros(8,bool))
    request=tmp_path/'request.json';request.write_text(json.dumps({'baseline_scene':str(base),'videos':[{'id':'new'}]}))
    export(request,fit,out)
    with np.load(out/'new/mjlab/episode.npz') as d:
        assert all(unchanged_arrays(original,dict(d),['object','object_state','object_observed']).values())
        np.testing.assert_array_equal(d['object'],recovered)
    assert (out/'old/mjlab/episode.npz').read_bytes()==(base/'old/mjlab/episode.npz').read_bytes()
    updated=json.loads((out/'new/mjlab/scene.json').read_text())
    assert updated['object']==cfg['object']
    assert 'object_initialization' not in updated
    assert updated['object_motion']=='video_silhouette_estimate'
    assert (out/'hand-trajectories.json').read_bytes()==(base/'hand-trajectories.json').read_bytes()
    for name in ['old','new']:
        for filename in ['full-hand.npz','full-hand.csv']:
            assert (out/name/'mjlab'/filename).read_bytes()==(base/name/'mjlab'/filename).read_bytes()


def test_rigid_pipeline_is_per_video_and_uses_explicit_paths(tmp_path):
    cfg=dict(schema='ego_sim.scene_workflow.v1',pipeline='rigid_motion',scene_id='different-room',
        videos=[dict(id='one',path='input.mov',split='fit')],runtimes={},baseline_scene='baseline',photo_reference='photos',
        rigid_motion=dict(registration='reg',inference='infer',checkpoint='sam.pt'))
    p=tmp_path/'request.json';p.write_text(json.dumps(cfg));out=normalize_request(p)
    assert out['rigid_motion']['registration']==str(tmp_path/'reg')
    assert RIGID_CATALOG['rigid.review']['depends']==['rigid.observe','rigid.fit','rigid.export']


def test_stationary_persistence_requires_validation_and_an_out_of_view_object():
    n=4;t=np.arange(n,dtype=float);C=np.tile(np.eye(4),(n,1,1));pose=np.eye(4);pose[2,3]=2
    C[2:,0,3]=10
    episode=dict(t=t,camera=C,intrinsics=np.array([[100,0,100],[0,100,100],[0,0,1]]),image_size=np.array([200,200]))
    track=np.full((n,4,4),np.nan);states=np.full(n,'missing',dtype='<U32')
    phase=dict(accepted=True,end=0.,pose=pose.tolist())
    assert persist_stationary_out_of_view(track,states,episode,[phase],[],.04,.12)==2
    assert np.isnan(track[:2]).all()  # visible missing evidence is never filled
    assert (states[2:]=='inferred_stationary_tail').all()
    track[:]=np.nan;phase['accepted']=False
    assert persist_stationary_out_of_view(track,states,episode,[phase],[],.04,.12)==0


def test_viewer_object_trail_preserves_gaps_and_excludes_inherited_initialization():
    poses=np.tile(np.eye(4),(3,1,1));poses[1]=np.nan
    episode=dict(head=np.tile(np.eye(4),(3,1,1)),hands=np.zeros((3,2,21,3)),object=poses)
    cfg=dict(object={'shape':'mesh'},object_motion='video_silhouette_estimate')
    paths=reference_paths(episode,cfg)
    assert 'object' in paths and np.isnan(paths['object'][1]).all()
    cfg['object_motion']='scene_initialization'
    assert 'object' not in reference_paths(episode,cfg)


def test_hand_supported_seed_selection_is_image_size_invariant_and_serializable():
    outputs=[]
    for size in [256,1024]:
        masks=np.zeros((1,2,size,size),np.uint8)
        cv2.circle(masks[0,0],(90,90),40,1,-1)
        masks[0,1,80:130,115:150]=1
        prompts={'views':[{'instances':[{'id':'target','label':'can'},{'id':'human','label':'hand'}]}]}
        rows=hand_supported_candidates({'masks':masks.astype(bool),'ids':np.array(['target','human'])},prompts,'can')
        json.dumps(rows)
        outputs.append(rows[0]['interaction_candidate'])
    assert outputs==[True,True]


def test_initial_out_of_view_persistence_uses_this_clips_validated_static_pose():
    C=np.tile(np.eye(4),(4,1,1));C[:2,0,3]=10;pose=np.eye(4);pose[2,3]=2
    episode=dict(t=np.arange(4),camera=C,intrinsics=np.array([[100,0,100],[0,100,100],[0,0,1]]),image_size=[200,200])
    track=np.full((4,4,4),np.nan);states=np.full(4,'missing',dtype='<U32')
    phase=dict(accepted=True,start=2.,end=3.,pose=pose.tolist())
    assert persist_stationary_out_of_view(track,states,episode,[phase],[],.04,.12)==2
    assert (states[:2]=='inferred_stationary_head').all()
    assert np.isnan(track[2:]).all()
