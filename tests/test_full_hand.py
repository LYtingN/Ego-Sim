import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_sim.hand_reconstruction import (decode_rotations, export, palm_frames,
    quaternions, resample_rotations, rotation_valid)
from ego_sim.rigid_review import unchanged_arrays
from ego_sim.scene_workflow import HAND_CATALOG, normalize_request


def test_rotation_interpolation_short_arc_missing_gap_and_no_extrapolation():
    t=np.array([0.,.5,2.,2.5]);query=np.arange(-.25,2.76,.25)
    r=Rotation.from_euler('z',np.array([170,-170,20,30])[:,None],degrees=True).as_matrix()[:,None]
    out,raw,status,segment,_=resample_rotations(t,r,np.ones(4,bool),query,max_gap=.6,sigma=0)
    missing=(query<0)|(query>2.5)|((query>.5)&(query<2))
    assert np.isnan(out[missing]).all() and (segment[missing]==-1).all()
    assert status[query==.25].item()=='interpolated'
    assert status[query==.5].item()=='video_estimate'
    np.testing.assert_allclose(out[query==.25][0,0],Rotation.from_euler('z',180,degrees=True).as_matrix(),atol=1e-7)
    np.testing.assert_equal(out,raw)
    assert rotation_valid(out[~missing]).all()


def test_rotation_smoothing_stays_on_so3_and_cannot_cross_occlusion():
    t=np.array([0.,.1,.2,2.,2.1,2.2]);r=Rotation.from_euler('x',np.array([0,30,0,90,90,90])[:,None],degrees=True).as_matrix()[:,None]
    out,raw,status,_,delta=resample_rotations(t,r,np.ones(6,bool),t,max_gap=.3,sigma=.1)
    assert rotation_valid(out).all() and delta[1,0]>0
    np.testing.assert_allclose(out[3:],raw[3:],atol=1e-10)
    assert (status=='video_estimate').all()
    invalid=r.copy();invalid[0,0,0,0]=-1  # reflection must not become an orientation
    assert not rotation_valid(invalid[0]).item()


def test_quaternion_order_sign_and_palm_frame_use_fingers():
    r=Rotation.from_euler('z',np.array([170,190,210])[:,None],degrees=True).as_matrix()
    q=quaternions(r)
    np.testing.assert_allclose(Rotation.from_quat(q,scalar_first=True).as_matrix(),r)
    assert (np.sum(q[:-1]*q[1:],axis=-1)>0).all()
    j=np.zeros((1,2,21,3));j[:,:,5]=[1,0,0];j[:,:,17]=[-1,0,0];j[:,:,9]=[0,1,0]
    np.testing.assert_allclose(palm_frames(j),np.tile(np.eye(3),(1,2,1,1)))
    j+=np.array([10,-3,5])
    np.testing.assert_allclose(palm_frames(j),np.tile(np.eye(3),(1,2,1,1)))
    j[:]=np.nan;assert np.isnan(palm_frames(j)).all()


def test_real_mano_fk_is_rotation_equivariant_for_both_hands():
    smplx=pytest.importorskip('smplx')
    model=Path('models/mano/MANO_RIGHT.pkl')
    if not model.exists():pytest.skip('MANO asset unavailable')
    layer=smplx.MANOLayer(str(model.parent),is_rhand=True,use_pca=False).cpu().eval()
    r=np.tile(np.eye(3),(1,2,16,1,1));shape=np.zeros((2,10));wrists=np.zeros((1,2,3))
    a,va=decode_rotations(layer,r,shape,wrists)
    R=Rotation.from_euler('xyz',[.2,-.7,.5]).as_matrix();r[:,:,0]=R
    wrists[:]=[.3,.5,-.1];b,vb=decode_rotations(layer,r,shape,wrists)
    np.testing.assert_allclose(b,a@R.T+wrists[:,:,None],atol=1e-7)
    np.testing.assert_allclose(vb,va@R.T+wrists[:,:,None],atol=1e-7)
    np.testing.assert_array_equal(b[:,:,0],wrists)
    # Left and right identity poses are mirrored around their saved wrists.
    np.testing.assert_allclose(a[:,0],a[:,1]*[-1,1,1],atol=1e-7)


def test_full_hand_export_preserves_camera_prop_and_wrist_arrays(tmp_path):
    base=tmp_path/'base';src=base/'clip/mjlab';src.mkdir(parents=True)
    n=3;pose=np.tile(np.eye(4),(n,1,1));hands=np.full((n,2,21,3),np.nan);hands[:,:,0]=.5
    original=dict(t=np.arange(n)/30,camera=pose.copy(),head=pose.copy(),object=pose.copy(),hands=hands,
        object_state=np.full(n,'missing'),three_point_xyz=np.zeros((n,3,3)))
    np.savez_compressed(src/'episode.npz',**original)
    config=dict(object={'shape':'mesh'},physical_scene={'static_objects':[]},provenance={},replay={},object_motion='video_silhouette_estimate')
    (src/'scene.json').write_text(json.dumps(config));(base/'parameters.json').write_text(json.dumps({'episodes':[{'id':'clip'}]}))
    reconstructed=tmp_path/'hands';folder=reconstructed/'clip';folder.mkdir(parents=True)
    joints=np.zeros_like(hands);joints[:,:,0]=hands[:,:,0]
    np.savez_compressed(folder/'full-hand.npz',t=original['t'],joints_world=joints,valid=np.ones((n,2),bool),status=np.full((n,2),'interpolated'),
        wrist_quat_wxyz=np.tile([1.,0,0,0],(n,2,1)),palm_quat_wxyz=np.tile([1.,0,0,0],(n,2,1)),finger_local_quat_wxyz=np.tile([1.,0,0,0],(n,2,15,1)))
    (folder/'full-hand.csv').write_text('t_s,hand\n')
    np.savez_compressed(folder/'visual-hands.npz',hand_vertices=np.zeros((n,2,778,3)),hand_faces=np.zeros((2,1,3),int))
    request=tmp_path/'request.json';request.write_text(json.dumps(dict(baseline_scene=str(base),videos=[{'id':'clip'}])))
    output=tmp_path/'export';export(request,reconstructed,output)
    d=dict(np.load(output/'clip/mjlab/episode.npz'))
    assert all(unchanged_arrays(original,d,['hands']).values())
    np.testing.assert_array_equal(d['hands'][:,:,0],original['hands'][:,:,0])
    assert json.loads((output/'clip/mjlab/scene.json').read_text())['object']==config['object']
    assert (output/'hand-trajectories.json').exists()


def test_full_hand_workflow_normalizes_paths_without_requiring_multiple_videos(tmp_path):
    p=tmp_path/'cfg.json';p.write_text(json.dumps(dict(schema='ego_sim.scene_workflow.v1',pipeline='full_hand',scene_id='room',
        videos=[dict(id='one',path='a.mov',split='fit',hand_geometry='geometry',hand_decoded='decode')],
        baseline_scene='base',photo_reference='photos',runtimes={},hand_motion={'mano':'MANO_RIGHT.pkl'})))
    cfg=normalize_request(p)
    assert cfg['videos'][0]['hand_geometry']==str(tmp_path/'geometry')
    assert cfg['hand_motion']['mano']==str(tmp_path/'MANO_RIGHT.pkl')
    assert HAND_CATALOG['hand.review']['depends']==['hand.reconstruct','hand.export']
