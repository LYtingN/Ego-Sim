"""Behavioral contracts for observed gaps, interpolation, pose timing and export."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_sim.trajectory_filter import filter_positions, pose_interpolation
from ego_sim.scene_workflow import MOTION_CATALOG, catalog_for, inspect, file_hashes, normalize_request
from ego_sim.photo_pipeline import write_json


def test_short_gap_is_interpolated_before_smoothing_and_long_gap_stays_missing():
    t=np.array([0.,.2,.4,.6,1.6,1.8])
    xyz=np.c_[t,np.zeros((len(t),2))]
    xyz[1]=np.nan
    q=np.round(np.arange(-.1,2.,.1),6)
    out=filter_positions(t,xyz,q,max_gap=.65,sigma=.1)
    gap=(q>.6)&(q<1.6)
    assert np.isnan(out['values'][gap]).all()
    assert np.isnan(out['values'][(q<0)|(q>1.8)]).all()
    i=np.flatnonzero(q==.2)[0]
    np.testing.assert_allclose(out['unsmoothed'][i],[.2,0,0])
    assert out['status'][i]=='interpolated'
    assert out['status'][q==.4][0]=='observed'
    assert out['values'][q==.6,0][0]<.6
    assert out['values'][q==1.6,0][0]>1.6
    assert np.isnan(xyz[1]).all()  # raw evidence is never overwritten


def test_smoothing_never_bridges_segments_or_missing_hand():
    t=np.array([0.,.1,.2,2.,2.1,2.2])
    xyz=np.zeros((6,3));xyz[3:]=100
    q=np.arange(23)/10
    out=filter_positions(t,xyz,q,max_gap=.3,sigma=.2)
    np.testing.assert_allclose(out['values'][q<=.2],0)
    np.testing.assert_allclose(out['values'][q>=2],100)
    assert np.isnan(out['values'][(q>.2)&(q<2)]).all()
    absent=filter_positions(t,np.full_like(xyz,np.nan),q)
    assert np.isnan(absent['values']).all()
    assert (absent['status']=='missing').all()


def test_isolated_spike_rejected_but_sustained_fast_motion_preserved():
    t=np.arange(5)/10
    xyz=np.zeros((5,3));xyz[2,0]=4
    out=filter_positions(t,xyz,t,sigma=0)
    assert out['source_rejected'].tolist()==[False,False,True,False,False]
    np.testing.assert_allclose(out['values'],0)
    xyz[:,0]=np.arange(5)*2.
    assert not filter_positions(t,xyz,t,sigma=0)['source_rejected'].any()


def test_pose_interpolation_uses_rotation_and_refuses_extrapolation():
    poses=np.tile(np.eye(4),(2,1,1));poses[1,:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
    poses[1,0,3]=4
    out=pose_interpolation([0,2],poses,[0,1,2])
    np.testing.assert_allclose(out[1,:3,:3],Rotation.from_euler('z',45,degrees=True).as_matrix(),atol=1e-10)
    assert out[1,0,3]==2
    with pytest.raises(ValueError,match='extrapolation'):
        pose_interpolation([0,2],poses,[-.1,1])


def test_motion_pipeline_dependencies_detect_stale_registration(tmp_path):
    state=dict(scene_id='unrelated-room',pipeline='three_point',steps={},max_attempts=3,current=None,delivery_claims={})
    for op in ['motion.infer','motion.register','motion.filter']:
        folder=tmp_path/op;folder.mkdir();(folder/'data').write_text(op)
        state['steps'][op]=[dict(status='complete',output=op,artifacts_sha256=file_hashes(folder),
            dependency_outputs={d:state['steps'][d][-1]['artifacts_sha256'] for d in MOTION_CATALOG[op]['depends']})]
    state['steps']['motion.register'][-1]['artifacts_sha256']={'data':'changed-registration'}
    write_json(tmp_path/'workflow.json',state)
    rows={r['operation']:r['status'] for r in inspect(tmp_path,check_hashes=False)['steps']}
    assert rows['motion.filter']=='stale_dependency'
    assert set(catalog_for(state))==set(MOTION_CATALOG)


def test_motion_request_does_not_require_unrelated_depth_models_or_multiple_clips(tmp_path):
    request=dict(schema='ego_sim.scene_workflow.v1',scene_id='new-room',pipeline='three_point',
        videos=[dict(id='one',path='clip.mov',split='fit')],runtimes={},
        photo_reference='photos',baseline_scene='scene',motion={})
    write_json(tmp_path/'request.json',request)
    assert normalize_request(tmp_path/'request.json')['videos'][0]['id']=='one'


def test_container_collision_is_shell_with_separate_convex_parts():
    from ego_sim.container_refinement import container_mesh
    mesh,parts=container_mesh([0,0,0,.4,.3,.5,.8],-.75)
    assert len(parts)==10 and all(p.is_watertight and p.is_convex for p in parts)
    assert sum(p.volume for p in parts)<.4*.3*.5/3
    assert np.isfinite(mesh.vertices).all()


@pytest.mark.parametrize('object_mode',['scene_initialization','omit',None])
def test_export_preserves_existing_motion_and_never_borrows_object_track(tmp_path,object_mode):
    from ego_sim.motion_reconstruction import export
    base=tmp_path/'baseline';old_dir=base/'old/mjlab';old_dir.mkdir(parents=True)
    old_t=np.array([0.,1.])
    old=dict(t=old_t,camera=np.tile(np.eye(4),(2,1,1)),head=np.tile(np.eye(4),(2,1,1)),
        hands=np.ones((2,2,21,3)),object=np.tile(np.eye(4),(2,1,1)),
        intrinsics=np.eye(3),image_size=[32,32],top_rgb=np.zeros((8,8,3),'uint8'),
        static_box_textures=np.zeros((0,6,8,8,3),'uint8'))
    old['object'][1,0,3]=2.  # Old motion must never be copied into the new clip.
    np.savez(old_dir/'episode.npz',**old)
    np.savez(old_dir/'background.npz',bg_xyz=np.eye(3))
    write_json(old_dir/'scene.json',dict(physical_scene=dict(static_objects=[]),
        object=dict(shape='cylinder'),background_asset_npz='background.npz',replay={},provenance={}))
    write_json(base/'parameters.json',dict(episodes=[dict(id='old')]))
    filtered=tmp_path/'filtered/new';filtered.mkdir(parents=True)
    np.savez(filtered/'three-point.npz',t=old_t,xyz=np.ones((2,3,3)),camera=old['camera'],
        hand_status=np.full((2,2),'observed'))
    (filtered/'three-point.csv').write_text('t_s\n0\n1\n')
    registered=tmp_path/'registered/new';registered.mkdir(parents=True)
    np.savez(registered/'registered.npz',t=old_t,intrinsics=np.tile(np.eye(3),(2,1,1)),image_size=[32,32])
    request=tmp_path/'request.json'
    write_json(request,dict(baseline_scene=str(base),videos=[dict(id='new')],
        motion=dict(object_mode=object_mode) if object_mode else {}))
    out=tmp_path/'export'
    export(request,registered.parent,filtered.parent,out)
    with np.load(out/'old/mjlab/episode.npz') as kept:
        for key in ['t','camera','head','hands','object']:np.testing.assert_array_equal(kept[key],old[key])
    scene=json.loads((out/'new/mjlab/scene.json').read_text())
    assert scene['object']['shape']==('none' if object_mode=='omit' else 'cylinder')
    assert scene['three_point_tracking'] and not scene['hand_tracking']
    with np.load(out/'new/mjlab/episode.npz') as data:
        assert np.isnan(data['hands'][:,:,1:]).all()
        np.testing.assert_allclose(data['hands'][:,:,0],1)
        if object_mode!='omit':
            np.testing.assert_array_equal(data['object'],np.tile(old['object'][0],(2,1,1)))
            assert (data['object_state']=='scene_initialization').all()
            assert not data['object_observed'].any()
            assert scene['object_initialization']['observed_in_this_video'] is False
    from ego_sim.replay_data import load_tracks
    with np.load(out/'new/mjlab/episode.npz') as data:
        tracks,report=load_tracks(out/'new/mjlab',dict(data))
    assert report['object_pose_frames']==0
    assert 'no finger reconstruction' in report['hand_trails']


def test_inference_refuses_a_second_writer_even_across_pid_namespaces(tmp_path):
    import fcntl
    from ego_sim.motion_inference import infer
    with (tmp_path/'inference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='active writer'):
            infer(tmp_path/'missing-request',tmp_path)


def test_single_gpu_rejects_concurrent_model_workers(tmp_path):
    from ego_sim.motion_inference import infer
    request=tmp_path/'request.json'
    write_json(request,dict(motion=dict(device='cuda:0',workers=2)))
    with pytest.raises(ValueError,match='single GPU'):
        infer(request,tmp_path/'prediction')
