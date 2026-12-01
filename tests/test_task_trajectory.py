import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_sim.task_trajectory import PoseCurve,TaskCurve,retime
from ego_sim.task_trajectory_review import checks


def example():
    t=np.linspace(0.,2.,21);n=len(t);obj=np.column_stack([t/5,np.zeros(n),np.ones(n)])
    hand=np.repeat((obj+[0.,-.15,0.])[:,None,:],21,axis=1);hand[:,[4,8],1]+=.07
    quat=np.tile([1.,0,0,0],(n,1));palm=Rotation.from_euler('z',(t*.2)[:,None]).as_quat(scalar_first=True)
    ref=dict(source_time_s=t,acting_side=np.array(1),human_joints=np.stack([hand,hand],axis=1),
        palm_quat_wxyz=np.stack([palm,palm],axis=1),wrist_valid=np.ones((n,2),bool),palm_valid=np.ones((n,2),bool),
        object_pos=obj,object_quat_wxyz=quat,object_valid=np.ones(n,bool),contact_certain=(t>=.6)&(t<=1.4))
    event=dict(acting_hand='right',events={k:dict(time_interval_s=v) for k,v in
        dict(first_contact=[.4,.6],lift_off=[.7,.8],set_down=[1.2,1.3],release=[1.4,1.6]).items()})
    settings=dict(grasp_center_joints=[4,8],max_gap_s=.11,hand_smooth_window=5)
    return ref,event,settings


def test_task_contact_is_consistent_without_loading_robot_or_changing_observations():
    ref,event,settings=example();original={k:v.copy() for k,v in ref.items()}
    curve=TaskCurve(ref,event,settings);result=curve.sample(np.linspace(0,2,401));contact=result['contact_certain']
    np.testing.assert_allclose(result['task_position'][contact],result['object_position'][contact],atol=1e-10)
    relative=Rotation.from_quat(result['object_quat_wxyz'][contact],scalar_first=True).inv()*Rotation.from_quat(result['task_quat_wxyz'][contact],scalar_first=True)
    assert np.max((relative*curve.relative.inv()).magnitude())<1e-10
    for name in ref:np.testing.assert_array_equal(ref[name],original[name])
    assert np.max(np.linalg.norm(np.diff(result['task_position'],axis=0),axis=1))<.006
    assert not np.allclose(result['planned_wrist_position'],result['task_position'])


def test_missing_can_stays_missing_and_missing_hand_inference_is_labelled():
    ref,event,settings=example();ref['object_valid'][10]=False
    ref['wrist_valid'][12,1]=False;ref['palm_valid'][12,1]=False
    result=TaskCurve(ref,event,settings).sample(ref['source_time_s'])
    assert not result['object_valid'][10] and not result['task_valid'][10]
    assert np.isnan(result['task_position'][10]).all()
    assert result['task_valid'][12] and result['task_inferred_from_object'][12]
    assert not result['source_hand_supported'][12] and not ref['wrist_valid'][12,1]


def test_pose_curve_never_interpolates_across_invalid_support():
    t=np.arange(5.);p=np.column_stack([t,t**2,t*0]);q=np.tile([1.,0,0,0],(5,1))
    curve=PoseCurve(t,p,q,[True,True,False,True,True],2.)
    xyz,_,valid=curve.sample([-.1,.5,1.5,2.,2.5,3.5,4.1])
    np.testing.assert_array_equal(valid,[False,True,False,False,False,True,False])
    assert np.isnan(xyz[~valid]).all()


def test_global_playback_retiming_preserves_path_and_source_times_and_limits_speed():
    ref,event,settings=example();bundle=TaskCurve(ref,event,settings).sample(np.linspace(0,2,401))
    original={k:v.copy() for k,v in bundle.items()};timing,_=retime(bundle,dict(linear_speed_m_s=.1,angular_speed_rad_s=.1))
    dt=np.diff(timing['playback_time_s']);p=bundle['task_position']
    assert np.max(np.linalg.norm(np.diff(p,axis=0),axis=1)/dt)<=.1+1e-9
    assert np.ptp(timing['segment_time_scale'])==0.
    for name in bundle:np.testing.assert_array_equal(bundle[name],original[name])


def test_contact_alignment_does_not_hide_colliding_or_missing_object():
    metrics=dict(source_preserved=True,task_coverage=1.,object_coverage=.5,contact_coverage=1.,
        contact_position_max_m=0.,contact_rotation_max_rad=0.,max_object_penetration_m=.02,
        max_task_proxy_penetration_m=0.,max_playback_linear_speed_m_s=.5,max_playback_angular_speed_rad_s=1.)
    gates=dict(coverage=1.,contact_position_m=.005,contact_rotation_rad=.05,penetration_m=.003,linear_speed_m_s=1.,angular_speed_rad_s=4.)
    result=checks(metrics,gates)
    assert result['contact_position'] and result['contact_orientation']
    assert not result['object_scene_collision'] and not result['object_coverage']
    assert not any('robot' in key or 'foot' in key or 'joint' in key for key in result)
