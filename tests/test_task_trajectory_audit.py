import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_sim.task_trajectory_audit import rates, sample_wrist


def rotating_task():
    t=np.linspace(0.,1.,11);p=np.zeros((len(t),3));q=Rotation.from_euler('z',2*t[:,None]).as_quat(scalar_first=True)
    offset=np.array([.2,0.,0.]);wrist=p-Rotation.from_quat(q,scalar_first=True).apply(offset)
    return dict(source_time_s=t,playback_time_s=t,task_position=p,task_quat_wxyz=q,task_valid=np.ones(len(t),bool),
        object_position=p,object_quat_wxyz=q,object_valid=np.ones(len(t),bool),contact_certain=np.ones(len(t),bool),
        task_rotation_in_object_wxyz=np.array([1.,0.,0.,0.]),wrist_to_task_in_palm_m=offset,planned_wrist_position=wrist)


def test_offset_wrist_moves_while_task_centre_is_stationary_and_preserves_input():
    original=rotating_task();before={k:v.copy() for k,v in original.items()}
    sampled,error=sample_wrist(original,2);linear,angular=rates(sampled)
    assert error<1e-10 and len(sampled['source_time_s'])==21
    assert linear.min()>.39 and linear.max()<.401
    np.testing.assert_allclose(angular,2.,atol=1e-10)
    for k in original:np.testing.assert_array_equal(original[k],before[k])


def test_exported_wrist_inconsistency_and_missing_support_remain_visible():
    source=rotating_task();source['planned_wrist_position'][3,0]+=.1
    source['task_valid'][5]=False
    sampled,error=sample_wrist(source,2)
    assert error==pytest.approx(.1)
    assert not sampled['task_valid'][9:12].any()
    assert np.isnan(sampled['wrist_position'][9:12]).all()


def test_wrist_audit_requires_between_knot_checks():
    with pytest.raises(ValueError,match='between'):sample_wrist(rotating_task(),1)


def test_retiming_includes_linear_velocity_of_offset_wrist():
    from ego_sim.task_trajectory import retime
    source=rotating_task();original=source['planned_wrist_position'].copy()
    timing,peaks=retime(source,dict(linear_speed_m_s=.1,angular_speed_rad_s=100.))
    assert peaks['task']['linear_speed_m_s']==0. and peaks['wrist']['linear_speed_m_s']>.39
    source.update(timing);sampled,_=sample_wrist(source,2);linear,_=rates(sampled)
    assert np.nanmax(linear)<=.1
    np.testing.assert_array_equal(source['planned_wrist_position'],original)


def test_diagnostic_cannot_accept_or_select_scene(tmp_path):
    from ego_sim.scene_diagnostics import write_json
    from ego_sim.scene_workflow import select_revision,submit_review
    write_json(tmp_path/'workflow.json',dict(pipeline='trajectory_audit'))
    feedback=tmp_path/'feedback.json';write_json(feedback,dict(decision='accept_task_trajectory'))
    with pytest.raises(ValueError,match='[Dd]iagnostic'):submit_review(tmp_path,feedback)
    with pytest.raises(ValueError,match='[Dd]iagnostic'):select_revision(tmp_path,None)
