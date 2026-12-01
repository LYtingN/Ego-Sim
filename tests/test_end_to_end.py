import json

import pytest

from ego_sim.end_to_end import episode_coverage,status,preserved_coverage,input_lineage


def test_three_successful_pilots_cannot_certify_twelve_episodes():
    required=[f'episode-{i}' for i in range(12)]
    report={'episodes':[{'id':i,'automatic_checks_passed':True} for i in required[:3]]}
    result=episode_coverage(required,report)
    assert not result['complete'] and len(result['missing'])==9
    report['episodes']=[{'id':i} for i in required]+[{'id':required[0]}]
    assert episode_coverage(required,report)['duplicate_ids']


def test_old_accepted_pose_checks_do_not_certify_new_temporal_requirements(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    run=tmp_path/'run';(run/'review').mkdir(parents=True)
    proof=dict(episodes=[dict(id='one')],automatic_gates_passed=True)
    path=run/'review/review.json';path.write_text(json.dumps(proof))
    (run/'workflow.json').write_text(json.dumps(dict(pipeline='task_trajectory',current=0,
        revisions=[dict(scene=str(run/'scene'))],delivery_claims=dict(task_space_trajectory=True))))
    monkeypatch.setattr(pipeline,'handle',lambda req:dict(next=[],failures=[],steps=[dict(status='complete')]))
    monkeypatch.setattr(pipeline,'current_step',lambda *a:dict(output='review'))
    monkeypatch.setattr(pipeline,'verify_revision',lambda *a:None)
    flags=['wrist_velocity_limits_checked','between_knot_geometry_checked']
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',endpoint='kinematic',scene_id='room',
        episodes=['one'],scope='kinematic path',stages=[dict(id='robot',pipeline='task_trajectory',run='run',episodes=['one'],
        required_claim='task_space_trajectory',required_review_flags=flags)])))
    result=status(plan)
    assert result['stages'][0]['accepted'] and not result['ready_for_use']
    assert result['stages'][0]['review_requirements']['missing']==flags
    proof.update(dict.fromkeys(flags,'true'));path.write_text(json.dumps(proof))
    assert not status(plan)['ready_for_use']
    proof.update(dict.fromkeys(flags,True));path.write_text(json.dumps(proof))
    assert status(plan)['ready_for_use']


def test_missing_physics_implementation_is_not_a_completed_pipeline(tmp_path):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',scene_id='new-room',
        episodes=['one'],scope='full scene, hand/object references, robot retarget and free grasp',stages=[
        dict(id='physics',pipeline='not_implemented',run='future-run',episodes=['one'],required_claim='dynamic_grasp')])) )
    report=status(plan)
    assert not report['all_stages_executed'] and not report['ready_for_use']
    assert report['unresolved']==['physics']
    assert report['stages'][0]['state']=='implementation_missing'


def test_changed_external_input_reports_stage_failure_without_hiding_remaining_work(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    def changed(*args,**kwargs):raise ValueError('Workflow inputs changed: external module')
    monkeypatch.setattr(pipeline,'handle',changed)
    run=tmp_path/'existing';run.mkdir();(run/'workflow.json').write_text('{}')
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',scene_id='room',
        episodes=['one'],scope='full reconstruction and physics',stages=[
            dict(id='input',pipeline='full_hand',run='existing',episodes=['one'],required_claim='full_hand_trajectories'),
            dict(id='physics',pipeline='not_implemented',run='future',episodes=['one'],depends=['input'])])))
    report=pipeline.status(plan)
    assert report['stages'][0]['state']=='integrity_failed'
    assert not report['stages'][0]['accepted']
    assert report['stages'][1]['state']=='implementation_missing'
    assert report['unresolved']==['input','physics'] and not report['ready_for_use']


def test_new_video_review_does_not_hide_lost_original_episode(tmp_path):
    scene=tmp_path/'scene';scene.mkdir()
    (scene/'parameters.json').write_text(json.dumps(dict(episodes=[dict(id='old'),dict(id='new')])))
    folder=scene/'new/mjlab';folder.mkdir(parents=True)
    (folder/'scene.json').write_text('{}');(folder/'episode.npz').write_bytes(b'example')
    assert episode_coverage(['new'],dict(episodes=[dict(id='new')]))['complete']
    result=preserved_coverage(['old','new'],scene)
    assert not result['complete'] and len(result['missing_files'])==2


def test_changed_accepted_export_reports_integrity_failure_and_keeps_other_stages_visible(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    run=tmp_path/'run';(run/'review').mkdir(parents=True)
    # A review without a retained-scene requirement need not contain a scene field.
    (run/'review/review.json').write_text(json.dumps(dict(episodes=[dict(id='one')],automatic_gates_passed=True)))
    (run/'workflow.json').write_text(json.dumps(dict(pipeline='full_hand',current=0,
        revisions=[{}],delivery_claims=dict(full_hand_trajectories=True))))
    monkeypatch.setattr(pipeline,'handle',lambda req:dict(next=[],failures=[],steps=[dict(status='complete')]))
    monkeypatch.setattr(pipeline,'current_step',lambda *a:dict(output='review'))
    def changed(*a):raise ValueError('Accepted scene export changed')
    monkeypatch.setattr(pipeline,'verify_revision',changed)
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',scene_id='room',
        episodes=['one'],scope='full reconstruction',stages=[
            dict(id='input',pipeline='full_hand',run='run',episodes=['one'],required_claim='full_hand_trajectories'),
            dict(id='other',pipeline='not_implemented',run='future',episodes=['one'],depends=['input'])])))
    result=status(plan)
    assert result['stages'][0]['state']=='integrity_failed' and not result['stages'][0]['accepted']
    assert result['stages'][1]['state']=='implementation_missing'
    assert not result['ready_for_use']


def test_missing_scene_cannot_certify_required_retained_episodes():
    result=preserved_coverage(['original','new'],None)
    assert not result['complete'] and result['missing']==['original','new']
    assert preserved_coverage([],None)['complete']


def test_composed_scene_can_preserve_accepted_trajectories_but_not_stale_copies(tmp_path):
    source=tmp_path/'accepted';actual=tmp_path/'composed'
    for root in [source,actual]:
        root.mkdir();(root/'trajectory.npz').write_bytes(b'corrected camera trajectory')
    stage=dict(depends=['camera'],input_bindings=[dict(stage='camera',request_field='baseline_scene',
        kind='files',files=['trajectory.npz'])])
    parent=dict(camera=dict(accepted=True,scene=str(source)))
    request=dict(baseline_scene='composed')
    assert input_lineage(stage,request,tmp_path,parent)['complete']
    (actual/'trajectory.npz').write_bytes(b'old camera trajectory')
    result=input_lineage(stage,request,tmp_path,parent)
    assert not result['complete']
    check=result['checks'][0]
    assert check['reason']=='upstream_files_missing_or_changed'
    assert check['files'][0]['actual_sha256']!=check['files'][0]['expected_sha256']
    (actual/'trajectory.npz').unlink()
    assert not input_lineage(stage,request,tmp_path,parent)['complete']


def test_rejected_or_different_upstream_scene_cannot_satisfy_binding(tmp_path):
    stage=dict(depends=['motion'],input_bindings=[dict(stage='motion',request_field='baseline_scene')])
    request=dict(baseline_scene='new')
    source=dict(motion=dict(accepted=False,scene=str(tmp_path/'new')))
    assert not input_lineage(stage,request,tmp_path,source)['complete']
    source['motion'].update(accepted=True,scene=str(tmp_path/'old'))
    assert not input_lineage(stage,request,tmp_path,source)['complete']
    source['motion']['scene']=str(tmp_path/'new')
    assert input_lineage(stage,request,tmp_path,source)['complete']


def test_nested_calibration_binding_and_missing_field(tmp_path):
    stage=dict(depends=['cal'],input_bindings=[dict(stage='cal',request_field='robot.calibration_run',kind='run')])
    parent=dict(cal=dict(accepted=True,run=str(tmp_path/'calibrated')))
    assert input_lineage(stage,dict(robot=dict(calibration_run='calibrated')),tmp_path,parent)['complete']
    assert not input_lineage(stage,{},tmp_path,parent)['complete']


def test_scoped_acceptance_does_not_hide_broken_lineage_in_full_pipeline(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    for name in ['upstream','downstream']:
        run=tmp_path/name;(run/'review').mkdir(parents=True)
        (run/'review/review.json').write_text(json.dumps(dict(episodes=[dict(id='one')],automatic_gates_passed=True)))
        (run/'workflow.json').write_text(json.dumps(dict(pipeline='full_hand',current=0,
            revisions=[dict(scene=str(tmp_path/name/'scene'))],delivery_claims=dict(full_hand_trajectories=True))))
    (tmp_path/'downstream/request.json').write_text(json.dumps(dict(baseline_scene=str(tmp_path/'stale/scene'))))
    monkeypatch.setattr(pipeline,'handle',lambda req:dict(next=[],failures=[],steps=[dict(status='complete')]))
    monkeypatch.setattr(pipeline,'current_step',lambda *a:dict(output='review'))
    monkeypatch.setattr(pipeline,'verify_revision',lambda *a:None)
    stages=[dict(id=name,pipeline='full_hand',run=name,episodes=['one'],required_claim='full_hand_trajectories')
        for name in ['upstream','downstream']]
    stages[1].update(depends=['upstream'],input_bindings=[dict(stage='upstream',request_field='baseline_scene')])
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',scene_id='room',
        episodes=['one'],scope='whole pipeline',stages=stages)))
    result=status(plan)
    assert result['all_stages_executed'] and all(r['accepted'] for r in result['stages'])
    assert not result['ready_for_use'] and result['unresolved']==['downstream']
    assert result['stages'][1]['input_lineage']['request_source']=='frozen'
    assert not result['stages'][1]['ready_for_use']


def test_advance_refuses_pending_stage_with_stale_declared_inputs(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    report=dict(stages=[dict(id='a',accepted=True,ready_for_use=True),
        dict(id='b',accepted=False,ready_for_use=False,depends=['a'],state='not_initialized',
            input_lineage=dict(complete=False),next=['trajectory.fit'])])
    monkeypatch.setattr(pipeline,'status',lambda _:report)
    def forbidden(*args):raise AssertionError('Must not launch a stale input binding')
    monkeypatch.setattr(pipeline,'handle',forbidden)
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(stages=[dict(id='a'),dict(id='b')])))
    assert pipeline.advance(plan)['executed']==[]


@pytest.mark.parametrize('stage',[
    dict(id='physics',pipeline='free_grasp',run='future',request='future.json'),
    dict(id='bench',pipeline='robot_calibration',run='future',request='future.json'),
    dict(id='indirect',pipeline='robot_bridge',run='future',request='future.json',required_claim='dynamic_grasp')])
def test_kinematic_endpoint_rejects_dynamic_execution_before_loading_any_run(tmp_path,stage):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',
        scene_id='room',endpoint='kinematic',episodes=['one'],scope='kinematic playback',stages=[stage])))
    with pytest.raises(ValueError,match='[Kk]inematic'):
        status(plan)


def test_reuse_only_calibration_never_launches_a_new_bench(tmp_path,monkeypatch):
    import ego_sim.end_to_end as pipeline
    report=dict(stages=[dict(id='cal',accepted=False,ready_for_use=False,depends=[],state='not_initialized',
        execution='reuse_only',input_lineage=dict(complete=True),next=[])])
    monkeypatch.setattr(pipeline,'status',lambda _:report)
    def forbidden(*a):raise AssertionError('Do not launch a dynamic calibration bench')
    monkeypatch.setattr(pipeline,'handle',forbidden)
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(stages=[dict(id='cal')])))
    assert pipeline.advance(plan)['executed']==[]


@pytest.mark.parametrize('pipeline',['robot_retarget','robot_bridge','robot_calibration','free_grasp'])
def test_trajectory_endpoint_rejects_robot_work_before_loading_runs(tmp_path,pipeline):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(schema='ego_sim.end_to_end.v1',
        scene_id='room',endpoint='trajectory',episodes=['one'],scope='task-space trajectories',
        stages=[dict(id='forbidden',pipeline=pipeline,run='missing',request='missing.json',execution='reuse_only') ])))
    with pytest.raises(ValueError,match='Trajectory-only'):
        status(plan)
