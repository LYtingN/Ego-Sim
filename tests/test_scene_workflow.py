import json
from pathlib import Path

import numpy as np
import pytest

from ego_sim.fusion_views import compose_masks, select_rows
from ego_sim.scene_diagnostics import sha256, write_json
from ego_sim.scene_fusion import merge_surfaces
from ego_sim.scene_workflow import CATALOG, file_hashes, inspect, normalize_request, submit_review, locked


def frozen_state(folder):
    (folder / 'source-snapshot').mkdir()
    write_json(folder / 'request.json', {})
    return dict(scene_id='other-room', request_sha256=sha256(folder / 'request.json'), source_sha256={},
                code_sha256={}, steps={}, max_attempts=3, current=None, revisions=[], delivery_claims={})


@pytest.mark.parametrize('candidate,expected',[(None,'revise_candidate_from_visual_feedback'),
    (2,'revise_candidate_from_visual_feedback'),(3,'investigation_budget_exhausted_requires_evidence')])
def test_numeric_pass_does_not_erase_visual_rejection(tmp_path,candidate,expected):
    from ego_sim.scene_workflow import SURFACE_CONTACT_CATALOG
    state=frozen_state(tmp_path);state['pipeline']='surface_contact'
    if candidate is not None:
        write_json(tmp_path/'request.json',dict(investigation=dict(id='bounded',candidate=candidate,max_candidates=3)))
        state['request_sha256']=sha256(tmp_path/'request.json')
    for operation,definition in SURFACE_CONTACT_CATALOG.items():
        folder=tmp_path/operation;folder.mkdir()
        write_json(folder/'review.json',dict(automatic_gates_passed=True))
        state['steps'][operation]=[dict(status='complete',output=operation,
            artifacts_sha256=file_hashes(folder),dependency_outputs={
                d:state['steps'][d][-1]['artifacts_sha256'] for d in definition['depends']})]
    state['revisions']=[dict(review_folder=str((tmp_path/'surface_contact.review').resolve()),
        feedback=dict(decision='reject'))]
    write_json(tmp_path/'workflow.json',state)
    result=inspect(tmp_path)
    assert result['decision']==expected
    if candidate is None:assert result['investigation_budget'] is None
    else:assert result['investigation_budget']['exhausted']==(candidate>=3)


@pytest.mark.parametrize('explicit,configured,expected',[
    (None,None,'interaction'),('wrist-only',None,'wrist-only'),(None,'wrist-only','wrist-only')])
def test_default_view_keeps_interactive_asset_but_respects_explicit_choice(tmp_path,explicit,configured,expected):
    from ego_sim.scene_workflow import resolve_scene
    state=frozen_state(tmp_path)
    baseline=tmp_path/'scene';baseline.mkdir()
    write_json(baseline/'parameters.json',dict(episodes=[dict(id='wrist-only'),dict(id='interaction')]))
    for name,shape in [('wrist-only','none'),('interaction','mesh')]:
        dest=baseline/name/'mjlab';dest.mkdir(parents=True)
        write_json(dest/'scene.json',dict(object=dict(shape=shape),three_point_tracking=shape=='none'))
    request=dict(baseline_scene=str(baseline),videos=[dict(id='wrist-only')],pipeline='three_point')
    if configured:request['default_episode']=configured
    write_json(tmp_path/'request.json',request)
    state.update(request_sha256=sha256(tmp_path/'request.json'),pipeline='three_point')
    write_json(tmp_path/'workflow.json',state)
    result=resolve_scene(tmp_path,explicit)
    assert result['episode']==expected
    assert result['capabilities']['object_asset']==(expected=='interaction')
    assert result['episodes'][0]['three_point_tracking']
    assert result['episodes'][1]['object_asset']


def test_motion_only_scene_still_resolves_without_a_prop(tmp_path):
    from ego_sim.scene_workflow import resolve_scene
    state=frozen_state(tmp_path)
    baseline=tmp_path/'scene';dest=baseline/'wrist-only/mjlab';dest.mkdir(parents=True)
    write_json(baseline/'parameters.json',dict(episodes=[dict(id='wrist-only')]))
    write_json(dest/'scene.json',dict(object=dict(shape='none'),three_point_tracking=True))
    write_json(tmp_path/'request.json',dict(baseline_scene=str(baseline)))
    state['request_sha256']=sha256(tmp_path/'request.json')
    write_json(tmp_path/'workflow.json',state)
    result=resolve_scene(tmp_path)
    assert result['episode']=='wrist-only' and not result['capabilities']['object_asset']


def test_scene_intervals_and_sampling_do_not_assume_clip_length():
    rows = [{'time_s': i / 2, 'source_frame': i * 15} for i in range(20)]
    assert [r['source_frame'] for r in select_rows(rows, [[1, 3]], 3)] == [30, 60, 90]
    assert select_rows(rows, [[20, 30]], 3) == []
    with pytest.raises(ValueError):
        select_rows(rows, [[3, 1]], 3)


def test_nested_static_instance_survives_furniture_but_not_human_mask(tmp_path):
    folder = tmp_path / 'instances'
    folder.mkdir()
    masks = np.zeros((1, 3, 20, 20), bool)
    masks[0, 0, 2:18, 2:18] = True  # erroneous furniture mask contains bin
    masks[0, 1, 8:14, 8:14] = True  # retained static instance
    masks[0, 2, 8:10, 8:10] = True  # real hand in front must still be excluded
    np.savez(folder / 'instance_masks.npz', masks=masks, ids=['support', 'container', 'occluder'])
    write_json(folder / 'detections.json', {'views': [{'instances': [
        {'id': 'support', 'label': 'shelf'}, {'id': 'container', 'label': 'basket'}, {'id': 'occluder', 'label': 'human'}]}]})
    write_json(folder / 'sampling.json', {'rows': [{}]})
    cfg = {'segmentation': {'labels': ['shelf', 'basket', 'human'], 'registration_exclude': ['human'],
                           'fusion_exclude': ['shelf', 'human'], 'fusion_keep': ['basket'], 'hard_exclude': ['human'], 'dilation_px': 0}}
    request = tmp_path / 'request.json'
    write_json(request, cfg)
    out = tmp_path / 'composed'
    compose_masks(request, folder, out)
    result = np.load(out / 'exclusion_masks.npz')['fusion'][0]
    assert not result[11, 11]
    assert result[8, 8]
    assert result[3, 3]


def test_atlas_merge_preserves_source_texel_locations():
    def surface(h, w, value):
        return {'bg_xyz': np.eye(3), 'bg_tri': np.array([[0, 1, 2]]),
                'bg_uv': np.array([[.5 / w, 1 - .5 / h], [(w-.5)/w, .5/h], [.5, .5]]),
                'bg_rgb': np.full((h, w, 3), value, np.uint8)}
    old, new = surface(4, 8, 30), surface(6, 4, 220)
    merged = merge_surfaces(old, new, new['bg_tri'])
    np.testing.assert_array_equal(merged['bg_rgb'][:4, :8], old['bg_rgb'])
    np.testing.assert_array_equal(merged['bg_rgb'][4:, :4], new['bg_rgb'])
    h, w = merged['bg_rgb'].shape[:2]
    for uv, expected in [(merged['bg_uv'][0], 30), (merged['bg_uv'][3], 220)]:
        x, y = int(uv[0] * w), int((1 - uv[1]) * h)
        assert (merged['bg_rgb'][y, x] == expected).all()


def test_stage_output_mutation_invalidates_dependents(tmp_path):
    state = {'scene_id': 'different-room', 'steps': {}, 'max_attempts': 3, 'current': None, 'delivery_claims': {}}
    for op in ['views.prepare', 'masks.segment']:
        folder = tmp_path / op
        folder.mkdir()
        (folder / 'result.json').write_text('{}')
        state['steps'][op] = [{'status': 'complete', 'output': op, 'artifacts_sha256': file_hashes(folder),
                               'dependency_outputs': {d: state['steps'][d][-1]['artifacts_sha256'] for d in CATALOG[op]['depends']}}]
    write_json(tmp_path / 'workflow.json', state)
    (tmp_path / 'views.prepare/result.json').write_text('{"changed":true}')
    statuses = {r['operation']: r['status'] for r in inspect(tmp_path, check_hashes=False)['steps']}
    assert statuses['views.prepare'] == 'complete'  # read-only fast inspection explicitly skips verification
    state['steps']['views.prepare'][-1]['artifacts_sha256'] = file_hashes(tmp_path / 'views.prepare')
    write_json(tmp_path / 'workflow.json', state)
    statuses = {r['operation']: r['status'] for r in inspect(tmp_path, check_hashes=False)['steps']}
    assert statuses['masks.segment'] == 'stale_dependency'


def test_failed_step_is_not_blindly_retried_by_next(tmp_path):
    write_json(tmp_path / 'workflow.json', {'scene_id': 'room', 'steps': {'views.prepare': [{'status': 'failed', 'output': 'failed'}]},
        'max_attempts': 3, 'current': None, 'delivery_claims': {}})
    status = inspect(tmp_path, check_hashes=False)
    assert status['next'] == []
    assert status['failures'] == ['views.prepare']


def test_duplicate_source_cannot_leak_between_fit_and_validation(tmp_path):
    cfg = {'schema': 'ego_sim.scene_workflow.v1', 'scene_id': 'room', 'videos': [{'id': 'a', 'path': 'clip.mp4', 'split': 'fit'},
                                                         {'id': 'b', 'path': 'clip.mp4', 'split': 'validation'}]}
    path = tmp_path / 'scene.json'
    write_json(path, cfg)
    with pytest.raises(ValueError, match='unique'):
        normalize_request(path)


def test_live_writer_does_not_depend_on_pid_namespace_visibility(tmp_path):
    write_json(tmp_path / 'workflow.json', {'scene_id': 'room',
        'steps': {'views.prepare': [{'status': 'running', 'pid': 999999999, 'process_start': 'unseen'}]},
        'max_attempts': 3, 'current': None, 'delivery_claims': {}})
    with locked(tmp_path):
        status = inspect(tmp_path, check_hashes=False)
        assert status['steps'][0]['status'] == 'running'
        assert status['next'] == []
    assert inspect(tmp_path, check_hashes=False)['steps'][0]['status'] == 'interrupted'


def test_changed_output_is_detected_without_updating_state(tmp_path):
    state = frozen_state(tmp_path)
    folder = tmp_path / 'result'
    folder.mkdir()
    (folder / 'rgb.png').write_bytes(b'original')
    state['steps']['views.prepare'] = [dict(status='complete', output='result',
        artifacts_sha256=file_hashes(folder), dependency_outputs={})]
    write_json(tmp_path / 'workflow.json', state)
    (folder / 'rgb.png').write_bytes(b'mutated')
    assert inspect(tmp_path)['steps'][0]['status'] == 'stale_outputs'


def test_duplicate_video_content_is_rejected_across_different_filenames(tmp_path):
    from ego_sim.scene_workflow import source_inputs
    for name in ['a.mp4', 'renamed.mp4']:
        (tmp_path / name).write_bytes(b'identical-video-content')
    with pytest.raises(ValueError, match='Duplicate video content'):
        source_inputs({'videos': [{'path': str(tmp_path / 'a.mp4')}, {'path': str(tmp_path / 'renamed.mp4')}]})


def test_old_comparison_cannot_approve_current_candidate(tmp_path):
    state = frozen_state(tmp_path)
    for op in CATALOG:
        folder = tmp_path / op
        folder.mkdir()
        (folder / 'evidence').write_text(op)
        if op == 'views.prepare':
            write_json(folder / 'sampling.json', {'rows': [{'split': 'validation'}]})
        if op == 'scene.review':
            write_json(folder / 'review.json', {'automatic_gates_passed': True, 'rows': [{'sample': 0, 'split': 'validation'}]})
            (folder / 'comparison.jpg').write_bytes(b'new-candidate')
        state['steps'][op] = [dict(status='complete', output=op, artifacts_sha256=file_hashes(folder),
            dependency_outputs={d: state['steps'][d][-1]['artifacts_sha256'] for d in CATALOG[op]['depends']})]
    write_json(tmp_path / 'workflow.json', state)
    write_json(tmp_path / 'feedback.json', dict(comparison_sha256='old-image-hash',
        review_sha256=sha256(tmp_path / 'scene.review/review.json'), decision='accept_background_patch',
        reviewer='test', observations=['old render looked good']))
    with pytest.raises(ValueError, match='exact rendered candidate'):
        submit_review(tmp_path, tmp_path / 'feedback.json')
    assert json.loads((tmp_path / 'workflow.json').read_text())['current'] is None


@pytest.mark.parametrize('pipeline,decision,claim',[
    ('background','accept_background_patch','background_fusion'),
    ('rigid_motion','accept_rigid_motion_estimates','rigid_motion_trajectories'),
    ('full_hand','accept_full_hand_estimates','full_hand_trajectories')])
def test_rollback_and_reselect_verify_committed_assets(tmp_path,pipeline,decision,claim):
    from ego_sim.scene_workflow import select_revision
    state = frozen_state(tmp_path)
    state['pipeline']=pipeline
    proof, release = tmp_path / 'proof', tmp_path / 'release'
    proof.mkdir(); release.mkdir()
    (proof / 'review.json').write_text('{}')
    (release / 'scene.json').write_text('{}')
    state['revisions'] = [dict(feedback={'decision': decision},
        review_folder=str(proof), review_artifacts_sha256=file_hashes(proof), scene=str(release),
        release_artifacts_sha256=file_hashes(release), asset_sha256={})]
    state['current'] = 0
    write_json(tmp_path / 'workflow.json', state)
    assert select_revision(tmp_path, None)['current'] is None
    (release / 'viewer.log').write_text('allowed viewer output')
    assert select_revision(tmp_path, 0)['current'] == 0
    assert json.loads((tmp_path/'workflow.json').read_text())['delivery_claims'][claim]
    state=json.loads((tmp_path/'workflow.json').read_text())
    state['revisions'][0]['feedback']['decision']='reject'
    write_json(tmp_path/'workflow.json',state)
    with pytest.raises(ValueError,match='accepted revision'):
        select_revision(tmp_path,0)
    state['revisions'][0]['feedback']['decision']=decision
    write_json(tmp_path/'workflow.json',state)
    (release / 'scene.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='export changed'):
        select_revision(tmp_path, 0)


def test_photo_seed_does_not_invent_interactive_assets(tmp_path):
    from tests.test_photo_pipeline import cached_run, prediction
    from ego_sim.scene_bootstrap import export_photo_baseline
    _, cached, _ = cached_run(tmp_path)
    mesh = cached / 'mesh'
    mesh.mkdir()
    np.savez(mesh / 'surface.npz', bg_xyz=np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1.]]),
             bg_tri=[[0, 1, 2]], bg_uv=[[0, 0], [1, 0], [0, 1]], bg_rgb=np.zeros((2, 2, 3), 'uint8'))
    target = tmp_path / 'unrelated-room'
    export_photo_baseline(cached, target)
    cfg = json.loads((target / 'photo-inspection/mjlab/scene.json').read_text())
    assert cfg['object']['shape'] == 'none'
    assert cfg['physical_scene']['static_objects'] == []
    assert not cfg['provenance']['scale_measured']
    episode = np.load(target / 'photo-inspection/mjlab/episode.npz')
    assert not np.isfinite(episode['hands']).any()
    assert episode['camera'].shape == (2, 4, 4)


def test_unregistered_validation_cannot_silently_disappear_from_acceptance():
    from ego_sim.fusion_review import validation_checks
    good = dict(sample=0, split='validation', gained_pixels=200, lost_pixels=0,
                existing_surface_mae_change=0., full_roi_mae_before=20., full_roi_mae_after=10.)
    samples = [{'split': 'validation'}, {'split': 'validation'}]
    partial = validation_checks([good], samples, {})
    assert not partial['automatic_gates_passed']
    assert partial['missing_validation_samples'] == [1]
    assert validation_checks([good, dict(good, sample=1)], samples, {})['automatic_gates_passed']
    assert not validation_checks([good, dict(good, sample=1, lost_pixels=1)], samples, {})['automatic_gates_passed']


def test_prepare_cannot_drop_a_configured_validation_video(tmp_path):
    from ego_sim.fusion_views import prepare
    video = tmp_path / 'held-out.mp4'
    video.write_bytes(b'source-video')
    inventory = tmp_path / 'inventory'
    inventory.mkdir()
    write_json(inventory / 'inventory.json', {'status': 'complete', 'videos': [
        {'source': str(video), 'sha256': sha256(video), 'sampling': 'samples.json'}]})
    write_json(inventory / 'samples.json', {'rows': [{'time_s': 20.}]})
    request = tmp_path / 'request.json'
    write_json(request, {'inventory': str(inventory), 'videos': [{'id': 'held-out', 'path': str(video),
        'split': 'validation', 'background_intervals_s': [[0, 2]]}]})
    with pytest.raises(ValueError, match='No samples.*held-out'):
        prepare(request, tmp_path / 'views')
