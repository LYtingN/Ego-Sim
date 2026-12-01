import json
from pathlib import Path

import pytest

from ego_sim.asset_maintenance import apply, plan
from ego_sim.scene_diagnostics import write_json


def test_cleanup_retains_json_and_symlink_dependencies(tmp_path):
    for name in ['current', 'source', 'shared', 'obsolete']:
        (tmp_path / 'runs' / name).mkdir(parents=True)
        (tmp_path / 'runs' / name / 'data.txt').write_text(name)
    write_json(tmp_path / 'runs/current/scene.json', {'source': '../source/data.txt'})
    (tmp_path / 'runs/source/shared').symlink_to(tmp_path / 'runs/shared', target_is_directory=True)
    result = plan(tmp_path, [Path('runs/current')], tmp_path / 'cleanup.json')
    assert result['targets'] == ['runs/obsolete']
    apply(tmp_path / 'cleanup.json')
    assert not (tmp_path / 'runs/obsolete').exists()
    assert (tmp_path / 'runs/shared/data.txt').read_text() == 'shared'


def test_cleanup_rejects_changed_targets_and_new_dependencies(tmp_path):
    for name in ['current', 'old']:
        (tmp_path / 'runs' / name).mkdir(parents=True)
    p = tmp_path / 'runs/old/data.txt'
    p.write_text('old')
    manifest = tmp_path / 'plan.json'
    plan(tmp_path, [Path('runs/current')], manifest)
    p.write_text('new content')
    with pytest.raises(ValueError, match='changed'):
        apply(manifest)
    plan(tmp_path, [Path('runs/current')], manifest)
    write_json(tmp_path / 'runs/current/new-reference.json', {'dependency': str(p)})
    with pytest.raises(ValueError, match='reachable'):
        apply(manifest)
    assert p.exists()


def test_cleanup_resumes_recorded_deletions_and_is_idempotent(tmp_path):
    import shutil
    for name in ['current', 'old-a', 'old-b']:
        p = tmp_path / 'runs' / name
        p.mkdir(parents=True)
        (p / 'data').write_text(name)
    manifest = tmp_path / 'plan.json'
    plan(tmp_path, [Path('runs/current')], manifest)
    state = json.loads(manifest.read_text())
    shutil.rmtree(tmp_path / 'runs/old-a')
    state['deleted'] = ['runs/old-a']
    write_json(manifest, state)
    result = apply(manifest)
    assert result['deleted'] == ['runs/old-a', 'runs/old-b']
    assert apply(manifest)['already_applied']


def test_cleanup_automatically_protects_accepted_runs_and_active_writers(tmp_path):
    from ego_sim.scene_workflow import locked
    for name in ['demo','accepted','writer','obsolete']:(tmp_path/'runs'/name).mkdir(parents=True)
    write_json(tmp_path/'runs/accepted/workflow.json',dict(current=None,
        revisions=[dict(feedback=dict(decision='accept_task_trajectory'))]))
    manifest=tmp_path/'plan.json'
    with locked(tmp_path/'runs/writer'):
        report=plan(tmp_path,[Path('runs/demo')],manifest)
        assert report['targets']==['runs/obsolete']
        assert 'writer' in report['automatic_protection']
    assert 'accepted' in report['automatic_protection']
    apply(manifest)
    assert (tmp_path/'runs/accepted').exists() and (tmp_path/'runs/writer').exists()


def test_cleanup_rechecks_writer_lock_before_removal(tmp_path):
    from ego_sim.scene_workflow import locked
    for name in ['demo','old']:(tmp_path/'runs'/name).mkdir(parents=True)
    (tmp_path/'runs/old/workflow.lock').touch()
    manifest=tmp_path/'plan.json';plan(tmp_path,[Path('runs/demo')],manifest)
    with locked(tmp_path/'runs/old'):
        with pytest.raises(ValueError,match='reachable'):apply(manifest)
    assert (tmp_path/'runs/old').exists()
