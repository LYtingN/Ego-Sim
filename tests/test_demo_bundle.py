import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from ego_sim.demo_bundle import export, status
from ego_sim.reference_gallery import prepare
from ego_sim.scene_diagnostics import sha256, write_json


def make_gallery(root):
    source = root/'source'
    folder = source/'sample/mjlab'
    folder.mkdir(parents=True)
    asset = root/'mesh.npz'
    np.savez(asset, vertices=np.zeros((3, 3)))
    write_json(source/'parameters.json', dict(episodes=[dict(id='sample')]))
    write_json(folder/'scene.json', dict(object=dict(shape='mesh', asset_npz=str(asset)),
                                        surface_contact=dict(file='hand-object-trajectory.npz', accepted=False)))
    np.savez(folder/'episode.npz', t=[0, 1], source_capture_index=[3, 7])
    np.savez(folder/'hand-object-trajectory.npz', t=[0, 1], wrist=[[0, 0, 0], [1, 2, 3]])
    images = folder.parent/'capture/images'
    images.mkdir(parents=True)
    (images/'000003.jpg').write_bytes(b'rgb')
    req = root/'request.json'
    write_json(req, dict(schema='ego_sim.reference_gallery.v1', scene='source'))
    preview = root/'preview'
    prepare(req, preview)
    (preview/'movies').mkdir()
    movie = preview/'movies/sample.mp4'
    movie.write_bytes(b'unchanged movie')
    (preview/'movies/sample.jpg').write_bytes(b'poster')
    cfg = json.loads((preview/'gallery.json').read_text())
    write_json(preview/'movies/sample.json', dict(movie_sha256=sha256(movie),
        sources_sha256=cfg['episodes'][0]['sources_sha256'], settings=cfg['render'], full_clip=True))
    return preview


def test_release_works_after_sources_deleted_and_folder_moved(tmp_path):
    original = tmp_path/'original'
    original.mkdir()
    preview = make_gallery(original)
    before = (original/'source/sample/mjlab/scene.json').read_bytes()
    bundle = tmp_path/'release'
    result = export(preview, bundle)
    assert result['complete'] and result['self_contained']
    assert (original/'source/sample/mjlab/scene.json').read_bytes() == before
    cfg = json.loads((bundle/'gallery.json').read_text())
    row = cfg['episodes'][0]
    assert row['missing_source_rgb_indices'] == [7]
    assert not Path(row['scene']).is_absolute()
    assert not any(p.is_symlink() for p in bundle.rglob('*'))
    shutil.rmtree(original)
    moved = tmp_path/'moved'
    bundle.rename(moved)
    assert status(moved)['complete']
    with np.load(moved/row['scene']/'hand-object-trajectory.npz') as traj:
        np.testing.assert_array_equal(traj['wrist'][1], [1, 2, 3])


def test_bundle_rejects_changed_mesh_and_path_escape(tmp_path):
    preview = make_gallery(tmp_path)
    bundle = tmp_path/'release'
    export(preview, bundle)
    mesh = next((bundle/'assets').iterdir())
    mesh.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        status(bundle)
    from ego_sim.demo_bundle import local
    with pytest.raises(ValueError, match='escapes'):
        local(bundle, '../mesh.npz')


def test_explicit_retirement_needs_intact_replacement_and_keeps_writer_lock(tmp_path):
    from ego_sim.asset_maintenance import apply, plan
    from ego_sim.scene_workflow import locked
    preview = make_gallery(tmp_path)
    bundle = tmp_path/'runs/final'
    export(preview, bundle)
    old = tmp_path/'runs/old'
    old.mkdir()
    write_json(old/'workflow.json', dict(current=0))
    manifest = tmp_path/'cleanup.json'
    args = dict(retire_accepted=['old'], retirement_reason='User explicitly requests only latest demo',
                replacement_bundle=Path('runs/final'))
    report = plan(tmp_path, [Path('runs/final')], manifest, **args)
    assert report['targets'] == ['runs/old']
    with locked(old):
        with pytest.raises(ValueError, match='reachable'):
            apply(manifest)
    # New lock metadata invalidates the original plan; replan explicitly.
    plan(tmp_path, [Path('runs/final')], manifest, **args)
    movie = bundle/'movies/sample.mp4'
    original = movie.read_bytes()
    movie.write_bytes(b'broken')
    with pytest.raises(ValueError, match='changed'):
        apply(manifest)
    assert old.exists()
    movie.write_bytes(original)
    apply(manifest)
    assert not old.exists() and status(bundle)['complete']


def test_no_implicit_retirement_of_accepted_runs(tmp_path):
    from ego_sim.asset_maintenance import plan
    for name in ['demo', 'accepted']:
        (tmp_path/'runs'/name).mkdir(parents=True)
    write_json(tmp_path/'runs/accepted/workflow.json', dict(current=0))
    result = plan(tmp_path, [Path('runs/demo')], tmp_path/'plan.json')
    assert result['targets'] == []
    with pytest.raises(ValueError, match='explicit reason'):
        plan(tmp_path, [Path('runs/demo')], tmp_path/'plan.json', retire_accepted=['accepted'])


def test_retired_pipeline_can_inspect_release_but_cannot_restart_deleted_work(tmp_path):
    from ego_sim.end_to_end import advance, status as pipeline_status
    preview = make_gallery(tmp_path)
    export(preview, tmp_path/'release')
    request = tmp_path/'retired.json'
    write_json(request, dict(schema='ego_sim.end_to_end.v1', scene_id='example', episodes=['sample'],
        retired=dict(reason='only latest demo retained', replacement_bundle='release')))
    report = pipeline_status(request)
    assert report['retired'] and report['playback_release']['complete']
    assert not report['ready_for_use']
    with pytest.raises(ValueError, match='retired'):
        advance(request)
    from ego_sim.scene_workflow import normalize_request
    with pytest.raises(ValueError, match='retired'):
        normalize_request(request)
    gallery_request = tmp_path/'demo.json'
    write_json(gallery_request, dict(schema='ego_sim.reference_gallery.v1', bundle='release'))
    prepare(gallery_request, tmp_path/'copy')
    assert status(tmp_path/'copy')['complete']
