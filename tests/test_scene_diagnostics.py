import json
import numpy as np
import pytest

from ego_sim.scene_diagnostics import inventory_check, isolated_output, trajectory_check
from ego_sim.scene_visibility_probe import clone_config, coverage_delta


def test_missing_instance_is_not_satisfied_by_other_asset_kind():
    rows = inventory_check([{'kind': 'training_table'}, {'kind': 'training_table'}],
                           [{'kind': 'training_table', 'minimum_count': 2}, {'kind': 'trash_bin', 'minimum_count': 1}])
    assert [r['missing_count'] for r in rows] == [0, 1]


def test_stale_pre_fit_state_summary_is_detected():
    data = {'t': np.array([0., 1., 2.]), 'object': np.tile(np.eye(4), (3, 1, 1)),
            'object_state': np.array(['stationary_multiview_fit', 'interpolated', 'inferred_stationary_tail'])}
    result = trajectory_check(data, {'interpolated': 3})
    assert result['declared_counts_match_export'] is False
    assert result['inferred_tail_frames'] == 1
    data['t'][2] = 1
    assert trajectory_check(data)['strictly_increasing_times'] is False


def test_output_cannot_overwrite_baseline(tmp_path):
    for output in [tmp_path, tmp_path / 'baseline', tmp_path / 'baseline/probe']:
        with pytest.raises(ValueError):
            isolated_output(tmp_path / 'baseline', output)
    isolated_output(tmp_path / 'baseline', tmp_path / 'audit')


def test_clone_changes_only_requested_visibility_and_resolves_assets(tmp_path):
    src, dst = tmp_path / 'source', tmp_path / 'probe'
    src.mkdir()
    cfg = {'object': {'asset_npz': '../object.npz'}, 'background_asset_npz': '../background.npz',
           'physical_scene': {'static_objects': [{'name': 'ground', 'asset_npz': '../floor.npz', 'collision_only': True}]}}
    (src / 'scene.json').write_text(json.dumps(cfg))
    (src / 'episode.npz').write_bytes(b'original')
    clone = clone_config(src, dst, ['ground'])
    assert json.loads((src / 'scene.json').read_text()) == cfg
    assert not clone['physical_scene']['static_objects'][0]['collision_only']
    assert (dst / 'episode.npz').read_bytes() == b'original'
    assert clone['object']['asset_npz'] == str(tmp_path / 'object.npz')


def test_coverage_uses_geometry_not_rgb_and_reports_remaining_gaps():
    before = np.array([[True, True], [False, False]])
    after = np.array([[False, True], [False, False]])
    revealed = np.array([[True, False], [True, False]])
    result = coverage_delta(before, after, revealed)
    assert result['gained_surface_pixels'] == 1
    assert result['probe_no_surface_pixels'] == 1
    assert result['revealed_object_visible_pixels'] == 2
    assert result['lost_surface_pixels'] == 0
