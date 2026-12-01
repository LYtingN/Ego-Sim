import numpy as np
import pytest

from ego_sim.interaction_audit import finding_codes, metrics, sample_index
from ego_sim.scene_workflow import handle, normalize_request


def test_wrist_distance_is_not_used_as_contact_failure():
    # A long hand can have its wrist far from the object and a fingertip on it.
    joints = np.tile([.2, 0, 0], (21, 1)); joints[8] = [.04, 0, 0]
    distances = np.full(21, .16); distances[8] = 0
    row = dict(metrics(joints, np.eye(4), distances, joints, .02),
               object_pose_available=True, hand_pose_available=True, acting_hand='right')
    assert row['wrist_to_object_origin_m'] == pytest.approx(.2)
    assert finding_codes(row, .02, .02) == []
    distances[8] = -.03
    row.update(metrics(joints, np.eye(4), distances, joints, .02))
    assert 'joint_material_penetration' in finding_codes(row, .02, .02)


def test_missing_pose_preserves_hand_mismatch_without_inventing_contact():
    row = dict(object_pose_available=False, hand_pose_available=True,
               acting_hand='right', upstream_inferred_hand='left')
    assert finding_codes(row, .02, .02) == [
        'acting_hand_disagrees_with_source_review', 'missing_object_pose']


def test_timestamp_queries_do_not_clamp_or_cross_large_gaps():
    assert sample_index([0, .33, .66], .35, .03) == 1
    for t in [-.01, .7, .5]:
        with pytest.raises(ValueError):
            sample_index([0, .33, .66], t, .03)


def test_audit_cannot_be_accepted_as_a_scene(tmp_path):
    import json
    (tmp_path/'workflow.json').write_text(json.dumps({'pipeline':'interaction_audit'}))
    with pytest.raises(ValueError, match='cannot certify'):
        handle(dict(action='review', run=str(tmp_path), feedback='does-not-exist'))
    with pytest.raises(ValueError, match='cannot select'):
        handle(dict(action='select', run=str(tmp_path), revision='baseline'))


def test_native_surface_preserves_empty_space_between_components():
    import sys
    from pathlib import Path
    mujoco = pytest.importorskip('mujoco')
    sys.path.insert(0, str(Path('third_party/DexAgent').resolve()))
    from tool_library.common.material_surface import MaterialSurface
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="object/root">
        <geom type="box" pos="-.1 0 0" size=".02 .1 .1"/>
        <geom type="box" pos=".1 0 0" size=".02 .1 .1"/>
        </body></worldbody></mujoco>''')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    surface = MaterialSurface(model, {1})
    distances, _ = surface.distances(data, [[0, 0, 0], [.1, 0, 0]])
    np.testing.assert_allclose(distances, [.08, -.02])
