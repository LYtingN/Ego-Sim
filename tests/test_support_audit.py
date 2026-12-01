import numpy as np
import pytest

from ego_sim.support_audit import initial_sample, rest_rollout, render_options

mujoco = pytest.importorskip('mujoco')
SETTINGS = dict(duration_s=.6, settled_window_s=.1, max_penetration_m=.003,
    max_displacement_m=.02, max_rotation_rad=.18, max_linear_speed_m_s=.03,
    max_angular_speed_rad_s=.2, min_support_weight_ratio=.8)


def model_at(z, x=0, proxy=False, mocap_table=False):
    table = '<geom name="table" type="box" size=".5 .5 .05" pos="0 0 -.05"/>'
    if mocap_table:
        table = '<body name="table_root" mocap="true">'+table+'</body>'
    marker = '<body name="finger" mocap="true" pos="0 0 .2"><geom name="finger_geom" type="box" size=".1 .1 .05"/></body>' if proxy else ''
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep=".002"/>
      <worldbody>{table}<geom name="floor" type="plane" size="2 2 .1" pos="0 0 -.8"/>
      <body name="object" pos="{x} 0 {z}"><freejoint/><geom name="can" type="box" size=".04 .04 .05" mass=".2"/></body>
      {marker}</worldbody></mujoco>''')
    return model, mujoco.MjData(model)


def test_supported_body_bears_its_weight_with_correct_contact_force_sign():
    model, data = model_at(.05)
    report, trace, _ = rest_rollout(model, data, 'object', ['table'], SETTINGS)
    assert report['initial_rest_consistent']
    assert .99 < report['metrics']['settled_expected_support_weight_ratio_min'] < 1.01
    assert trace[-1, 1] < .001


@pytest.mark.parametrize('z,x', [(.15, 0), (-.3, 0), (.05, 1)])
def test_floating_below_table_and_outside_table_are_not_valid_initial_rest(z, x):
    model, data = model_at(z, x)
    report, _, _ = rest_rollout(model, data, 'object', ['table'], SETTINGS)
    assert not report['initial_rest_consistent']
    assert report['metrics']['max_drop_m'] > .08
    if x or z < 0:
        assert not report['gates']['expected_support']


def test_initial_interpenetration_cannot_be_hidden_by_settling():
    model, data = model_at(.025)
    report, _, _ = rest_rollout(model, data, 'object', ['table'], SETTINGS)
    assert report['metrics']['initial_penetration_m'] > .02
    assert not report['gates']['penetration']


def test_mocap_finger_cannot_substitute_for_table_support():
    model, data = model_at(.3, proxy=True)
    report, _, _ = rest_rollout(model, data, 'object', ['table'], SETTINGS)
    assert report['metrics']['disabled_dynamic_colliders'] == ['finger_geom']
    assert report['metrics']['max_drop_m'] > .2
    assert not report['initial_rest_consistent']


def test_declared_static_mocap_asset_uses_its_copied_transform():
    model, data = model_at(.35, mocap_table=True)
    data.mocap_pos[0, 2] = .3
    report, _, _ = rest_rollout(model, data, 'object', ['table'], SETTINGS, ('table_root',))
    assert report['initial_rest_consistent']
    assert abs(data.mocap_pos[0, 2]-.3) < 1e-12


def test_missing_prefix_and_postcontact_pose_are_not_backfilled():
    poses = np.tile(np.eye(4), (4, 1, 1)); poses[:2] = np.nan
    episode = dict(t=np.arange(4.), object=poses)
    event = dict(events=dict(first_contact=dict(time_interval_s=[2., 3.])))
    i, row = initial_sample(episode, event)
    assert i == 2 and row['missing_prefix_frames'] == 2
    assert row['issues'] == ['missing_initial_object_pose', 'no_supported_precontact_pose']
    assert np.isnan(poses[:2]).all()


def test_native_audit_view_keeps_static_furniture_visible():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="table" type="box" size="1 1 .05" group="5"/>
      <geom name="hand_marker" type="sphere" size=".01" group="4"/>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=10)
    mujoco.mjv_updateScene(model, data, render_options(), None, mujoco.MjvCamera(),
        mujoco.mjtCatBit.mjCAT_ALL, scene)
    names = {model.geom(g.objid).name for g in scene.geoms[:scene.ngeom]
        if g.objtype == mujoco.mjtObj.mjOBJ_GEOM}
    assert 'table' in names and 'hand_marker' not in names
