import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ego_sim.task_path_repair import NativeClearance,SupportPatch,plan,upper_envelope
from ego_sim.task_trajectory import TaskCurve,retime
from ego_sim.task_playback import TaskPlayback
from test_task_trajectory import example

mujoco=pytest.importorskip('mujoco')


def geometry_fixture(settings):
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="table/top" type="box" pos="0 0 .925" size="1 1 .025"/>
      <body name="object/body" pos="0 0 .94"><freejoint/>
        <geom name="object/collider" type="box" size=".03 .03 .05"/></body>
      <body name="right_0/tracker" mocap="true"><geom size=".009" contype="0" conaffinity="0"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return NativeClearance(model,data,'right',settings)


def settings_for_plan():
    return dict(support_geom_names=['table/top'],pick_support_geom='table/top',place_support_geom='table/top',
        rest_object_axis=[0.,0.,1.],clearance_m=.001,airborne_clearance_m=.03,
        max_object_lift_m=.2,max_task_lift_m=.4,smoothing_window_s=.12)


def test_smooth_lift_envelope_never_lowers_required_clearance_and_keeps_fixed_phase():
    t=np.arange(101)/100.;need=np.zeros(101);need[50]=.1;weight=np.sin(np.pi*t)**2
    value=upper_envelope(need,t,.1,weight)
    assert np.all(value>=need) and value[0]==0. and value[-1]<1e-10
    assert np.max(np.abs(np.diff(value)))<.03
    with pytest.raises(ValueError,match='fixed phase'):
        upper_envelope(np.r_[.1,np.zeros(100)],t,.1,weight)


def test_support_insets_object_footprint_instead_of_putting_center_on_edge():
    support=SupportPatch(np.array([[x,y,z] for x in [-1.,1.] for y in [-1.,1.] for z in [-.1,0.]]))
    p=support.inside(np.array([2.,0.]),.2)
    assert p[0]==pytest.approx(.8) and p[1]==pytest.approx(0.)
    assert support.overlaps([1.1,0.],.2)


def test_scene_only_planning_fills_labelled_static_gaps_and_repairs_table_penetration():
    reference,event,settings=example();settings.update(planning=settings_for_plan(),collision_geom_prefixes=['table/'])
    reference['object_pos'][:,2]=.94;reference['object_valid'][:2]=False;reference['object_valid'][-2:]=False
    reference['wrist_valid'][:3,1]=False;reference['palm_valid'][:3,1]=False
    originals={k:v.copy() for k,v in reference.items()};geometry=geometry_fixture(settings)
    times=np.linspace(0,2,401);curve=TaskCurve(reference,event,settings)
    result,report=plan(curve,times,reference,event,settings,geometry)
    assert result['object_valid'].all() and result['task_valid'].all()
    assert result['object_inferred_from_static_phase'].any() and result['task_idle_inferred'].any()
    assert report['object_projection_budget_passed'] and report['task_projection_budget_passed']
    np.testing.assert_allclose(result['object_position'][times<.7],np.tile(result['object_position'][0],((times<.7).sum(),1)))
    airborne=(times>=.8)&(times<=1.2)
    assert np.min(result['object_position'][airborne,2]-.05-.95)>=.03-1e-8
    contact=result['contact_certain'];np.testing.assert_allclose(result['task_position'][contact],result['object_position'][contact])
    for key in reference:np.testing.assert_array_equal(reference[key],originals[key])
    timing,_=retime(result,dict(linear_speed_m_s=1.,angular_speed_rad_s=4.));result.update(timing)
    between=TaskPlayback(result).sample((times[:-1]+times[1:])/2)
    assert max(geometry.penetration(p,q,'object') for p,q in zip(between['object_position'],between['object_quat_wxyz']))<.0001


def test_missing_carry_object_is_not_fabricated_as_a_static_prior():
    reference,event,settings=example();settings.update(planning=settings_for_plan(),collision_geom_prefixes=['table/'])
    reference['object_valid'][10]=False;geometry=geometry_fixture(settings)
    with pytest.raises(ValueError,match='moving-object'):
        plan(TaskCurve(reference,event,settings),np.linspace(0,2,401),reference,event,settings,geometry)


def test_stationary_event_boundary_between_knots_can_supply_an_anchor():
    reference,event,settings=example();settings.update(planning=settings_for_plan(),collision_geom_prefixes=['table/'])
    event['events']['first_contact']['time_interval_s'][1]=.735
    event['events']['lift_off']['time_interval_s'][0]=.735
    result,report=plan(TaskCurve(reference,event,settings),np.linspace(0,2,401),reference,event,settings,geometry_fixture(settings))
    assert report['anchors'][0]['source_samples']==0
    assert report['anchors'][0]['interpolated_boundary_samples']==1
    assert result['object_valid'].all()


def test_independent_phase_check_rejects_sliding_or_moving_after_setdown():
    from ego_sim.task_trajectory_review import phase_metrics
    reference,event,settings=example();bundle=TaskCurve(reference,event,settings).sample(np.linspace(0,2,401))
    metrics=phase_metrics(bundle,event,np.array([[0,0,-.05]]),.95)
    assert metrics['airborne_clearance_min_m']==pytest.approx(0.)
    assert metrics['static_position_drift_max_m']>.1


def test_insufficient_geometric_lift_budget_is_reported_without_hidden_overrun():
    _,_,settings=example();settings.update(planning=settings_for_plan(),collision_geom_prefixes=['table/']);geometry=geometry_fixture(settings)
    lift,failed=geometry.required_lift(np.array([[0.,0.,.94]]),np.array([[1.,0,0,0]]),'object',.001,.01)
    assert failed==[0] and lift[0]==pytest.approx(.01)
