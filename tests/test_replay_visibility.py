"""Exercise the real mjlab/Viser geometry bridge without opening a socket."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
from mjlab.viewer.viser.scene import MjlabViserScene

from ego_sim.replay import ReplayViewer


class RecordingScene:
    """Replace only the network transport; mesh export and visibility stay real."""
    def __init__(self):
        self.handles = {}

    def configure_environment_map(self, **kwargs):
        pass

    def __getattr__(self, method):
        if not method.startswith('add_'):
            raise AttributeError(method)

        def add(name, *geometry, **attributes):
            handle = SimpleNamespace(visible=True, **{k: v for k, v in attributes.items() if k != 'visible'})
            handle.visible = attributes.get('visible', True)
            handle.geometry = geometry
            handle.remove = lambda: self.handles.pop(name, None)
            self.handles[name] = handle
            return handle
        return add


def viewer_for_model(model):
    server = SimpleNamespace(scene=RecordingScene(), atomic=nullcontext)
    viewer = ReplayViewer.__new__(ReplayViewer)
    viewer.scene = MjlabViserScene(server, model, num_envs=1)
    viewer.background = SimpleNamespace(value='纹理网格')
    viewer.show_static_objects = SimpleNamespace(value=True)
    viewer.mode = SimpleNamespace(value='轨迹参考')
    return viewer, server


@pytest.fixture
def viewer():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="background" type="box" size="1 1 .01" group="2"/>
      <body name="table"><geom name="top" type="box" size=".7 .3 .02" group="5"/>
        <geom name="collision" type="box" size=".7 .3 .02" group="5" rgba="0 0 0 0"/></body>
      <body name="chair"><geom type="box" size=".2 .2 .03" group="5"/></body>
      <body name="object"><freejoint/><geom type="cylinder" size=".03 .05" group="1"/></body>
    </worldbody></mujoco>''')
    return viewer_for_model(model)[0]


def fixed_handles(viewer, body_name):
    model = viewer.scene.mj_model
    return [h for (body, group, _), h in viewer.scene._fixed_geom_handles.items()
            if model.body(body).name == body_name]


@pytest.mark.parametrize('background', ['纹理网格', '隐藏背景'])
def test_furniture_stays_visible_when_background_changes(viewer, background):
    viewer.background.value = background
    viewer._update_scene_visibility(object_valid=True)
    for name in ['table', 'chair']:
        handles = fixed_handles(viewer, name)
        assert handles and all(h.visible for h in handles)
        assert all(len(h.geometry[0].faces) > 0 for h in handles)
    assert all(h.visible == (background == '纹理网格') for h in fixed_handles(viewer, 'world'))
    # Fully transparent collision geometry is not exported as a visible solid.
    assert sum(len(h.geometry[0].faces) for h in fixed_handles(viewer, 'table')) == 12


def test_static_toggle_leaves_background_and_dynamic_object_unchanged(viewer):
    viewer._update_scene_visibility(True)
    viewer.show_static_objects.value = False
    viewer._update_scene_visibility(True)
    assert not any(h.visible for h in fixed_handles(viewer, 'table')+fixed_handles(viewer, 'chair'))
    assert all(h.visible for h in fixed_handles(viewer, 'world'))
    assert all(g.handle.visible for g in viewer.scene._mesh_groups if g.group_id == 1)
    viewer.show_static_objects.value = True
    viewer.mode.value = '自由物理'
    viewer._update_scene_visibility(False)
    assert all(h.visible for h in fixed_handles(viewer, 'table')+fixed_handles(viewer, 'chair'))
    assert all(g.handle.visible for g in viewer.scene._mesh_groups if g.group_id == 1)


@pytest.mark.parametrize('initialized',[False,True])
def test_three_point_controls_hide_fingers_and_unavailable_physics(initialized):
    viewer=ReplayViewer.__new__(ReplayViewer)
    hands=np.full((2,2,21,3),np.nan);hands[:,:,0]=0
    viewer.episode={'t':np.array([0.,1.]),'hands':hands,'object':np.tile(np.eye(4),(2,1,1))}
    viewer.times=viewer.episode['t']
    viewer.demo=SimpleNamespace(cfg=dict(object=dict(shape='none'),hand_tracking=False,three_point_tracking=True))
    if initialized:
        viewer.demo.cfg.update(object=dict(shape='mesh'),object_motion='scene_initialization')
    viewer.paths={'left':hands[:,0,0],'right':hands[:,1,0]}
    gui=MagicMock()
    def handle(*args,**kwargs):
        h=MagicMock()
        h.value=kwargs.get('initial_value',args[1] if len(args)>1 else None)
        h.options=kwargs.get('options',())
        h.visible=kwargs.get('visible',True)
        h.on_update.side_effect=lambda fn:fn
        h.on_click.side_effect=lambda fn:fn
        return h
    for method in ['add_markdown','add_checkbox','add_dropdown','add_slider','add_button_group',
                   'add_button','add_folder','add_image']:
        getattr(gui,method).side_effect=handle
    viewer.server=SimpleNamespace(gui=gui)
    viewer._build_controls()
    assert viewer.mode.options==(('场景初始摆放','自由物理') if initialized else ('轨迹参考',))
    assert not viewer.scope.visible and not viewer.show_joints.visible and not viewer.show_mesh.visible
    folder=next(c for c in gui.add_folder.call_args_list if c.args==('刚体交互',))
    assert folder.kwargs['visible'] is initialized
