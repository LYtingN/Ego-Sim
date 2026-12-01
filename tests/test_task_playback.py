from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ego_sim.replay import ReplayViewer
from ego_sim.task_playback import TaskPlayback


@pytest.mark.parametrize('surface',[False,True])
def test_viewer_moves_planned_can_between_source_frames_and_can_show_raw_again(tmp_path,surface):
    t=np.array([0.,1.,2.]);q=np.tile([1.,0,0,0],(3,1));p=np.column_stack([t,t*0,np.ones(3)])
    bundle=dict(source_time_s=t,playback_time_s=t*2,task_rotation_in_object_wxyz=q[0],contact_certain=np.zeros(3,bool),wrist_to_task_in_palm_m=np.array([.1,0,0]))
    for name in ['object','task']:bundle.update({name+'_position':p,name+'_quat_wxyz':q,name+'_valid':np.ones(3,bool)})
    viewer=ReplayViewer.__new__(ReplayViewer);viewer.task_sampler=TaskPlayback(bundle);viewer.task_overlay={}
    raw=np.tile(np.eye(4),(3,1,1));raw[:,0,3]=-5.
    viewer.episode=dict(t=t,object=raw.copy(),hands=np.full((3,2,21,3),np.nan),head=np.tile(np.eye(4),(3,1,1)))
    viewer.times=t;viewer.paths={};viewer.has_hands=False;viewer.run=tmp_path/'mjlab'
    viewer.demo=SimpleNamespace(cfg={'object':{'shape':'mesh'}},set_tracking=MagicMock(),set_object=MagicMock(),sim=SimpleNamespace(forward=MagicMock(),data=None))
    viewer.server=SimpleNamespace(atomic=nullcontext);viewer.scene=MagicMock();viewer._update_scene_visibility=MagicMock()
    viewer.mode=SimpleNamespace(value='规划轨迹');viewer.scope=SimpleNamespace(value='完整头手');viewer.view=SimpleNamespace(value='自由观察')
    for name in ['task_trail','task_frame','task_label','task_wrist_trail','task_wrist_marker','task_wrist_label','head_axes','frustum','frame','status']:
        setattr(viewer,name,SimpleNamespace())
    for name in ['show_task','show_head','show_joints']:
        setattr(viewer,name,SimpleNamespace(value=True))
    viewer.joints=[SimpleNamespace(),SimpleNamespace()];viewer.bones=[SimpleNamespace(),SimpleNamespace()]
    viewer.hand_meshes=[];viewer.comparison=None
    if surface:
        from ego_sim.surface_contact_playback import SurfaceContactPlayback
        joints=np.zeros((21,3));joints[5]=[.04,.1,0];joints[9]=[0,.1,0];joints[17]=[-.04,.1,0]
        corrected=dict(t=t,object_rotation=np.tile(np.eye(3),(3,1,1)),contact=np.ones(3,bool),
            object_position=p,joints=joints[None]+p[:,None],vertices=np.zeros((3,778,3))+p[:,None],wrist=p)
        viewer.surface_sampler=SurfaceContactPlayback(corrected);viewer.surface_side=1
        viewer.hand_meshes=[SimpleNamespace(),SimpleNamespace()];viewer.show_mesh=SimpleNamespace(value=True)
        viewer.episode['hand_vertices']=np.full((3,2,778,3),np.nan)
    for query in [.25,.75]:
        viewer.playhead=query;viewer.draw(0)
        actual=viewer.demo.set_object.call_args.args[0]
        np.testing.assert_allclose(actual[:3],[query,0,1])
        np.testing.assert_allclose(viewer.task_frame.position,[query,0,1])
        np.testing.assert_allclose(viewer.task_wrist_marker.position,[query if surface else query-.1,0,1])
        if surface:
            np.testing.assert_allclose(viewer.hand_meshes[1].vertices,np.tile([query,0,1],(778,1)))
            np.testing.assert_allclose(viewer.joints[1].batched_positions[0],[query,0,1])
    viewer.mode.value='原始视觉估计';viewer.draw(0)
    np.testing.assert_allclose(viewer.demo.set_object.call_args.args[0][:3],[-5,0,0])
    assert not viewer.task_frame.visible and not viewer.task_trail.visible
    assert not viewer.task_wrist_marker.visible and not viewer.task_wrist_trail.visible
    if surface:assert not viewer.hand_meshes[1].visible
    np.testing.assert_array_equal(viewer.episode['object'],raw)
