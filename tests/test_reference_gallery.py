import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ego_sim.reference_gallery import prepare,verify,ReferenceState,add_navigation,status


def test_preview_does_not_link_mutable_viewer_files_into_frozen_sources(tmp_path):
    src=tmp_path/'source';folder=src/'sample/mjlab';folder.mkdir(parents=True)
    (src/'parameters.json').write_text(json.dumps(dict(episodes=[dict(id='sample')])))
    (folder/'scene.json').write_text(json.dumps(dict(object=dict(shape='none'))))
    np.savez(folder/'episode.npz',t=[0,1]);(folder/'replay-server.json').write_text('original')
    req=tmp_path/'request.json';req.write_text(json.dumps(dict(schema='ego_sim.reference_gallery.v1',scene='source')))
    out=tmp_path/'preview';prepare(req,out)
    row=json.loads((out/'gallery.json').read_text())['episodes'][0];dst=Path(row['scene'])
    assert not (dst/'replay-server.json').exists()
    (dst/'replay-server.json').write_text('new session')
    assert (folder/'replay-server.json').read_text()=='original'
    assert json.loads((dst/'scene.json').read_text())['replay']['trajectory_only']
    verify(row)
    assert not status(out)['complete']


def test_preview_rejects_metrics_from_another_trajectory(tmp_path):
    src=tmp_path/'source';folder=src/'sample/mjlab';folder.mkdir(parents=True)
    (src/'parameters.json').write_text(json.dumps(dict(episodes=[dict(id='sample')])))
    (folder/'scene.json').write_text(json.dumps(dict(object=dict(shape='none'),surface_contact=dict(accepted=False))))
    np.savez(folder/'episode.npz',t=[0,1]);np.savez(folder/'hand-object-trajectory.npz',t=[0,1])
    proof=tmp_path/'review.json';proof.write_text(json.dumps(dict(episodes=[dict(id='sample',trajectory_sha256='wrong')])) )
    req=tmp_path/'request.json';req.write_text(json.dumps(dict(schema='ego_sim.reference_gallery.v1',scene='source',review='review.json')))
    with pytest.raises(ValueError,match='different trajectory'):prepare(req,tmp_path/'preview')


def test_workflow_preview_rejects_interrupted_review_before_using_old_evidence(tmp_path,monkeypatch):
    from ego_sim import scene_workflow
    run=tmp_path/'run';run.mkdir();(run/'workflow.json').write_text('{}')
    monkeypatch.setattr(scene_workflow,'inspect',lambda _:dict(steps=[
        dict(operation='surface_contact.prepare',status='complete'),dict(operation='surface_contact.fit',status='complete'),
        dict(operation='surface_contact.review',status='interrupted')]))
    req=tmp_path/'request.json';req.write_text(json.dumps(dict(schema='ego_sim.reference_gallery.v1',workflow_run='run')))
    with pytest.raises(ValueError,match='complete, hash-verified'):prepare(req,tmp_path/'preview')


def test_native_reference_uses_synchronized_surface_sidecar(tmp_path):
    t=np.array([0.,1.]);original=dict(t=t,object=np.full((2,4,4),np.nan),
        hands=np.zeros((2,2,21,3)),hand_vertices=np.zeros((2,2,778,3)))
    surface=dict(t=t,side=1,contact=np.ones(2,bool),object_rotation=np.tile(np.eye(3),(2,1,1)))
    for name,shape in [('vertices',(778,3)),('joints',(21,3)),('wrist',(3,)),('object_position',(3,))]:
        surface[name]=np.stack([np.zeros(shape),np.ones(shape)])
    np.savez(tmp_path/'hand-object-trajectory.npz',**surface)
    _,pose,visual=ReferenceState(tmp_path,original).sample(.25)
    np.testing.assert_allclose(pose[:3,3],.25)
    assert np.isfinite(pose).all()  # New reference may cover a missing raw object.
    np.testing.assert_allclose(visual['hand_vertices'][0,1],.25)
    np.testing.assert_array_equal(original['hand_vertices'],0)
    np.testing.assert_array_equal(visual['hand_vertices'][0,0],0)


class Control:
    def __init__(self,value=None):self.value=value
    def on_update(self,callback):self.changed=callback
    def on_click(self,callback):self.clicked=callback


def test_navigation_switches_only_after_explicit_selection():
    class Gui:
        def add_dropdown(self,*args,**kw):self.select=Control(kw['initial_value']);return self.select
        def add_button_group(self,*args,**kw):self.buttons=Control();return self.buttons
    gui=Gui();viewer=SimpleNamespace(server=SimpleNamespace(gui=gui),lock=threading.RLock(),stopped=False)
    add_navigation(viewer,[dict(id='a',label='raw'),dict(id='b',label='candidate')],0)
    gui.buttons.clicked(SimpleNamespace(target=SimpleNamespace(value='上一段')))
    assert not viewer.stopped and viewer.next_episode is None
    gui.buttons.clicked(SimpleNamespace(target=SimpleNamespace(value='下一段')))
    assert viewer.stopped and viewer.next_episode==1
