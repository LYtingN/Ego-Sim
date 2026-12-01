import copy
import json
import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull
from ego_sim.parametric_assets import parts_for, part_mesh, pack_asset
from ego_sim.parametric_fit import refine_rectangle, rectangle_corners, project
from ego_sim.parametric_scene import build


def table():
    return dict(id='test', kind='training_table', parameters=dict(length=1.4, depth=.6, height=.75,
        top_thickness=.025, leg_inset=.4, leg_radius=.027, panel_offset=.3))


def test_compound_collisions_preserve_space_below_table():
    parts = parts_for(table()); meshes = [part_mesh(p) for p in parts]; packed = pack_asset(parts, meshes)
    assert sum(k.startswith('collision_vertices') for k in packed) == len(parts)
    probe = np.array([0, 0, -.40])
    for m in meshes:
        mesh = trimesh.Trimesh(m['vertices'], m['faces'], process=True)
        assert mesh.is_watertight and mesh.volume > 0
        hull = ConvexHull(mesh.vertices)
        assert np.isclose(mesh.volume, hull.volume, rtol=1e-5)
        assert not np.all(hull.equations[:, :3]@probe+hull.equations[:, 3] < 0)


def test_parameters_change_geometry_and_support_height():
    a = table(); a['parameters'].update(length=2., height=.9)
    parts = parts_for(a); meshes = [part_mesh(p) for p in parts]
    assert np.allclose(np.ptp(meshes[0]['vertices'], axis=0), [2., .6, .025])
    allv = np.concatenate([m['vertices'] for m in meshes])
    assert np.isclose(allv[:, 2].min(), -.9)
    assert np.isclose(allv[:, 2].max(), 0.)


def test_can_visual_rings_do_not_fill_concavities_in_collision():
    a = dict(kind='food_can', parameters=dict(radius=.035, height=.1, rim_radius=.001, pull_tab=True))
    parts = parts_for(a); packed = pack_asset(parts, [part_mesh(p) for p in parts])
    assert sum(p['collision'] for p in parts) == 1
    collider = trimesh.Trimesh(packed['collision_vertices_0'], packed['collision_faces_0'], process=True)
    assert collider.is_watertight
    assert np.allclose(np.ptp(collider.vertices, axis=0), [.07, .07, .1])
    assert np.isfinite(packed['uv']).all() and packed['uv'].min() >= 0 and packed['uv'].max() <= 1


def test_fixed_camera_fit_improves_synthetic_rectangle():
    import cv2
    C = np.diag([1., -1., -1., 1.]); C[2, 3] = 2.
    K = np.array([[200., 0, 128], [0, 200, 128], [0, 0, 1]])
    truth = np.array([.04, -.03, 1.4, .6, .15]); initial = truth+[.04, -.03, -.08, .05, .03]
    target = np.zeros((256, 256), np.uint8)
    cv2.fillConvexPoly(target, np.rint(project(np.c_[rectangle_corners(truth), np.zeros(4)], C, K)).astype(int), 1)
    original = C.copy()
    fitted, report = refine_rectangle(initial, [dict(view=0, target=target.astype(bool), camera=C, K=K)])
    assert report['accepted'] and report['after'][0]['iou'] > report['before'][0]['iou']+.05
    assert np.linalg.norm(fitted[:2]-truth[:2]) < .02
    assert np.array_equal(C, original)


def test_no_silent_fallback_when_blender_missing(tmp_path, monkeypatch):
    monkeypatch.setattr('ego_sim.parametric_scene.shutil.which', lambda name: None)
    with pytest.raises(FileNotFoundError):
        build(dict(assets=[]), tmp_path/'out', 'blender')
    report = json.loads((tmp_path/'out/build.json').read_text())
    assert report['status'] == 'failed' and not report['blender_executed']
    assert not (tmp_path/'out/assets').exists()
