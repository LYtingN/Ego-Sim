"""Geometry tests without scene categories, pretrained weights or manual labels."""

import unittest

import numpy as np

from ego_sim.surface_completion import CompletionConfig, acceptable, complete_surface, depth_evidence
from ego_sim.surface_holes import boundary_loops, fill_local_holes, triangulate_polygon


def plane_prediction(h=48, w=64):
    K = np.array([[70., 0, w/2], [0, 70., h/2], [0, 0, 1.]])
    y, x = np.indices((h, w))
    points = np.stack([(x-w/2)/70, (y-h/2)/70, np.ones_like(x)], -1)
    return {'pts3d': np.stack([points]*2), 'depth_z': np.ones((2, h, w, 1)),
            'intrinsics': np.stack([K]*2), 'camera_poses': np.tile(np.eye(4), (2, 1, 1)),
            'mask': np.ones((2, h, w, 1), bool), 'img_no_norm': np.full((2, h, w, 3), .5)}


def ring_mesh():
    # Planar annulus, facing +z. The outside is deliberately small enough to
    # qualify by diameter alone: topology must keep it from being capped.
    vertices = np.array([[-.06,-.06,1], [.06,-.06,1], [.06,.06,1], [-.06,.06,1],
                         [-.02,-.02,1], [.02,-.02,1], [.02,.02,1], [-.02,.02,1]])
    faces = []
    for i in range(4):
        j=(i+1)%4
        faces.extend([[i,j,4+j], [i,4+j,4+i]])
    return vertices, np.asarray(faces)


class SurfaceCompletionTests(unittest.TestCase):
    def test_occlusion_is_distinguished_from_free_space(self):
        pred=plane_prediction()
        pred['depth_z'][1]=.5
        cfg=CompletionConfig()
        valid=pred['mask'][...,0]
        evidence=depth_evidence(np.array([[0.,0.,1.]]),pred,valid,cfg)
        self.assertEqual(evidence['support'][0],1)
        self.assertEqual(evidence['occluded'][0],1)
        self.assertEqual(evidence['conflict'][0],0)
        self.assertTrue(acceptable(evidence,cfg)[0])
        pred['depth_z'][1]=2.
        evidence=depth_evidence(np.array([[0.,0.,1.]]),pred,valid,cfg)
        self.assertEqual(evidence['conflict'][0],1)
        self.assertFalse(acceptable(evidence,cfg)[0])

    def test_depth_holes_do_not_vote_as_free_space(self):
        pred=plane_prediction()
        pred['mask'][1]=False
        pred['depth_z'][1]=0
        evidence=depth_evidence(np.array([[0.,0.,1.]]),pred,pred['mask'][...,0],CompletionConfig())
        self.assertEqual(evidence['support'][0],1)
        self.assertEqual(evidence['conflict'][0],0)

    def test_only_inner_boundary_is_filled(self):
        vertices,faces=ring_mesh()
        def inspect(points):
            return {'conflict':np.zeros(points.shape[:-1]),'in_image':np.ones(points.shape[:-1])}
        filled,report=fill_local_holes(vertices,faces,inspect,max_diameter=.2)
        self.assertEqual(len(filled),2)
        self.assertTrue((filled>=4).all())
        normal=np.cross(vertices[filled[:,1]]-vertices[filled[:,0]],vertices[filled[:,2]]-vertices[filled[:,0]])
        self.assertTrue((normal[:,2]>0).all())
        self.assertEqual(report['external_or_ambiguous_boundary'],1)

    def test_real_opening_is_not_capped(self):
        vertices,faces=ring_mesh()
        pred=plane_prediction()
        pred['depth_z'][:]=2.
        def inspect(points):
            return depth_evidence(points,pred,pred['mask'][...,0],CompletionConfig())
        filled,report=fill_local_holes(vertices,faces,inspect,max_diameter=.2)
        self.assertEqual(len(filled),0)
        self.assertEqual(report['depth_or_visibility_rejected'],1)

    def test_large_and_nonplanar_holes_remain_open(self):
        vertices,faces=ring_mesh()
        def inspect(points):
            return {'conflict':np.zeros(points.shape[:-1]),'in_image':np.ones(points.shape[:-1])}
        filled,_=fill_local_holes(vertices,faces,inspect,max_diameter=.01)
        self.assertEqual(len(filled),0)
        vertices[4,2]+=.04
        filled,report=fill_local_holes(vertices,faces,inspect,max_diameter=.2)
        self.assertEqual(len(filled),0)
        self.assertGreater(report.get('nonplanar',0),0)

    def test_concave_polygon_triangulation_keeps_notch(self):
        points=np.array([[0.,0.],[2.,0.],[2.,1.],[1.,1.],[1.,2.],[0.,2.]])
        faces=triangulate_polygon(points)
        triangles=points[faces]
        edge1,edge2=triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
        area=np.abs(edge1[:,0]*edge2[:,1]-edge1[:,1]*edge2[:,0]).sum()/2
        self.assertAlmostEqual(area,3.)
        centers=triangles.mean(1)
        self.assertFalse(((centers[:,0]>1)&(centers[:,1]>1)).any())

    def test_recovers_plane_and_exports_face_evidence(self):
        pred=plane_prediction()
        # Half the surface is only visible in one input view.
        pred['mask'][1,:,:32]=False
        arrays,report=complete_surface(pred,CompletionConfig(target_triangles=10000))
        self.assertGreater(len(arrays['bg_tri']),100)
        np.testing.assert_allclose(arrays['bg_xyz'][:,2],1.,atol=.008)
        self.assertIn(0,arrays['bg_face_kind'])
        self.assertIn(1,arrays['bg_face_kind'])
        self.assertEqual(len(arrays['bg_face_kind']),len(arrays['bg_tri']))
        self.assertFalse(report['training_ready'])
        self.assertTrue(((arrays['bg_uv']>=0)&(arrays['bg_uv']<=1)).all())

    def test_bad_configuration_fails_before_meshing(self):
        for config in [CompletionConfig(voxel_size=-1),CompletionConfig(maximum_conflict_fraction=.6),
                       CompletionConfig(hole_max_diameter=-1),CompletionConfig(target_triangles=100.5)]:
            with self.assertRaises(ValueError):
                config.validate()

    def test_inconsistent_winding_does_not_mutate_boundary_graph(self):
        # Same directed edge in neighboring faces: skip the ambiguous boundary.
        self.assertEqual(list(boundary_loops(np.array([[0,1,2],[1,2,3]]))), [])

    def test_visibility_votes_are_invariant_to_world_frame(self):
        pred=plane_prediction(h=40,w=80)
        points=np.array([[0.,0.,1.],[.1,.1,1.]])
        cfg=CompletionConfig()
        expected=depth_evidence(points,pred,pred['mask'][...,0],cfg)
        angle=.7
        rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        translation=np.array([1.,-.3,2.])
        pred['camera_poses'][:,:3,:3]=rotation
        pred['camera_poses'][:,:3,3]=translation
        actual=depth_evidence(points@rotation.T+translation,pred,pred['mask'][...,0],cfg)
        for key in expected:
            np.testing.assert_array_equal(actual[key],expected[key])

    def test_hole_filling_does_not_assume_horizontal_surfaces(self):
        vertices,faces=ring_mesh()
        rotation=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
        def inspect(points):
            return {'conflict':np.zeros(points.shape[:-1]),'in_image':np.ones(points.shape[:-1])}
        expected,_=fill_local_holes(vertices,faces,inspect,max_diameter=.2)
        transformed=vertices@rotation.T+[1.,2.,3.]
        actual,_=fill_local_holes(transformed,faces,inspect,max_diameter=.2)
        def area(f,v):
            t=v[f]
            return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()/2
        self.assertEqual(len(actual),2)
        self.assertAlmostEqual(area(actual,transformed),area(expected,vertices))


if __name__=='__main__':
    unittest.main()
