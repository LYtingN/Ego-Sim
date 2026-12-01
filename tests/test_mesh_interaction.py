"""Geometry, identity and time contracts for reusable mesh interaction builds."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from ego_sim.interaction_alignment import fit_similarity,rectangle_cover,support_at
from ego_sim.interaction_can import mesh,constrain_support,release_identity_gate
from ego_sim.interaction_hands import conjugate_left,MIRROR
from ego_sim.mesh_interaction import object_track


class MeshInteractionTests(unittest.TestCase):
    def test_similarity_recovers_scale_and_rotation(self):
        rng=np.random.default_rng(3);source=np.tile(np.eye(4),(12,1,1));source[:,:3,3]=rng.normal(size=(12,3))
        source[:,:3,:3]=Rotation.from_rotvec(rng.normal(size=(12,3))*.2).as_matrix()
        R=Rotation.from_rotvec([.3,-.2,.4]).as_matrix();s=1.7;t=np.array([.1,-.8,1.])
        reference=source.copy();reference[:,:3,:3]=R@source[:,:3,:3];reference[:,:3,3]=s*source[:,:3,3]@R.T+t
        scale,rot,tr,errors=fit_similarity(source,reference)
        self.assertAlmostEqual(scale,s,places=7);np.testing.assert_allclose(rot,R,atol=1e-7);np.testing.assert_allclose(tr,t,atol=1e-7)
        self.assertLess(errors.max(),1e-7)

    def test_stationary_cameras_cannot_determine_scale(self):
        poses=np.tile(np.eye(4),(5,1,1))
        with self.assertRaisesRegex(ValueError,'scale'):fit_similarity(poses,poses)

    def test_collision_cover_preserves_l_shaped_opening(self):
        grid=np.ones((12,12),bool);grid[:7,:7]=False;covered=np.zeros_like(grid)
        for x0,y0,x1,y1 in rectangle_cover(grid,min_cells=1):
            self.assertFalse(covered[y0:y1,x0:x1].any());covered[y0:y1,x0:x1]=True
        np.testing.assert_array_equal(covered,grid)
        support={'grid':grid,'origin':np.array([0.,0.]),'step':.1}
        self.assertFalse(support_at(support,[-.01,.8]));self.assertFalse(support_at(support,[.2,.2]))
        self.assertTrue(support_at(support,[.8,.2]))

    def test_cylinder_is_closed_outward_and_dimensions_match(self):
        import trimesh
        v,f=mesh(.033,.103);m=trimesh.Trimesh(v,f,process=False)
        self.assertTrue(m.is_watertight);self.assertTrue(m.is_winding_consistent);self.assertGreater(m.volume,0)
        np.testing.assert_allclose(np.ptp(v,axis=0),[.066,.066,.103],atol=1e-7)
        self.assertAlmostEqual(m.volume,np.pi*.033**2*.103,delta=1e-6)

    def test_left_rotation_conjugation_preserves_mirrored_fk(self):
        R=Rotation.from_rotvec([.5,.1,-.3]).as_matrix();p=np.array([.03,.02,.01])
        Q=conjugate_left(R)
        np.testing.assert_allclose(MIRROR@Q@p,R@MIRROR@p,atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(Q),1.)

    def row(self,t,x,rest=False):
        p=np.eye(4);p[:3,3]=[x,0,.05]
        return {'time':t,'pose':p,'accepted':True,'resting':rest}

    def test_long_unobserved_moving_gap_remains_missing(self):
        rows=[self.row(0,0),self.row(3,.3)]
        poses,state,_=object_track(rows,np.arange(4.),.03,.1,1.5)
        self.assertTrue(np.isnan(poses[1:3]).all());self.assertEqual(state[3],'silhouette_fit')

    def test_stationary_tail_is_distinguished_from_observation(self):
        rows=[self.row(0,0,True),self.row(1,0,True)]
        poses,state,_=object_track(rows,np.array([0.,.5,1.,2.]),.03,.1,1.5)
        self.assertEqual(state[-1],'inferred_stationary_tail');np.testing.assert_allclose(poses[-1],rows[-1]['pose'])
        self.assertEqual(state[1],'interpolated')

    def test_post_release_mask_jump_does_not_reassign_identity(self):
        rows=[self.row(0,0,False),*[self.row(i,.01,True) for i in range(1,4)],self.row(4,.2,False),self.row(5,.21,False)]
        for row in rows:row['gap']=1. if row['resting'] else .05
        rows[4]['gap']=2.
        result=release_identity_gate(rows,.03)
        self.assertFalse(result[4]['accepted']);self.assertFalse(result[5]['accepted'])
        self.assertTrue(result[3]['accepted'])

    def test_contact_correction_preserves_camera_relative_object_pose(self):
        support={'grid':np.ones((20,20),np.uint8),'origin':np.array([0.,0.]),'step':.02}
        rows=[self.row(0,-.02,True),self.row(1,-.03,True)]
        for row in rows:row['camera']=np.eye(4);row['camera'][2,3]=.8
        camera=np.stack([r['camera'].copy() for r in rows]);before=[np.linalg.inv(r['camera'])@r['pose'] for r in rows]
        ep={'camera':camera,'t':np.array([0.,1.])}
        report=constrain_support(ep,rows,support,.03,.1,static_validator=lambda *args: {'accepted':True,'uses_static_scene_evidence':True})
        self.assertTrue(report['applied'])
        for row,b in zip(rows,before):
            np.testing.assert_allclose(np.linalg.inv(row['camera'])@row['pose'],b,atol=1e-8)
            self.assertTrue(support_at(support,row['pose'][:2,3]))

    def test_support_projection_cannot_validate_its_own_world_placement(self):
        support={'grid':np.ones((20,20),np.uint8),'origin':np.array([0.,0.]),'step':.02}
        rows=[self.row(0,-.02,True),self.row(1,-.03,True)]
        for row in rows:row['camera']=np.eye(4)
        ep={'camera':np.tile(np.eye(4),(2,1,1)),'t':np.array([0.,1.])}
        before=ep['camera'].copy();poses=[r['pose'].copy() for r in rows]
        report=constrain_support(ep,rows,support,.03,.1)
        self.assertFalse(report['applied']);self.assertFalse(report['placement_validated'])
        np.testing.assert_array_equal(before,ep['camera'])
        for pose,row in zip(poses,rows):np.testing.assert_array_equal(pose,row['pose'])

    def test_fingertips_interpolate_without_bridging_missing_hands(self):
        from ego_sim.interaction_rollout import fingertip_targets
        hand=np.zeros((3,2,21,3));hand[1]=1;hand[2]=2;hand[2,0]=np.nan
        target=fingertip_targets(np.array([0.,1.,2.]),hand,np.array([.5,1.5]),[0,0,10])
        np.testing.assert_allclose(target[0],.5)
        np.testing.assert_allclose(target[1,5:],1.5)
        np.testing.assert_allclose(target[1,:5],np.tile([0,0,10],(5,1)))

    def test_contact_correction_refuses_large_relocation(self):
        support={'grid':np.ones((20,20),np.uint8),'origin':np.array([0.,0.]),'step':.02}
        rows=[self.row(0,-2,True),self.row(1,-2,True)];ep={'camera':np.tile(np.eye(4),(2,1,1)),'t':np.array([0.,1.])}
        report=constrain_support(ep,rows,support,.03,.1,max_shift=.3)
        self.assertFalse(report['applied']);self.assertFalse(report['groups'][0]['accepted'])


if __name__=='__main__':unittest.main()
