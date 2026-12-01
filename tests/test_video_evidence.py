"""Pixel conventions, temporal evidence, scale, provenance and asset boundaries."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_sim.auto_prompts import grounded_category
from ego_sim.video_depth import camera_points, pixel_intrinsics
from ego_sim.video_observations import sample_video
from ego_sim.video_registration import anchor_similarity, depth_scale, track_interval, transform_poses
from ego_sim.video_scene_assets import candidate_views, observed_surface
from ego_sim.world_registration import RegistrationConfig, build_map


class VideoEvidenceTests(unittest.TestCase):
    def test_moge_normalized_intrinsics_preserve_pixel_centers(self):
        K=pixel_intrinsics(np.array([[.8,0,.5],[0,1.2,.5],[0,0,1.]]),(80,60))
        np.testing.assert_allclose(K,[[64,0,39.5],[0,72,29.5],[0,0,1]])
        xyz=camera_points(np.full((60,80),2.),K)
        projected=xyz@K.T
        y,x=np.indices((60,80));np.testing.assert_allclose(projected[...,:2]/projected[...,2:],np.stack([x,y],-1),atol=1e-12)

    def test_original_rgb_features_use_explicit_crop_and_scale(self):
        y,x=np.indices((40,50));points=np.stack([x*.01,y*.01,np.full_like(x,2)],-1)
        pred={'img_no_norm':np.zeros((1,40,50,3)),'depth_z':np.ones((1,40,50,1))*2,
              'pts3d':points[None],'mask':np.ones((1,40,50,1),bool),
              'source_to_prediction_pixels':np.array([[[.5,0,-2],[0,.5,-3],[0,0,1.]]])}
        coords=[(float(16+4*(i%8)),float(18+6*(i//8))) for i in range(32)]
        class Detector:
            def detectAndCompute(self,image,mask):
                return [cv2.KeyPoint(a,b,3) for a,b in coords],np.ones((32,128),np.float32)
        with patch('cv2.SIFT_create',return_value=Detector()):
            result=build_map(pred,config=RegistrationConfig(),source_images=[np.zeros((90,110,3),np.uint8)])
        expected=np.column_stack([np.asarray(coords)*.5- [2,3],np.full(32,2.)]);expected[:,:2]*=.01
        np.testing.assert_allclose(result['points'],expected,atol=1e-7)
        pred.pop('source_to_prediction_pixels')
        with self.assertRaises(ValueError):build_map(pred,source_images=[np.zeros((90,110,3),np.uint8)])

    def test_depth_scale_robustness_and_rejection(self):
        K=np.array([[80.,0,39.5],[0,80.,29.5],[0,0,1.]])
        depth=np.ones((60,80));xy=np.array([(x,y) for y in range(10,50,5) for x in range(10,70,5)],float)
        points=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T*2
        scale,quality=depth_scale(points,xy,np.eye(4),K,depth,np.ones_like(depth,bool))
        self.assertTrue(quality['accepted']);self.assertAlmostEqual(scale,2.)
        depth[xy[:,1].astype(int),xy[:,0].astype(int)]=np.tile([.4,1.,2.5],len(xy)//3)
        self.assertIsNone(depth_scale(points,xy,np.eye(4),K,depth,np.ones_like(depth,bool))[0])

    def test_anchor_similarity_scales_translation_without_scaling_rotation(self):
        local=np.tile(np.eye(4),(2,1,1));local[0,:3,3]=[1,2,3];local[1,:3,3]=[2,2,3]
        target=np.eye(4);target[:3,:3]=cv2.Rodrigues(np.array([0.,0.,.4]))[0];target[:3,3]=[4,1,2]
        R,t=anchor_similarity(local[0],target,1.7);mapped=transform_poses(local,R,t,1.7)
        np.testing.assert_allclose(mapped[0],target,atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(mapped[1,:3,3]-mapped[0,:3,3]),1.7)
        self.assertAlmostEqual(np.linalg.det(mapped[1,:3,:3]),1.)

    def test_candidate_label_does_not_merge_distant_same_class_object(self):
        masks=np.zeros((1,3,100,120),bool)
        masks[0,0,10:40,10:40]=True   # same-label object far from hands
        masks[0,1,60:80,70:90]=True
        masks[0,2,60:90,85:115]=True
        ids=['bin','held','hand'];prompts={'views':[{'instances':[{'id':i,'label':l} for i,l in zip(ids,['can','can','hand'])]}]}
        rows,_=candidate_views(masks,ids,prompts,'can')
        self.assertFalse(rows[0]['interaction_candidate']);self.assertTrue(rows[1]['interaction_candidate'])
        self.assertFalse(rows[1]['identity_verified']);self.assertFalse(rows[1]['contact_confirmed'])

    def test_surface_preserves_occlusion_hole(self):
        rgb=np.full((40,60,3),120,np.uint8);depth=np.ones((40,60))
        valid=np.ones((40,60),bool);valid[12:28,20:40]=False
        K=np.array([[100.,0,29.5],[0,100.,19.5],[0,0,1.]])
        mesh=observed_surface(rgb,depth,valid,K,stride=1)
        vertices=mesh['vertices']+mesh['camera_center_of_surface'];projected=vertices@K.T
        uv=projected[:,:2]/projected[:,2:]
        self.assertFalse(((uv[:,0]>20)&(uv[:,0]<39)&(uv[:,1]>12)&(uv[:,1]<27)).any())
        self.assertLess(len(mesh['faces']),2*39*59)

    def test_shortened_phrase_requires_unambiguous_noun(self):
        self.assertEqual(grounded_category('can',['beverage can','hand']),'beverage can')
        self.assertIsNone(grounded_category('can',['beverage can','trash can']))
        self.assertIsNone(grounded_category('handbag',['hand']))

    def test_sampling_and_dense_flow_keep_original_frame_correspondence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'pan.avi'
            rng=np.random.default_rng(8);base=rng.integers(0,255,(120,160,3),dtype=np.uint8)
            base=cv2.GaussianBlur(base,(3,3),0)
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(160,120))
            self.assertTrue(writer.isOpened())
            for i in range(6):writer.write(cv2.warpAffine(base,np.float32([[1,0,i],[0,1,0]]),(160,120)))
            writer.release();sampled=sample_video(video,root/'samples',max_frames=2,max_size=160)
            self.assertEqual([r['source_frame'] for r in sampled['rows']],[0,5])
            rgb=cv2.cvtColor(cv2.imread(str(root/'samples/images/000000.png')),cv2.COLOR_BGR2RGB)
            K=np.array([[120.,0,79.5],[0,120.,59.5],[0,0,1.]])
            valid=np.ones((120,160),bool);valid[:10]=False;valid[-10:]=False;valid[:,:10]=False;valid[:,-10:]=False
            points,uv,quality=track_interval(video,0,5,rgb,valid,np.ones((120,160))*2,K,np.eye(4),1.)
            self.assertGreater(quality['survived'],30)
            initial=points@K.T;initial=initial[:,:2]/initial[:,2:]
            np.testing.assert_allclose(np.median(uv-initial,axis=0),[5,0],atol=.15)
            with self.assertRaises(FileExistsError):sample_video(video,root/'samples')


if __name__=='__main__':unittest.main()
