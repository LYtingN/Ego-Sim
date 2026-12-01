"""Shared-frame geometry, rejection gates, cross-capture refinement and provenance."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from ego_sim.photo_reconstruction import sha256
from ego_sim.photo_texture import resize_transform
from ego_sim.shared_world import add_episode, attach_observations, identifier, resolve_manifest, verify_world
from ego_sim.world_assets import associate, prediction_masks
from ego_sim.world_refinement import (RefinementConfig, acceptance, evaluate, fit, refine_world,
                                      render_silhouette)
from ego_sim.world_registration import RegistrationConfig, resize_camera, solve_camera


def cube():
    vertices = np.array([[-.4,-.3,-.2],[.4,-.3,-.2],[.4,.3,-.2],[-.4,.3,-.2],
                         [-.4,-.3,.2],[.4,-.3,.2],[.4,.3,.2],[-.4,.3,.2]])
    faces = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
                      [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])
    return vertices, faces


def observations():
    vertices, faces = cube()
    K = np.array([[120.,0,63.5],[0,120.,47.5],[0,0,1]])
    cameras = np.tile(np.eye(4), (3,1,1)); cameras[1,0,3] = .2; cameras[2,1,3] = -.1
    objects = np.tile(np.eye(4), (3,1,1)); objects[:,2,3] = 3.; objects[2,0,3] = .3
    target = vertices * [1.1,1.,1.]
    masks = np.array([render_silhouette(target, faces, K, c, o, (128,96)) for c,o in zip(cameras,objects)])
    return {'masks': masks, 'valid': np.ones_like(masks), 'intrinsics': np.tile(K,(3,1,1)),
            'camera_to_world': cameras, 'object_to_world': objects, 'view_ids': np.array([0,0,1]),
            'capture_ids': np.array(['photos','task_a','task_b'])}


class RegistrationTests(unittest.TestCase):
    def geometry(self):
        rng = np.random.default_rng(4)
        points = rng.uniform([-1,-.8,3], [1,.8,5], (150,3))
        K = np.array([[400.,0,320],[0,400.,240],[0,0,1]])
        rv, tv = np.array([.04,-.07,.03]), np.array([.2,-.1,.1])
        pixels = cv2.projectPoints(points,rv,tv,K,np.zeros(5))[0][:,0]
        return points,pixels,K,rv,tv

    def test_pose_recovers_common_world_with_outliers(self):
        points,pixels,K,rv,tv = self.geometry()
        pixels[1::11] += [120,-90]
        pose, report = solve_camera(points,pixels,K,np.arange(len(points))%3,(640,480))
        self.assertTrue(report['accepted'], report)
        R=cv2.Rodrigues(rv)[0]
        np.testing.assert_allclose(pose[:3,:3],R.T,atol=1e-5)
        np.testing.assert_allclose(pose[:3,3],-R.T@tv,atol=1e-5)

    def test_disjoint_verification_rejects_pose_fitting_only_training_points(self):
        points,pixels,K,_,_ = self.geometry()
        pixels[::5] += [100,0]
        pose, report = solve_camera(points,pixels,K,np.arange(len(points))%3,(640,480))
        self.assertIsNone(pose)
        self.assertIn('held_out_reprojection',report['reason'])

    def test_one_reference_and_concentrated_matches_do_not_pass(self):
        points,pixels,K,_,_ = self.geometry()
        self.assertIsNone(solve_camera(points,pixels,K,np.zeros(len(points)),(640,480))[0])
        config=replace(RegistrationConfig(),min_image_coverage=.95)
        self.assertIsNone(solve_camera(points,pixels,K,np.arange(len(points))%3,(640,480),config)[0])

    def test_resizing_preserves_projective_pixel_centers(self):
        K=np.array([[400.,0,319.5],[0,400.,239.5],[0,0,1]])
        rgb=np.zeros((480,640,3),np.uint8)
        image,new_K,A=resize_camera(rgb,K,320)
        self.assertEqual(image.shape,(240,320,3))
        np.testing.assert_allclose(new_K,A@K)
        np.testing.assert_allclose(A@[-.5,-.5,1],[-.5,-.5,1])


class AssetTests(unittest.TestCase):
    def test_original_masks_require_explicit_original_pixel_transform(self):
        pred={'depth_z':np.ones((1,10,20,1)), 'image_transforms':np.eye(3)[None]}
        masks=np.zeros((1,1,20,40),bool);masks[0,0,8:12,18:22]=True
        with self.assertRaisesRegex(ValueError,'pixel transforms'): prediction_masks(pred,masks)
        pred['source_to_prediction_pixels']=resize_transform((40,20),(20,10))[None]
        mapped=prediction_masks(pred,masks)
        self.assertTrue(mapped[0,0,5,10])
        self.assertFalse(mapped[0,0,8,18])

    def test_same_view_objects_stay_separate_and_cross_view_identity_uses_3d(self):
        y,x=np.indices((12,20));xyz=np.stack([x*.01,y*.01,np.ones_like(x)],-1)
        pred={'pts3d':np.stack([xyz,xyz]),'mask':np.ones((2,12,20,1),bool)}
        masks=np.zeros((2,2,12,20),bool);masks[:,0,:,:10]=True;masks[:,1,:,10:]=True
        prompts={'views':[{'instances':[{'id':'a','label':'thing'},{'id':'b','label':'thing'}]}]*2}
        groups=associate(pred,masks,['a','b'],prompts)
        self.assertEqual(len(groups),2)
        self.assertEqual([g['views'] for g in groups],[[0,1],[0,1]])

    def test_shared_shape_fit_checks_three_captures_without_mutating_evidence(self):
        v,f=cube();obs=observations();before=obs['masks'].copy()
        candidate,report=fit(v,f,obs,RefinementConfig(max_evaluations=80,max_dimension=128))
        self.assertTrue(report['accepted'],report['reason'])
        self.assertEqual(len(report['after_iou']),3)
        self.assertTrue(np.all(np.array(report['after_iou'])>=np.array(report['before_iou'])-.01))
        self.assertLessEqual(np.max(np.abs(np.array(report['parameters'])[:3])),.12)
        np.testing.assert_array_equal(before,obs['masks'])
        self.assertFalse(np.array_equal(v,candidate))

    def test_mean_improvement_cannot_hide_a_regressing_view(self):
        accepted,reason=acceptance([.3,.9],[.8,.8],RefinementConfig())
        self.assertFalse(accepted);self.assertEqual(reason,'view_regression')

    def test_perfect_asset_is_not_rewritten(self):
        v,f=cube();v=v*[1.1,1,1]
        candidate,report=fit(v,f,observations(),RefinementConfig(max_evaluations=12,max_dimension=128))
        self.assertFalse(report['accepted'])
        np.testing.assert_array_equal(candidate,v)

    def test_single_view_cannot_authorize_shared_shape_edit(self):
        v,f=cube();obs={k:value[:1] for k,value in observations().items()}
        candidate,report=fit(v,f,obs)
        self.assertEqual(report['reason'],'insufficient_multiview_evidence')
        np.testing.assert_array_equal(candidate,v)

    def test_refinement_versioning_invalidates_affected_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'assets/a';folder.mkdir(parents=True)
            (root/'map.npz').write_bytes(b'map')
            (root/'world.json').write_text(json.dumps({'source_sha256':{},'map_sha256':sha256(root/'map.npz')}))
            v,f=cube();np.savez(folder/'mesh-v000.npz',vertices=v,faces=f)
            np.savez(folder/'observations.npz',**observations())
            row={'id':'a','revision':0,'mesh':'assets/a/mesh-v000.npz','observations':'assets/a/observations.npz',
                 'mesh_sha256':sha256(folder/'mesh-v000.npz'),'observations_sha256':sha256(folder/'observations.npz')}
            (root/'assets/registry.json').write_text(json.dumps({'assets':[row]}))
            ep=root/'episodes/not_observed';ep.mkdir(parents=True)
            (ep/'episode.json').write_text(json.dumps({'id':'not_observed','objects':{'a':{'needs_revalidation':False}}}))
            result=refine_world(root,RefinementConfig(max_dimension=128))
            self.assertTrue(result[0]['accepted'])
            self.assertEqual(sha256(folder/'mesh-v000.npz'),row['mesh_sha256'])
            self.assertTrue((folder/'mesh-v001.npz').exists())
            self.assertTrue(json.loads((ep/'episode.json').read_text())['objects']['a']['needs_revalidation'])
            self.assertFalse((root/'.refinement.lock').exists())
            (folder/'observations.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'trusted observations'):refine_world(root)
            self.assertFalse((root/'.refinement.lock').exists())


class ContractTests(unittest.TestCase):
    def make_world(self,root):
        (root/'assets').mkdir();(root/'episodes').mkdir()
        np.savez(root/'map.npz',points=np.zeros((1,3)),pixels=np.zeros((1,2)),
                 descriptors=np.zeros((1,128),np.float32),view_ids=np.array([0]))
        (root/'world.json').write_text(json.dumps({'source_sha256':{},'map_sha256':sha256(root/'map.npz'),
            'scene_id':'room','registration':{},'episodes':[],'pending':[]}))
        (root/'assets/registry.json').write_text(json.dumps({'assets':[]}))

    def test_unregistered_video_retains_missing_poses_and_own_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_world(root)
            source=root/'blank.avi'
            writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for _ in range(10):writer.write(np.zeros((48,64,3),np.uint8))
            writer.release()
            result=add_episode(root,{'id':'blank','video':str(source),'task':'unknown target','max_frames':3})
            self.assertEqual(result['status'],'unregistered')
            with np.load(root/'episodes/blank/camera.npz') as data:
                self.assertTrue(np.isnan(data['camera_to_world']).all())
                self.assertFalse(data['valid'].any())
                self.assertGreater(data['t'][-1],data['t'][0])
            with self.assertRaisesRegex(ValueError,'already registered'):
                add_episode(root,{'id':'blank','video':str(source),'task':'again'})

    def test_two_episodes_share_asset_with_separate_poses_and_reverification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_world(root);folder=root/'assets/a';folder.mkdir()
            v,f=cube();np.savez(folder/'mesh-v000.npz',vertices=v,faces=f)
            obs=observations();photo={k:x[:1] for k,x in obs.items()}
            np.savez(folder/'observations.npz',**photo)
            row={'id':'a','revision':0,'mesh':'assets/a/mesh-v000.npz','observations':'assets/a/observations.npz',
                 'mesh_sha256':sha256(folder/'mesh-v000.npz'),'observations_sha256':sha256(folder/'observations.npz')}
            (root/'assets/registry.json').write_text(json.dumps({'assets':[row]}))
            for index,name in enumerate(('task_a','task_b'),start=1):
                ep=root/'episodes'/name;ep.mkdir();(ep/'frames').mkdir()
                cv2.imwrite(str(ep/'frames/000000.jpg'),np.zeros((96,128,3),np.uint8))
                np.savez(ep/'camera.npz',t=[0.],camera_to_world=obs['camera_to_world'][index:index+1],
                         intrinsics=obs['intrinsics'][index:index+1],valid=[True])
                np.savez(ep/'a.npz',t=[0.],object_to_world=obs['object_to_world'][index:index+1],valid=[True])
                np.savez(root/f'{name}-mask.npz',masks=obs['masks'][index:index+1])
                report={'id':name,'camera_sha256':sha256(ep/'camera.npz'),'objects':{'a':{
                    'asset_revision':0,'needs_revalidation':False,'trajectory':'a.npz',
                    'trajectory_sha256':sha256(ep/'a.npz'),'localized_frames':1}}}
                (ep/'episode.json').write_text(json.dumps(report))
                result=attach_observations(root,name,'a',root/f'{name}-mask.npz')
                self.assertEqual(result['attached_views'],1)
            registry=json.loads((root/'assets/registry.json').read_text())
            with np.load(root/registry['assets'][0]['observations']) as data:
                self.assertEqual(data['capture_ids'].tolist(),['photos','task_a','task_b'])
                self.assertFalse(np.array_equal(data['object_to_world'][1],data['object_to_world'][2]))
            refine_world(root,RefinementConfig(max_dimension=128))
            for name in ('task_a','task_b'):
                track=json.loads((root/'episodes'/name/'episode.json').read_text())['objects']['a']
                self.assertEqual(track['asset_revision'],1)
                self.assertEqual(track['status'],'rechecked_observed_views')
                self.assertFalse(track['needs_revalidation'])

    def test_scene_identity_paths_and_tasks_are_checked(self):
        for name in ('../outside','', '/tmp/a','a/b'):
            with self.assertRaises(ValueError):identifier(name)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'manifest.json'
            data={'schema':'ego_sim.shared_world.v1','scene_id':'room','photo_run':'photos',
                  'episodes':[{'id':'task','task':'pick up object','video':'a.mp4','scene_id':'another'}]}
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Different physical scenes'):resolve_manifest(p)
            data['episodes'][0]['scene_id']='room';data['episodes']*=2;p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Duplicate'):resolve_manifest(p)

    def test_source_mutation_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input';source.write_bytes(b'original')
            (root/'map.npz').write_bytes(b'map')
            (root/'world.json').write_text(json.dumps({'source_sha256':{str(source):sha256(source)},
                                                      'map_sha256':sha256(root/'map.npz')}))
            verify_world(root);source.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError,'source changed'):verify_world(root)


if __name__=='__main__':unittest.main()
