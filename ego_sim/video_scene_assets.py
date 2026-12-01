"""Export observed video surfaces and contact-proximate object candidates.

Class labels and detector IDs do not establish physical identity. Candidate
selection uses proximity to human masks; it is not a contact-state estimator.
Unobserved backs and collision geometry are deliberately absent.
"""

import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .dense_mesh import grid_triangles, make_dense_mesh
from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .photo_texture import resize_transform
from .scene_diagnostics import read_npz
from .shared_world import snapshot
from .video_depth import camera_points


HUMAN = {'hand', 'arm', 'person', 'wearer', 'bystander'}


def candidate_views(masks, ids, prompts, target_label, proximity_fraction=.03):
    labels = {item['id']: item['label'] for view in prompts['views'] for item in view['instances']}
    humans = [j for j, name in enumerate(ids) if labels[name] in HUMAN]
    targets = [j for j, name in enumerate(ids) if labels[name] == target_label]
    candidates = []
    for i, per_instance in enumerate(masks):
        human = per_instance[humans].any(0) if humans else np.zeros(per_instance.shape[1:], bool)
        distance = cv2.distanceTransform((~human).astype(np.uint8), cv2.DIST_L2, 3) if human.any() else None
        for j in targets:
            target = per_instance[j]; visible = target & ~human
            if not target.any(): continue
            proximity = float(np.percentile(distance[target],25)) if distance is not None else None
            supported = proximity is not None and proximity <= proximity_fraction*min(target.shape)
            candidates.append({'sample_index': i, 'mask_index': j, 'detector_id': ids[j],
                               'mask_pixels': int(target.sum()), 'visible_pixels': int(visible.sum()),
                               'hand_proximity_px': proximity, 'interaction_candidate': supported,
                               'contact_confirmed': False, 'identity_verified': False})
    return candidates, humans


def observed_surface(rgb, depth, valid, K, stride=2):
    """Texture an image-grid surface without closing silhouettes or depth gaps."""
    full_h, full_w = depth.shape
    yy, xx = np.indices(depth.shape)
    points = camera_points(depth, K)[::stride, ::stride]
    mask = valid[::stride, ::stride] & np.isfinite(points).all(-1)
    differences = []
    for axis in (0,1):
        length = np.linalg.norm(np.diff(points,axis=axis),axis=-1)
        adjacent = (mask[1:]&mask[:-1]) if axis==0 else (mask[:,1:]&mask[:,:-1])
        differences.extend(length[adjacent].tolist())
    if len(differences)<30: raise ValueError('Too little visible depth for an object surface')
    faces = grid_triangles(points, mask, max_edge=max(1e-5,5*float(np.median(differences))))
    if len(faces)<30: raise ValueError('Object surface lacks consistent local depth')
    selected, inverse = np.unique(faces, return_inverse=True)
    vertices = points.reshape(-1,3)[selected]
    center = np.median(vertices,axis=0)
    uv = np.stack([(xx+.5)/full_w,1-(yy+.5)/full_h],-1)[::stride,::stride].reshape(-1,2)[selected]
    return {'vertices': vertices-center, 'faces': inverse.reshape(-1,3), 'uv': uv, 'texture': rgb,
            'camera_center_of_surface': center}


def export_glb(mesh, path):
    import trimesh
    visual = trimesh.visual.texture.TextureVisuals(uv=mesh['uv'], image=Image.fromarray(mesh['texture']))
    trimesh.Trimesh(mesh['vertices'],mesh['faces'],visual=visual,process=False).export(path)


def preview_object(rgb, mask, mesh, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    y,x = np.where(mask); x0,x1=max(0,x.min()-20),min(rgb.shape[1],x.max()+21)
    y0,y1=max(0,y.min()-20),min(rgb.shape[0],y.max()+21)
    fig = plt.figure(figsize=(10,3.4),dpi=140)
    a=fig.add_subplot(131);a.imshow(rgb[y0:y1,x0:x1]);a.set_title('Source crop');a.axis('off')
    overlay=rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([40,230,100])*.5).astype(np.uint8)
    a=fig.add_subplot(132);a.imshow(overlay[y0:y1,x0:x1]);a.set_title('Visible mask, hands removed');a.axis('off')
    a=fig.add_subplot(133,projection='3d');v=mesh['vertices'];f=mesh['faces'];uv=mesh['uv'][f].mean(1)
    tx=np.clip((uv[:,0]*rgb.shape[1]).astype(int),0,rgb.shape[1]-1)
    ty=np.clip(((1-uv[:,1])*rgb.shape[0]).astype(int),0,rgb.shape[0]-1)
    colors=rgb[ty,tx]/255.
    # Display camera x right, camera z away, camera y down.
    shown=v[:,[0,2,1]]*[1,1,-1]
    a.add_collection3d(Poly3DCollection(shown[f],facecolors=colors,edgecolors='none'))
    center=(shown.max(0)+shown.min(0))/2;radius=max(np.ptp(shown,axis=0))*.6
    a.set_xlim(center[0]-radius,center[0]+radius);a.set_ylim(center[1]-radius,center[1]+radius)
    a.set_zlim(center[2]-radius,center[2]+radius);a.set_box_aspect((1,1,1));a.view_init(25,-75)
    a.set_title('Observed surface (open back)');a.set_axis_off()
    fig.tight_layout();fig.savefig(dest);plt.close(fig)


def export(registration, output, target_label):
    registration, output = Path(registration).resolve(), Path(output).resolve()
    summary = json.loads((registration/'registration.json').read_text())
    if summary['status'] != 'complete_with_quality_reports': raise ValueError('Registration is incomplete')
    for name,digest in summary['source_sha256'].items():
        if sha256(name)!=digest: raise ValueError('Registration source manifest changed')
    observations=json.loads((Path(summary['observations'])/'observations.json').read_text())
    output.mkdir(parents=True,exist_ok=False)
    report = {'scene_id': summary['scene_id'], 'registration': str(registration),
              'registration_sha256': sha256(registration/'registration.json'), 'target_label': target_label,
              'status': 'processing', 'episodes': [], 'source_sha256': sha256(__file__),
              'training_ready': False, 'collision_ready': False, 'scale_measured': False}
    report['code_sha256']=snapshot(output)
    write_json(output/'reconstruction.json',report)
    scene_frames=[]; parts=[]
    try:
        for episode in summary['episodes']:
            folder=Path(episode['folder']);dest=output/episode['id'];dest.mkdir()
            source=next(e for e in observations['episodes'] if e['id']==episode['id'])
            for name,digest in source['files_sha256'].items():
                if sha256(folder/name)!=digest: raise ValueError('Observation evidence changed')
            if sha256(folder/'depth/depth.json')!=episode['depth_sha256']: raise ValueError('Depth manifest changed')
            depth_report=json.loads((folder/'depth/depth.json').read_text())
            for d in depth_report['rows']:
                if sha256(folder/'depth'/d['file'])!=d['sha256']: raise ValueError('Depth evidence changed')
            track=read_npz(registration/episode['id']/'camera.npz')
            if sha256(registration/episode['id']/'camera.npz') != episode['camera_sha256']:
                raise ValueError('Camera estimate changed')
            prompts=json.loads((folder/'detections.json').read_text());instances=read_npz(folder/'instance_masks.npz')
            masks=instances['masks'].astype(bool);ids=instances['ids'].tolist()
            samples=json.loads((folder/'sampling.json').read_text())['rows']
            for sample in samples:
                if sha256(folder/sample['image'])!=sample['sha256']: raise ValueError('RGB evidence changed')
            candidates,humans=candidate_views(masks,ids,prompts,target_label)
            write_json(dest/'object-candidates.json',candidates)
            eligible=[r for r in candidates if r['interaction_candidate'] and r['visible_pixels']>=100]
            row={'id':episode['id'],'sampled_frames':len(samples),'photo_anchored_frames':episode['photo_anchored_frames'],
                 'temporal_components':episode['temporal_components'],'interaction_candidate_views':len(eligible),
                 'candidate_identity': 'unverified; one selected observation per episode, no class-based merging'}
            if eligible:
                chosen=max(eligible,key=lambda r:r['visible_pixels']);i=chosen['sample_index'];j=chosen['mask_index']
                rgb=cv2.cvtColor(cv2.imread(str(folder/samples[i]['image'])),cv2.COLOR_BGR2RGB)
                d=read_npz(folder/'depth'/f'{i:06d}.npz')
                human=masks[i,humans].any(0) if humans else np.zeros_like(masks[i,j])
                visible=masks[i,j]&~human&d['valid']
                mesh=observed_surface(rgb,d['depth'],visible,d['intrinsics'])
                export_glb(mesh,dest/'observed-object.glb');np.savez_compressed(dest/'observed-object.npz',**mesh)
                preview_object(rgb,visible,mesh,dest/'object-review.jpg')
                row['object']={'chosen_observation':chosen,'source_frame':samples[i]['source_frame'],'time_s':samples[i]['time_s'],
                               'representation':'single-view learned-depth surface; hidden geometry absent',
                               'vertices':len(mesh['vertices']),'faces':len(mesh['faces']),
                               'extent_model_units':np.ptp(mesh['vertices'],axis=0).tolist(),
                               'coordinate_frame':'selected camera orientation, centered at visible surface median',
                               'mesh':f"{episode['id']}/observed-object.glb",'mesh_sha256':sha256(dest/'observed-object.glb')}
            # Select a bounded number of geometrically anchored views per clip.
            good=np.flatnonzero(track['photo_anchored'])
            for i in good[np.unique(np.linspace(0,len(good)-1,min(6,len(good))).round().astype(int))] if len(good) else []:
                rgb=cv2.cvtColor(cv2.imread(str(folder/samples[i]['image'])),cv2.COLOR_BGR2RGB)
                d=read_npz(folder/'depth'/f'{i:06d}.npz');h,w=d['depth'].shape
                size=(320,round(h*320/w));A=resize_transform((w,h),size);K=A@track['intrinsics'][i]
                depth=cv2.resize(d['depth'],size,interpolation=cv2.INTER_NEAREST)*track['depth_scale'][i]
                valid=cv2.resize((d['valid']&~masks[i].any(0)).astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)
                cam=track['camera_to_world'][i]
                scene_frames.append({'rgb':cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)/255.,'depth':depth,'valid':valid,
                                     'K':K,'camera':cam,'points':camera_points(depth,K)@cam[:3,:3].T+cam[:3,3]})
            report['episodes'].append(row)
            parts.append(f"<h2>{html.escape(episode['id'])}</h2><p>Photo-anchored estimates: {row['photo_anchored_frames']}/{row['sampled_frames']}. "
                         f"Temporal components: {row['temporal_components']}. Contact-proximate candidate views: {len(eligible)}.</p>"+
                         (f"<img src='{episode['id']}/object-review.jpg'><p><a href='{episode['id']}/observed-object.glb'>Observed object GLB</a></p>" if eligible else ''))
        if len(scene_frames)>=2:
            pred={'pts3d':np.array([s['points'] for s in scene_frames]),'depth_z':np.array([s['depth'] for s in scene_frames])[...,None],
                  'mask':np.array([s['valid'] for s in scene_frames])[...,None],'intrinsics':np.array([s['K'] for s in scene_frames]),
                  'camera_poses':np.array([s['camera'] for s in scene_frames]),'img_no_norm':np.array([s['rgb'] for s in scene_frames]),
                  'image_transforms':np.tile(np.eye(3),(len(scene_frames),1,1)),'source_intrinsics':scene_frames[0]['K']}
            try:
                surface,quality=make_dense_mesh(pred,np.zeros(pred['mask'].shape[:3],bool),min_views=2)
                export_glb({'vertices':surface['bg_xyz'],'faces':surface['bg_tri'],'uv':surface['bg_uv'],'texture':surface['bg_rgb']},output/'observed-scene.glb')
                np.savez_compressed(output/'observed-scene.npz',**surface)
                preview=output/'native-preview';(preview/'mesh').mkdir(parents=True)
                (preview/'mesh/surface.npz').symlink_to(output/'observed-scene.npz')
                selected=np.unique(np.linspace(0,len(scene_frames)-1,min(4,len(scene_frames))).round().astype(int))
                np.savez_compressed(preview/'predictions.npz',img_no_norm=pred['img_no_norm'][selected],
                                    camera_poses=pred['camera_poses'][selected],intrinsics=pred['intrinsics'][selected])
                write_json(preview/'preview-inputs.json',{'input_kind':'ego video keyframes',
                           'scope':'static surface inspection only; not continuous object/hand replay',
                           'selected_fusion_view_ids':selected.tolist()})
                report['scene']={'status':'observed_partial_surface','source':'new video RGB-D only; photo reconstruction used for camera anchors',
                                 'source_views':len(scene_frames),'quality':quality,'mesh_sha256':sha256(output/'observed-scene.glb')}
            except ValueError as error:
                report['scene']={'status':'rejected','reason':str(error)}
        report['status']='complete_with_limitations'
        (output/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>Ego video reconstruction</title>"
            "<style>body{max-width:1100px;margin:40px auto;font:16px system-ui;background:#151a23;color:#eee}img{width:100%}a{color:#79c5ff}</style>"
            "<h1>两段 ego 视频：重建试跑</h1><p>房间和罐子的可见表面估计。深度与尺度未经实测；缺失轨迹没有插值。"
            "罐子仅为单视图可见表面，不是完整形状或碰撞体。候选物体未按类别合并。</p>"
            "<p><a href='observed-scene.glb'>视频场景 GLB</a> · <a href='reconstruction.json'>质量与限制</a></p>"+''.join(parts),encoding='utf-8')
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally: write_json(output/'reconstruction.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('registration',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--target-label',required=True);a=p.parse_args();export(a.registration,a.output,a.target_label)
