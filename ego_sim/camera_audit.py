"""Recheck exported cameras against static photo correspondences without fitting.

The audit compares the stored photo anchor, registered camera and exported
camera on the same matches. It never uses the can to localize the camera and
never edits an accepted scene. Photo geometry still has unmeasured scale.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .fusion_registration import reference_map
from .motion_reconstruction import padded_transform
from .replay_data import camera_at_times
from .scene_diagnostics import read_json, write_json, sha256
from .scene_diagnostics import read_npz
from .world_registration import RegistrationConfig, match_map


def reprojection(points, pixels, camera, K, limit):
    if not np.isfinite(camera).all():
        return dict(available=False, matches=len(points)), np.full_like(pixels, np.nan)
    local=(points-camera[:3,3])@camera[:3,:3]
    uvz=local@K.T
    uv=uvz[:,:2]/np.where(abs(uvz[:,2:])>1e-9,uvz[:,2:],np.nan)
    error=np.linalg.norm(uv-pixels,axis=1)
    held=np.arange(len(points))%5==0
    positive=local[:,2]>0
    checked=held&positive&np.isfinite(error)
    report=dict(available=True,matches=len(points),held_matches=int(held.sum()),
        held_positive_depth_fraction=float(positive[held].mean()) if held.any() else None,
        held_median_px=float(np.median(error[checked])) if checked.any() else None,
        held_fraction=float((positive[held]&(error[held]<=limit)).mean()) if held.any() else None)
    return report, uv


def consistent(report, settings):
    return bool(report.get('available') and report['matches']>=settings.min_matches
        and report.get('held_fraction') is not None
        and report['held_fraction']>=settings.min_validation_fraction)


def sample_indices(video, raw, settings):
    ids=video.get('camera_samples')
    if ids is None:
        # Uniform sampling also includes both clip endpoints. Requests may name
        # exact source indices when investigating a particular event.
        ids=np.unique(np.linspace(0,len(raw['t'])-1,settings.get('samples_per_video',8)).round().astype(int)).tolist()
    if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,int) or not 0<=i<len(raw['t']) for i in ids):
        raise ValueError('Camera audit requires unique in-range source frame indices')
    return ids


def source_files(cfg):
    if cfg['camera_audit'].get('metadata_only'):return set()
    s=cfg['camera_audit'];root=Path(s['registration']);inference=Path(s['inference'])
    paths={root/'registration.json',inference/'inference.json'}
    for video in cfg['videos']:
        identity=video['id'];p=root/identity/'registered.npz';paths.add(p)
        raw=read_npz(p)
        for i in sample_indices(video,raw,s):
            paths.add(root/identity/f'capture/images/{i:06d}.jpg')
            paths.add(inference/identity/f'geometry/frames/{i:06d}.npz')
        if s.get('object_observations'):
            paths.add(Path(s['object_observations'])/identity/'masks.npz')
    return paths


def audit(request, output):
    cfg=read_json(request);s=cfg['camera_audit'];reg=RegistrationConfig(**cfg.get('registration',{}))
    if s.get('metadata_only'):
        from .video_camera_metadata import audit as metadata_audit
        return metadata_audit(request,output)
    if s.get('temporal'):
        from .temporal_camera_audit import audit as temporal_audit
        return temporal_audit(request,output)
    cv2.setNumThreads(int(s.get('threads',2)))
    fmap,reference=reference_map(cfg,reg)
    base=Path(cfg['baseline_scene']);W=np.asarray(read_json(base/'parameters.json')['world_from_photo'])
    invW=np.linalg.inv(W);rows=[];episodes=[];overview=[]
    output.mkdir(parents=True,exist_ok=False)
    for video in cfg['videos']:
        identity=video['id'];root=Path(s['registration'])/identity
        raw=read_npz(root/'registered.npz');episode=read_npz(base/identity/'mjlab/episode.npz')
        ids=sample_indices(video,raw,s)
        if raw['t'][ids].min()<episode['t'][0] or raw['t'][ids].max()>episode['t'][-1]+1e-6:
            raise ValueError('Audit timestamps extend outside exported camera support')
        exported=camera_at_times(episode['t'],episode['camera'],raw['t'][ids])
        masks=read_npz(Path(s['object_observations'])/identity/'masks.npz') if s.get('object_observations') else None
        if masks is not None and not np.allclose(masks['t'],raw['t'],rtol=0,atol=1e-8):
            raise ValueError('Object mask and registered source timestamps differ')
        dest=output/identity;dest.mkdir();tiles=[];local_rows=[]
        for j,i in enumerate(ids):
            image_path=root/f'capture/images/{i:06d}.jpg'
            frame_path=Path(s['inference'])/identity/f'geometry/frames/{i:06d}.npz'
            frame=read_npz(frame_path);rgb=np.asarray(Image.open(image_path).convert('RGB'))
            if abs(float(frame['t'])-float(raw['t'][i]))>1e-8:raise ValueError('Source timestamps disagree')
            A=padded_transform(rgb.shape[1::-1],frame['rgb'].shape[1::-1]);inverse=np.linalg.inv(A)
            K=inverse@frame['intrinsics'];exclude=np.zeros(rgb.shape[:2],np.uint8)
            for box,visible in zip(frame['bbox'],frame['hand_mask']):
                if visible:
                    xy=(np.array([[box[0],box[1],1],[box[2],box[3],1]])@inverse.T)[:,:2].round().astype(int)
                    cv2.rectangle(exclude,tuple(xy[0]),tuple(xy[1]),1,-1)
            boundary=None
            if masks is not None:
                mask=masks['masks'][i]
                if mask.shape!=exclude.shape:raise ValueError('Object mask and source RGB dimensions differ')
                exclude|=(mask|masks['human'][i]).astype(np.uint8)
                y,x=np.nonzero(mask)
                boundary=dict(pixels=len(x),touches_image_boundary=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),
                    bbox_xyxy=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None)
            points,pixels,views,eK,meta=match_map(rgb,K,fmap,reg,exclude.astype(bool))
            cameras=dict(photo_anchor=invW@raw['photo_anchors'][i],registered=invW@raw['camera'][i],exported=invW@exported[j])
            metrics={};projections={}
            for name,C in cameras.items():metrics[name],projections[name]=reprojection(points,pixels,C,eK,reg.validation_px)
            anchor_ok=bool(raw['anchor_valid'][i]) and consistent(metrics['photo_anchor'],reg)
            codes=[]
            if len(points)<reg.min_matches:codes.append('insufficient_static_correspondences')
            elif not consistent(metrics['exported'],reg):codes.append('exported_camera_photo_reprojection_failed')
            if anchor_ok and not consistent(metrics['exported'],reg):codes.append('validated_photo_anchor_lost_after_correction')
            if boundary and boundary['touches_image_boundary']:codes.append('object_silhouette_truncated')
            row=dict(episode=identity,split=video['split'],source_index=i,time_s=float(raw['t'][i]),
                source_image=str(image_path),source_image_sha256=sha256(image_path),source_npz_sha256=sha256(frame_path),
                original_photo_anchor_valid=bool(raw['anchor_valid'][i]),camera_status=str(raw['camera_status'][i]),
                metrics=metrics,object_image_evidence=boundary,issues=codes)
            np.savez_compressed(dest/f'{i:06d}-correspondences.npz',points_photo=points,pixels=pixels,
                reference_views=views,K=eK,**cameras)
            row['correspondences_sha256']=sha256(dest/f'{i:06d}-correspondences.npz')
            # Green = stored photo anchor; red = exported camera on the same
            # reserved matches. Do not fit a new camera in a diagnostic stage.
            tile=cv2.resize(rgb,tuple(meta['evaluation_size']));held=np.arange(len(points))%5==0
            for name,color in [('photo_anchor',(30,220,60)),('exported',(250,40,40))]:
                uv=projections[name]
                for a,b in zip(pixels[held],uv[held]):
                    if np.isfinite(b).all() and abs(b).max()<10000:
                        cv2.line(tile,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),color,1)
                        cv2.circle(tile,tuple(np.rint(b).astype(int)),2,color,-1)
            picture=Image.fromarray(tile);picture.thumbnail((512,288))
            canvas=Image.new('RGB',(512,330),'#18222b');canvas.paste(picture,(0,0))
            def display(name):
                v=metrics[name].get('held_median_px');return 'n/a' if v is None else f'{v:.1f}px'
            ImageDraw.Draw(canvas).text((5,291),f'{identity} t={raw["t"][i]:.2f}s  photo={display("photo_anchor")} export={display("exported")}',fill='white')
            ImageDraw.Draw(canvas).text((5,309),'green: photo anchor | red: exported camera | diagnostic',fill='white')
            canvas.save(dest/f'{i:06d}.jpg',quality=94);row['image_sha256']=sha256(dest/f'{i:06d}.jpg')
            tiles.append(canvas);rows.append(row);local_rows.append(row)
        sheet=Image.new('RGB',(1024,330*((len(tiles)+1)//2)),'#18222b')
        for j,tile in enumerate(tiles):sheet.paste(tile,(j%2*512,j//2*330))
        sheet.save(dest/'comparison.jpg',quality=94);overview.extend(tiles[:2])
        episodes.append(dict(id=identity,samples=len(local_rows),
            lost_photo_anchors=sum('validated_photo_anchor_lost_after_correction' in r['issues'] for r in local_rows)))
        write_json(output/'progress.json',dict(episodes=episodes));print(episodes[-1],flush=True)
    sheet=Image.new('RGB',(1024,330*((len(overview)+1)//2)),'#18222b')
    for j,tile in enumerate(overview):sheet.paste(tile,(j%2*512,j//2*330))
    sheet.save(output/'comparison.jpg',quality=94)
    write_json(output/'review.json',dict(schema='ego_sim.camera_audit.v1',scene=str(base),reference=reference,
        episodes=episodes,rows=rows,automatic_gates_passed=False,audit_only=True,visual_review_required=False,
        issues=[dict(episode=r['episode'],source_index=r['source_index'],code=c) for r in rows for c in r['issues']],
        limitations=['No camera or object pose was changed or fitted.',
            'Static correspondence consistency does not establish measured scale or complete scene geometry.',
            'Reserved matches use the deterministic every-fifth partition; this is not an unseen-video benchmark.',
            'Missing photo matches are insufficient evidence, not proof that a camera is wrong.']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('request',type=Path);p.add_argument('output',type=Path)
    audit(**vars(p.parse_args()))
