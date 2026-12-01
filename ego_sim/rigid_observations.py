"""Reusable hand-conditioned instance tracking on registered video samples.

Detector IDs never establish temporal identity: one verified-by-review seed is
propagated in both directions by SAM2. Every sample retains its original PTS.
"""
import argparse
from contextlib import nullcontext
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .photo_pipeline import write_json
from .scene_diagnostics import read_json, sha256
from .scene_diagnostics import read_npz
from .shared_world import snapshot
from .motion_reconstruction import padded_transform


def hand_supported_candidates(instances,prompts,target_label):
    from .video_scene_assets import candidate_views
    rows,_=candidate_views(instances['masks'],instances['ids'].tolist(),prompts,target_label)
    for row in rows:
        y,x=np.nonzero(instances['masks'][row['sample_index'],row['mask_index']])
        extent=max(np.ptp(x),np.ptp(y),1)
        # Contact proximity must scale with the object, not the whole image.
        # A large held object has many interior pixels far from the hand edge.
        gap=row['hand_proximity_px']
        row['hand_gap_fraction']=float(gap/extent) if gap is not None else None
        row['interaction_candidate']=bool(gap is not None and gap/extent<=.15)
    return rows


def source_files(cfg):
    settings=cfg['rigid_motion']; root=Path(settings['registration'])
    paths=[Path(settings['checkpoint']),root/'registration.json']
    for video in cfg['videos']:
        folder=root/video['id'];paths.append(folder/'registered.npz')
        paths.extend(sorted((folder/'capture/images').glob('*.jpg')))
        raw=Path(settings['inference'])/video['id']/'geometry/frames'
        paths.extend(sorted(raw.glob('*.npz')))
    return {str(p.resolve()):sha256(p) for p in paths}


def verify_image_observation_reuse(cfg, original, report):
    """Permit camera-only changes after checking every consumed image input.

    Mask generation consumes source images, model frames, sample identity and
    segmentation settings. Registered world poses are not mask inputs. Verify
    the original manifest first; never rewrite its hashes to authorize reuse.
    """
    if source_files(original)!=report['source_sha256']:
        raise ValueError('Original observation inputs changed')
    keys=['target_label','seed_views','detection_threshold','detector','device']
    new,old=cfg['rigid_motion'],original['rigid_motion']
    if any(new.get(k)!=old.get(k) for k in keys):raise ValueError('Segmentation configuration differs')
    if sha256(new['checkpoint'])!=sha256(old['checkpoint']):raise ValueError('Segmentation checkpoint differs')
    before={v['id']:v for v in original['videos']};after={v['id']:v for v in cfg['videos']}
    if before.keys()!=after.keys():raise ValueError('Observation video inventory differs')
    identities=[]
    for identity in after:
        if sha256(before[identity]['path'])!=sha256(after[identity]['path']):raise ValueError('Observation source video differs')
        previous=Path(old['registration'])/identity;current=Path(new['registration'])/identity
        a=read_npz(previous/'registered.npz');b=read_npz(current/'registered.npz')
        if any(not np.array_equal(a[k],b[k]) for k in ['t','source_frame']):
            raise ValueError('Observation source timestamps or frame indices differ')
        pairs=[(previous/'capture/images',current/'capture/images','*.jpg'),
            (Path(old['inference'])/identity/'geometry/frames',Path(new['inference'])/identity/'geometry/frames','*.npz')]
        fingerprints=[]
        for left,right,pattern in pairs:
            first={p.name:sha256(p) for p in left.glob(pattern)}
            second={p.name:sha256(p) for p in right.glob(pattern)}
            if not first or first!=second:raise ValueError('Observation RGB or raw inference frames differ')
            fingerprints.append(first)
        identities.append(dict(id=identity,source_video_sha256=sha256(after[identity]['path']),
            rgb_sha256=fingerprints[0],raw_inference_sha256=fingerprints[1]))
    return dict(mode='verified_image_inputs_after_camera_change',episodes=identities,
        original_source_manifest_verified=True,world_camera_poses_reused=False)


def observe(request, output):
    import torch
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from .auto_prompts import detect
    from .segment import segment
    cfg=read_json(request);settings=cfg['rigid_motion'];registration=Path(settings['registration'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'request.json').write_bytes(Path(request).read_bytes())
    sources=source_files(cfg)
    resumed=None;resume=settings.get('resume_from');resume_hashes={}
    if resume:
        resume=Path(resume);resumed=read_json(resume/'observations.json')
        original=read_json(resume/'request.json')['rigid_motion']
        if any(resumed['source_sha256'].get(p)!=h for p,h in sources.items()) or any(original.get(k)!=settings.get(k) for k in
            ['target_label','seed_views','detection_threshold','checkpoint','detector','device']):
            raise ValueError('Partial observation cache has different inputs or segmentation settings')
        resume_hashes[str(resume/'observations.json')]=sha256(resume/'observations.json')
        resume_hashes[str(resume/'request.json')]=sha256(resume/'request.json')
    manifest=dict(schema='ego_sim.rigid_observations.v1',status='running',request_sha256=sha256(request),
        source_sha256=sources,code_sha256=snapshot(output),episodes=[],contact_confirmed=False,
        seed_policy='hand distance normalized by object extent; manual image review still required',
        resume_from=str(resume) if resume else None,resume_sha256=resume_hashes)
    write_json(output/'observations.json',manifest)
    seedfolder=output/'seed-views';(seedfolder/'images').mkdir(parents=True)
    samples=[];ranges={};device=settings.get('device','cpu');checkpoint=settings['checkpoint']
    for video in cfg['videos']:
        folder=registration/video['id'];raw=read_npz(folder/'registered.npz')
        indices=np.unique(np.linspace(0,len(raw['t'])-1,min(len(raw['t']),settings.get('seed_views',12))).round().astype(int))
        ranges[video['id']]=[]
        for index in indices:
            i=len(samples);ranges[video['id']].append(i)
            Image.open(folder/f'capture/images/{index:06d}.jpg').save(seedfolder/f'images/{i:06d}.png')
            samples.append(dict(episode=video['id'],index=int(index),time=float(raw['t'][index])))
    write_json(seedfolder/'samples.json',samples)
    labels=[settings['target_label'],'hand','arm']
    reuse_seeds=resume is not None and (resume/'seed-views/instance_masks.npz').exists()
    if reuse_seeds:
        old=resume/'seed-views'
        old_samples=read_json(old/'samples.json');selected=[]
        for i,row in enumerate(samples):
            if row not in old_samples:raise ValueError('Partial seed sample times differ')
            previous=old_samples.index(row);selected.append(previous)
            if sha256(seedfolder/f'images/{i:06d}.png')!=sha256(old/f'images/{previous:06d}.png'):
                raise ValueError('Partial seed RGB differs')
        for name in ['detections.json','instance_masks.npz','samples.json']:
            resume_hashes[str(old/name)]=sha256(old/name)
        prompts=read_json(old/'detections.json')
        prompts['views']=[prompts['views'][i] for i in selected]
        prompts['raw_detections']=[prompts['raw_detections'][i] for i in selected]
        write_json(seedfolder/'detections.json',prompts)
        prior=read_npz(old/'instance_masks.npz')
        active_ids={o['id'] for view in prompts['views'] for o in view['instances']}
        keep=[i for i,name in enumerate(prior['ids']) if name in active_ids]
        np.savez_compressed(seedfolder/'instance_masks.npz',masks=prior['masks'][selected][:,keep],ids=prior['ids'][keep])
    else:
        prompts=detect(seedfolder,seedfolder/'detections.json',tuple(labels),settings.get('detection_threshold',.25),
                       settings.get('detector','IDEA-Research/grounding-dino-tiny'),seedfolder/'detection-checkpoints',
                       settings.get('reuse_detection_checkpoints'))
        segment(seedfolder,prompts,Path(checkpoint),threads=settings.get('threads',4))
    instances=read_npz(seedfolder/'instance_masks.npz')
    candidates=hand_supported_candidates(instances,prompts,settings['target_label'])
    write_json(output/'seed-candidates.json',candidates)
    torch.set_num_threads(settings.get('threads',4))
    video_predictor=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',checkpoint,device=device)
    image_predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',checkpoint,device=device))
    context=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
    with torch.inference_mode(),context:
        for video in cfg['videos']:
            identity=video['id'];folder=registration/identity;raw=read_npz(folder/'registered.npz')
            dest=output/identity;dest.mkdir();(dest/'images').symlink_to((folder/'capture/images').resolve(),target_is_directory=True)
            oldrow=next((r for r in resumed['episodes'] if r['id']==identity),None) if resumed else None
            if oldrow:
                previous=resume/identity
                if sha256(previous/'masks.npz')!=oldrow['masks_sha256']:raise ValueError('Completed partial masks changed')
                for name in ['masks.npz','target-masks.npz','review.jpg']:
                    resume_hashes[str(previous/name)]=sha256(previous/name);(dest/name).symlink_to((previous/name).resolve())
                manifest['episodes'].append(dict(oldrow,reused_from=str(previous),seed_policy='retained reviewed prior seed'))
                write_json(output/'observations.json',manifest);continue
            supported=[r for r in candidates if r['sample_index'] in ranges[identity] and r['interaction_candidate'] and r['visible_pixels']>=100]
            if not supported:raise ValueError(f'{identity}: no hand-supported target seed; inspect detections')
            chosen=max(supported,key=lambda r:r['visible_pixels']);sample=samples[chosen['sample_index']];index=sample['index']
            seed=instances['masks'][chosen['sample_index'],chosen['mask_index']]
            n=len(raw['t']);masks=np.zeros((n,*seed.shape),bool);human=np.zeros_like(masks)
            partial=next((r for r in resumed.get('partial_targets',[]) if r['id']==identity),None) if resumed else None
            if partial:
                path=resume/identity/'target-masks.npz'
                if sha256(path)!=partial['sha256']:raise ValueError('Partial target masks changed')
                cached=read_npz(path)
                if not np.array_equal(cached['t'],raw['t']) or not np.array_equal(cached['source_frame'],raw['source_frame']) or cached['masks'].shape!=masks.shape:
                    raise ValueError('Partial target timeline or pixel grid differs')
                masks=cached['masks'];resume_hashes[str(path)]=sha256(path)
                chosen={'source':'reused bidirectional target masks from interrupted worker','path':str(path)};index=None
            else:
                write_json(dest/'tracking-seed.json',dict(chosen=chosen,index=index))
                state=video_predictor.init_state(str(dest/'images'),offload_video_to_cpu=True,offload_state_to_cpu=True)
                video_predictor.add_new_mask(state,frame_idx=index,obj_id=1,mask=seed)
                for reverse in (False,True):
                    for i,ids,logits in video_predictor.propagate_in_video(state,start_frame_idx=index,reverse=reverse):
                        masks[i]=(logits[ids.index(1),0]>0).cpu().numpy()
                del state
            np.savez_compressed(dest/'target-masks.npz',masks=masks,t=raw['t'],source_frame=raw['source_frame'])
            # Independent hand segmentation uses the existing detector's boxes.
            # It is only an occlusion allowance, never a can position proxy.
            for i in range(n):
                frame=read_npz(Path(settings['inference'])/identity/f'geometry/frames/{i:06d}.npz')
                valid=np.asarray(frame['hand_mask']).reshape(-1).astype(bool)
                if valid.any():
                    rgb=np.array(Image.open(dest/f'images/{i:06d}.jpg').convert('RGB'))
                    inverse=np.linalg.inv(padded_transform(rgb.shape[1::-1],frame['rgb'].shape[1::-1]))
                    image_predictor.set_image(rgb)
                    for box in np.asarray(frame['bbox']).reshape(-1,4)[valid]:
                        box=np.array([box[:2],box[2:]])@inverse[:2,:2].T+inverse[:2,2]
                        if np.any(box[1]-box[0]<3):continue
                        result,_,_=image_predictor.predict(box=box.ravel().astype('float32'),multimask_output=False)
                        human[i]|=result[0].astype(bool)
                human[i]&=~masks[i]
                if i%10==0:print(f'{identity}: occlusion {i}/{n}',flush=True)
            np.savez_compressed(dest/'masks.npz',masks=masks,human=human,t=raw['t'],source_frame=raw['source_frame'])
            picks=np.unique(np.linspace(0,n-1,12).round().astype(int));sheet=Image.new('RGB',(1280,202*3),'#18222b')
            for cell,i in enumerate(picks):
                rgb=np.array(Image.open(dest/f'images/{i:06d}.jpg'));rgb[masks[i]]=(rgb[masks[i]]*.5+[110,20,35]).clip(0,255).astype('uint8')
                x,y=cell%4*320,cell//4*202;sheet.paste(Image.fromarray(rgb).resize((320,180)),(x,y))
                ImageDraw.Draw(sheet).text((x+4,y+182),f'{identity} {raw["t"][i]:.2f}s | {int(masks[i].sum())} px',fill='white')
            sheet.save(dest/'review.jpg',quality=94)
            row=dict(id=identity,seed=chosen,seed_frame=index,frames=n,nonempty=int(masks.any((1,2)).sum()),
                     masks_sha256=sha256(dest/'masks.npz'),identity='one seed, bidirectional SAM2; visual review required')
            manifest['episodes'].append(row);write_json(output/'observations.json',manifest)
            print(f'{identity}: tracked {n} source frames',flush=True)
    if any(sha256(p)!=h for p,h in sources.items()):raise ValueError('Observation inputs changed during inference')
    if any(sha256(p)!=h for p,h in resume_hashes.items()):raise ValueError('Partial observation inputs changed during inference')
    manifest['status']='complete';write_json(output/'observations.json',manifest)
    return manifest


def freeze_partial(source,output):
    """Snapshot only completed, hash-checked episodes and completed seed masks."""
    report=read_json(source/'observations.json')
    if not (source/'seed-views/instance_masks.npz').exists():raise ValueError('Seed inference is incomplete')
    for row in report['episodes']:
        if sha256(source/row['id']/'masks.npz')!=row['masks_sha256']:raise ValueError('Completed masks changed')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'request.json',output/'request.json')
    (output/'seed-views').symlink_to((source/'seed-views').resolve(),target_is_directory=True)
    (output/'source-snapshot').symlink_to((source/'source-snapshot').resolve(),target_is_directory=True)
    for row in report['episodes']:(output/row['id']).symlink_to((source/row['id']).resolve(),target_is_directory=True)
    done={r['id'] for r in report['episodes']};partial=[]
    for path in source.glob('*/target-masks.npz'):
        identity=path.parent.name
        if identity in done:continue
        (output/identity).mkdir();(output/identity/'target-masks.npz').symlink_to(path.resolve())
        partial.append(dict(id=identity,sha256=sha256(path)))
    write_json(output/'observations.json',dict(report,status='partial_snapshot',snapshot_origin=str(source.resolve()),partial_targets=partial))


def collect(request,output):
    """Join independently completed episodes, never interpolate between clips."""
    cfg=read_json(request);sources=source_files(cfg);parts={};episodes={};covered=set()
    for name in cfg['rigid_motion']['observation_parts']:
        root=Path(name);report=read_json(root/'observations.json');original=read_json(root/'request.json')['rigid_motion']
        if report['status'] not in {'complete','partial_snapshot'}:raise ValueError('Freeze a partial writer before collection')
        if any(original.get(k)!=cfg['rigid_motion'].get(k) for k in ['target_label','seed_views','detection_threshold','checkpoint','detector','device']):
            raise ValueError('Observation parts have different segmentation settings')
        if any(sources[p]!=h for p,h in report['source_sha256'].items() if p in sources):raise ValueError('Observation part inputs differ')
        covered.update(set(sources)&set(report['source_sha256']))
        parts[str(root.resolve())]=sha256(root/'observations.json')
        for row in report['episodes']:
            if row['id'] in episodes:raise ValueError('Duplicate episode in observation collection')
            if sha256(root/row['id']/'masks.npz')!=row['masks_sha256']:raise ValueError('Observation masks changed')
            episodes[row['id']]=(root,row)
    if set(episodes)!={v['id'] for v in cfg['videos']}:raise ValueError('Require exactly one observation result per requested video')
    if covered!=set(sources):raise ValueError('Observation parts do not cover every required source hash')
    output.mkdir(parents=True,exist_ok=False);(output/'request.json').write_bytes(Path(request).read_bytes())
    rows=[]
    for video in cfg['videos']:
        root,row=episodes[video['id']];(output/video['id']).symlink_to((root/video['id']).resolve(),target_is_directory=True)
        rows.append(dict(row,observation_part=str(root.resolve())))
    write_json(output/'observations.json',dict(schema='ego_sim.rigid_observations.v1',status='complete',
        request_sha256=sha256(request),source_sha256=sources,parts=parts,episodes=rows,code_sha256=snapshot(output),
        contact_confirmed=False,identity='per-video seeded SAM2; independent episode clocks retained'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('request',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--action',choices=['observe','freeze_partial','collect'],default='observe')
    a=p.parse_args()
    try:globals()[a.action](a.request,a.output)
    except BaseException as error:
        if a.action=='observe' and (a.output/'observations.json').exists():
            report=read_json(a.output/'observations.json');report.update(status='failed',error=f'{type(error).__name__}: {error}')
            write_json(a.output/'observations.json',report)
        raise
