"""Scene-independent three-point trajectories: localization, filtering, export."""
import argparse
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .fusion_registration import reference_map
from .photo_pipeline import write_json
from .photo_texture import resize_transform
from .scene_diagnostics import read_json, sha256
from .scene_diagnostics import read_npz
from .trajectory_filter import filter_positions, pose_interpolation
from .video_registration import depth_scale
from .world_registration import RegistrationConfig, match_map, solve_camera


def video_frames(path, selected, maximum=768):
    wanted = set(map(int, selected))
    with av.open(str(path)) as reader:
        for i, frame in enumerate(reader.decode(video=0)):
            if i not in wanted:
                continue
            rgb = np.rot90(frame.to_ndarray(format='rgb24'), round(frame.rotation/90))
            h, w = rgb.shape[:2]; scale = min(1., maximum/max(w,h))
            yield i, cv2.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)


def padded_transform(source_size, model_size):
    """Exact resize pixel centers plus padding used by upstream preprocessing."""
    w,h = source_size; mw,mh = model_size; s=min(mw/w,mh/h)
    tw,th = round(w*s),round(h*s)
    A = resize_transform(source_size, (tw,th)); A[:2,2] += [(mw-tw)//2,(mh-th)//2]
    return A


def register(request, inference, output):
    cfg=read_json(request); settings=cfg['motion']; summary=read_json(inference/'inference.json')
    if summary['status']!='complete':raise ValueError('Complete motion inference is required')
    if settings.get('temporal_camera_refinement'):
        from .camera_consistency import register as refine_cameras
        return refine_cameras(cfg,inference,output)
    output.mkdir(parents=True,exist_ok=False)
    reg=RegistrationConfig(**cfg.get('registration',{})); fmap,evidence=reference_map(cfg,reg)
    W=np.array(read_json(Path(cfg['baseline_scene'])/'parameters.json')['world_from_photo'])
    report=dict(schema='ego_sim.motion_registration.v1',reference=evidence,episodes=[],status='running')
    for video in cfg['videos']:
        entry=next(x for x in summary['episodes'] if x['id']==video['id'])
        folder=inference/video['id']
        if sha256(video['path'])!=entry['source_sha256']:raise ValueError('Motion source video changed')
        for name,digest in entry['artifacts_sha256'].items():
            if sha256(folder/name)!=digest:raise ValueError('Motion prediction changed')
        trajectory=read_npz(folder/'geometry/trajectory.npz'); hands=read_npz(folder/'hands/hands.npz')
        n=len(trajectory['t']); anchors=np.full((n,4,4),np.nan); scales=np.full(n,np.nan); checks=[]
        capture=output/video['id']/'capture/images';capture.mkdir(parents=True)
        for j,(index,rgb) in enumerate(video_frames(video['path'],trajectory['source_frame_index'])):
            frame=read_npz(folder/f'geometry/frames/{j:06d}.npz')
            if index!=int(frame['source_frame_index']):raise ValueError('Source frame ordering changed')
            A=padded_transform(rgb.shape[1::-1],frame['rgb'].shape[1::-1]); inverse=np.linalg.inv(A)
            K=inverse@frame['intrinsics'];exclude=np.zeros(rgb.shape[:2],np.uint8)
            for box,visible in zip(frame['bbox'],frame['hand_mask']):
                if visible:
                    corners=np.array([[box[0],box[1],1],[box[2],box[3],1]])@inverse.T
                    xy=corners[:,:2].round().astype(int);cv2.rectangle(exclude,tuple(xy[0]),tuple(xy[1]),1,-1)
            points,pixels,refs,evaluated,meta=match_map(rgb,K,fmap,reg,exclude.astype(bool))
            C,quality=solve_camera(points,pixels,evaluated,refs,meta['evaluation_size'],reg)
            if C is not None:
                model_pixels=(np.column_stack([pixels,np.ones(len(pixels))])@A.T)[:,:2]
                scale,depth_check=depth_scale(points,model_pixels,C,frame['intrinsics'],frame['pts3d_camera'][...,2],
                                             frame['confidence']>1.01,minimum=12)
                quality['depth_check']=depth_check
                if scale is not None:anchors[j]=C;scales[j]=scale
            Image.fromarray(rgb).save(capture/f'{j:06d}.jpg',quality=93)
            checks.append(dict(index=j,source_frame=index,t=float(trajectory['t'][j]),accepted=bool(np.isfinite(scales[j])),check=quality))
        good=np.flatnonzero(np.isfinite(scales))
        if len(good)<3:
            report['episodes'].append(dict(id=video['id'],status='failed',anchors=len(good),diagnostics=checks))
            report['status']='failed';write_json(output/'registration.json',report)
            raise ValueError(f'{video["id"]}: only {len(good)} photo anchors; more static overlap or calibrated intrinsics required')
        scale=float(np.median(scales[good]));local=trajectory['camera_to_world'].astype(float)
        R=Rotation.from_matrix(anchors[good,:3,:3]@local[good,:3,:3].transpose(0,2,1)).mean().as_matrix()
        tr=np.median(anchors[good,:3,3]-scale*local[good,:3,3]@R.T,axis=0)
        base=local.copy();base[:,:3,:3]=R@local[:,:3,:3];base[:,:3,3]=scale*local[:,:3,3]@R.T+tr
        errors=np.linalg.norm(base[good,:3,3]-anchors[good,:3,3],axis=1)
        # Anchor corrections retain predicted motion between measurements.
        delta=anchors[good]@np.linalg.inv(base[good]);t=trajectory['t']
        q=np.clip(t,t[good[0]],t[good[-1]])
        corrections=pose_interpolation(t[good],delta,q)
        camera=W@(corrections@base)
        nearest=np.min(np.abs(t[:,None]-t[good]),axis=1)
        camera_status=np.where(nearest>settings.get('max_anchor_distance_s',3.),'unverified_dead_reckoning','anchor_corrected')
        camera_status[good]='photo_anchor'
        static_checks = None
        static_profile = settings.get('static_surface_registration', {})
        if static_profile.get('enabled'):
            from .support_registration import register_sequence, table_evidence, support_outline, overlap
            params=read_json(Path(cfg['baseline_scene'])/'parameters.json')
            frames=[read_npz(folder/f'geometry/frames/{i:06d}.npz') for i in range(n)]
            held=np.arange(2,n-1,5);train=np.setdiff1d(np.arange(n),held)
            registered,details,_,polygons=register_sequence(camera[train],[frames[i] for i in train],
                t[train],params['assets'],static_profile,protected=np.isfinite(scales[train]))
            correction=registered@np.linalg.inv(camera[train])
            refined=pose_interpolation(t[train],correction,t)@camera
            # Include photo anchors that were held out from the tabletop fit.
            # The held-out role remains independent for outline validation.
            refined[good]=camera[good]
            static_checks=[]
            fit_details={int(i):detail for i,detail in zip(train,details)}
            for i in range(n):
                e=table_evidence(frames[i]['rgb'],frames[i]['pts3d_camera'],static_profile)
                score=overlap(polygons,refined[i],frames[i]['intrinsics'],e)
                detail=fit_details.get(i)
                static_checks.append(dict(index=i,held_out=bool(i in held),iou=score,fit=detail,
                    photo_anchor_preserved=bool(np.isfinite(scales[i]))))
                if np.isfinite(scales[i]):
                    camera_status[i]='photo_anchor'
                elif score>=static_profile.get('min_static_iou',.90):
                    camera_status[i]=('support_held_out' if i in held else
                                      'support_outline' if detail['accepted'] else 'support_inferred')
                else:
                    camera_status[i]='weak_support_correction'
            camera=refined
        world_hands=np.einsum('tij,thkj->thki',camera[:,:3,:3],hands['hands_camera']*scale)+camera[:,None,None,:3,3]
        accepted=hands['valid'].copy()
        decode=read_json(folder/'hands/hands.json')
        for row in decode['projection_diagnostics']:
            side=0 if row['side']=='left' else 1
            if row['joint_fraction_inside_padded_detector_box']<settings.get('min_hand_projection_fraction',.65):accepted[row['frame'],side]=False
        world_hands[~accepted]=np.nan
        np.savez_compressed(output/video['id']/'registered.npz',t=t,source_frame=trajectory['source_frame_index'],
            camera=camera,camera_uncorrected=W@base,photo_anchors=W@anchors,anchor_valid=np.isfinite(scales),
            camera_status=camera_status,hands_raw=world_hands,hand_valid=accepted,hand_scale=scale,
            hands_camera=hands['hands_camera'],intrinsics=hands['intrinsics'],image_size=frame['rgb'].shape[1::-1])
        row=dict(id=video['id'],frames=n,anchors=len(good),anchor_times=t[good].tolist(),scale=scale,
            raw_anchor_position_error_median=float(np.median(errors)),raw_anchor_position_error_max=float(errors.max()),
            unverified_camera_frames=int(np.isin(camera_status,['unverified_dead_reckoning','weak_support_correction']).sum()),
            direct_valid_hand_samples=accepted.sum(0).tolist(),camera_scale_measured=False,
            source=str(folder.resolve()),diagnostics=checks,static_checks=static_checks)
        report['episodes'].append(row);write_json(output/'registration.json',report)
        print(json.dumps({k:v for k,v in row.items() if k not in ['diagnostics','anchor_times']}),flush=True)
    report['status']='complete';write_json(output/'registration.json',report)


def smooth(request, registration, output):
    cfg=read_json(request);settings=cfg['motion'];output.mkdir(parents=True,exist_ok=False);rows=[]
    for video in cfg['videos']:
        src=registration/video['id'];d=read_npz(src/'registered.npz');t=d['t'];fps=settings.get('output_fps',30)
        query=np.arange(np.ceil(t[0]*fps),np.floor(t[-1]*fps)+1)/fps
        camera=pose_interpolation(t,d['camera'],query)
        head_filter=filter_positions(t,d['camera'][:,:3,3],query,max_gap=settings.get('max_camera_gap_s',1),sigma=.06,max_speed=20)
        # Camera rays must retain the registered poses used for image fitting.
        # Smooth the head proxy separately instead of moving the render camera.
        wrist_raw=d['hands_raw'][:,:,0];wrists=[];unsmoothed=[];labels=[];displacements=[];rejected=[]
        for side in range(2):
            result=filter_positions(t,wrist_raw[:,side],query,settings.get('max_hand_gap_s',.65),
                                    settings.get('smoothing_sigma_s',.1),settings.get('max_wrist_speed',6.))
            wrists.append(result['values']);unsmoothed.append(result['unsmoothed']);labels.append(result['status'])
            displacements.append(result['smoothing_displacement']);rejected.append(result['source_rejected'])
        xyz=np.stack([head_filter['values'],*wrists],axis=1)
        dest=output/video['id'];dest.mkdir()
        np.savez_compressed(dest/'three-point.npz',t=query,xyz=xyz,point_names=['head_camera_proxy','left_wrist','right_wrist'],
            camera=camera,head_smoothing_displacement=head_filter['smoothing_displacement'],
            source_t=t,source_frame=d['source_frame'],raw_xyz=np.concatenate([d['camera'][:,:3,3][:,None],wrist_raw],axis=1),
            interpolated_wrists=np.stack(unsmoothed,axis=1),hand_status=np.stack(labels,axis=1),
            smoothing_displacement=np.stack(displacements,axis=1),rejected_source_samples=np.stack(rejected,axis=1),
            camera_source_status=d['camera_status'],coordinate_frame='shared mjlab scene',units='model-scale metres, unmeasured')
        with (dest/'three-point.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['t_s',*[f'{p}_{a}' for p in ['head_camera_proxy','left_wrist','right_wrist'] for a in 'xyz'],
                             'left_status','right_status'])
            for i,stamp in enumerate(query):
                writer.writerow([float(stamp),*[float(v) if np.isfinite(v) else '' for v in xyz[i].ravel()],
                                 labels[0][i],labels[1][i]])
        rows.append(dict(id=video['id'],source_frames=len(t),output_frames=len(query),start_s=float(query[0]),end_s=float(query[-1]),
            observed_hand_samples=np.isfinite(wrist_raw).all(-1).sum(0).tolist(),
            valid_output_samples=np.isfinite(xyz).all(-1).sum(0).tolist(),
            interpolated_output_samples=[int((x=='interpolated').sum()) for x in labels],
            rejected_source_spikes=[int(x.sum()) for x in rejected],
            max_smoothing_displacement=[float(np.nanmax(x)) if np.isfinite(x).any() else None for x in displacements]))
    write_json(output/'smoothing.json',dict(schema='ego_sim.three_point.v1',episodes=rows,settings=settings,
        head='camera optical center proxy; camera-to-head offset uncalibrated',
        hands='decoded MANO wrist joints; bounded linear interpolation then per-segment Gaussian smoothing',
        no_endpoint_extrapolation=True,long_occlusions_remain_missing=True,metric_ground_truth=False))


def initial_object_asset(baseline, episodes, settings):
    """Retain an asset and a labelled scene initialization, never an old motion."""
    mode=settings.get('object_mode','scene_initialization')
    if mode not in {'scene_initialization','omit'}:raise ValueError('Unknown motion object_mode')
    if mode=='omit':return None
    requested=settings.get('object_asset_episode')
    for episode in episodes:
        if requested and episode['id']!=requested:continue
        source=baseline/episode['id']/'mjlab'
        asset=read_json(source/'scene.json')['object']
        if asset.get('shape','none')=='none':continue
        data=read_npz(source/'episode.npz')
        valid=np.flatnonzero(np.isfinite(data['object']).all((1,2)))
        if not len(valid):raise ValueError('Interactive asset requires an explicit valid initialization pose')
        i=int(valid[0])
        if 'asset_npz' in asset:asset['asset_npz']=str((source/asset['asset_npz']).resolve())
        return dict(asset=asset,pose=data['object'][i],top_rgb=data['top_rgb'],source=dict(episode=episode['id'],
            scene=str((source/'scene.json').resolve()),frame=i,time_s=float(data['t'][i]),
            kind='inherited_scene_initialization',observed_in_this_video=False))
    if requested:raise ValueError('Requested object_asset_episode has no interactive object')
    return None


def export(request, registration, filtered, output):
    cfg=read_json(request);base=Path(cfg['baseline_scene']);params=read_json(base/'parameters.json')
    source=base/params['episodes'][0]['id']/'mjlab';old=read_npz(source/'episode.npz')
    initial=initial_object_asset(base,params['episodes'],cfg.get('motion',{}))
    output.mkdir(parents=True,exist_ok=False);episodes=[]
    from .scene_visibility_probe import clone_config
    new_ids={v['id'] for v in cfg['videos']}
    for existing in params['episodes']:
        if existing['id'] in new_ids:continue
        src=base/existing['id'];dst=output/existing['id']
        clone_config(src/'mjlab',dst/'mjlab',[])
        if (src/'capture').exists():(dst/'capture').symlink_to((src/'capture').resolve(),target_is_directory=True)
        episodes.append(dict(existing,retained_existing_episode=True))
    for video in cfg['videos']:
        d=read_npz(filtered/video['id']/'three-point.npz');raw=read_npz(registration/video['id']/'registered.npz');dest=output/video['id']/'mjlab'
        dest.mkdir(parents=True)
        scene=read_json(source/'scene.json')
        for obj in scene['physical_scene']['static_objects']:
            if 'asset_npz' in obj:obj['asset_npz']=str((source/obj['asset_npz']).resolve())
        scene['background_asset_npz']=str((source/scene['background_asset_npz']).resolve())
        scene.pop('object_initialization',None)
        scene.pop('object_motion',None)
        scene['object']=dict(shape='none',size_m=[0,0,0],mass_kg=1,friction=0)
        if initial:
            scene['object']=dict(initial['asset'])
            scene['object_initialization']=initial['source']
            scene['object_motion']='scene_initialization'
        scene['hand_tracking']=False
        scene['three_point_tracking']=True
        scene.pop('hand_marker_kind',None)
        scene['replay']['comparison_panels']=False
        scene['replay']['notice']='头部为相机中心代理；左右手腕含有标记的短间隔插值与平滑。未恢复本视频的 can 轨迹或验证抓握。'
        if initial:
            scene['replay']['notice']='头手为本视频的三点估计。物体使用已有场景的初始摆放，可切换自由物理；本视频的物体运动轨迹尚未恢复。'
        scene['provenance']['trajectories']='RGB inferred three points in shared scene; no object tracking or dynamic grasp claim'
        scene['provenance'].update(head='camera optical center proxy; uncalibrated head extrinsic',
            hands='decoded MANO wrist joints, bounded interpolation then smoothing',
            camera='photo anchors and optional configured support-outline correction; per-frame evidence retained',
            object_placement='not reconstructed for this video',background=f'inherited baseline: {base}',
            object_motion='not reconstructed for this video',source_video=video.get('path'),
            reference_trajectories_used=True,scale_measured=False)
        n=len(d['t']);objects=np.tile(np.eye(4),(n,1,1));objects[:,:3,3]=[0,0,10]
        extra={}
        if initial:
            objects[:]=initial['pose']
            extra=dict(object_state=np.full(n,'scene_initialization'),object_observed=np.zeros(n,bool))
            scene['provenance']['object_placement']='inherited scene initialization; not a video observation'
        if bool(raw.get('intrinsics_refined',False)):
            extra.update(intrinsics_refined=True,calibration_source_t=raw['t'],calibration_intrinsics=raw['intrinsics'])
            scene['provenance']['intrinsics']='Estimated shared focal/crop model; source intrinsic matrices and hand observations retained in registration; not measured calibration'
        hands=np.full((n,2,21,3),np.nan);hands[:,:,0]=d['xyz'][:,1:]
        K=np.median(raw['intrinsics'],axis=0)
        per_frame_K=np.array([np.interp(d['t'],raw['t'],raw['intrinsics'][:,i,j])
                             for i in range(3) for j in range(3)]).T.reshape(n,3,3)
        nearest=np.abs(d['t'][:,None]-raw['t']).argmin(axis=1)
        head=d['camera'].copy();head[:,:3,3]=d['xyz'][:,0]
        np.savez_compressed(dest/'episode.npz',t=d['t'],camera=d['camera'],head=head,hands=hands,object=objects,
            intrinsics=K,intrinsics_per_frame=per_frame_K,image_size=raw['image_size'],
            top_rgb=initial['top_rgb'] if initial else old['top_rgb'],static_box_textures=old['static_box_textures'],
            wrist_status=d['hand_status'],three_point_xyz=d['xyz'],
            source_capture_index=nearest,source_capture_t=raw['t'][nearest],**extra)
        write_json(dest/'scene.json',scene)
        (dest/'three-point.npz').symlink_to((filtered/video['id']/'three-point.npz').resolve())
        (dest/'three-point.csv').symlink_to((filtered/video['id']/'three-point.csv').resolve())
        capture=registration/video['id']/'capture'
        if capture.exists():(dest.parent/'capture').symlink_to(capture.resolve(),target_is_directory=True)
        episodes.append(dict(id=video['id'],scene=str((dest/'scene.json').resolve()),frames=n,
                             trajectory_sha256=sha256(dest/'episode.npz')))
    write_json(output/'parameters.json',dict(params,episodes=episodes,three_point_only=initial is None))
    write_json(output/'export.json',dict(episodes=episodes,source_baseline=str(base),dynamic_grasp=False,
        object_motion=False,interactive_object_asset=initial is not None,
        object_initialization=initial['source'] if initial else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    for action,args in [('register',['request','inference','output']),('smooth',['request','registration','output']),
                        ('export',['request','registration','filtered','output'])]:
        q=s.add_parser(action)
        for key in args:q.add_argument(key,type=Path)
    args=vars(p.parse_args());action=args.pop('action');globals()[action](**args)
