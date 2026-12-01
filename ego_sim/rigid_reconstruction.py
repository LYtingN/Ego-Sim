"""Known-shape rigid motion from silhouettes, with fixed accepted cameras.

The cylinder backend estimates translation and axis tilt, not axial spin.
Shape dimensions/physics are inherited priors. No pose comes from a wrist or
from another episode; missing motion remains missing after bounded filtering.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .interaction_can import residual_shape
from .motion_reconstruction import padded_transform
from .photo_pipeline import write_json
from .primitive_reconstruction import cylinder, mask_contour, silhouette
from .refine_placement import mask_iou, containing_table
from .replay_data import camera_at_times
from .scene_diagnostics import read_json, sha256
from .scene_diagnostics import read_npz
from .trajectory_filter import filter_positions, pose_interpolation


def cached_observations(request, output):
    from .rigid_observations import observe, source_files, verify_image_observation_reuse
    cfg=read_json(request);cached=cfg['rigid_motion'].get('cached_observations')
    if not cached:
        observe(request,output/'data');return
    root=Path(cached);report=read_json(root/'observations.json')
    if report['status']!='complete':raise ValueError('Cached observation inputs are incomplete')
    for part,expected in report.get('parts',{}).items():
        if sha256(Path(part)/'observations.json')!=expected:raise ValueError('Cached observation part changed')
    original_path=Path(cfg['rigid_motion'].get('observation_request',root/'request.json'))
    if sha256(original_path)!=report['request_sha256']:raise ValueError('Cached request identity differs')
    original=read_json(original_path)
    reuse_contract=None
    if report['source_sha256']!=source_files(cfg):
        reuse_contract=verify_image_observation_reuse(cfg,original,report)
    keys=['target_label','seed_views','detection_threshold','checkpoint','detector','device']
    if any(original['rigid_motion'].get(k)!=cfg['rigid_motion'].get(k) for k in keys):
        raise ValueError('Cached segmentation configuration differs')
    expected={v['id'] for v in cfg['videos']}
    if expected!={r['id'] for r in report['episodes']}:raise ValueError('Cached episode set differs')
    for row in report['episodes']:
        if sha256(root/row['id']/'masks.npz')!=row['masks_sha256']:raise ValueError('Cached masks changed')
    output.mkdir(parents=True,exist_ok=False)
    if reuse_contract:write_json(output/'image-input-reuse.json',reuse_contract)
    if cfg['rigid_motion'].get('occlusion_refinement'):
        from .occlusion_refinement import refine
        refine(request,root,output/'data')
    else:(output/'data').symlink_to(root.resolve(),target_is_directory=True)
    write_json(output/'reuse.json',dict(source=str(root.resolve()),sha256=sha256(root/'observations.json'),verified=True,
        target_masks_reused=True,occlusion_refined=bool(cfg['rigid_motion'].get('occlusion_refinement')),
        image_input_contract_sha256=sha256(output/'image-input-reuse.json') if reuse_contract else None))


def observation_rows(cfg, identity, observations):
    settings=cfg['rigid_motion'];folder=Path(settings['registration'])/identity
    raw=read_npz(folder/'registered.npz');masks=read_npz(observations/identity/'masks.npz')
    episode=read_npz(Path(cfg['baseline_scene'])/identity/'mjlab/episode.npz')
    cameras=camera_at_times(episode['t'],episode['camera'],np.clip(raw['t'],episode['t'][0],episode['t'][-1]))
    rows=[]
    for i,(mask,human,C) in enumerate(zip(masks['masks'],masks['human'],cameras)):
        if mask.sum()<20:continue
        y,x=np.nonzero(mask);extent=max(np.ptp(x),np.ptp(y))
        A=padded_transform(mask.shape[::-1],raw['image_size']);K=np.linalg.inv(A)@raw['intrinsics'][i]
        dist=cv2.distanceTransform((~human).astype('uint8'),cv2.DIST_L2,5)
        contour=mask_contour(mask);allow=cv2.dilate((mask|human).astype('uint8'),np.ones((3,3),np.uint8))
        cropped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
        interior=(contour[:,0]>2)&(contour[:,0]<mask.shape[1]-3)&(contour[:,1]>2)&(contour[:,1]<mask.shape[0]-3)
        rows.append(dict(index=i,time=float(raw['t'][i]),camera=C,K=K,mask=mask,human=human,
            distance=cv2.distanceTransform(1-allow,cv2.DIST_L2,5),contour=contour.astype(float),
            contour_unoccluded=(dist[contour[:,1],contour[:,0]]>3)&interior,extent=float(extent),
            outside_image_penalty=0 if cropped else 60,cropped=cropped,
            gap=float(np.quantile(dist[mask],.1))/max(extent,1),
            image=str(folder/f'capture/images/{i:06d}.jpg'),camera_status=str(raw['camera_status'][i]),
            held_out=i%settings.get('validation_stride',5)==2))
    return rows,raw,episode


def fit_cylinder(row,radius,height,previous=None):
    base=cylinder(radius,height);C,K=row['camera'],row['K']
    y,x=np.nonzero(row['mask']);uv=np.array([(x.min()+x.max())/2,(y.min()+y.max())/2,1.])
    ray=np.linalg.solve(K,uv);unit=C[:3,3]+C[:3,:3]@ray
    poly=silhouette(base+unit,C,K);depth=max(np.ptp(poly,axis=0))/row['extent']
    center=C[:3,3]+C[:3,:3]@ray*depth
    # Upright pose is an initialization/weak axis prior, not a support snap.
    def vertices(v):return base@Rotation.from_rotvec([v[3],v[4],0]).as_matrix().T+v[:3]
    def residual(v):
        p=(v[:3]-C[:3,3])@C[:3,:3]
        return np.r_[residual_shape(row,vertices(v)),v[3:]*.12,max(0.,.05-p[2])*100]
    upright=least_squares(lambda p:residual(np.r_[p,0.,0.]),center,loss='soft_l1',diff_step=1e-4,max_nfev=70)
    initial=np.r_[upright.x,0.,0.]
    opt=least_squares(residual,initial,loss='soft_l1',diff_step=1e-4,max_nfev=100,
                      bounds=(np.r_[initial[:3]-.8,-1.5,-1.5],np.r_[initial[:3]+.8,1.5,1.5]))
    options=[initial,opt.x]
    if previous is not None:
        r=np.clip(Rotation.from_matrix(previous[:3,:3]).as_rotvec()[:2],-1.49,1.49)
        # Foreshortened far silhouettes can have a bad size-based depth start.
        # A previous visual fit supplies a second initialization, not a tether.
        for position in [upright.x,previous[:3,3]]:
            seed=np.r_[position,r]
            trial=least_squares(residual,seed,loss='soft_l1',diff_step=1e-4,max_nfev=80,
                bounds=(np.r_[position-.8,-1.5,-1.5],np.r_[position+.8,1.5,1.5]))
            options.append(trial.x)
    values=[]
    for v in options:
        pose=np.eye(4);pose[:3,:3]=Rotation.from_rotvec([v[3],v[4],0]).as_matrix();pose[:3,3]=v[:3]
        values.append((mask_iou(row,pose,radius,height),pose))
    iou,pose=max(values,key=lambda x:x[0])
    return pose,iou


def absolute_jacobian(function, point, steps):
    """Central differences survive float32 image geometry, including zero angles.

    scipy's relative diff_step falls back to machine epsilon at zero. Our image
    hull uses float32, so such rotations can produce identical pixel contours.
    """
    columns=[]
    for i, step in enumerate(steps):
        delta=np.zeros(len(point));delta[i]=step
        columns.append((function(point+delta)-function(point-delta))/(2*step))
    return np.stack(columns,axis=1)


def cylinder_axis_seeds(row, original):
    """Image major axis supplies hypotheses, never a recovered depth direction."""
    seeds=[original]
    y,x=np.nonzero(row['mask']);pixels=np.c_[x,y]
    _,vectors=np.linalg.eigh(np.cov(pixels.T))
    major=vectors[:,-1]
    # Three camera-depth hypotheses, both image-axis signs are equivalent for a
    # cylinder. Canonical positive world-z avoids an unnecessary pi rotation.
    for depth in [-.8,0.,.8]:
        axis=row['camera'][:3,:3]@np.r_[major*np.sqrt(1-depth**2),depth]
        if axis[2]<0:axis=-axis
        cross=np.cross([0.,0.,1.],axis);norm=np.linalg.norm(cross)
        r=cross/max(norm,1e-12)*np.arctan2(norm,axis[2])
        seed=original.copy();seed[3:]=r[:2];seeds.append(seed)
    return seeds


def fit_cylinder_multistart(row,radius,height,previous=None,settings=None):
    """Occlusion-aware image fit with absolute Jacobians and axis hypotheses."""
    settings=settings or {};pose,score=fit_cylinder(row,radius,height,previous)
    if score>=settings.get('refine_below_iou',.90):return pose,score
    base=cylinder(radius,height);C=row['camera']
    initial=np.r_[pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_rotvec()[:2]]
    def residual(v):
        points=base@Rotation.from_rotvec([v[3],v[4],0]).as_matrix().T+v[:3]
        depth=((v[:3]-C[:3,3])@C[:3,:3])[2]
        return np.r_[residual_shape(row,points),v[3:]*.12,max(0.,.05-depth)*100]
    steps=np.array([settings.get('translation_step_m',.0001)]*3+[settings.get('angle_step_rad',.002)]*2)
    bounds=(np.r_[initial[:3]-.8,-np.pi,-np.pi],np.r_[initial[:3]+.8,np.pi,np.pi])
    for seed in cylinder_axis_seeds(row,initial):
        result=least_squares(residual,seed,jac=lambda x:absolute_jacobian(residual,x,steps),
            loss='soft_l1',bounds=bounds,max_nfev=settings.get('max_nfev',100))
        candidate=np.eye(4);candidate[:3,3]=result.x[:3]
        candidate[:3,:3]=Rotation.from_rotvec([*result.x[3:],0]).as_matrix()
        value=mask_iou(row,candidate,radius,height)
        if value>score:pose,score=candidate,value
    return pose,score


def fit_stationary_groups(rows,radius,height,assets,minimum_iou):
    """Only fix a support pose if multiple fixed-camera silhouettes support it.

    Validation samples never enter the objective. Height belongs to the actual
    containing table; no nearest-surface XY snapping or camera adjustment.
    """
    groups=[];group=[]
    for i,row in enumerate(rows):
        eligible=not row['held_out'] and row['gap']>.2
        if eligible:
            if group and row['time']-rows[group[-1]]['time']>1.1:groups.append(group);group=[]
            group.append(i)
        elif not row['held_out'] and group:groups.append(group);group=[]
    if group:groups.append(group)
    reports=[];tables=[a for a in assets if a.get('kind')=='training_table']
    for ids in groups:
        if len(ids)<3:continue
        anchors=[i for i in ids if rows[i].get('accepted',False)]
        if len(anchors)<3:continue
        start,end=rows[ids[0]]['time'],rows[ids[-1]]['time']
        checks=[r for r in rows if r['held_out'] and start<=r['time']<=end and r['gap']>.2]
        if not checks:continue
        center=np.median([rows[i]['pose'][:3,3] for i in anchors],axis=0)
        table_id,_=containing_table(center,radius,tables)
        if table_id is None:continue
        table=next(a for a in tables if a['id']==table_id);z=table['position'][2]+height/2
        if abs(center[2]-z)>.12:continue
        fit=least_squares(lambda xy:np.concatenate([residual_shape(rows[i],cylinder(radius,height)+[*xy,z]) for i in ids]),
                          center[:2],loss='soft_l1',diff_step=1e-4,max_nfev=100)
        pose=np.eye(4);pose[:3,3]=[*fit.x,z]
        # At tiny silhouettes the dilated boundary objective has local minima.
        # Select a bounded coarse/fine XY hypothesis using TRAINING IoU only;
        # held-out frames are evaluated once, after the position is fixed.
        best=float(np.mean([mask_iou(rows[i],pose,radius,height) for i in ids]))
        for origin,span,steps in [(center[:2],2*radius,9),(None,radius/2,5)]:
            origin=pose[:2,3].copy() if origin is None else origin
            for dx in np.linspace(-span,span,steps):
                for dy in np.linspace(-span,span,steps):
                    candidate=np.eye(4);candidate[:3,3]=[* (origin+[dx,dy]),z]
                    if containing_table(candidate[:3,3],radius,tables)[0]!=table_id:continue
                    score=float(np.mean([mask_iou(rows[i],candidate,radius,height) for i in ids]))
                    if score>best:best=score;pose=candidate
        training=[mask_iou(rows[i],pose,radius,height) for i in ids];validation=[mask_iou(r,pose,radius,height) for r in checks]
        inside,_=containing_table(pose[:3,3],radius,tables)
        accepted=inside==table_id and np.median(training)>=minimum_iou and min(validation)>=.65
        reports.append(dict(start=start,end=end,fit_indices=[rows[i]['index'] for i in ids],
            validation_indices=[r['index'] for r in checks],training_iou=training,validation_iou=validation,
            accepted=bool(accepted),support=table_id,pose=pose.tolist()))
        if accepted:
            for i in ids:
                iou=mask_iou(rows[i],pose,radius,height)
                rows[i].update(pose=pose.copy(),accepted=True,
                    state='stationary_multiview_fit' if iou>=minimum_iou else 'inferred_stationary_gap',iou=iou)
    return reports


def interpolate_objects(times,poses,query,max_gap=.65,sigma=.06):
    valid=np.isfinite(poses).all((1,2));ids=np.flatnonzero(valid)
    result=np.full((len(query),4,4),np.nan);states=np.full(len(query),'missing',dtype='<U32')
    filt=filter_positions(times,poses[:,:3,3],query,max_gap=max_gap,sigma=sigma,max_speed=3.)
    ids=np.flatnonzero(filt['source_valid'])
    for group in np.split(ids,np.flatnonzero(np.diff(times[ids])>max_gap)+1):
        if not len(group):continue
        chosen=np.flatnonzero((query>=times[group[0]]-1e-8)&(query<=times[group[-1]]+1e-8))
        if len(group)==1:chosen=chosen[np.isclose(query[chosen],times[group[0]],atol=1e-6,rtol=0)]
        if not len(chosen):continue
        if len(group)==1:result[chosen]=poses[group[0]]
        else:result[chosen]=pose_interpolation(times[group],poses[group],query[chosen])
        result[chosen,:3,3]=filt['values'][chosen];states[chosen]='interpolated'
        exact=np.min(abs(query[chosen,None]-times[group]),axis=1)<1e-6
        states[chosen[exact]]='silhouette_fit'
    return result,states,filt


def persist_stationary_out_of_view(track,states,episode,stationary,rows,radius,height):
    """Retain validated stationary poses outside the clip's visible interval.

    This is explicitly a persistence prior. It must not fill missing visible
    evidence or continue a moving object beyond its last observation.
    """
    phases=[p for p in stationary if p['accepted']]
    if not phases:return 0
    filled=0;w,h=episode['image_size']
    Ks=episode.get('intrinsics_per_frame',np.tile(episode['intrinsics'],(len(track),1,1)))
    for initial,phase in [(True,min(phases,key=lambda p:p.get('start',p['end']))),(False,max(phases,key=lambda p:p['end']))]:
        pose=np.asarray(phase['pose']);center=pose[:3,3];boundary=phase.get('start',phase['end']) if initial else phase['end']
        beyond=lambda t:t<boundary if initial else t>boundary
        evidence=[r for r in rows if beyond(r['time'])]
        if any(r['gap']<.15 for r in evidence):continue
        if any(r['accepted'] and np.linalg.norm(r['pose'][:3,3]-center)>radius for r in evidence):continue
        points=cylinder(radius,height)@pose[:3,:3].T+center
        for i in np.flatnonzero(beyond(episode['t'])&~np.isfinite(track).all((1,2))):
            C=episode['camera'][i];local=(points-C[:3,3])@C[:3,:3];uvz=local@Ks[i].T
            uv=uvz[:,:2]/np.maximum(uvz[:,2:],1e-8)
            outside=(local[:,2]<=0).all() or (uv[:,0]<0).all() or (uv[:,0]>=w).all() or (uv[:,1]<0).all() or (uv[:,1]>=h).all()
            if outside:
                track[i]=pose;states[i]='inferred_stationary_head' if initial else 'inferred_stationary_tail';filled+=1
    return filled


def fit(request, observations, output):
    cfg=read_json(request);settings=cfg['rigid_motion'];base=Path(cfg['baseline_scene']);params=read_json(base/'parameters.json')
    output.mkdir(parents=True,exist_ok=False);reports=[]
    for video in cfg['videos']:
        identity=video['id'];scene=read_json(base/identity/'mjlab/scene.json');size=scene['object']['size_m']
        if settings.get('shape_backend','cylinder')!='cylinder' or not np.isclose(size[0],size[1]):
            raise ValueError('This backend requires a known cylindrical asset; add a backend for other shapes')
        radius,height=size[0]/2,size[2];rows,raw,episode=observation_rows(cfg,identity,observations)
        minimum=settings.get('min_silhouette_iou',.72);previous=None
        for row in rows:
            row.update(accepted=False,state='missing')
            if row['held_out']:continue
            backend=settings.get('pose_fitter','legacy')
            if backend=='absolute_multistart':
                pose,iou=fit_cylinder_multistart(row,radius,height,previous,settings.get('pose_solver'))
            elif backend=='legacy':pose,iou=fit_cylinder(row,radius,height,previous)
            else:raise ValueError('Unknown cylinder pose fitter')
            accepted=iou>=minimum and np.isfinite(pose).all()
            row.update(pose=pose,iou=float(iou),accepted=bool(accepted),state='silhouette_fit' if accepted else 'rejected_silhouette')
            if accepted:previous=pose
            print(f'{identity} {row["index"]}: IoU {iou:.3f} accepted={accepted}',flush=True)
        stationary=fit_stationary_groups(rows,radius,height,params.get('assets',[]),minimum)
        poses=np.full((len(raw['t']),4,4),np.nan);quality=np.zeros(len(raw['t']))
        source_states=np.full(len(raw['t']),'missing',dtype='<U32')
        for row in rows:
            if row['accepted']:
                poses[row['index']]=row['pose'];quality[row['index']]=row['iou'];source_states[row['index']]=row['state']
        track,states,filtered=interpolate_objects(raw['t'],poses,episode['t'],settings.get('max_gap_s',.65),settings.get('smoothing_sigma_s',.06))
        for phase in stationary:
            if not phase['accepted']:continue
            inside=(episode['t']>=phase['start'])&(episode['t']<=phase['end'])
            track[inside]=np.asarray(phase['pose']);states[inside]='stationary_multiview_fit'
            nearest=np.abs(episode['t'][:,None]-raw['t']).argmin(1)
            states[inside&(source_states[nearest]=='inferred_stationary_gap')]='inferred_stationary_gap'
        persisted=persist_stationary_out_of_view(track,states,episode,stationary,rows,radius,height)
        validation_track,_,_=interpolate_objects(raw['t'],poses,raw['t'],settings.get('max_gap_s',.65),0)
        for row in rows:
            if row['held_out']:
                pose=validation_track[row['index']];valid=np.isfinite(pose).all()
                row.update(pose=pose,iou=mask_iou(row,pose,radius,height) if valid else 0.,state='held_out_interpolation',accepted=False)
        dest=output/identity;dest.mkdir()
        np.savez_compressed(dest/'object-motion.npz',t=episode['t'],object=track,object_state=states,
            object_observed=states=='silhouette_fit',source_t=raw['t'],source_pose=poses,source_iou=quality,
            source_state=source_states,source_rejected=filtered['source_rejected'],source_camera_status=raw['camera_status'])
        serial=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()
                 if k in ['index','time','pose','iou','accepted','state','camera_status','held_out','image','gap','cropped']} for row in rows]
        write_json(dest/'fits.json',dict(rows=serial,stationary=stationary,radius=radius,height=height,
            shape='inherited closed cylinder mesh; no metric recalibration',axial_yaw='unobserved; canonical zero twist',
            camera='accepted head trajectory fixed; no object-based camera adjustment'))
        finite=np.isfinite(track).all((1,2));held=[r['iou'] for r in rows if r['held_out']]
        accepted=[r['iou'] for r in rows if r['accepted']]
        summary=dict(id=identity,frames=len(track),valid_frames=int(finite.sum()),coverage=float(finite.mean()),
            fitted_source_frames=int((quality>0).sum()),held_out_frames=len(held),held_out_iou_median=float(np.median(held)) if held else 0.,
            fitted_iou_median=float(np.median(accepted)) if accepted else 0.,stationary_phases=sum(r['accepted'] for r in stationary),
            inferred_stationary_out_of_view_frames=persisted,
            motion_extent_m=np.ptp(track[finite,:3,3],axis=0).tolist() if finite.any() else [0,0,0],
            dynamic_grasp_verified=False,metric_scale_measured=False)
        reports.append(summary);write_json(output/'fitting.json',dict(episodes=reports,status='running'))
        # Full-size crops keep far-away cans inspectable in the contact sheet.
        picks=np.unique(np.linspace(0,len(rows)-1,12).round().astype(int));sheet=Image.new('RGB',(1280,268*3),'#18222b')
        for cell,j in enumerate(picks):
            row=rows[j];rgb=np.array(Image.open(row['image']));y,x=np.nonzero(row['mask'])
            if np.isfinite(row['pose']).all():
                poly=silhouette(cylinder(radius,height)@row['pose'][:3,:3].T+row['pose'][:3,3],row['camera'],row['K'])
                cv2.polylines(rgb,[np.rint(poly).astype(int)],True,(0,245,80) if row['accepted'] else (255,180,20),2)
            l,t=max(0,x.min()-60),max(0,y.min()-60);r,b=min(rgb.shape[1],x.max()+61),min(rgb.shape[0],y.max()+61)
            tile=Image.fromarray(rgb[t:b,l:r]);tile.thumbnail((320,240));cx,cy=cell%4*320,cell//4*268
            sheet.paste(tile,(cx,cy));ImageDraw.Draw(sheet).text((cx+4,cy+242),f'{identity} {row["time"]:.2f}s {row["iou"]:.2f} '+('CHECK' if row['held_out'] else 'FIT'),fill='white')
        sheet.save(dest/'comparison.jpg',quality=94)
    write_json(output/'fitting.json',dict(episodes=reports,status='complete',observations=str(observations.resolve())))


def export(request, fitted, output):
    import shutil
    from .scene_visibility_probe import clone_config
    cfg=read_json(request);base=Path(cfg['baseline_scene']);params=read_json(base/'parameters.json')
    output.mkdir(parents=True,exist_ok=False);new={v['id'] for v in cfg['videos']};episodes=[]
    for ep in params['episodes']:
        identity=ep['id'];src=base/identity;dst=output/identity
        scene=clone_config(src/'mjlab',dst/'mjlab',[])
        if (src/'capture').exists():(dst/'capture').symlink_to((src/'capture').resolve(),target_is_directory=True)
        for name in ['three-point.npz','three-point.csv','full-hand.npz','full-hand.csv']:
            if (src/'mjlab'/name).exists():(dst/'mjlab'/name).symlink_to((src/'mjlab'/name).resolve())
        if identity in new:
            motion=read_npz(fitted/identity/'object-motion.npz');old=read_npz(src/'mjlab/episode.npz')
            if not np.array_equal(old['t'],motion['t']):raise ValueError('Object and accepted head/hand timeline differ')
            if not np.isfinite(motion['object']).all((1,2)).any():raise ValueError(f'{identity}: no recovered object poses')
            old.update({k:motion[k] for k in ['object','object_state','object_observed']})
            (dst/'mjlab/episode.npz').unlink();np.savez_compressed(dst/'mjlab/episode.npz',**old)
            (dst/'mjlab/object-motion.npz').symlink_to((fitted/identity/'object-motion.npz').resolve())
            with (dst/'mjlab/object-motion.csv').open('w') as stream:
                writer=csv.writer(stream);writer.writerow(['time_s','x','y','z','qx','qy','qz','qw','state'])
                for t,pose,state in zip(motion['t'],motion['object'],motion['object_state']):
                    quat=Rotation.from_matrix(pose[:3,:3]).as_quat() if np.isfinite(pose).all() else np.full(4,np.nan)
                    writer.writerow([t,*pose[:3,3],*quat,state])
            scene.pop('object_initialization',None);scene['object_motion']='video_silhouette_estimate'
            scene['replay']['notice']='本视频 can 轮廓拟合与短缺口插值；轴向自转未恢复。头手轨迹保留，长遮挡为空；抓握动力学尚未验证。'
            scene['provenance'].update(object_motion='per-video silhouettes, fixed accepted cameras, bounded interpolation',
                trajectories='accepted head/wrist estimates plus video-specific rigid-object motion estimates',
                object_placement='video-specific estimate; no old trajectory or wrist attachment',dynamic_grasp=False)
            write_json(dst/'mjlab/scene.json',scene)
        episodes.append(dict(ep,scene=str((dst/'mjlab/scene.json').resolve()),trajectory_sha256=sha256(dst/'mjlab/episode.npz')))
    write_json(output/'parameters.json',dict(params,episodes=episodes,rigid_motion=True))
    if (base/'hand-trajectories.json').exists():shutil.copy2(base/'hand-trajectories.json',output/'hand-trajectories.json')
    write_json(output/'export.json',dict(baseline=str(base),fitting=str(fitted.resolve()),episodes=sorted(new),dynamic_grasp=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    for action,args in [('cached_observations',['request','output']),('fit',['request','observations','output']),('export',['request','fitted','output'])]:
        q=s.add_parser(action)
        for name in args:q.add_argument(name,type=Path)
    args=vars(p.parse_args());action=args.pop('action');globals()[action](**args)
