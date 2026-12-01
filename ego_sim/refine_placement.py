"""Refine scene registration, then estimate stationary prop locations from RGB.

Initial camera fitting uses static tabletop edges only. A bounded joint stage
fits stationary prop silhouettes while retaining those fixed world constraints.
One prop observation per phase is held out; no nearest-table XY snapping is used.
"""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from .interaction_can import observations,residual_shape
from .primitive_reconstruction import cylinder,silhouette
from .mesh_interaction import object_track
from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .replay_data import camera_at_times
from .scene_diagnostics import read_npz
from .support_registration import register_sequence,projected,overlap
from .stationary_bundle import bundle_stationary,camera_at_observation

ROOT=Path(__file__).resolve().parents[1]


def absolute(value):
    p=Path(value);return p if p.is_absolute() else ROOT/p


def mask_iou(row,pose,radius,height):
    points=cylinder(radius,height)@pose[:3,:3].T+pose[:3,3]
    poly=silhouette(points,row['camera'],row['K'],96);mask=np.zeros_like(row['mask'],np.uint8)
    cv2.fillPoly(mask,[np.rint(poly).astype('int32')],1)
    visible=~row['human'];a=mask.astype(bool);b=row['mask']
    return float(((a&b)&visible).sum()/max(((a|b)&visible).sum(),1))


def containing_table(position,radius,assets):
    for a in assets:
        if a['kind']!='training_table':continue
        local=(np.asarray(position)-a['position'])@Rotation.from_euler('z',a['yaw']).as_matrix()
        p=a['parameters'];margins=np.array([p['length']/2,p['depth']/2])-np.abs(local[:2])-radius
        if np.all(margins>0):return a['id'],float(margins.min())
    return None,None


def stationary_groups(rows):
    result=[];group=[]
    for i,row in enumerate(rows):
        if row['accepted'] and row['resting']:
            if group and row['time']-rows[group[-1]]['time']>1.5:result.append(group);group=[]
            group.append(i)
        elif group:result.append(group);group=[]
    if group:result.append(group)
    return [g for g in result if len(g)>=3]


def refit_size(prepared,radius,height):
    refs=[];provenance=[]
    for item in prepared:
        rows=item['rows'];groups=stationary_groups(rows)
        if not groups:continue
        group=groups[0];held=group[len(group)//2]
        for i in group[:5]:
            if i==held:continue
            row=rows[i];C,_,_,_=camera_at_observation(row,item['polygons'])
            refs.append({**row,'camera':C});provenance.append(dict(episode=item['name'],index=i,time=row['time']))
    if len(refs)<3:raise ValueError('Insufficient initial resting observations for a shared can size')
    initial=np.r_[np.log([radius,height]),np.array([r['pose'][:2,3] for r in refs]).ravel()]
    def residual(x):
        r,h=np.exp(x[:2]);base=cylinder(r,h)
        return np.concatenate([residual_shape(row,base+[*xy,h/2]) for row,xy in zip(refs,x[2:].reshape(-1,2))])
    lo=np.r_[np.log([radius*.6,height*.6]),initial[2:]-.6];hi=np.r_[np.log([radius*1.6,height*1.6]),initial[2:]+.6]
    fit=least_squares(residual,initial,bounds=(lo,hi),loss='soft_l1',f_scale=2.,diff_step=1e-4,max_nfev=100)
    r,h=np.exp(fit.x[:2])
    return float(r),float(h),dict(radius=float(r),height=float(h),previous_radius=radius,previous_height=height,
        source='initial resting silhouettes with statically registered cameras',views=provenance,
        release_masks_used=False,stationary_holdout_masks_used=False,metric_scale_measured=False)


def refit_reference_pose(row,radius,height):
    base=cylinder(radius,height);prior=row['pose'];R=prior[:3,:3]
    if row['resting']:
        fit=least_squares(lambda xy:residual_shape(row,base+[*xy,height/2]),prior[:2,3],
                          loss='soft_l1',diff_step=1e-4,max_nfev=80)
        pose=np.eye(4);pose[:3,3]=[*fit.x,height/2]
    else:
        initial=np.r_[prior[:3,3],0.,0.]
        def vertices(x):return base@(R@Rotation.from_rotvec([x[3],x[4],0]).as_matrix()).T+x[:3]
        def residual(x):return np.r_[residual_shape(row,vertices(x)),(x[:3]-initial[:3])/.2,x[3:]/.4]
        fit=least_squares(residual,initial,jac='3-point',loss='soft_l1',diff_step=1e-4,max_nfev=80)
        pose=np.eye(4);pose[:3,:3]=R@Rotation.from_rotvec([fit.x[3],fit.x[4],0]).as_matrix();pose[:3,3]=fit.x[:3]
    return pose


def apply_camera_bundles(cameras,times,groups):
    result=cameras.copy()
    for k,group in enumerate(groups):
        if not group['accepted']:continue
        updates=group['camera_updates'];key=np.array([u['time'] for u in updates])
        D=np.array([np.array(u['camera_after'])@np.linalg.inv(u['camera_before']) for u in updates])
        if key[0]>times[0]:key=np.r_[max(times[0],key[0]-.5),key];D=np.concatenate([np.eye(4)[None],D])
        if key[-1]<times[-1]:
            tail=D[-1] if k==len(groups)-1 else np.eye(4)
            key=np.r_[key,times[-1] if k==len(groups)-1 else min(times[-1],key[-1]+.5)];D=np.concatenate([D,tail[None]])
        indices=np.flatnonzero((times>=key[0])&(times<=key[-1]));query=times[indices]
        delta=np.broadcast_to(np.eye(4),(len(query),4,4)).copy()
        delta[:,:3,:3]=Slerp(key,Rotation.from_matrix(D[:,:3,:3]))(query).as_matrix()
        delta[:,:3,3]=np.stack([np.interp(query,key,D[:,j,3]) for j in range(3)],1)
        result[indices]=delta@cameras[indices]
    return result


def save_scene_parameters(parameters,results,output):
    """Keep the editable scene's initial prop pose consistent with its episode."""
    from .parametric_assets import parts_for
    if results:
        groups=results[0]['support_constraints']['groups']
        if groups and groups[0]['accepted']:
            can=next(a for a in parameters['assets'] if a['kind']=='food_can')
            can.update(position=groups[0]['position'],yaw=0.,quaternion=[1.,0.,0.,0.],
                       scene_pose_source='first episode stationary multi-view fit; absolute scale unmeasured')
    write_json(output/'parameters.json',parameters)
    write_json(output/'blueprint.json',dict(schema='ego_sim.blender_blueprint.v1',assets=[dict(a,parts=parts_for(a)) for a in parameters['assets']]))


def fit_stationary(rows,indices,radius,height,assets):
    usable=[i for i in indices if rows[i]['static_iou']>=.90]
    if len(usable)<3:return dict(accepted=False,indices=indices,reason='Insufficient independently registered static views')
    # Reserve a complete object observation for a temporal reprojection check.
    held_out=usable[-1];training=usable[:-1];initial=np.median([rows[i]['pose'][:2,3] for i in training],axis=0)
    base=cylinder(radius,height)
    def error(xy):
        return np.concatenate([residual_shape(rows[i],base+[*xy,height/2]) for i in training])
    fit=least_squares(error,initial,bounds=(initial-.6,initial+.6),loss='soft_l1',max_nfev=100,diff_step=1e-4)
    pose=np.eye(4);pose[:3,3]=[*fit.x,height/2]
    scores=[mask_iou(rows[i],pose,radius,height) for i in usable]
    table,margin=containing_table(pose[:3,3],radius,assets)
    accepted=bool(table and np.median(scores[:-1])>=.72 and scores[-1]>=.65)
    if accepted:
        for i in indices:rows[i]['pose_before_stationary_fit']=rows[i]['pose'].copy();rows[i]['pose']=pose.copy()
    return dict(accepted=accepted,indices=indices,times=[rows[i]['time'] for i in indices],position=pose[:3,3].tolist(),
        table=table,edge_clearance_model_m=margin,training_indices=training,held_out_index=held_out,
        silhouette_iou=scores,held_out_iou=scores[-1],stationary_support_prior=True,
        camera_fitted_to_object=False,nearest_support_snap=False,metric_ground_truth=False)


def review(rows,old_cameras,new_cameras,frames,records,polygons,output,radius,height):
    picks=np.unique(np.linspace(0,len(frames)-1,12).round().astype(int));sheet=Image.new('RGB',(768,250*len(picks)),'#171717')
    for j,i in enumerate(picks):
        f=frames[i]
        for side,camera in enumerate([old_cameras[i],new_cameras[i]]):
            rgb=f['rgb'].copy()
            for uv in projected(polygons,camera,f['intrinsics']):
                cv2.polylines(rgb,[np.clip(np.rint(uv),-10000,10000).astype('int32')],True,(240,60,60) if side==0 else (50,240,80),2)
            sheet.paste(Image.fromarray(rgb),(side*384,j*250))
        ImageDraw.Draw(sheet).text((5,j*250+228),f"{records[i]['time']:.2f}s static IoU {records[i]['before_iou']:.3f} -> {records[i]['iou']:.3f}",fill='white')
    sheet.save(output/'static-registration.jpg',quality=92)
    resting=[r for r in rows if r['resting'] and r['accepted']]
    sheet=Image.new('RGB',(960,270*len(resting)),'#171717')
    for j,row in enumerate(resting):
        rgb=row['rgb'].copy();points=cylinder(radius,height)@row['pose'][:3,:3].T+row['pose'][:3,3]
        poly=silhouette(points,row['camera'],row['K'],96)
        cv2.polylines(rgb,[np.rint(poly).astype('int32')],True,(40,230,60),2)
        for uv in projected(polygons,row['camera'],row['K']):cv2.polylines(rgb,[np.clip(uv,-10000,10000).astype('int32')],True,(30,170,240),2)
        im=Image.fromarray(rgb).resize((480,270));sheet.paste(im,(0,j*270))
        yy,xx=np.nonzero(row['mask']);pad=35;box=[max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),min(rgb.shape[1],int(xx.max())+pad),min(rgb.shape[0],int(yy.max())+pad)]
        crop=Image.fromarray(rgb).crop(box);crop.thumbnail((400,240));sheet.paste(crop,(490,j*270+20))
        ImageDraw.Draw(sheet).text((490,j*270+2),f"{row['time']:.2f}s can IoU {mask_iou(row,row['pose'],radius,height):.3f}",fill='white')
    sheet.save(output/'placement-reprojection.jpg',quality=92)


def refine(config_path,output):
    config=json.loads(Path(config_path).read_text());source=absolute(config['source']);output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False);(output/'assets').mkdir()
    for path in (source/'assets').iterdir():
        if path.name not in ['can.npz','can.glb','scene.mjb','scene.blend']:(output/'assets'/path.name).symlink_to(path.resolve())
    parameters=json.loads((source/'parameters.json').read_text());write_json(output/'parameters.json',parameters)
    (output/'photos').symlink_to((source/'photos').resolve(),target_is_directory=True)
    results=[];prepared=[]
    for spec in config['episodes']:
        name=spec['id'];folder=source/name/'mjlab';data=read_npz(folder/'episode.npz');cfg=json.loads((folder/'scene.json').read_text())
        dest=output/name;dest.mkdir();(dest/'mjlab').mkdir();(dest/'capture').symlink_to((source/name/'capture').resolve(),target_is_directory=True)
        geometry=absolute(spec['geometry']);frames=[read_npz(p) for p in sorted((geometry/'frames').glob('*.npz'))]
        if not np.allclose(data['t'],[f['t'] for f in frames]):raise ValueError('Geometry and reference timestamps differ')
        old=data['camera'].copy()
        camera,records,evidence,polygons=register_sequence(old,frames,data['t'],parameters['assets'],config.get('profile'))
        np.savez_compressed(dest/'static-registration.npz',camera_before=old,camera_after=camera,
            t=data['t'],masks=np.array([e['mask'] for e in evidence]),occlusion=np.array([e['occlusion'] for e in evidence]))
        write_json(dest/'static-registration.json',dict(camera_evidence='static tabletop outline only; no can/hand pose fitting',
            rows=records,measured_scale=False,external_ground_truth=False))
        upstream=absolute(spec['object_fit']);oldreport=json.loads((upstream/'reconstruction.json').read_text());keys=read_npz(upstream/'object-keyframes.npz')
        paths={k:str(absolute(spec[k])) for k in ['observations','targets']}
        episode=dict(t=data['t'],camera=camera,frames=frames,scale=oldreport['alignment']['scale'])
        rows=observations(episode,paths);before_at_keys=camera_at_times(data['t'],old,np.array([r['time'] for r in rows]))
        for i,row in enumerate(rows):
            j=int(np.argmin(abs(keys['t']-row['time'])))
            if abs(keys['t'][j]-row['time'])>1e-5:raise ValueError('Object keyframe timestamps differ')
            row.update(pose=row['camera']@np.linalg.inv(before_at_keys[i])@keys['object_raw'][j],
                       accepted=bool(keys['accepted'][j]),resting=bool(keys['resting'][j]),
                       static_profile=config.get('profile'),
                       static_iou=records[int(np.argmin(abs(data['t']-row['time'])))]['iou'])
        prepared.append(dict(name=name,dest=dest,data=data,cfg=cfg,old=old,camera=camera,rows=rows,records=records,
                             frames=frames,evidence=evidence,polygons=polygons))
    radius=prepared[0]['cfg']['object']['size_m'][0]/2;height=prepared[0]['cfg']['object']['size_m'][2]
    radius,height,size_report=refit_size(prepared,radius,height);write_json(output/'can-size-refinement.json',size_report)
    from .parametric_assets import export_preview,parts_for
    can=next(a for a in parameters['assets'] if a['kind']=='food_can');can['parameters'].update(radius=radius,height=height)
    export_preview(can,output/'assets');write_json(output/'parameters.json',parameters)
    write_json(output/'blueprint.json',dict(schema='ego_sim.blender_blueprint.v1',assets=[dict(a,parts=parts_for(a)) for a in parameters['assets']]))
    for item in prepared:
        name=item['name'];dest=item['dest'];data=item['data'];cfg=item['cfg'];old=item['old'];camera=item['camera']
        rows=item['rows'];records=item['records'];frames=item['frames'];polygons=item['polygons']
        cfg['object']['size_m']=[radius*2,radius*2,height]
        for row in rows:row['pose']=refit_reference_pose(row,radius,height)
        groups=[bundle_stationary(rows,g,radius,height,polygons,parameters['assets']) for g in stationary_groups(rows)]
        independent=camera.copy();camera=apply_camera_bundles(independent,data['t'],groups)
        final_at_keys=camera_at_times(data['t'],camera,np.array([r['time'] for r in rows]))
        for row,C in zip(rows,final_at_keys):
            if 'pose_before_stationary_fit' not in row:row['pose']=C@np.linalg.inv(row['camera'])@row['pose']
            row['camera']=C
        for group in groups:
            if not group['accepted']:continue
            group['trajectory_silhouette_iou']=[mask_iou(rows[i],rows[i]['pose'],radius,height) for i in group['indices']]
            held=group['indices'].index(group['held_out_index']);group['trajectory_held_out_iou']=group['trajectory_silhouette_iou'][held]
        for i,record in enumerate(records):record['final_iou']=overlap(polygons,camera[i],frames[i]['intrinsics'],item['evidence'][i])
        registration=read_npz(dest/'static-registration.npz');registration['camera_final']=camera
        np.savez_compressed(dest/'static-registration.npz',**registration)
        delta=camera@np.linalg.inv(old)
        for key in ['hands','hand_vertices']:
            data[key]=np.einsum('tij,thkj->thki',delta[:,:3,:3],data[key])+delta[:,None,None,:3,3]
        data['camera_before_static_registration']=old;data['camera_static_only']=independent;data['camera']=data['head']=camera
        data['object'],data['object_state'],track=object_track(rows,data['t'],radius,height,1.5)
        for group in groups:
            if not group['accepted']:continue
            start,end=group['times'][0],group['times'][-1]
            if group is groups[-1]:end=data['t'][-1]
            select=(data['t']>=start)&(data['t']<=end)
            data['object'][select]=np.eye(4);data['object'][select,:3,3]=group['position']
            data['object_state'][select]='stationary_multiview_fit'
            data['object_state'][select & (data['t']>group['times'][-1])]='inferred_stationary_tail'
        cfg['provenance']['camera']='static tabletop registration followed by bounded stationary-object bundle refinement'
        cfg['provenance']['object_placement']='fixed table outlines and multi-view stationary silhouettes; one object view excluded per phase'
        cfg['replay']['notice']='落点经过静态桌边重定位和多帧轮廓拟合；这是参考轨迹，尚非动力学抓握复现。'
        np.savez_compressed(dest/'mjlab/episode.npz',**data);write_json(dest/'mjlab/scene.json',cfg)
        report=dict(id=name,status='placement_candidate',source=str(source/name),support_constraints=dict(groups=groups,applied=any(g['accepted'] for g in groups)),
            placement_image_validated=bool(groups and all(g['accepted'] and g.get('trajectory_held_out_iou',0)>.65 for g in groups)),
            target_placement_image_validated=bool(groups and groups[-1]['accepted'] and groups[-1].get('trajectory_held_out_iou',0)>.65),metric_scale_measured=False,
            human_grasp_dynamics_validated=False,object=track,
            static_iou_before_median=float(np.median([r['before_iou'] for r in records])),
            static_iou_after_median=float(np.median([r['final_iou'] for r in records])),
            cameras_directly_registered=sum(r['accepted'] for r in records),frames=len(records))
        write_json(dest/'reconstruction.json',report);results.append(report)
        write_json(dest/'static-registration.json',dict(camera_evidence='fixed table outlines plus stationary-object training constraints',
            rows=records,measured_scale=False,external_ground_truth=False,object_holdout_masks_excluded=True))
        review(rows,old,camera,frames,records,polygons,dest,radius,height)
        np.savez_compressed(dest/'object-keyframes.npz',t=[r['time'] for r in rows],object=[r['pose'] for r in rows],
                            accepted=[r['accepted'] for r in rows],resting=[r['resting'] for r in rows])
        print(json.dumps({k:report[k] for k in ['id','placement_image_validated','target_placement_image_validated','static_iou_after_median']}),flush=True)
    save_scene_parameters(parameters,results,output)
    build=json.loads((source/'build.json').read_text());build.update(status='static_registration_and_placement_refined',
        source_geometry_run=str(source),placement_image_validated=all(r['placement_image_validated'] for r in results),
        target_placement_image_validated=all(r['target_placement_image_validated'] for r in results),
        placement_validated=False,human_grasp_dynamics_validated=False,training_ready=False,refinement_results=results,
        refinement_code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'ego_sim/support_registration.py',ROOT/'ego_sim/stationary_bundle.py']})
    build['assets_sha256']={str(p.relative_to(output)):sha256(p) for p in (output/'assets').iterdir() if p.is_file()}
    build['native_rigid_asset_tests_passed']=False;build.pop('verification_reuse',None)
    build['native_reference_support_tests_passed']=False
    for relative in build['refinement_code_sha256']:
        dest=output/'source-snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
    shutil.copy2(config_path,output/'source-snapshot/refinement-config.json')
    write_json(output/'build.json',build);write_json(output/'refinement-config.json',config)
    from .parametric_review import write
    write(output)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();refine(a.config,a.output)
