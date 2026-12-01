"""Embodiment-free manipulation trajectories with explicit source provenance.

The task frame is the grasp centre, not a robot wrist or a reconstructed hand
surface. A fixed object-relative grasp transform is estimated from observed
palm orientations; outside contact it follows the observed thumb/index centre.
No robot model, joint solver, policy, calibration bench or dynamics is loaded.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline

from .scene_diagnostics import read_json, write_json, sha256
from .scene_diagnostics import read_npz
from .trajectory_reference import build_reference, event_schedule


class PoseCurve:
    """C1 positions and smooth rotations on independently supported intervals."""
    def __init__(self,times,positions,quaternions,valid,max_gap_s,smooth_window=1):
        self.t=np.asarray(times,float);p=np.asarray(positions,float);q=np.asarray(quaternions,float)
        valid=np.asarray(valid,bool)
        if (self.t.ndim!=1 or p.shape!=(len(self.t),3) or q.shape!=(len(self.t),4)
                or valid.shape!=self.t.shape or not np.isfinite(self.t).all() or np.any(np.diff(self.t)<=0)
                or max_gap_s<=0 or not isinstance(smooth_window,int) or smooth_window<1 or smooth_window%2!=1):
            raise ValueError('Synchronized poses, increasing times, positive gap and odd smoothing window required')
        ids=np.flatnonzero(valid&np.isfinite(p).all(1)&np.isfinite(q).all(1))
        self.groups=[]
        for group in np.split(ids,np.flatnonzero((np.diff(ids)>1)|(np.diff(self.t[ids])>max_gap_s))+1):
            if not len(group):continue
            if np.any(np.linalg.norm(q[group],axis=1)<1e-8):raise ValueError('Zero orientation is invalid')
            xyz=p[group].copy();window=min(smooth_window,len(group) if len(group)%2 else len(group)-1)
            if window>=5:xyz=savgol_filter(xyz,window,2,axis=0,mode='interp')
            rot=Rotation.from_quat(q[group],scalar_first=True)
            self.groups.append((self.t[group],xyz,rot,
                PchipInterpolator(self.t[group],xyz) if len(group)>1 else None,
                RotationSpline(self.t[group],rot) if len(group)>1 else None))

    def sample(self,times):
        times=np.asarray(times,float);p=np.full((len(times),3),np.nan);q=np.full((len(times),4),np.nan)
        for t,xyz,rot,pc,rc in self.groups:
            inside=(times>=t[0]-1e-10)&(times<=t[-1]+1e-10)
            if len(t)==1:inside=np.isclose(times,t[0],atol=1e-10,rtol=0.)
            query=np.clip(times[inside],t[0],t[-1])
            if not len(query):continue
            p[inside]=pc(query) if pc else xyz[0]
            q[inside]=rc(query).as_quat(scalar_first=True) if rc else rot.as_quat(scalar_first=True)[0]
        return p,q,np.isfinite(p).all(1)&np.isfinite(q).all(1)


class TaskCurve:
    def __init__(self,reference,event,settings):
        self.ref=reference;self.event=event;self.settings=settings
        t=reference['source_time_s'];side=int(reference['acting_side'])
        hand=reference['human_joints'][:,side];palm=reference['palm_quat_wxyz'][:,side]
        valid=reference['wrist_valid'][:,side]&reference['palm_valid'][:,side]
        indices=settings['grasp_center_joints']
        if len(indices)<2 or len(set(indices))!=len(indices) or any(i<0 or i>=hand.shape[1] for i in indices):
            raise ValueError('Declare at least two distinct grasp-centre hand joint indices')
        centre=np.mean(hand[:,indices],axis=1)
        use=valid&reference['object_valid']&reference['contact_certain']
        if not use.any():raise ValueError('No observed hand/object contact support for the task frame')
        local=(Rotation.from_quat(reference['object_quat_wxyz'][use],scalar_first=True).inv()
            *Rotation.from_quat(palm[use],scalar_first=True))
        self.relative=local.mean()
        offset=Rotation.from_quat(palm[use],scalar_first=True).inv().apply(centre[use]-hand[use,0])
        self.wrist_to_task=np.median(offset,axis=0)
        gap=settings['max_gap_s']
        self.object=PoseCurve(t,reference['object_pos'],reference['object_quat_wxyz'],reference['object_valid'],gap)
        self.hand=PoseCurve(t,centre,palm,valid,gap,settings['hand_smooth_window'])

    def sample(self,times):
        t=np.asarray(times,float);obj,oq,ov=self.object.sample(t);point,quat,hv=self.hand.sample(t)
        weight=event_schedule(self.event,t)['contact_weight'];need=weight>0
        # An inferred task frame is separate from observed human wrist data.
        valid=(hv&~need)|(need&ov);inferred=need&ov&~hv
        use=need&ov;target=np.full_like(quat,np.nan)
        if use.any():target[use]=(Rotation.from_quat(oq[use],scalar_first=True)*self.relative).as_quat(scalar_first=True)
        blend=use&hv
        point[blend]=(1-weight[blend,None])*point[blend]+weight[blend,None]*obj[blend]
        if blend.any():
            start=Rotation.from_quat(quat[blend],scalar_first=True)
            delta=(Rotation.from_quat(target[blend],scalar_first=True)*start.inv()).as_rotvec()
            quat[blend]=(Rotation.from_rotvec(delta*weight[blend,None])*start).as_quat(scalar_first=True)
        point[inferred]=obj[inferred];quat[inferred]=target[inferred]
        point[~valid]=np.nan;quat[~valid]=np.nan
        wrist=np.full_like(point,np.nan)
        wrist[valid]=point[valid]-Rotation.from_quat(quat[valid],scalar_first=True).apply(self.wrist_to_task)
        return dict(source_time_s=t,task_position=point,task_quat_wxyz=quat,task_valid=valid,
            planned_wrist_position=wrist,task_inferred_from_object=inferred,source_hand_supported=hv,
            object_position=obj,object_quat_wxyz=oq,object_valid=ov,contact_weight=weight,
            contact_certain=event_schedule(self.event,t)['contact_certain'],
            task_frame=np.array('grasp centre; not hand surface or robot wrist'),
            task_rotation_in_object_wxyz=self.relative.as_quat(scalar_first=True),
            wrist_to_task_in_palm_m=self.wrist_to_task)


def retime(bundle,settings):
    """Separate playback time, retaining the source path and missing intervals."""
    t=bundle['source_time_s'];dt=np.diff(t);required=dt.copy();source_rates={}
    limits=np.array([settings['linear_speed_m_s'],settings['angular_speed_rad_s'],settings.get('sampling_margin',1.02)])
    if len(dt)<1 or not np.isfinite(t).all() or np.any(dt<=0) or not np.isfinite(limits).all() or np.any(limits[:2]<=0) or limits[2]<1:
        raise ValueError('Positive finite task speeds, increasing times and margin at least one required')
    tracks=[('task',bundle['task_position'],bundle['task_quat_wxyz'],bundle['task_valid']),
            ('object',bundle['object_position'],bundle['object_quat_wxyz'],bundle['object_valid'])]
    if 'planned_wrist_position' in bundle:
        tracks.append(('wrist',bundle['planned_wrist_position'],bundle['task_quat_wxyz'],bundle['task_valid']))
    for name,position,quat,valid in tracks:
        use=valid[:-1]&valid[1:];linear=np.zeros(len(dt));angular=linear.copy()
        linear[use]=np.linalg.norm(np.diff(position,axis=0)[use],axis=1)
        if use.any():angular[use]=(Rotation.from_quat(quat[1:][use],scalar_first=True)*Rotation.from_quat(quat[:-1][use],scalar_first=True).inv()).magnitude()
        required=np.maximum(required,linear/settings['linear_speed_m_s'])
        required=np.maximum(required,angular/settings['angular_speed_rad_s'])
        source_rates[name]=dict(linear_speed_m_s=float(np.max(linear/dt)),angular_speed_rad_s=float(np.max(angular/dt)))
    # A single scale retains C1 continuity of the source-time pose curve. Local
    # segment stretching would introduce velocity discontinuities at knots.
    scale=max(1.,float(np.max(required/dt))*settings.get('sampling_margin',1.02))
    return dict(playback_time_s=t[0]+(t-t[0])*scale,segment_time_scale=np.full(len(dt),scale)),source_rates


def source_files(cfg):
    event_path=Path(cfg['task_trajectory']['events']);paths={event_path}
    for row in read_json(event_path)['episodes']:
        for event in row['events'].values():
            for evidence in event.get('evidence',[]):
                p=Path(evidence['source'])
                if sha256(p)!=evidence['sha256']:raise ValueError('Source-reviewed event evidence changed')
                paths.add(p)
    return paths


def fit(request,output):
    from .scene_visibility_probe import clone_config
    cfg=read_json(request);settings=cfg['task_trajectory'];base=Path(cfg['baseline_scene'])
    if not np.isfinite(settings['path_sample_hz']) or settings['path_sample_hz']<settings['rate_hz']:
        raise ValueError('Path samples must be at least as dense as reference knots')
    events={e['id']:e for e in read_json(settings['events'])['episodes']}
    params=read_json(base/'parameters.json');ids=[e['id'] for e in params['episodes']]
    if set(ids)!=set(settings['episodes']):raise ValueError('Process every declared scene episode')
    output.mkdir(parents=True,exist_ok=False);scene=output/'scene';rows=[]
    for identity in ids:
        src=base/identity;dest=scene/identity;clone_config(src/'mjlab',dest/'mjlab',[])
        for p in (src/'mjlab').iterdir():
            if p.suffix in {'.npz','.csv'} and not (dest/'mjlab'/p.name).exists():(dest/'mjlab'/p.name).symlink_to(p.resolve())
        if (src/'capture').exists():(dest/'capture').symlink_to((src/'capture').resolve(),target_is_directory=True)
        scene_cfg=read_json(dest/'mjlab/scene.json');scene_cfg.update(hand_tracking=False,three_point_tracking=True)
        write_json(dest/'mjlab/scene.json',scene_cfg)
        data=read_npz(src/'mjlab/episode.npz');reference=build_reference(data,events[identity],settings)
        curve=TaskCurve(reference,events[identity],settings);source_t=reference['source_time_s']
        t=np.unique(np.r_[np.arange(source_t[0],source_t[-1],1/settings['path_sample_hz']),source_t[-1]])
        planning_report=None
        if settings.get('planning'):
            import mujoco
            from .simulate import RigidEpisode
            from .task_path_repair import NativeClearance,plan
            demo=RigidEpisode(dest/'mjlab')
            try:
                model=demo.sim.mj_model;native=mujoco.MjData(model);native.qpos[:]=demo.sim.data.qpos[0].cpu().numpy()
                native.mocap_pos[:]=demo.sim.data.mocap_pos[0].cpu().numpy();native.mocap_quat[:]=demo.sim.data.mocap_quat[0].cpu().numpy()
                geometry=NativeClearance(model,native,events[identity]['acting_hand'],settings)
                result,planning_report=plan(curve,t,reference,events[identity],settings,geometry)
            finally:demo.env.close()
            write_json(dest/'mjlab/task-planning.json',planning_report)
        else:result=curve.sample(t)
        timing,rates=retime(result,settings['timing']);result.update(timing)
        np.savez_compressed(dest/'mjlab/source-reference.npz',**reference)
        np.savez_compressed(dest/'mjlab/task-trajectory.npz',**result)
        scene_cfg['task_trajectory']=dict(file='task-trajectory.npz',scope='task_space_only',planned_object=bool(planning_report))
        scene_cfg.setdefault('replay',{}).update(trajectory_only=True,notice='操作点与 can 的参考轨迹；原始人手保留。未加入机器人全身。')
        write_json(dest/'mjlab/scene.json',scene_cfg)
        rows.append(dict(id=identity,frames=len(t),source_episode_sha256=sha256(src/'mjlab/episode.npz'),
            exported_episode_sha256=sha256(dest/'mjlab/episode.npz'),source_rates=rates,
            task_coverage=float(result['task_valid'].mean()),object_coverage=float(result['object_valid'].mean()),
            task_inferred_frames=int(result['task_inferred_from_object'].sum()),
            task_sha256=sha256(dest/'mjlab/task-trajectory.npz')))
        if planning_report:rows[-1]['planning']=planning_report
        print(rows[-1],flush=True)
    write_json(scene/'parameters.json',params);shutil.copy2(settings['events'],scene/'interaction-events.json')
    write_json(output/'fit.json',dict(scene=str(scene.resolve()),episodes=rows,scope='task_space_only',
        source_observations_preserved=True,object_knots_unchanged=not bool(settings.get('planning')),robot_model_loaded=False,dynamics_steps=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['fit'])
    parser.add_argument('request',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();fit(args.request,args.output)
