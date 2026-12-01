"""Shared source-aware head/hand/object sampling, independent of any robot."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def resample_supported(times, values, valid, grid, max_gap_s, quaternion=False):
    """Interpolate inside consecutive valid support only, without extrapolation."""
    times=np.asarray(times,dtype=float);grid=np.asarray(grid,dtype=float)
    values=np.asarray(values,dtype=float)
    if len(times)!=len(values) or np.any(np.diff(times)<=0) or max_gap_s<=0:
        raise ValueError('Strictly increasing times and a positive support gap required')
    finite=np.isfinite(values).reshape(len(times),-1).all(1)
    ids=np.flatnonzero(np.asarray(valid,bool)&finite)
    result=np.full((len(grid),*values.shape[1:]),np.nan)
    for group in np.split(ids,np.flatnonzero((np.diff(ids)>1)|(np.diff(times[ids])>max_gap_s))+1):
        if not len(group):continue
        if len(group)==1:
            exact=np.isclose(grid,times[group[0]],rtol=0,atol=1e-8)
            result[exact]=values[group[0]]
            continue
        inside=(grid>=times[group[0]])&(grid<=times[group[-1]])
        if not inside.any():continue
        query=grid[inside]
        if quaternion:
            flat=values[group].reshape(len(group),-1,4)
            if np.any(np.linalg.norm(flat,axis=-1)<1e-8):raise ValueError('Invalid zero quaternion')
            out=np.stack([Slerp(times[group],Rotation.from_quat(flat[:,j],scalar_first=True))(query)
                .as_quat(scalar_first=True) for j in range(flat.shape[1])],axis=1)
            result[inside]=out.reshape(len(query),*values.shape[1:])
        else:
            flat=values[group].reshape(len(group),-1)
            result[inside]=np.stack([np.interp(query,times[group],v) for v in flat.T],axis=-1).reshape(len(query),*values.shape[1:])
    available=np.isfinite(result).reshape(len(grid),-1).all(1)
    return result,available


def event_schedule(event, grid):
    if event['acting_hand'] not in ('left','right'):
        raise ValueError('This single-object trajectory adapter needs a source-reviewed left or right hand')
    intervals={k:v['time_interval_s'] for k,v in event['events'].items()}
    if any(intervals.get(k) is None for k in ('first_contact','lift_off','set_down','release')):
        raise ValueError('Object transfer requires four source-reviewed event brackets')
    for lo,hi in intervals.values():
        if lo>hi or lo<grid[0]-1e-6 or hi>grid[-1]+1e-6:
            raise ValueError('Event bracket lies outside the exported time support')
    def ramp(span):
        lo,hi=span
        if hi==lo:return (grid>=lo).astype(float)
        x=np.clip((grid-lo)/(hi-lo),0,1)
        return x**3*(10-15*x+6*x*x)
    weight=ramp(intervals['first_contact'])*(1-ramp(intervals['release']))
    certain=(grid>=intervals['first_contact'][1])&(grid<=intervals['release'][0])
    airborne=(grid>=intervals['lift_off'][1])&(grid<=intervals['set_down'][0])
    return dict(acting_side=0 if event['acting_hand']=='left' else 1,contact_weight=weight,
        contact_certain=certain,airborne_certain=airborne,intervals=intervals)


def build_reference(data,event,settings):
    times=np.asarray(data['t'],float);rate=float(settings['rate_hz'])
    if rate<=0:raise ValueError('Positive trajectory sample rate required')
    # Include the source endpoint without extrapolating it to the next tick.
    grid=np.arange(times[0],times[-1]+1e-9,1/rate)
    if times[-1]-grid[-1]>1e-8:grid=np.r_[grid,times[-1]]
    gap=float(settings['max_gap_s']);n=len(times)
    head,head_valid=resample_supported(times,data['head'][:,:3,3],np.ones(n,bool),grid,gap)
    camera,camera_valid=resample_supported(times,data['camera'][:,:3,3],np.ones(n,bool),grid,gap)
    forward=data['camera'][:,:2,2];level=np.linalg.norm(forward,axis=1)>.2
    yaw=np.full(n,np.nan);yaw[level]=np.unwrap(np.arctan2(forward[level,1],forward[level,0]))
    heading,heading_valid=resample_supported(times,yaw,level,grid,gap)
    wrists=[];wrist_valid=[];palms=[];palm_valid=[];joints=[];fingers=[]
    for side in (0,1):
        seen=data['hand_valid'][:,side]
        j,ok=resample_supported(times,data['hands'][:,side],seen,grid,gap)
        q,qok=resample_supported(times,data['palm_quat_wxyz'][:,side],seen,grid,gap,quaternion=True)
        f,_=resample_supported(times,data['finger_local_quat_wxyz'][:,side],seen,grid,gap,quaternion=True)
        joints.append(j);wrists.append(j[:,0]);wrist_valid.append(ok);palms.append(q);palm_valid.append(qok);fingers.append(f)
    object_valid=np.isfinite(data['object']).all((1,2))
    xyz,ok=resample_supported(times,data['object'][:,:3,3],object_valid,grid,gap)
    quat=np.full((n,4),np.nan)
    quat[object_valid]=Rotation.from_matrix(data['object'][object_valid,:3,:3]).as_quat(scalar_first=True)
    object_quat,qok=resample_supported(times,quat,object_valid,grid,gap,quaternion=True)
    schedule=event_schedule(event,grid)
    return dict(t=grid-times[0],source_time_s=grid,head_pos=head,head_valid=head_valid,
        camera_pos=camera,camera_valid=camera_valid,head_yaw=heading,heading_valid=heading_valid,
        human_wrist_pos=np.stack(wrists,1),wrist_valid=np.stack(wrist_valid,1),
        human_joints=np.stack(joints,1),palm_quat_wxyz=np.stack(palms,1),palm_valid=np.stack(palm_valid,1),
        finger_local_quat_wxyz=np.stack(fingers,1),object_pos=xyz,object_quat_wxyz=object_quat,object_valid=ok&qok,
        contact_weight=schedule['contact_weight'],contact_certain=schedule['contact_certain'],
        airborne_certain=schedule['airborne_certain'],acting_side=np.array(schedule['acting_side']),
        source_t=times,source_object_valid=object_valid,
        source_object_observed=data.get('object_observed',data['object_state']=='silhouette_fit'),
        observation_flag_origin=np.array('exported' if 'object_observed' in data else 'legacy silhouette_fit status only'),
        source_object_state=data['object_state'],source_hand_valid=data['hand_valid'])


