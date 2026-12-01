"""Explicit shared-focal camera model and observation-preserving hand seeds.

The fitted focal length includes unknown video crop. It is a model estimate, not
a conversion of 35 mm equivalent metadata or a measured camera calibration.
"""
import numpy as np


def shared_intrinsics(original,focal):
    K=np.asarray(original,float).copy()
    if not np.isfinite(K).all() or np.any(K[:,0,0]<=0) or np.any(K[:,1,1]<=0):raise ValueError('Invalid source intrinsics')
    ratio=np.median(K[:,1,1]/K[:,0,0])
    K[:,0,0]=focal;K[:,1,1]=focal*ratio
    return K


def observation_intrinsics(observation_K,source_model_K,target_model_K):
    """Preserve resize and padding transforms of each observation grid."""
    return observation_K@np.linalg.inv(source_model_K)@target_model_K


def preserve_wrist_projection(hands,source_K,target_K):
    """Translate each hand rigidly to preserve its observed wrist pixel and depth.

    Original finger pixels and MANO estimates stay separate observations. This
    creates a new initialization, not a full-hand image fitting certificate.
    """
    result=np.asarray(hands,float).copy();wrists=result[:,:,0]
    uvz=np.einsum('tij,thj->thi',source_K,wrists)
    new=np.einsum('tij,thj->thi',np.linalg.inv(target_K),uvz)
    result+= (new-wrists)[:,:,None,:]
    return result


def projection_intrinsics_at(episode,original,times):
    """Use corrected projection K while keeping original observation pixels fixed."""
    if not bool(episode.get('intrinsics_refined',False)):return np.asarray(original)
    source_t=np.asarray(episode['calibration_source_t']);values=np.asarray(episode['calibration_intrinsics'])
    times=np.asarray(times)
    if not np.isfinite(times).all() or times.min()<source_t[0]-1e-8 or times.max()>source_t[-1]+1e-8:
        raise ValueError('Projection timestamps exceed calibrated source support')
    if values.shape!=(len(source_t),3,3) or np.any(np.diff(source_t)<=0):raise ValueError('Invalid calibration timeline')
    return np.array([np.interp(times,source_t,values[:,i,j]) for i in range(3) for j in range(3)]).T.reshape(len(times),3,3)


def feasible_pose_scale(seed,candidate,pairs,minimum):
    """Backtrack toward source poses until all translation baselines are feasible.

    Only needed when a soft least-squares penalty leaves an infeasible result.
    The final image errors are independently re-evaluated after this operation.
    """
    edges=[];invalid=False
    for p in pairs:
        a,b=p['ia'],p['ib'];d=seed[a,:3,3]-seed[b,:3,3];length=np.linalg.norm(d)
        if length<1e-8:continue
        final=candidate[a,:3,3]-candidate[b,:3,3];change=final-d
        edges.append((d,change,length));invalid|=np.linalg.norm(final)<minimum*length
    if not invalid:return 1.
    scale=1.
    for d,change,length in edges:
        aa=change@change;bb=2*d@change;cc=length**2*(1-minimum**2)
        if aa<1e-24:continue
        discriminant=bb*bb-4*aa*cc
        if discriminant<=0:continue
        first=(-bb-np.sqrt(discriminant))/(2*aa)
        if 0<first<scale:scale=first
    return max(0.,scale*(1-1e-6))
