"""Resolve partially visible tabletop pose ambiguity with stationary prop evidence.

Table outlines remain fixed world constraints throughout the joint fit. One
complete prop observation is excluded: its camera is predicted from neighboring
training corrections and refined against table edges only.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from .interaction_can import residual_shape
from .primitive_reconstruction import cylinder
from .support_registration import table_evidence,fit_camera,static_residual,outline_samples,overlap


def camera_at_observation(row,polygons):
    h,w=row['rgb'].shape[:2];scale=384/w;H=round(h*scale);pad=(224-H)//2
    rgb=np.pad(cv2.resize(row['rgb'],(384,H)),((pad,224-H-pad),(0,0),(0,0)))
    A=np.array([[scale,0,(scale-1)/2],[0,scale,pad+(scale-1)/2],[0,0,1.]])
    evidence=table_evidence(rgb,profile=row.get('static_profile'));K=A@row['K'];C,report=fit_camera(polygons,row['camera'],K,evidence)
    return C,K,evidence,report


def bundle_stationary(rows,indices,radius,height,polygons,assets):
    from .refine_placement import mask_iou,containing_table
    observations=[]
    for i in indices:
        C,K,e,score=camera_at_observation(rows[i],polygons)
        observations.append(dict(index=i,camera=C,K=K,evidence=e,score=score))
    held=len(indices)//2;training=[j for j in range(len(indices)) if j!=held]
    if len(training)<2:return dict(accepted=False,indices=indices,reason='Need training observations and an independent temporal check')
    initial=np.median([rows[indices[j]]['pose'][:2,3] for j in training],axis=0);base=cylinder(radius,height);dense=outline_samples(polygons)
    def camera(j,x):
        C=observations[j]['camera'].copy();C[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix()@C[:3,:3];C[:3,3]+=x[3:];return C
    def block(j,xy,x):
        C=camera(j,x);o=observations[j];row={**rows[o['index']],'camera':C}
        return np.r_[static_residual(polygons,C,o['K'],o['evidence'],dense)/2,
                     residual_shape(row,base+[*xy,height/2]),x[:3]/.06,x[3:]/.08]
    def residual(x):return np.concatenate([block(j,x[:2],x[2+6*n:8+6*n]) for n,j in enumerate(training)])
    x0=np.r_[initial,np.zeros(len(training)*6)]
    def jacobian(x):
        # OpenCV silhouette hulls use float32. Relative finite differences at a
        # zero camera increment are too small and falsely yield zero gradients.
        step=1e-4;eye=np.eye(len(x))*step
        return np.column_stack([(residual(x+d)-residual(x-d))/(2*step) for d in eye])
    bound=np.r_[[.4,.4],np.tile([.35,.35,.35,.35,.35,.35],len(training))]
    result=least_squares(residual,x0,jac=jacobian,x_scale='jac',bounds=(x0-bound,x0+bound),loss='soft_l1',f_scale=2.,
                         max_nfev=100,ftol=1e-5)
    pose=np.eye(4);pose[:3,3]=[*result.x[:2],height/2]
    corrections=[];times=[];new_cameras={}
    for n,j in enumerate(training):
        C=camera(j,result.x[2+6*n:8+6*n]);new_cameras[j]=C
        corrections.append(C@np.linalg.inv(observations[j]['camera']));times.append(rows[indices[j]]['time'])
    corrections=np.array(corrections);time=rows[indices[held]]['time']
    D=np.eye(4);D[:3,:3]=Slerp(times,Rotation.from_matrix(corrections[:,:3,:3]))(time).as_matrix()
    D[:3,3]=[np.interp(time,times,corrections[:,k,3]) for k in range(3)]
    o=observations[held];seed=D@o['camera']
    new_cameras[held],_=fit_camera(polygons,seed,o['K'],o['evidence'],rotation_prior=.015,translation_prior=.025)
    scores=[];static_scores=[];updates=[]
    for j,i in enumerate(indices):
        C=new_cameras[j];o=observations[j]
        scores.append(mask_iou({**rows[i],'camera':C},pose,radius,height))
        static_scores.append(overlap(polygons,C,o['K'],o['evidence']))
        updates.append(dict(time=rows[i]['time'],camera_before=rows[i]['camera'].tolist(),camera_after=C.tolist()))
    table,margin=containing_table(pose[:3,3],radius,assets)
    accepted=bool(table and np.median([scores[j] for j in training])>.78 and scores[held]>.65
                  and np.median(static_scores)>.90 and min(static_scores)>.80)
    if accepted:
        for j,i in enumerate(indices):
            rows[i]['pose_before_stationary_fit']=rows[i]['pose'].copy();rows[i]['pose']=pose.copy();rows[i]['camera']=new_cameras[j]
    return dict(accepted=accepted,indices=indices,times=[rows[i]['time'] for i in indices],position=pose[:3,3].tolist(),
        table=table,edge_clearance_model_m=margin,training_indices=[indices[j] for j in training],held_out_index=indices[held],
        silhouette_iou=scores,held_out_iou=scores[held],static_iou=static_scores,stationary_support_prior=True,
        camera_fitted_to_object=True,held_out_camera_uses_object_mask=False,static_world_constraints_retained=True,
        nearest_support_snap=False,metric_ground_truth=False,camera_updates=updates,evaluations=result.nfev)
