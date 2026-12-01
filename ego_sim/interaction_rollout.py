"""Audit whether recovered fingertips reproduce a reference manipulation in mjlab.

The object is initialized once. There are no root-pose updates, welds, attachment
constraints or external object forces during the rollout. Reference object poses
are used only for scoring, never as actions. The input hands are not optimized.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .photo_pipeline import write_json


def fingertip_targets(times,hands,query,park,tip_indices=(4,8,12,16,20)):
    """Interpolate only consecutive visible observations; do not bridge missing hands."""
    tips=hands[:,:,tip_indices,:].reshape(len(times),10,3)
    right=np.clip(np.searchsorted(times,query,side='right'),1,len(times)-1);left=right-1
    alpha=np.clip((query-times[left])/(times[right]-times[left]),0,1)
    good=np.isfinite(tips[left]).all(2)&np.isfinite(tips[right]).all(2)
    values=(1-alpha[:,None,None])*tips[left]+alpha[:,None,None]*tips[right]
    return np.where(good[:,:,None],values,np.asarray(park))


def run(folder):
    from .simulate import RigidEpisode
    from .scene import PARK
    demo=RigidEpisode(folder)
    try:
        e=demo.episode;t=e['t'];steps=round((t[-1]-t[0])/demo.dt)
        query=t[0]+np.arange(steps+1)*demo.dt
        targets=fingertip_targets(t,e['hands'],query,PARK)
        sample_steps=np.rint((t-t[0])/demo.dt).astype(int)
        positions=[];qpos=[];sample=0;aborted=None
        for step in range(steps+1):
            while sample<len(t) and step>=sample_steps[sample]:
                demo.sim.forward();position=demo.observation();positions.append(position)
                qpos.append(demo.sim.data.qpos[0].cpu().numpy().copy());sample+=1
                if sample%20==0:print(f'Native dynamics {sample}/{len(t)}',flush=True)
            if step==steps:break
            demo.tip_targets=targets[step];demo.step()
            if positions and (not np.isfinite(positions[-1]).all() or np.linalg.norm(positions[-1])>100):
                aborted='nonfinite or escaped simulation state';break
        positions=np.asarray(positions);reference=e['object'][:len(positions),:3,3];valid=np.isfinite(reference).all(1)
        error=np.linalg.norm(positions-reference,axis=1)
        initial=positions[0];ref_lift=float(np.nanmax(reference[:,2])-reference[0,2])
        actual_lift=float(positions[:,2].max()-initial[2]);lifted=reference[:,2]>reference[0,2]+max(.04,ref_lift*.3)
        tracking=float(np.sqrt(np.mean(error[valid]**2)));final_error=float(error[-1])
        held_error=float(np.sqrt(np.mean(error[lifted]**2))) if lifted.any() else None
        passed=bool(aborted is None and len(positions)==len(t) and ref_lift>.04 and actual_lift>.5*ref_lift
                    and held_error is not None and held_error<.05 and final_error<.05)
        result={'engine':'native mjlab env.step / MuJoCo Warp CPU','scope':'unmodified recovered fingertip trajectories',
                'pass':passed,'reference_peak_lift_model_m':ref_lift,'actual_peak_lift_model_m':actual_lift,
                'trajectory_rms_model_m':tracking,'held_interval_rms_model_m':held_error,'final_error_model_m':final_error,
                'frames':len(positions),'requested_frames':len(t),'aborted':aborted,
                'object_pose_overrides_during_rollout':False,'object_attachment_constraints':False,
                'external_object_forces':False,'fingertips_interpolated_at_physics_rate':True,
                'scale_measured':False,'accurate_scene_placement_validated':False,
                'reference_is_ground_truth':False,'pass_threshold_model_m':.05}
        np.savez_compressed(folder/'grasp-rollout.npz',t=t[:len(positions)],reference=reference,
                            simulated=positions,qpos=qpos,error=error)
        write_json(folder/'grasp-rollout.json',result);print(json.dumps(result),flush=True)
        return result
    finally:demo.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    run(p.parse_args().run)
