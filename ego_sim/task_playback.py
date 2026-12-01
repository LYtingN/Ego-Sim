"""Continuous pose sampling for task-space playback and independent checking."""
import numpy as np
from scipy.spatial.transform import Rotation
from .task_trajectory import PoseCurve


class TaskPlayback:
    def __init__(self,bundle):
        self.bundle=bundle;self.times=np.asarray(bundle['source_time_s'],float)
        gap=float(np.max(np.diff(self.times)))*1.01
        self.curves={name:PoseCurve(self.times,bundle[name+'_position'],bundle[name+'_quat_wxyz'],bundle[name+'_valid'],gap)
            for name in ['task','object']}

    def sample(self,times):
        query=np.asarray(times,float);result={}
        for name,curve in self.curves.items():
            p,q,valid=curve.sample(query);result.update({name+'_position':p,name+'_quat_wxyz':q,name+'_valid':valid})
        right=np.clip(np.searchsorted(self.times,query),0,len(self.times)-1);left=np.maximum(right-1,0)
        exact=np.isclose(self.times[right],query,atol=1e-10,rtol=0.);left[exact]=right[exact]
        result['contact_certain']=self.bundle['contact_certain'][left]&self.bundle['contact_certain'][right]
        result.update(source_time_s=query,playback_time_s=np.interp(query,self.times,self.bundle['playback_time_s']),
            task_rotation_in_object_wxyz=self.bundle['task_rotation_in_object_wxyz'])
        if 'wrist_to_task_in_palm_m' in self.bundle:
            valid=result['task_valid'];wrist=np.full_like(result['task_position'],np.nan)
            wrist[valid]=result['task_position'][valid]-Rotation.from_quat(result['task_quat_wxyz'][valid],scalar_first=True).apply(self.bundle['wrist_to_task_in_palm_m'])
            result['planned_wrist_position']=wrist
        return result
