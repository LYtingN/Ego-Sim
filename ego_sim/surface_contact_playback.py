"""One sampling contract for full-hand reference playback and validation."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def rotation_midpoints(rotations):
    """Differentiable shortest-arc midpoints, matching the native Slerp path.

    Select the largest quaternion component to avoid division near zero or pi.
    Branch selection is discrete; gradients within each rotation chart remain
    connected to both endpoint matrices. At exactly pi either arc is ambiguous.
    """
    import torch
    relative=rotations[:-1].transpose(-1,-2)@rotations[1:]
    a,b,c=relative.unbind(-2)
    d=torch.stack([1+a[...,0]+b[...,1]+c[...,2],
                   1+a[...,0]-b[...,1]-c[...,2],
                   1-a[...,0]+b[...,1]-c[...,2],
                   1-a[...,0]-b[...,1]+c[...,2]],-1)
    candidates=torch.stack([
        torch.stack([d[...,0],c[...,1]-b[...,2],a[...,2]-c[...,0],b[...,0]-a[...,1]],-1),
        torch.stack([c[...,1]-b[...,2],d[...,1],a[...,1]+b[...,0],a[...,2]+c[...,0]],-1),
        torch.stack([a[...,2]-c[...,0],a[...,1]+b[...,0],d[...,2],b[...,2]+c[...,1]],-1),
        torch.stack([b[...,0]-a[...,1],a[...,2]+c[...,0],b[...,2]+c[...,1],d[...,3]],-1)],-2)
    candidates=candidates/(2*d.clamp_min(torch.finfo(d.dtype).eps).sqrt()[...,None])
    index=d.argmax(-1)
    q=candidates.gather(-2,index[...,None,None].expand(*index.shape,1,4)).squeeze(-2)
    q=torch.nn.functional.normalize(q,dim=-1)
    q=torch.where(q[...,:1]<0,-q,q)
    half=torch.nn.functional.normalize(q+q.new_tensor([1.,0.,0.,0.]),dim=-1)
    w,x,y,z=half.unbind(-1);zero=torch.zeros_like(w)
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(*w.shape,3,3)
    eye=torch.eye(3,dtype=rotations.dtype,device=rotations.device)
    return rotations[:-1]@(eye+2*w[...,None,None]*skew+2*(skew@skew))


def collision_samples(vertices,object_position,object_rotation):
    """Knots followed by their playback midpoints, without adding fitted DOFs."""
    import torch
    v=torch.cat([vertices,(vertices[:-1]+vertices[1:])/2])
    p=torch.cat([object_position,(object_position[:-1]+object_position[1:])/2])
    r=torch.cat([object_rotation,rotation_midpoints(object_rotation)])
    return v,p,r


class SurfaceContactPlayback:
    def __init__(self, bundle):
        self.bundle=bundle;self.times=np.asarray(bundle['t'])
        if len(self.times)<2 or np.any(np.diff(self.times)<=0):raise ValueError('Increasing surface trajectory timestamps required')
        self.rotation=Slerp(self.times,Rotation.from_matrix(bundle['object_rotation']))

    def sample(self,times):
        q=np.asarray(times,float)
        if (q<self.times[0]-1e-7).any() or (q>self.times[-1]+1e-7).any():raise ValueError('No surface trajectory extrapolation')
        q=np.clip(q,self.times[0],self.times[-1])
        right=np.clip(np.searchsorted(self.times,q),1,len(self.times)-1);left=right-1
        a=(q-self.times[left])/(self.times[right]-self.times[left]);out={}
        for key in ['joints','vertices','wrist','object_position']:
            data=self.bundle[key];w=a.reshape((len(q),)+(1,)*(data.ndim-1))
            out[key]=data[left]*(1-w)+data[right]*w
        contact=self.bundle['contact'][left]&self.bundle['contact'][right]
        exact=np.isclose(q,self.times[right],atol=1e-10,rtol=0.)
        contact[exact]=self.bundle['contact'][right[exact]]
        out.update(t=q,object_rotation=self.rotation(q).as_matrix(),contact=contact)
        return out


def comparison_states(bundle,times):
    """Return the actual optimizer initialization and result at identical times."""
    result=SurfaceContactPlayback(bundle).sample(times)
    original=dict(bundle)
    for key in ['joints','vertices']:
        original[key]=bundle['original_'+key]
    original['wrist']=original['joints'][:,0]
    original['object_position']=bundle['object_original_position']
    original['object_rotation']=bundle.get('object_original_rotation',bundle['object_rotation'])
    return SurfaceContactPlayback(original).sample(times),result
