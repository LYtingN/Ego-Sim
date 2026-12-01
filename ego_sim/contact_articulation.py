"""Shared differentiable MANO geometry for the full-hand contact optimizer."""
import numpy as np

from .interaction_hands import OPENPOSE, TIPS


def rotation_matrix(vector):
    import torch
    x,y,z=vector.unbind(-1);zero=torch.zeros_like(x)
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(*vector.shape[:-1],3,3)
    angle=torch.linalg.vector_norm(vector,dim=-1)[...,None,None]
    eye=torch.eye(3,device=vector.device,dtype=vector.dtype)
    return eye+torch.sinc(angle/torch.pi)*skew+.5*torch.sinc(angle/(2*torch.pi))**2*(skew@skew)


def mano_world(layer, rotations, betas, wrists, scale, side):
    import torch
    mirror=torch.diag(torch.tensor([-1.,1.,1.],dtype=rotations.dtype,device=rotations.device))
    r=mirror@rotations@mirror if side==0 else rotations
    p=layer(global_orient=r[:,:1],hand_pose=r[:,1:],betas=betas)
    vertices=p.vertices;joints=torch.cat([p.joints,vertices[:,TIPS]],dim=1)[:,OPENPOSE]
    if side==0:vertices=vertices@mirror;joints=joints@mirror
    root=joints[:,:1]
    return (joints-root)*scale+wrists[:,None],(vertices-root)*scale+wrists[:,None]



def finger_regions(vertices, joints):
    """Stable per-pose skin partition, fixed before optimization."""
    closest = np.argmin(np.sum((vertices[:, None]-joints[None])**2, axis=-1), axis=1)
    return (closest >= 1) & (closest <= 4), closest >= 5
