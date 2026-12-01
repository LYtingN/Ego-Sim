"""Small PyTorch adapter of ContactOpt's DiffContact capsule model.

Derived from facebookresearch/ContactOpt/contactopt/diffcontact.py (MIT).
Copyright (c) Facebook, Inc. and its affiliates.
See licenses/ContactOpt/LICENSE. This adapter does not load DeepContact.
Closest surface correspondences are provided explicitly, so PyTorch3D is not
required. The caller must independently enforce signed mesh penetration limits.
"""
import torch


def capsule_contact(points, surface, normals, radius=.001, top=.0005, bottom=-.0015):
    if radius <= 0 or top <= bottom:
        raise ValueError('Positive radius and distinct ordered capsule endpoints required')
    end = surface + normals * top
    axis = normals * (bottom - top)
    delta = points - end
    fraction = ((delta * axis).sum(-1) / axis.square().sum(-1).clamp_min(1e-16)).clamp(0, 1)
    distance = torch.linalg.vector_norm(delta - fraction[..., None] * axis, dim=-1) / radius
    return (1 / (distance + .0001)).clamp(0, 1)
