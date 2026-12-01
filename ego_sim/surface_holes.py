"""Bounded planar inner-hole triangulation with image-depth rejection tests."""

from collections import Counter, defaultdict

import numpy as np


def boundary_loops(faces):
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owners = np.tile(np.arange(len(faces)), 3)
    _, first, counts = np.unique(np.sort(directed, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = first[counts == 1]
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for edge in boundary:
        a, b = map(int, directed[edge])
        outgoing[a].append((b, int(owners[edge])))
        incoming[b].append(a)
    visited = set()
    for start in outgoing:
        if start in visited:
            continue
        loop, adjacent, current = [], [], start
        while current not in visited and len(outgoing.get(current, ())) == 1 and len(incoming.get(current, ())) == 1:
            visited.add(current)
            loop.append(current)
            current, owner = outgoing[current][0]
            adjacent.append(owner)
        if current == start and len(loop) >= 3:
            yield np.asarray(loop), np.asarray(adjacent)


def cross2(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def triangulate_polygon(points):
    """Ear clipping for a simple concave polygon; preserve input winding."""
    signed = float(cross2(points, np.roll(points, -1, axis=0)).sum())
    if abs(signed) < 1e-12:
        return None
    sign = np.sign(signed)
    remaining, result = list(range(len(points))), []
    while len(remaining) > 3:
        for j in range(len(remaining)):
            a, b, c = remaining[j-1], remaining[j], remaining[(j+1) % len(remaining)]
            A, B, C = points[[a, b, c]]
            if sign * cross2(B-A, C-A) <= 1e-12:
                continue
            others = [i for i in remaining if i not in (a, b, c)]
            P = points[others]
            inside = ((sign*cross2(B-A, P-A) >= -1e-12)
                      & (sign*cross2(C-B, P-B) >= -1e-12)
                      & (sign*cross2(A-C, P-C) >= -1e-12))
            if inside.any():
                continue
            result.append([a, b, c])
            remaining.pop(j)
            break
        else:
            return None
    result.append(remaining)
    return np.asarray(result, dtype=np.int64)


def fill_local_holes(vertices, faces, inspect, max_diameter=.15, max_edges=64, planarity_ratio=.05):
    """Fill small inner boundaries only; reject patches in observed free space.

The support mesh must have consistently oriented faces. External sheet borders
are excluded by comparing the loop area vector to incident face normals.
"""
    report = Counter()
    added = []
    if max_diameter == 0:
        return np.empty((0, 3), dtype=np.int64), {'disabled': True}
    tri = vertices[faces]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    for loop, adjacent in boundary_loops(faces):
        report['closed_boundary_loops'] += 1
        if len(loop) > max_edges:
            report['too_many_edges'] += 1
            continue
        points = vertices[loop]
        diameter = np.linalg.norm(points[:, None]-points[None, :], axis=-1).max()
        if diameter > max_diameter or diameter < 1e-8:
            report['size_rejected'] += 1
            continue
        center = points.mean(0)
        relative = points - center
        _, _, basis = np.linalg.svd(relative, full_matrices=False)
        deviation = np.max(np.abs(relative @ basis[2]))
        if deviation > planarity_ratio*diameter:
            report['nonplanar'] += 1
            continue
        area_vector = np.cross(relative, np.roll(relative, -1, axis=0)).sum(0)
        normal = normals[adjacent].sum(0)
        if np.dot(area_vector, normal) >= -1e-14:
            report['external_or_ambiguous_boundary'] += 1
            continue
        # Reversing the directed hole boundary produces manifold face winding.
        loop = loop[::-1]
        projected = (vertices[loop] - center) @ basis[:2].T
        indices = triangulate_polygon(projected)
        if indices is None:
            report['triangulation_rejected'] += 1
            continue
        candidate = loop[indices]
        xyz = vertices[candidate]
        samples = np.concatenate([xyz.mean(1)[:, None], (xyz+np.roll(xyz, 1, axis=1))*.5], axis=1)
        evidence = inspect(samples)
        # Even a single valid ray into free space contradicts an inferred cap.
        if np.any(evidence['conflict'] > 0) or np.any(evidence['in_image'] == 0):
            report['depth_or_visibility_rejected'] += 1
            continue
        added.append(candidate)
        report['filled_loops'] += 1
        report['inferred_triangles'] += len(candidate)
    return (np.concatenate(added) if added else np.empty((0, 3), dtype=np.int64)), dict(report)
