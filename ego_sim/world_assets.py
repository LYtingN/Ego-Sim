"""Build an instance registry from masks and geometry in a shared photo frame.

Instance IDs supplied by image-space trackers are deliberately not trusted as
cross-view identities. Geometric association is provisional and records its
evidence. Exported assets contain observed surfaces, not inferred solid CAD.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .photo_pipeline import write_json
from .scene_diagnostics import sha256


HUMAN_LABELS = {'person', 'hand', 'arm', 'wearer', 'bystander'}


def prediction_masks(prediction, instance_masks, pixel_space='source'):
    masks = np.asarray(instance_masks, bool)
    n, h, w = prediction['depth_z'].shape[:3]
    if masks.ndim != 4 or masks.shape[0] != n:
        raise ValueError('Instance masks must have shape [views, instances, height, width]')
    if pixel_space == 'prediction':
        if masks.shape[2:] != (h,w): raise ValueError('Prediction-space masks have incorrect dimensions')
        return masks.copy()
    if pixel_space != 'source': raise ValueError('Unknown mask pixel space')
    transforms = prediction.get('source_to_prediction_pixels')
    if transforms is None:
        raise ValueError('Source-to-prediction pixel transforms are required for masks')
    out = np.empty((n, masks.shape[1], h, w), bool)
    for i in range(n):
        for j in range(masks.shape[1]):
            out[i, j] = cv2.warpPerspective(masks[i, j].astype(np.uint8), transforms[i], (w, h),
                                           flags=cv2.INTER_NEAREST).astype(bool)
    return out


def associate(prediction, masks, ids, prompts, maximum_distance=.18, ambiguity_margin=.04):
    """Associate static photo instances; never merge two detections in one view."""
    groups = []
    valid = prediction['mask'][..., 0].astype(bool)
    for view, definition in enumerate(prompts['views']):
        for item in definition['instances']:
            label = item['label']
            if label in HUMAN_LABELS or item.get('absent'): continue
            mask = masks[view, ids.index(item['id'])] & valid[view]
            xyz = prediction['pts3d'][view][mask]
            xyz = xyz[np.isfinite(xyz).all(1)]
            if len(xyz) < 30: continue
            xyz = xyz[::max(1, len(xyz) // 1200)]
            center = np.median(xyz, axis=0)
            extent = max(float(np.linalg.norm(np.quantile(xyz, .95, axis=0)
                                             - np.quantile(xyz, .05, axis=0))), 1e-6)
            candidates = []
            for index, group in enumerate(groups):
                if group['label'] != label or view in group['views']: continue
                old = np.concatenate(group['clouds'])
                old_center = np.median(old, axis=0)
                scale = max(extent, group['extent'])
                if np.linalg.norm(center - old_center) > scale: continue
                # Bidirectional distance prevents a tiny fragment from absorbing a whole object.
                distance = max(float(np.median(cKDTree(old).query(xyz)[0])),
                               float(np.median(cKDTree(xyz).query(old)[0]))) / scale
                if distance <= maximum_distance: candidates.append((distance, index))
            candidates.sort()
            ambiguous = len(candidates) > 1 and candidates[1][0] - candidates[0][0] < ambiguity_margin
            if candidates and not ambiguous:
                distance, index = candidates[0]
                group = groups[index]
            else:
                group = {'id': f'asset_{len(groups):04d}', 'label': label, 'views': [],
                         'masks': [], 'clouds': [], 'extent': extent, 'association': []}
                groups.append(group)
                distance = None
            group['views'].append(view); group['masks'].append(mask); group['clouds'].append(xyz)
            group['extent'] = max(extent, group['extent'])
            group['association'].append({'view': view, 'detection_id': item['id'],
                                         'normalized_distance': distance, 'ambiguous_new_instance': ambiguous})
    return groups


def surface_faces(surface, prediction, masks, minimum_fraction=.6):
    centers = surface['bg_xyz'][surface['bg_tri']].mean(axis=1)
    n, h, w = prediction['depth_z'].shape[:3]
    support, contradict = np.zeros(len(centers), int), np.zeros(len(centers), int)
    for i in range(n):
        if not masks[i].any(): continue
        camera = prediction['camera_poses'][i]
        local = (centers - camera[:3, 3]) @ camera[:3, :3]
        proj = local @ prediction['intrinsics'][i].T
        finite = np.isfinite(proj).all(1) & (local[:, 2] > 1e-5)
        uv = np.zeros((len(centers), 2), int)
        uv[finite] = np.rint(proj[finite, :2] / proj[finite, 2:3]).astype(int)
        inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ids = np.flatnonzero(inside)
        x, y = uv[ids].T
        depth = prediction['depth_z'][i, y, x, 0]
        good = prediction['mask'][i, y, x, 0].astype(bool) & (abs(local[ids, 2] - depth) < .03 + .03 * depth)
        ids, x, y = ids[good], x[good], y[good]
        support[ids] += masks[i, y, x]
        contradict[ids] += ~masks[i, y, x]
    keep = (support > 0) & (support / np.maximum(1, support + contradict) >= minimum_fraction)
    return keep


def build_assets(output, prediction, surface_path, masks_path, prompts_path, feature_map=None):
    """Consume explicit observations; keep source association and geometry uncertainty."""
    with np.load(masks_path, allow_pickle=False) as source:
        ids = source['ids'].tolist()
        masks = prediction_masks(prediction, source['masks'], str(source.get('pixel_space', 'source')))
    prompts = json.loads(Path(prompts_path).read_text())
    if len(prompts['views']) != len(masks): raise ValueError('Prompt view count differs from predictions')
    groups = associate(prediction, masks, ids, prompts)
    with np.load(surface_path, allow_pickle=False) as source:
        surface = {key: source[key] for key in ('bg_xyz', 'bg_tri')}
    assets = []
    all_masks = masks.any(axis=1)
    for group in groups:
        combined = np.zeros_like(all_masks)
        for view, mask in zip(group['views'], group['masks']): combined[view] |= mask
        selected = surface_faces(surface, prediction, combined)
        faces = surface['bg_tri'][selected]
        if len(faces) < 4:
            assets.append({'id': group['id'], 'label': group['label'], 'status': 'insufficient_surface',
                           'association': group['association'], 'views': group['views']})
            continue
        vertex_ids, remapped = np.unique(faces, return_inverse=True)
        center = np.median(np.concatenate(group['clouds']), axis=0)
        vertices = surface['bg_xyz'][vertex_ids] - center
        local = Path('assets') / group['id']
        folder = output / local
        folder.mkdir(parents=True)
        np.savez_compressed(folder / 'mesh-v000.npz', vertices=vertices, faces=remapped.reshape(-1, 3))
        views = group['views']
        poses = np.tile(np.eye(4), (len(views), 1, 1)); poses[:, :3, 3] = center
        # Pixels belonging to other segmented objects are not assumed to expose this object.
        visible = prediction['mask'][views, ..., 0].astype(bool) & ~(all_masks[views] & ~combined[views])
        np.savez_compressed(folder / 'observations.npz', masks=combined[views], valid=visible,
                            intrinsics=prediction['intrinsics'][views],
                            camera_to_world=prediction['camera_poses'][views], object_to_world=poses,
                            view_ids=np.asarray(views), capture_ids=np.asarray(['photos'] * len(views)))
        asset = {'id': group['id'], 'label': group['label'], 'revision': 0,
                 'mesh': str(local / 'mesh-v000.npz'), 'observations': str(local / 'observations.npz'),
                 'mesh_sha256': sha256(folder / 'mesh-v000.npz'),
                 'observations_sha256': sha256(folder / 'observations.npz'),
                 'views': views, 'association': group['association'], 'status': 'observed_surface',
                 'identity_status': 'provisional_geometry_association',
                 'geometry_status': 'partial_observed_surface', 'collision_ready': False,
                 'default_object_to_world': poses[0].tolist(),
                 'faces': len(faces), 'source': str(Path(surface_path).resolve())}
        if feature_map is not None:
            feature_keep = np.zeros(len(feature_map['points']), bool)
            for view in views:
                indices = np.flatnonzero(feature_map['view_ids'] == view)
                xy = np.rint(feature_map['pixels'][indices]).astype(int)
                feature_keep[indices] = combined[view, xy[:, 1], xy[:, 0]]
            if feature_keep.sum() >= 20:
                object_map = {key: value[feature_keep].copy() for key, value in feature_map.items()}
                object_map['points'] -= center
                np.savez_compressed(folder / 'features.npz', **object_map)
                asset['features'] = str(local / 'features.npz')
                asset['features_sha256'] = sha256(folder / 'features.npz')
        assets.append(asset)
    record = {'schema': 'ego_sim.shared_assets.v1', 'assets': assets,
              'association_scope': 'static photo capture only; episode identities require additional evidence',
              'source_masks_sha256': sha256(masks_path), 'source_prompts_sha256': sha256(prompts_path),
              'training_ready': False}
    (output / 'assets').mkdir(exist_ok=True)
    write_json(output / 'assets/registry.json', record)
    return record
