"""Conservative RGB-D odometry and photo anchoring for multiple ego episodes.

Depth is learned, not measured. Each failed temporal link starts a new component;
components are never joined by interpolation. Photo matches independently anchor
components and diagnose drift. Single-anchor paths remain unverified for drift.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .scene_diagnostics import read_npz
from .shared_world import snapshot, verify_world
from .video_depth import camera_points
from .world_assets import prediction_masks
from .world_registration import RegistrationConfig, build_map, match_map, solve_camera


def depth_scale(points, pixels, pose, K, depth, valid, minimum=18, max_relative_mad=.2):
    """Align predicted depth to geometrically matched static landmarks."""
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    proj = local @ K.T
    xy = np.rint(pixels).astype(int)
    h, w = depth.shape
    good = (local[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    good &= np.linalg.norm(proj[:, :2] / np.maximum(proj[:, 2:3], 1e-9) - pixels, axis=1) <= 6.
    ids = np.flatnonzero(good); x, y = xy[ids].T
    ids = ids[valid[y, x] & (depth[y, x] > 0)]
    if len(ids) < minimum: return None, {'accepted': False, 'reason': 'insufficient_static_depth_anchors', 'points': len(ids)}
    x, y = xy[ids].T
    ratios = local[ids, 2] / depth[y, x]
    scale = float(np.median(ratios)); mad = float(np.median(np.abs(ratios-scale))/scale)
    accepted = bool(np.isfinite(scale) and scale > 0 and mad <= max_relative_mad)
    return (scale if accepted else None), {'accepted': accepted, 'points': len(ids), 'scale': scale,
                                          'relative_mad': mad, 'reason': 'depth_consistent' if accepted else 'inconsistent_depth_scale'}


def frame_map(rgb, depth, valid, K, pose, scale, config):
    points = camera_points(depth * scale, K) @ pose[:3, :3].T + pose[:3, 3]
    return build_map({'pts3d': points[None], 'depth_z': depth[None, ..., None],
                      'mask': valid[None, ..., None], 'img_no_norm': rgb[None]/255.}, config=config)


def track_interval(video, start, end, rgb, valid, depth, K, pose, scale):
    """Track static depth landmarks through every intervening decoded frame."""
    if end <= start: raise ValueError('Optical-flow interval must advance source time')
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8))*255
    uv = cv2.goodFeaturesToTrack(gray, 2000, .003, 6, mask=mask, blockSize=7)
    if uv is None: return np.empty((0,3)), np.empty((0,2)), {'seeds': 0, 'survived': 0}
    seed_count = len(uv)
    xy = uv[:,0]; z = cv2.remap(depth.astype(np.float32), xy[:,0:1], xy[:,1:2], cv2.INTER_LINEAR).ravel()
    points = (np.column_stack([xy, np.ones(len(xy))]) @ np.linalg.inv(K).T) * (z*scale)[:,None]
    points = points @ pose[:3,:3].T + pose[:3,3]
    cap = cv2.VideoCapture(str(video)); h,w = gray.shape
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start+1))
        for index in range(start+1, end+1):
            ok, bgr = cap.read()
            if not ok: raise ValueError(f'Cannot decode intermediate source frame {index}')
            if len(uv) < 6: break
            current = cv2.cvtColor(cv2.resize(bgr,(w,h),interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            forward, good, error = cv2.calcOpticalFlowPyrLK(gray, current, uv, None, winSize=(25,25), maxLevel=3)
            backward, back_good, _ = cv2.calcOpticalFlowPyrLK(current, gray, forward, None, winSize=(25,25), maxLevel=3)
            keep = (good.ravel()>0)&(back_good.ravel()>0)&(error.ravel()<30)
            keep &= np.linalg.norm((uv-backward)[:,0],axis=1)<1.
            keep &= (forward[:,0,0]>=0)&(forward[:,0,0]<w)&(forward[:,0,1]>=0)&(forward[:,0,1]<h)
            points = points[keep]; uv = forward[keep]; gray = current
        if index != end and len(uv) >= 6: raise ValueError('Incomplete flow interval')
    finally:
        cap.release()
    # No extrapolation for tracks lost before the requested endpoint.
    if index != end: points,uv = np.empty((0,3)),np.empty((0,1,2))
    return points, uv[:,0], {'seeds': seed_count, 'survived': len(uv), 'decoded_interval': [start,end],
                            'method': 'forward/backward Lucas-Kanade through original intermediate frames'}


def anchor_similarity(local_pose, photo_pose, scale):
    R = photo_pose[:3, :3] @ local_pose[:3, :3].T
    t = photo_pose[:3, 3] - scale * R @ local_pose[:3, 3]
    return R, t


def transform_poses(poses, R, t, scale):
    result = poses.copy()
    result[:, :3, :3] = R @ poses[:, :3, :3]
    result[:, :3, 3] = scale * (poses[:, :3, 3] @ R.T) + t
    return result


def photo_map(world, config):
    state = verify_world(world)
    inputs = json.loads((world/'inputs.json').read_text())
    photo = Path(inputs['photo_run'])
    pred = read_npz(photo/'predictions.npz')
    pred['source_to_prediction_pixels'] = np.array(state['source_to_prediction_pixels'])
    rows = json.loads((photo/'inputs.json').read_text())
    images = [cv2.cvtColor(cv2.imread(row['source']), cv2.COLOR_BGR2RGB) for row in rows]
    raw = read_npz(inputs['instance_masks'])
    excluded = prediction_masks(pred, raw['masks'], str(raw.get('pixel_space', 'source'))).any(1)
    return build_map(pred, excluded, config, images)


def reconstruct(world, observations, output):
    world, observations, output = Path(world).resolve(), Path(observations).resolve(), Path(output).resolve()
    manifest = json.loads((observations/'observations.json').read_text())
    state = verify_world(world)
    if manifest['status'] != 'complete' or manifest['scene_id'] != state['scene_id']:
        raise ValueError('Require complete observations from the same physical scene')
    config = RegistrationConfig(**state['registration'])
    pair_config = replace(config, min_reference_views=1)
    reference = photo_map(world, config)
    extent = float(np.linalg.norm(np.ptp(reference['points'], axis=0)))
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'photo-map.npz', **reference)
    report = {'schema': 'ego_sim.video_registration.v1', 'scene_id': state['scene_id'],
              'status': 'processing', 'world': str(world), 'observations': str(observations),
              'method': 'static SIFT + held-out PnP, learned RGB-D scale, independent photo anchors',
              'source_sha256': {str(observations/'observations.json'): sha256(observations/'observations.json'),
                                str(world/'world.json'): sha256(world/'world.json')},
              'code_sha256': snapshot(output), 'episodes': [], 'training_ready': False,
              'metric_scale_measured': False, 'photo_map_features': len(reference['points'])}
    write_json(output/'registration.json', report)
    try:
        for episode in manifest['episodes']:
            folder = observations/episode['folder']; dest = output/episode['id']; dest.mkdir()
            for name, digest in episode['files_sha256'].items():
                if sha256(folder/name) != digest: raise ValueError(f'Observation evidence changed: {name}')
            sampling = json.loads((folder/'sampling.json').read_text())
            if sha256(sampling['video']) != sampling['video_sha256']: raise ValueError('Source video changed')
            depth_info = json.loads((folder/'depth/depth.json').read_text())
            if depth_info['status'] != 'complete' or depth_info['sampling_sha256'] != sha256(folder/'sampling.json'):
                raise ValueError('Depth must be complete and correspond to the sampled frames')
            masks = read_npz(folder/'dynamic_masks.npz')['masks'].astype(bool)
            n = len(sampling['rows'])
            if len(depth_info['rows']) != n or len(masks) != n: raise ValueError('Frame counts disagree')
            rgb, depths = [], []
            for row, d in zip(sampling['rows'], depth_info['rows']):
                if sha256(folder/row['image']) != row['sha256'] or sha256(folder/'depth'/d['file']) != d['sha256']:
                    raise ValueError('RGB or depth evidence changed')
                rgb.append(cv2.cvtColor(cv2.imread(str(folder/row['image'])), cv2.COLOR_BGR2RGB))
                depths.append(read_npz(folder/'depth'/d['file']))
            if max(rgb[0].shape[:2]) > config.max_image_size:
                raise ValueError('Observation resolution exceeds registration pixel grid')
            # One fixed-lens estimate per episode; no per-frame focal fitting to
            # pose verification matches. Store raw per-image predictions too.
            raw_K = np.array([d['intrinsics'] for d in depths])
            K = np.median(raw_K, axis=0)
            cameras = np.tile(np.eye(4), (n, 1, 1)); scales = np.ones(n)
            components = np.zeros(n, int); rows = []; anchors = []
            previous_map = None; component = 0
            for i in range(n):
                valid = depths[i]['valid'] & ~masks[i]
                row = {'sample_index': i, 'time_s': sampling['rows'][i]['time_s'], 'temporal': {'reason': 'component_origin'}}
                if previous_map is not None:
                    p, uv, views, evaluated_K, meta = match_map(rgb[i], K, previous_map, pair_config, masks[i])
                    pose, quality = solve_camera(p, uv, evaluated_K, views, meta['evaluation_size'], pair_config)
                    quality['correspondence_backend'] = 'SIFT'
                    if pose is None:
                        sift_quality = quality
                        p, uv, flow = track_interval(sampling['video'], sampling['rows'][i-1]['source_frame'],
                            sampling['rows'][i]['source_frame'], rgb[i-1], depths[i-1]['valid'] & ~masks[i-1],
                            depths[i-1]['depth'], K, cameras[i-1], scales[i-1])
                        xy = np.rint(uv).astype(int)
                        if len(xy):
                            xy[:,0] = np.clip(xy[:,0],0,valid.shape[1]-1); xy[:,1] = np.clip(xy[:,1],0,valid.shape[0]-1)
                            keep = valid[xy[:,1],xy[:,0]]; p,uv = p[keep],uv[keep]
                        pose, quality = solve_camera(p, uv, K, np.zeros(len(p),int), rgb[i].shape[1::-1], pair_config)
                        quality.update(correspondence_backend='intermediate_frame_optical_flow', flow=flow,
                                       sift_attempt=sift_quality)
                    row['temporal'] = quality
                    if pose is not None:
                        scale, scale_report = depth_scale(p, uv, pose, K, depths[i]['depth'], valid)
                        row['temporal']['depth_alignment'] = scale_report
                        if scale is not None and .25 < scale/scales[i-1] < 4.:
                            cameras[i] = pose; scales[i] = scale
                        else:
                            pose = None; row['temporal'].update(accepted=False, reason='depth_scale_rejected')
                    if pose is None: component += 1
                elif i:
                    component += 1
                components[i] = component; row['component'] = component
                try: previous_map = frame_map(rgb[i], depths[i]['depth'], valid, K, cameras[i], scales[i], pair_config)
                except ValueError: previous_map = None
                p, uv, views, evaluated_K, meta = match_map(rgb[i], K, reference, config, masks[i])
                pose, quality = solve_camera(p, uv, evaluated_K, views, meta['evaluation_size'], config)
                row['photo'] = quality
                if pose is not None:
                    scale, scale_report = depth_scale(p, uv, pose, K, depths[i]['depth'], valid)
                    row['photo']['depth_alignment'] = scale_report
                    if scale is not None:
                        anchors.append({'index': i, 'pose': pose, 'scale': scale/scales[i],
                                        'score': quality['inliers']*quality['validation_fraction']})
                rows.append(row)
                print(episode['id'], i, 'component', component, 'photo', quality['accepted'], flush=True)
                write_json(dest/'progress.json', {'rows': rows})
            world_cameras = np.full_like(cameras, np.nan); world_scales = np.full(n, np.nan)
            alignment = []
            for group in np.unique(components):
                ids = np.flatnonzero(components == group)
                candidates = [a for a in anchors if components[a['index']] == group]
                record = {'component': int(group), 'frames': ids.tolist(), 'photo_anchors': len(candidates),
                          'status': 'local_only_no_photo_anchor'}
                if candidates:
                    chosen = max(candidates, key=lambda a: a['score']); j = chosen['index']; s = chosen['scale']
                    R, t = anchor_similarity(cameras[j], chosen['pose'], s)
                    mapped = transform_poses(cameras, R, t, s)
                    errors = []
                    for a in candidates:
                        k = a['index']; rotation = mapped[k, :3, :3].T @ a['pose'][:3, :3]
                        errors.append({'sample_index': k, 'used_for_alignment': k == j,
                                       'position_model_units': float(np.linalg.norm(mapped[k, :3, 3]-a['pose'][:3, 3])),
                                       'rotation_degrees': float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2,-1,1))))})
                    consistent = all(e['position_model_units'] < .05*extent and e['rotation_degrees'] < 10 for e in errors)
                    record.update(anchor_sample=j, scale_to_photo=s, independent_anchor_residuals=errors,
                                  status='photo_anchored_drift_unverified' if len(candidates)==1 else
                                  'photo_anchor_checks_passed' if consistent else 'photo_anchors_disagree')
                    if consistent:
                        world_cameras[ids] = mapped[ids]; world_scales[ids] = scales[ids]*s
                alignment.append(record)
            np.savez_compressed(dest/'camera.npz', t=[r['time_s'] for r in sampling['rows']],
                                source_frame=[r['source_frame'] for r in sampling['rows']],
                                local_camera_to_world=cameras, local_depth_scale=scales, component=components,
                                camera_to_world=world_cameras, depth_scale=world_scales,
                                photo_anchored=np.isfinite(world_cameras).all((1,2)),
                                intrinsics=np.tile(K,(n,1,1)), predicted_intrinsics=raw_K)
            result = {'id': episode['id'], 'sampled_frames': n, 'temporal_components': len(alignment),
                      'photo_anchored_frames': int(np.isfinite(world_cameras).all((1,2)).sum()),
                      'direct_photo_matches': len(anchors), 'alignment': alignment, 'rows': rows,
                      'intrinsics_source': 'per-episode median of MoGe predictions; not measured calibration',
                      'camera_sha256': sha256(dest/'camera.npz'), 'training_ready': False,
                      'depth_sha256': sha256(folder/'depth/depth.json'), 'folder': str(folder)}
            write_json(dest/'episode.json', result); report['episodes'].append({k:v for k,v in result.items() if k!='rows'})
            write_json(output/'registration.json', report)
        report['status'] = 'complete_with_quality_reports'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}'); raise
    finally:
        write_json(output/'registration.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('world', type=Path); p.add_argument('observations', type=Path); p.add_argument('output', type=Path)
    args = p.parse_args(); reconstruct(args.world, args.observations, args.output)
