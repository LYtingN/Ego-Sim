"""Shared photo scene + independently timed task videos.

The map, reusable object assets and per-episode state have separate lifetimes.
RGB localization and object tracks are estimates; missing observations remain
missing. This baseline does not claim collision-ready geometry or policy data.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from .photo_pipeline import write_json
from .scene_diagnostics import sha256, read_npz
from .photo_validation import validate_predictions
from .world_registration import RegistrationConfig, build_map, camera_matrix, localize, resize_camera


SCHEMA = 'ego_sim.shared_world.v1'


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
        raise ValueError('Scene and episode IDs must be simple nonempty identifiers')
    return value


def resolve_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA: raise ValueError(f'Expected schema {SCHEMA}')
    identifier(manifest['scene_id'])
    for key in ('photo_run', 'surface', 'instance_masks', 'detections'):
        if manifest.get(key): manifest[key] = str((path.parent / manifest[key]).resolve())
    RegistrationConfig(**manifest.get('registration', {})).validate()
    episodes = manifest.get('episodes', [])
    names = [identifier(e['id']) for e in episodes]
    if len(names) != len(set(names)): raise ValueError('Duplicate episode ID')
    for episode in episodes:
        if not episode.get('task', '').strip(): raise ValueError('Each episode requires a task description')
        if episode.get('scene_id', manifest['scene_id']) != manifest['scene_id']:
            raise ValueError('Different physical scenes require different shared worlds')
        episode['video'] = str((path.parent / episode['video']).resolve())
        for key in ('intrinsics_file', 'exclusion_masks'):
            if episode.get(key): episode[key] = str((path.parent / episode[key]).resolve())
    manifest['episodes'] = episodes
    return manifest


def snapshot(output):
    root = Path(__file__).resolve().parent
    hashes = {}
    for p in sorted(root.glob('*.py')):
        dst = output / 'source-snapshot/ego_sim' / p.name
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
        hashes[p.name] = sha256(p)
    return hashes


def verify_world(world):
    state = json.loads((world / 'world.json').read_text())
    for name, expected in state['source_sha256'].items():
        if sha256(name) != expected: raise ValueError(f'Shared-world source changed: {name}')
    if sha256(world / 'map.npz') != state['map_sha256']: raise ValueError('Committed feature map changed')
    return state


def build(manifest_path, output):
    manifest = resolve_manifest(manifest_path)
    output = Path(output).resolve()
    source = Path(manifest['photo_run'])
    pred_path = source / 'predictions.npz'
    pred = read_npz(pred_path)
    validation = validate_predictions(pred)
    inputs = json.loads((source / 'inputs.json').read_text())
    if len(inputs) != len(pred['camera_poses']): raise ValueError('Photo manifest/view count mismatch')
    sources = {str(pred_path): sha256(pred_path), str(source / 'inputs.json'): sha256(source / 'inputs.json')}
    # Legacy prediction image_transforms describe the processed images, not the
    # original-photo masks. Recover the documented backend preprocessing exactly.
    if 'source_to_prediction_pixels' not in pred:
        from .photo_texture import preprocessing_transform
        info_path = source / 'inference.json'
        info = json.loads(info_path.read_text())
        h, w = pred['depth_z'].shape[1:3]
        pred['source_to_prediction_pixels'] = np.stack([
            preprocessing_transform(row['size'], (w, h), info['backend']) for row in inputs])
        sources[str(info_path)] = sha256(info_path)
    for row in inputs:
        original = Path(row['source'])
        if sha256(original) != row['sha256']: raise ValueError('Original photo changed since inference')
        sources[str(original)] = row['sha256']
    for key in ('surface', 'instance_masks', 'detections'):
        if manifest.get(key): sources[manifest[key]] = sha256(manifest[key])
    if bool(manifest.get('instance_masks')) != bool(manifest.get('detections')):
        raise ValueError('Both instance masks and detector provenance are required')
    if manifest.get('instance_masks') and not manifest.get('surface'):
        raise ValueError('Instance extraction requires a common-frame source surface')
    config = RegistrationConfig(**manifest.get('registration', {}))
    feature_map = build_map(pred, config=config)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'episodes').mkdir()
    code_hashes = snapshot(output)
    write_json(output / 'inputs.json', manifest)
    state = {'schema': SCHEMA, 'scene_id': manifest['scene_id'], 'status': 'building',
             'created_at_utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': sources,
             'code_sha256': code_hashes, 'registration': config.validate(),
             'coordinate_frame': 'OpenCV, original photo reconstruction frame',
             'scale': {'source': 'photo model estimate', 'measured': False},
             'photo_validation': validation, 'episodes': [], 'training_ready': False,
             'source_to_prediction_pixels': pred['source_to_prediction_pixels'].tolist(),
             'collision_ready': False, 'pending': []}
    write_json(output / 'world.json', state)
    try:
        if manifest.get('instance_masks'):
            from .world_assets import build_assets, prediction_masks
            build_assets(output, pred, manifest['surface'], manifest['instance_masks'], manifest['detections'], feature_map)
            raw = read_npz(manifest['instance_masks'])
            exclusions = prediction_masks(pred, raw['masks'], str(raw.get('pixel_space', 'source'))).any(axis=1)
            # Camera registration uses the environment outside all detected objects.
            # If insufficient, fail explicitly instead of silently following a movable target.
            camera_map = build_map(pred, excluded=exclusions, config=config)
            state['reference_masking'] = 'all detected instances excluded from camera map'
        else:
            camera_map = feature_map
            (output / 'assets').mkdir()
            write_json(output / 'assets/registry.json', {'schema': 'ego_sim.shared_assets.v1', 'assets': [],
                                                        'training_ready': False})
            state['reference_masking'] = 'unmasked; static-photo assumption, requires review'
            state['pending'].append('object_segmentation_and_assets')
        np.savez_compressed(output / 'map.npz', **camera_map)
        state['map_sha256'] = sha256(output / 'map.npz')
        state['map_features'] = len(camera_map['points'])
        state['status'] = 'awaiting_episodes' if not manifest['episodes'] else 'processing_episodes'
        write_json(output / 'world.json', state)
        # Leave-one-photo-out localization checks the registration implementation;
        # the source depth itself used all photos, so this is not geometry ground truth.
        audit = []
        for i, rgb in enumerate(pred['img_no_norm']):
            pose, report = localize(np.clip(rgb * 255, 0, 255).astype(np.uint8), pred['intrinsics'][i],
                                    feature_map, config, exclude_reference_views=(i,))
            if pose is not None:
                report['camera_center_difference_model_units'] = float(np.linalg.norm(
                    pose[:3, 3] - pred['camera_poses'][i, :3, 3]))
            audit.append(dict(report, photo_view=i))
        write_json(output / 'photo-registration.json', {'views': audit,
                   'scope': 'reference image excluded from feature matching; depth prediction used all photos',
                   'independent_geometry_ground_truth': False})
        for episode in manifest['episodes']:
            add_episode(output, episode)
        state = verify_world(output)
        state['status'] = 'awaiting_episodes' if not state['episodes'] else 'processed_with_quality_reports'
        if not state['episodes']: state['pending'].append('task_specific_ego_videos_for_this_scene')
        state['pending'].extend(['complete_object_geometry', 'physical_interaction_verification'])
        write_json(output / 'world.json', state)
    except BaseException as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        write_json(output / 'world.json', state)
        raise
    return state


def add_episode(world, specification):
    world = Path(world).resolve(); state = verify_world(world)
    episode_id = identifier(specification['id'])
    if specification.get('scene_id', state['scene_id']) != state['scene_id']:
        raise ValueError('Episode belongs to a different physical scene')
    if not specification.get('task', '').strip(): raise ValueError('Task description is required')
    if episode_id in state['episodes']: raise ValueError('Episode already registered')
    path = Path(specification['video']).resolve()
    input_hash = sha256(path)
    config = RegistrationConfig(**state['registration'])
    features = read_npz(world / 'map.npz')
    registry = json.loads((world / 'assets/registry.json').read_text())
    object_maps = {}
    for asset in registry['assets']:
        if not asset.get('features'): continue
        if sha256(world / asset['features']) != asset['features_sha256']:
            raise ValueError('Object feature evidence changed')
        object_maps[asset['id']] = (asset, read_npz(world / asset['features']))
    object_config = replace(config, min_matches=20, min_inliers=10, min_reference_views=1, min_image_coverage=.005)
    capture = cv2.VideoCapture(str(path))
    total, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), float(capture.get(cv2.CAP_PROP_FPS))
    maximum = int(specification.get('max_frames', 40)); sample_fps = float(specification.get('sample_fps', 2.))
    if not capture.isOpened() or total < 1 or not np.isfinite(fps) or fps <= 0 or maximum < 1 or sample_fps <= 0:
        capture.release(); raise ValueError('Invalid video timing or sampling configuration')
    indices = np.unique(np.linspace(0, total - 1, min(total, maximum, max(1, round(total / fps * sample_fps)))).round().astype(int))
    K_input = specification.get('intrinsics')
    if specification.get('intrinsics_file'):
        data = json.loads(Path(specification['intrinsics_file']).read_text())
        K_input = data.get('K', data.get('intrinsics')) if isinstance(data, dict) else data
    if K_input is not None: K_input = camera_matrix(K_input)
    excluded = None
    if specification.get('exclusion_masks'):
        excluded = read_npz(specification['exclusion_masks'])['masks'].astype(bool)
        if len(excluded) != len(indices): capture.release(); raise ValueError('Exclusions must match sampled frames')
    folder = world / 'episodes' / episode_id
    folder.mkdir(parents=True, exist_ok=False); (folder / 'frames').mkdir()
    report = {'id': episode_id, 'scene_id': state['scene_id'], 'task': specification['task'],
              'video': str(path), 'video_sha256': input_hash, 'status': 'processing',
              'intrinsics_source': 'provided' if K_input is not None else 'unmeasured focal prior: 1.2 * max(image_size)',
              'intrinsics_calibrated': bool(specification.get('intrinsics_calibrated', False)) and K_input is not None,
              'input_intrinsics': K_input.tolist() if K_input is not None else None,
              'auxiliary_sha256': {str(Path(specification[key]).resolve()): sha256(specification[key])
                                   for key in ('intrinsics_file', 'exclusion_masks') if specification.get(key)},
              'sampling': {'max_frames': maximum, 'sample_fps': sample_fps},
              'time_source': 'decoded frame index / container FPS', 'fps': fps,
              'rows': [], 'objects': {}, 'training_ready': False}
    write_json(folder / 'episode.json', report)
    cameras, intrinsics, object_poses = [], [], {key: [] for key in object_maps}
    try:
        for sample_index, frame_index in enumerate(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, bgr = capture.read()
            if not ok: raise ValueError(f'Cannot decode video frame {frame_index}')
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]
            K = K_input if K_input is not None else np.array([[1.2 * max(h, w), 0, (w - 1) / 2],
                [0, 1.2 * max(h, w), (h - 1) / 2], [0, 0, 1.]])
            query_mask = excluded[sample_index] if excluded is not None else None
            pose, quality = localize(rgb, K, features, config, query_mask)
            resized, K_saved, _ = resize_camera(rgb, K, config.max_image_size)
            cv2.imwrite(str(folder / 'frames' / f'{sample_index:06d}.jpg'), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
            cameras.append(pose if pose is not None else np.full((4, 4), np.nan)); intrinsics.append(K_saved)
            row = dict(quality, sample_index=sample_index, source_frame=int(frame_index), time_s=float(frame_index / fps), objects={})
            for asset_id, (asset, feature_map) in object_maps.items():
                object_pose = None
                object_quality = {'accepted': False, 'reason': 'camera_not_localized'}
                if pose is not None:
                    camera_to_object, object_quality = localize(rgb, K, feature_map, object_config)
                    if camera_to_object is not None: object_pose = pose @ np.linalg.inv(camera_to_object)
                object_poses[asset_id].append(object_pose if object_pose is not None else np.full((4, 4), np.nan))
                row['objects'][asset_id] = object_quality
            report['rows'].append(row); write_json(folder / 'episode.json', report)
        np.savez_compressed(folder / 'camera.npz', t=indices / fps, source_frame=indices,
                            camera_to_world=np.asarray(cameras), intrinsics=np.asarray(intrinsics),
                            valid=np.isfinite(cameras).all(axis=(1, 2)))
        report['camera_sha256'] = sha256(folder / 'camera.npz')
        for asset_id, poses in object_poses.items():
            asset = object_maps[asset_id][0]
            np.savez_compressed(folder / f'{asset_id}.npz', t=indices / fps, object_to_world=np.asarray(poses),
                                valid=np.isfinite(poses).all(axis=(1, 2)))
            report['objects'][asset_id] = {'asset_revision': asset['revision'], 'trajectory': f'{asset_id}.npz',
                'trajectory_sha256': sha256(folder / f'{asset_id}.npz'),
                'localized_frames': int(np.isfinite(poses).all(axis=(1, 2)).sum()),
                'status': 'candidate_geometry_association', 'needs_revalidation': False,
                'identity_verified': False}
        if sha256(path) != input_hash: raise ValueError('Video changed during execution')
        for name, expected in report['auxiliary_sha256'].items():
            if sha256(name) != expected: raise ValueError('Episode calibration or masks changed during execution')
        accepted = int(np.isfinite(cameras).all(axis=(1, 2)).sum())
        report.update(status='localized' if accepted == len(indices) else 'partial' if accepted else 'unregistered',
                      localized_frames=accepted, sampled_frames=len(indices),
                      camera_is_head_proxy=True, metric_scale_measured=False)
        state['episodes'].append(episode_id); state['status'] = 'processed_with_quality_reports'
        state['pending'] = [x for x in state['pending'] if x != 'task_specific_ego_videos_for_this_scene']
        write_json(world / 'world.json', state)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        capture.release(); write_json(folder / 'episode.json', report)
    return report


def attach_observations(world, episode_id, asset_id, masks_path):
    """Bind a segmented video instance to an asset with existing geometric tracks.

Masks use saved episode frame pixels and order. The association is explicit;
matching category names alone never merges two physical objects.
"""
    from .photo_texture import resize_transform
    from .world_refinement import validate_observations
    world = Path(world).resolve(); verify_world(world)
    identifier(episode_id); identifier(asset_id)
    registry_path = world / 'assets/registry.json'
    registry = json.loads(registry_path.read_text())
    asset = next(a for a in registry['assets'] if a['id'] == asset_id)
    folder = world / 'episodes' / episode_id
    episode = json.loads((folder / 'episode.json').read_text())
    track_info = episode['objects'][asset_id]
    if track_info['asset_revision'] != asset['revision'] or track_info.get('needs_revalidation'):
        raise ValueError('Episode track references a stale asset; re-localize before attaching observations')
    if sha256(folder / 'camera.npz') != episode['camera_sha256']:
        raise ValueError('Episode camera evidence changed')
    if sha256(folder / track_info['trajectory']) != track_info['trajectory_sha256']:
        raise ValueError('Episode object trajectory changed')
    obs_path = world / asset['observations']
    if sha256(obs_path) != asset['observations_sha256']: raise ValueError('Existing observations changed')
    obs = read_npz(obs_path)
    if episode_id in obs['capture_ids']: raise ValueError('Episode observations already attached')
    camera = read_npz(folder / 'camera.npz'); objects = read_npz(folder / track_info['trajectory'])
    input_masks = read_npz(masks_path)
    masks = input_masks['masks'].astype(bool)
    if masks.ndim != 3 or len(masks) != len(camera['t']):
        raise ValueError('Masks must use sampled episode frame order')
    image = cv2.imread(str(folder / 'frames/000000.jpg'))
    if image is None or masks.shape[1:] != image.shape[:2]:
        raise ValueError('Masks must use saved episode frame pixel coordinates')
    valid_masks = input_masks.get('valid', np.ones_like(masks)).astype(bool)
    if valid_masks.shape != masks.shape: raise ValueError('Invalid episode visibility masks')
    good = camera['valid'] & objects['valid'] & ((masks & valid_masks).sum((1, 2)) >= 4)
    indices = np.flatnonzero(good)
    if not len(indices): raise ValueError('No jointly localized and segmented object observations')
    h, w = obs['masks'].shape[1:]
    A = resize_transform(masks.shape[1:][::-1], (w, h))
    new = {'masks': np.array([cv2.resize(masks[i].astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST).astype(bool)
                               for i in indices]),
           'valid': np.array([cv2.resize(valid_masks[i].astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST).astype(bool)
                               for i in indices]),
           'intrinsics': A @ camera['intrinsics'][indices],
           'camera_to_world': camera['camera_to_world'][indices],
           'object_to_world': objects['object_to_world'][indices], 'view_ids': indices,
           'capture_ids': np.asarray([episode_id] * len(indices))}
    validate_observations(new)
    merged = {key: np.concatenate([obs[key], new[key]]) for key in obs}
    version = len(list(obs_path.parent.glob('observations*.npz')))
    destination = obs_path.parent / f'observations-v{version:03d}.npz'
    if destination.exists(): raise FileExistsError(destination)
    np.savez_compressed(destination, **merged)
    asset['observations'] = str(destination.relative_to(world)); asset['observations_sha256'] = sha256(destination)
    asset.setdefault('episode_bindings', []).append({'episode_id': episode_id, 'frames': indices.tolist(),
        'source_masks': str(Path(masks_path).resolve()), 'source_masks_sha256': sha256(masks_path),
        'identity_source': 'explicit instance binding plus geometric localization', 'ground_truth': False})
    write_json(registry_path, registry)
    return {'asset_id': asset_id, 'episode_id': episode_id, 'attached_views': len(indices)}


def prepare_observations(photo_run, output, labels):
    """Run existing detector/SAM backends on a common prediction pixel grid."""
    import os
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault('HF_HOME', str(root / 'models/hf'))
    os.environ.setdefault('TORCH_HOME', str(root / 'models/torch'))
    from .auto_prompts import detect
    from .segment import segment
    source = Path(photo_run).resolve() / 'predictions.npz'
    pred = read_npz(source); validate_predictions(pred)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    provenance = {'status': 'running', 'predictions': str(source), 'predictions_sha256': sha256(source),
                  'pixel_space': 'prediction', 'labels': labels, 'code_sha256': snapshot(output)}
    write_json(output / 'preparation.json', provenance)
    try:
        for i, image in enumerate(pred['img_no_norm']):
            cv2.imwrite(str(output / 'images' / f'{i:06d}.png'),
                        cv2.cvtColor(np.clip(image*255,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        prompts = detect(output, output / 'detections.json', tuple(labels))
        segment(output, prompts, root / 'models/sam2/sam2.1_hiera_tiny.pt')
        data = read_npz(output / 'instance_masks.npz')
        np.savez_compressed(output / 'instance_masks.npz', **data, pixel_space=np.array('prediction'))
        if sha256(source) != provenance['predictions_sha256']: raise ValueError('Photo predictions changed')
        provenance['status'] = 'complete'
    except BaseException as error:
        provenance.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(output / 'preparation.json', provenance)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('build'); make.add_argument('manifest', type=Path); make.add_argument('output', type=Path)
    add = sub.add_parser('add-episode'); add.add_argument('world', type=Path); add.add_argument('video', type=Path)
    add.add_argument('--id', required=True); add.add_argument('--task', required=True)
    add.add_argument('--intrinsics-file', type=Path); add.add_argument('--max-frames', type=int, default=40)
    attach = sub.add_parser('attach-observations'); attach.add_argument('world', type=Path)
    attach.add_argument('--episode', required=True); attach.add_argument('--asset', required=True)
    attach.add_argument('--masks', type=Path, required=True)
    prep = sub.add_parser('prepare-observations'); prep.add_argument('photo_run', type=Path)
    prep.add_argument('output', type=Path); prep.add_argument('--labels', nargs='+', required=True)
    args = parser.parse_args()
    if args.command == 'build': result = build(args.manifest, args.output)
    elif args.command == 'attach-observations':
        result = attach_observations(args.world, args.episode, args.asset, args.masks)
    elif args.command == 'prepare-observations':
        result = prepare_observations(args.photo_run, args.output, args.labels)
    else:
        spec = {'id': args.id, 'video': str(args.video), 'task': args.task, 'max_frames': args.max_frames}
        if args.intrinsics_file: spec['intrinsics_file'] = str(args.intrinsics_file)
        result = add_episode(args.world, spec)
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'code_sha256', 'source_sha256')}, indent=2))


if __name__ == '__main__': main()
