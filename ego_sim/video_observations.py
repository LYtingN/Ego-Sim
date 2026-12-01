"""Prepare reusable, independently timed RGB and instance evidence for a scene.

Labels are semantic task inputs. Pixel prompts and geometry are never hardcoded.
Detection IDs are local candidates, not verified identities across episodes.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .shared_world import resolve_manifest, snapshot
from .world_registration import resize_camera


def sample_video(path, output, max_frames=24, max_size=960, sample_fps=1.):
    path, output = Path(path).resolve(), Path(output)
    if max_frames < 2 or max_size < 32 or not np.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError('Invalid video sampling configuration')
    digest = sha256(path)
    cap = cv2.VideoCapture(str(path))
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    if not cap.isOpened() or total < 2 or not np.isfinite(fps) or fps <= 0:
        cap.release(); raise ValueError('Video has no usable timing or frames')
    count = min(total, max_frames, max(2, round(total / fps * sample_fps)))
    indices = np.unique(np.linspace(0, total - 1, count).round().astype(int))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    rows = []
    try:
        for i, index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = cap.read()
            if not ok: raise ValueError(f'Cannot decode source frame {index}')
            image, _, A = resize_camera(bgr, np.eye(3), max_size)
            dest = output / 'images' / f'{i:06d}.png'
            if not cv2.imwrite(str(dest), image): raise IOError(f'Cannot write {dest}')
            rows.append({'sample_index': i, 'source_frame': int(index), 'time_s': float(index / fps),
                         'image': f'images/{dest.name}', 'sha256': sha256(dest),
                         'source_size': list(bgr.shape[1::-1]), 'size': list(image.shape[1::-1]),
                         'source_to_image_pixels': A.tolist(),
                         'sharpness': float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())})
        if sha256(path) != digest: raise ValueError('Video changed during sampling')
    finally:
        cap.release()
    report = {'video': str(path), 'video_sha256': digest, 'fps': fps, 'source_frames': total,
              'duration_s': total / fps, 'rows': rows, 'max_frames': max_frames, 'sample_fps': sample_fps,
              'time_source': 'decoded frame index / container average FPS',
              'rotation': 'OpenCV display orientation', 'max_image_size': max_size}
    write_json(output / 'sampling.json', report)
    return report


def prepare(manifest, output, labels, max_frames=24, max_size=960):
    from .auto_prompts import detect
    from .segment import segment

    cfg = resolve_manifest(manifest)
    if not cfg['episodes']: raise ValueError('At least one episode is required')
    if not labels or len(set(labels)) != len(labels): raise ValueError('Provide distinct semantic labels')
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    state = {'schema': 'ego_sim.video_observations.v1', 'scene_id': cfg['scene_id'], 'status': 'processing',
             'labels': labels, 'episodes': [], 'code_sha256': snapshot(output), 'training_ready': False}
    write_json(output / 'observations.json', state)
    try:
        for episode in cfg['episodes']:
            folder = output / episode['id']
            sampling = sample_video(episode['video'], folder, max_frames, max_size)
            prompts = detect(folder, folder / 'detections.json', tuple(labels))
            segment(folder, prompts, Path(__file__).resolve().parents[1] / 'models/sam2/sam2.1_hiera_tiny.pt')
            row = {'id': episode['id'], 'task': episode['task'], 'folder': episode['id'],
                   'sampled_frames': len(sampling['rows']), 'video_sha256': sampling['video_sha256'],
                   'identity_status': 'local image-space candidate tracks; cross-episode identity unverified',
                   'files_sha256': {p.name: sha256(p) for p in (folder / 'sampling.json', folder / 'detections.json',
                                                               folder / 'instance_masks.npz', folder / 'dynamic_masks.npz')}}
            state['episodes'].append(row); write_json(output / 'observations.json', state)
        state['status'] = 'complete'
    except BaseException as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(output / 'observations.json', state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--max-frames', type=int, default=24)
    parser.add_argument('--max-size', type=int, default=960)
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.output, args.labels, args.max_frames, args.max_size), indent=2))
