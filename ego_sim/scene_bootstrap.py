"""Create a scene-independent fusion request from photos and ego videos.

The photo pipeline estimates a static visual baseline. No supports, interactive
objects, metric scale or human motion are inferred by this adapter. Existing
interactive baselines can instead be supplied directly to scene_workflow.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from .photo_pipeline import input_manifest, write_json
from .scene_diagnostics import read_json, sha256


ROOT = Path(__file__).resolve().parents[1]


def export_photo_baseline(reference, output):
    """Adapt the photo interchange to the rigid viewer without fabricating a prop."""
    from .photo_validation import validate_predictions
    with np.load(reference / 'predictions.npz', allow_pickle=False) as source:
        pred = dict(source)
    inputs = read_json(reference / 'inputs.json')
    validate_predictions(pred, len(inputs))
    for row in inputs:
        if sha256(row['source']) != row['sha256']:
            raise ValueError('Reference photo changed')
    with np.load(reference / 'mesh/surface.npz', allow_pickle=False) as source:
        surface = dict(source)
    output.mkdir(parents=True, exist_ok=False)
    assets = output / 'assets'
    assets.mkdir()
    W = np.eye(4)
    # Camera x-right/y-down/z-forward -> display x-right/y-forward/z-up.
    # This is only a display convention, not measured gravity or metric scale.
    W[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    surface['bg_xyz'] = surface['bg_xyz'] @ W[:3, :3].T
    np.savez_compressed(assets / 'background.npz', **surface)
    folder = output / 'photo-inspection/mjlab'
    folder.mkdir(parents=True)
    capture = folder.parent / 'capture/images'
    capture.mkdir(parents=True)
    rgb = np.clip(pred['img_no_norm'] * 255, 0, 255).astype('uint8')
    n, h, w = rgb.shape[:3]
    for i, image in enumerate(rgb):
        Image.fromarray(image).save(capture / f'{i:06d}.jpg', quality=95)
    cameras = W @ pred['camera_poses']
    parked = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    parked[:, :3, 3] = [0, 0, 10]
    np.savez_compressed(folder / 'episode.npz', t=np.arange(n, dtype=float), camera=cameras, head=cameras,
        object=parked, hands=np.full((n, 2, 21, 3), np.nan), intrinsics=pred['intrinsics'][0],
        intrinsics_per_frame=pred['intrinsics'], image_size=[w, h], top_rgb=np.zeros((256, 256, 3), 'uint8'),
        static_box_textures=np.empty((0, 256, 256, 3), 'uint8'))
    center = np.median(surface['bg_xyz'], axis=0)
    extent = max(float(np.linalg.norm(np.ptp(surface['bg_xyz'], axis=0))), .5)
    scene = dict(object=dict(shape='none', size_m=[0, 0, 0], mass_kg=1., friction=0.),
        background_asset_npz='../../assets/background.npz', physical_scene={'static_objects': []},
        support={'size_m': [0, 0]}, hand_tracking=False, calibrated_render_camera=True,
        render_background_mesh=True, appearance='baked_rgb',
        viewer=dict(lookat=center.tolist(), distance=extent, elevation=-25, azimuth=110),
        replay={'notice': '照片视角检查；照片序号不是时间。没有交互物体、手部轨迹或碰撞模型。'},
        provenance=dict(geometry='observed photo surface', scale_measured=False, trajectories=False,
                        object='geometry-free viewer compatibility body; not a reconstructed asset'))
    write_json(folder / 'scene.json', scene)
    write_json(output / 'parameters.json', dict(schema='ego_sim.photo_baseline.v1', world_from_photo=W.tolist(),
        episodes=[{'id': 'photo-inspection'}], background={'photo_reference': str(reference.resolve())},
        source_sha256={str((reference / p).resolve()): sha256(reference / p)
                       for p in ['predictions.npz', 'inputs.json', 'mesh/surface.npz']},
        training_ready=False, metric_scale=False, interactive_objects=[],
        input_kind='unordered photo cameras, not measured trajectories'))
    return output


def bootstrap(request, output):
    cfg = read_json(request)
    if cfg.get('schema') != 'ego_sim.scene_bootstrap.v1':
        raise ValueError('Expected ego_sim.scene_bootstrap.v1')
    base = request.resolve().parent
    resolve = lambda value: (base / value).resolve()
    photos = resolve(cfg['photos'])
    # Validate both input sets before creating a run or starting inference.
    inputs = input_manifest(photos)
    videos = cfg['videos']
    paths = [str(resolve(v['path'])) for v in videos]
    if len(set(paths)) != len(paths) or {v['split'] for v in videos} != {'fit', 'validation'}:
        raise ValueError('Provide unique videos and separate fit/validation episodes')
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    runtimes = {k: os.path.abspath(base / v) for k, v in cfg['runtimes'].items()}
    if any(not Path(v).is_file() for v in runtimes.values()):
        raise ValueError('A configured runtime is missing')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(schema='ego_sim.bootstrap_run.v1', request=str(request.resolve()), request_sha256=sha256(request),
                 source_sha256={**{r['source']: r['sha256'] for r in inputs}, **{p: sha256(p) for p in paths}},
                 status='running', steps=[], started_at=datetime.now(timezone.utc).isoformat())
    write_json(output / 'bootstrap.json', state)
    env = dict(os.environ, HF_HOME=str(ROOT / 'models/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    def step(name, cmd):
        row = {'name': name, 'command': cmd, 'status': 'running', 'log': f'{name}.log'}
        state['steps'].append(row)
        write_json(output / 'bootstrap.json', state)
        with (output / row['log']).open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row.update(exit_code=result.returncode, status='complete' if result.returncode == 0 else 'failed')
        write_json(output / 'bootstrap.json', state)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {output / row["log"]}')
    try:
        photo = cfg['photo']
        cmd = [runtimes['vision_python'], '-m', 'ego_sim.photo_pipeline', str(photos), str(output / 'photo'),
               '--backend', photo.get('backend', 'pi4'), '--no-render', '--software-render',
               '--profile', str(resolve(photo['profile'])), '--inference-python', runtimes['photo_python'],
               '--mesh-python', runtimes['vision_python'], '--sim-python', runtimes['sim_python']]
        for setting, flag in [('checkpoint', '--model'), ('repo', '--repo'), ('reuse_reference', '--reuse-inference')]:
            if photo.get(setting):
                cmd += [flag, str(resolve(photo[setting]))]
        step('photo-baseline', cmd)
        reference = output / 'photo/scene'
        export_photo_baseline(reference, output / 'baseline')
        # Sample explicit sources, even when clips live in different folders.
        from .video_inventory import sample
        inventory = output / 'inventory'
        inventory.mkdir()
        listing = dict(schema='ego_sim.video_inventory.v1', status='complete', videos=[])
        for i, path in enumerate(paths):
            folder = inventory / f'{i:03d}'
            record = sample(Path(path), folder, count=cfg.get('inventory_samples', 16), max_size=768)
            listing['videos'].append(dict(source=path, sha256=sha256(path), sampling=f'{i:03d}/sampling.json'))
        write_json(inventory / 'inventory.json', listing)
        fusion = dict(cfg['fusion'], schema='ego_sim.scene_workflow.v1', scene_id=cfg['scene_id'],
                      inventory=str(inventory), photo_reference=str(reference), baseline_scene=str(output / 'baseline'),
                      videos=[dict(v, path=p) for v, p in zip(videos, paths)], runtimes=runtimes)
        for section in ['segmentation', 'depth']:
            fusion[section] = dict(fusion[section], checkpoint=str(resolve(fusion[section]['checkpoint'])))
        write_json(output / 'fusion-request.json', fusion)
        if any(sha256(p) != h for p, h in state['source_sha256'].items()) or sha256(request) != state['request_sha256']:
            raise ValueError('Bootstrap sources or request changed while running')
        step('workflow-init', [runtimes['vision_python'], '-m', 'ego_sim.scene_workflow', 'init',
                              '--request', str(output / 'fusion-request.json'), '--run', str(output / 'workflow')])
        state.update(status='complete', next_command=[runtimes['vision_python'], '-m', 'ego_sim.scene_workflow',
                     'run', '--run', str(output / 'workflow')],
                     scope='static visual baseline and fusion request; interactive assets still require a separate model and validation')
    except BaseException as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(output / 'bootstrap.json', state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(bootstrap(args.request, args.output), ensure_ascii=False, indent=2))
