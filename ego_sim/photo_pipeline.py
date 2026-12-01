"""One command for unordered photos -> prediction -> textured mesh -> mjlab.

Each run has an immutable input manifest, a code snapshot, per-stage logs and
an explicit success/failure state. Cached inference is reused only after
checking backend, profile, source hashes and prepared RGB against the inputs.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageOps

from .scene_diagnostics import sha256
from .photo_validation import validate_predictions


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = {
    'pi4': ('Pi4', 'ego_sim.photo_pi4', 'configs/photo-pi4.json'),
}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def input_manifest(source):
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(files) < 2:
        raise ValueError('At least two overlapping scene images are required')
    rows = []
    for path in files:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
            image.load()
            rows.append({'source': str(path.resolve()), 'sha256': sha256(path), 'size': list(image.size)})
    return rows


def reuse_inference(source, target, inputs, backend, profile):
    info = json.loads((source / 'inference.json').read_text())
    old_inputs = json.loads((source / 'inputs.json').read_text())
    if info.get('status') != 'complete' or info.get('backend') != BACKENDS[backend][0]:
        raise ValueError('Cached inference must be complete and use the requested backend')
    if json.loads((source / 'profile.json').read_text()) != json.loads(profile.read_text()):
        raise ValueError('Cached inference profile differs from the requested profile')
    if len(inputs) != len(old_inputs):
        raise ValueError('Cached inference has a different number of source photos')
    for current, old in zip(inputs, old_inputs):
        if current['sha256'] != old['sha256'] or current['size'] != old['size']:
            raise ValueError('Cached input hashes/order differ from the requested photos')
        if Path(old['image']).name != old['image']:
            raise ValueError('Prepared image paths must be simple filenames')
        prepared = source / 'images' / old['image']
        if old.get('prepared_sha256') and sha256(prepared) != old['prepared_sha256']:
            raise ValueError('Cached prepared RGB hash mismatch')
        with Image.open(current['source']) as original, Image.open(prepared) as saved:
            if not np.array_equal(np.asarray(ImageOps.exif_transpose(original).convert('RGB')),
                                  np.asarray(saved.convert('RGB'))):
                raise ValueError('Cached prepared RGB differs from the original photo')
    with np.load(source / 'predictions.npz', allow_pickle=False) as pred:
        validation = validate_predictions(pred, len(inputs))
    target.mkdir()
    shutil.copytree(source / 'images', target / 'images')
    for name in ('inputs.json', 'profile.json', 'inference.json', 'predictions.npz', 'camera-calibration.json'):
        if (source / name).exists():
            shutil.copy2(source / name, target / name)
    provenance = {'source_run': str(source), 'predictions_sha256': sha256(target / 'predictions.npz'),
                  'inference_executed_in_this_run': False, 'validation': validation}
    write_json(target / 'inference-reuse.json', provenance)
    return provenance


def run(args):
    images, output = args.images.resolve(), args.output.resolve()
    profile = (args.profile or ROOT / BACKENDS[args.backend][2]).resolve()
    inputs = input_manifest(images)
    configuration = json.loads(profile.read_text())
    completion_profile = getattr(args, 'completion_profile', None)
    if completion_profile:
        from .surface_completion import CompletionConfig
        CompletionConfig(**json.loads(completion_profile.read_text())).validate()
    if args.texture_max_size < 0 or args.atlas_max_size < 32:
        raise ValueError('Invalid texture/atlas size')
    if not 1 <= configuration['mesh_min_views'] <= len(inputs):
        raise ValueError('mesh_min_views must be between 1 and the input view count')
    output.mkdir(parents=True, exist_ok=False)
    scene = output / 'scene'
    snapshot = output / 'source-snapshot'
    snapshot.mkdir()
    hashes = {}
    for source in sorted((ROOT / 'ego_sim').glob('*.py')) + [ROOT / 'third_party.lock.json']:
        relative = source.relative_to(ROOT)
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        hashes[str(relative)] = sha256(dest)
    shutil.copy2(profile, output / 'profile.json')
    if completion_profile:
        shutil.copy2(completion_profile, output / 'completion-profile.json')
    state = {'schema_version': 1, 'status': 'running', 'backend': args.backend,
             'created_at_utc': datetime.now(timezone.utc).isoformat(),
             'inputs': inputs, 'profile_sha256': sha256(output / 'profile.json'),
             'code_sha256': hashes, 'stages': [],
             'texture_max_size': args.texture_max_size, 'atlas_max_size': args.atlas_max_size,
             'training_ready': False, 'scale_measured': False, 'manual_corrections': False}
    if completion_profile:
        state['completion_profile_sha256'] = sha256(output / 'completion-profile.json')
    write_json(output / 'pipeline.json', state)
    # Execute the snapshot so subsequent workspace edits cannot change this run.
    env = dict(os.environ, PYTHONPATH=str(snapshot), PYTHONDONTWRITEBYTECODE='1')
    env.setdefault('OMP_NUM_THREADS', '8')
    env.setdefault('OPENBLAS_NUM_THREADS', '8')
    env.setdefault('HF_HOME', str(ROOT / 'models/hf'))
    env.setdefault('TORCH_HOME', str(ROOT / 'models/torch'))
    env.setdefault('MPLCONFIGDIR', '/tmp/ego-mpl')
    env.setdefault('WARP_CACHE_PATH', '/tmp/ego-warp')
    if args.software_render:
        env.update(MUJOCO_GL='egl', EGL_PLATFORM='surfaceless', LIBGL_ALWAYS_SOFTWARE='1', PYOPENGL_PLATFORM='egl')

    def stage(name, command=None, callback=None):
        row = {'name': name, 'status': 'running', 'command': command}
        state['stages'].append(row)
        write_json(output / 'pipeline.json', state)
        start = time.monotonic()
        print(f'{name}: started', flush=True)
        try:
            if command:
                row['log'] = f'{name}.log'
                with (output / row['log']).open('w') as log:
                    subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            else:
                row['result'] = callback()
            row['status'] = 'complete'
        except BaseException as error:
            row.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            row['seconds'] = time.monotonic() - start
            write_json(output / 'pipeline.json', state)
        print(f'{name}: complete ({row["seconds"]:.1f}s)', flush=True)

    try:
        if args.reuse_inference:
            stage('reuse-inference', callback=lambda: reuse_inference(
                args.reuse_inference.resolve(), scene, inputs, args.backend, output / 'profile.json'))
        else:
            command = [str(args.inference_python.absolute()), '-u', '-m', BACKENDS[args.backend][1]]
            command += [str(images), str(scene), '--profile', str(output / 'profile.json')]
            model = args.model or ROOT / 'models/pi4/model.safetensors'
            repo = args.repo or ROOT / 'third_party/Pi4'
            command += ['--checkpoint', str(model.resolve()),
                        '--repo', str(repo.resolve())]
            stage('inference', command)
        mesh_command = [str(args.mesh_python.absolute()), '-u', '-m', 'ego_sim.photo_reconstruction', 'mesh',
                       str(scene), '--texture-max-size', str(args.texture_max_size),
                       '--atlas-max-size', str(args.atlas_max_size)]
        if completion_profile:
            mesh_command += ['--completion-profile', str(output / 'completion-profile.json')]
        stage('mesh', mesh_command)
        if not args.no_render:
            stage('render', [str(args.sim_python.absolute()), '-u', '-m', 'ego_sim.photo_preview', str(scene)])
            if completion_profile:
                stage('render-evidence', [str(args.sim_python.absolute()), '-u', '-m', 'ego_sim.photo_preview',
                                         str(scene), '--evidence', '--no-orbit'])
        if input_manifest(images) != inputs:
            raise ValueError('Source photos changed during execution')
        artifacts = ['scene/predictions.npz', 'scene/mesh/scene.glb', 'scene/mesh/surface.npz']
        if not args.no_render:
            artifacts += ['scene/mjlab/comparison.jpg', 'scene/mjlab/orbit.mp4']
        if completion_profile:
            artifacts += ['completion-profile.json', 'scene/mesh/evidence.glb']
            if not args.no_render:
                artifacts += ['scene/mjlab-evidence/comparison.jpg']
        state.update(status='complete', artifacts={p: sha256(output / p) for p in artifacts},
                     render_status='skipped' if args.no_render else 'complete')
    except BaseException as error:
        state.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        state['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'pipeline.json', state)
    print(f'Scene: {scene}', flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('output', type=Path, help='New directory; previous results are never overwritten')
    parser.add_argument('--backend', choices=BACKENDS, default='pi4')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--reuse-inference', type=Path, help='Completed run with matching photos, backend and profile')
    for name in ('inference', 'mesh', 'sim'):
        parser.add_argument(f'--{name}-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--texture-max-size', type=int, default=2048, help='Per-photo texture limit; 0 uses inference RGB')
    parser.add_argument('--atlas-max-size', type=int, default=8192)
    parser.add_argument('--completion-profile', type=Path,
                        help='Separate meshing configuration; does not invalidate cached inference')
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--software-render', action='store_true', help='Use Mesa EGL when no GPU renderer is accessible')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
