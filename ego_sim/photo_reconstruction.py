"""Reconstruct a static image collection without video or object assumptions.

Inference and meshing are separate commands so GPU and Open3D environments can
remain isolated. Input order, checksums, predictions and failures are preserved.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps
from .scene_diagnostics import sha256


def prepare(source, output, profile):
    paths = sorted(p for p in source.iterdir()
                   if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'})
    if len(paths) < 2:
        raise ValueError('At least two overlapping scene images are required')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'images').mkdir()
    shutil.copy2(profile, output / 'profile.json')
    rows = []
    for i, path in enumerate(paths):
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
            image.save(output / 'images' / f'{i:06d}.png')
            rows.append({'view': i, 'source': str(path.resolve()), 'sha256': sha256(path),
                         'image': f'{i:06d}.png', 'size': list(image.size),
                         'prepared_sha256': sha256(output / 'images' / f'{i:06d}.png'),
                         'exif_present': bool(original.getexif())})
    (output / 'inputs.json').write_text(json.dumps(rows, indent=2) + '\n')
    return rows


def mesh(run, texture_max_size=0, atlas_max_size=8192, completion_profile=None):
    import trimesh
    from .dense_mesh import make_dense_mesh
    from .photo_validation import validate_predictions

    output = run / 'mesh'
    output.mkdir(exist_ok=False)
    cfg = json.loads((run / 'profile.json').read_text())
    pred = dict(np.load(run / 'predictions.npz'))
    validation = validate_predictions(pred, len(json.loads((run / 'inputs.json').read_text())))
    (output / 'prediction-validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    dynamic = np.zeros(pred['mask'].shape[:3], bool)
    if completion_profile:
        from .surface_completion import CompletionConfig, complete_surface
        completion = CompletionConfig(**json.loads(completion_profile.read_text())).validate()
        arrays, report = complete_surface(pred, completion)
        shutil.copy2(completion_profile, output / 'completion-profile.json')
    else:
        arrays, report = make_dense_mesh(pred, dynamic, min_views=cfg['mesh_min_views'])
    if texture_max_size:
        from .photo_texture import retexture
        arrays, report['texture'] = retexture(run, pred, arrays, texture_max_size, atlas_max_size)
    np.savez_compressed(output / 'surface.npz', **arrays)
    visual = trimesh.visual.texture.TextureVisuals(uv=arrays['bg_uv'], image=Image.fromarray(arrays['bg_rgb']))
    surface = trimesh.Trimesh(arrays['bg_xyz'], arrays['bg_tri'], visual=visual, process=False)
    surface.export(output / 'scene.glb')
    if 'bg_face_kind' in arrays:
        from .surface_completion import evidence_surface
        evidence = evidence_surface(arrays)
        visual = trimesh.visual.texture.TextureVisuals(uv=evidence['bg_uv'], image=Image.fromarray(evidence['bg_rgb']))
        trimesh.Trimesh(evidence['bg_xyz'], evidence['bg_tri'], visual=visual, process=False).export(output / 'evidence.glb')
    valid = pred['mask'][..., 0] & np.isfinite(pred['pts3d']).all(-1)
    rgb = np.clip(pred['img_no_norm'] * 255, 0, 255).astype(np.uint8)
    trimesh.points.PointCloud(pred['pts3d'][valid], colors=rgb[valid]).export(run / 'points.ply')
    report.update(manual_corrections=False, shape_completion=report.get('shape_completion', False), collision_ready=False,
                  representation='Static visual surface; inferred patches labeled separately; no separate manipulable bodies',
                  scale='model estimate, not measured', training_ready=False)
    (output / 'mesh.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('mesh')
    p.add_argument('run', type=Path)
    p.add_argument('--texture-max-size', type=int, default=0,
                   help='Original-photo texture size limit; 0 preserves inference RGB')
    p.add_argument('--atlas-max-size', type=int, default=8192)
    p.add_argument('--completion-profile', type=Path, help='Enable observed recovery and bounded local hole completion')
    args = parser.parse_args()
    mesh(args.run, args.texture_max_size, args.atlas_max_size, args.completion_profile)
