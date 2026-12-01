"""Counterfactual visibility probe; only cloned configs are changed.

Native segmentation distinguishes missing geometry from black objects. The
probe measures render coverage, not reconstruction accuracy or true hole area.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .scene_diagnostics import isolated_output, read_json, sha256, write_json


def clone_config(folder, output, reveal):
    cfg = read_json(folder / 'scene.json')
    for obj in [cfg['object'], *cfg.get('physical_scene', {}).get('static_objects', [])]:
        if 'asset_npz' in obj:
            obj['asset_npz'] = str((folder / obj['asset_npz']).resolve())
    if cfg.get('background_asset_npz'):
        cfg['background_asset_npz'] = str((folder / cfg['background_asset_npz']).resolve())
    static = cfg.get('physical_scene', {}).get('static_objects', [])
    for name in reveal:
        matches = [obj for obj in static if obj['name'] == name]
        if len(matches) != 1 or not matches[0].get('collision_only'):
            raise ValueError(f'{name}: expected exactly one collision-only static object')
        matches[0]['collision_only'] = False
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'scene.json', cfg)
    (output / 'episode.npz').symlink_to((folder / 'episode.npz').resolve())
    return cfg


def coverage_delta(before_missing, after_missing, revealed_pixels):
    if before_missing.shape != after_missing.shape or after_missing.shape != revealed_pixels.shape:
        raise ValueError('Probe images must have identical dimensions')
    gained = before_missing & ~after_missing
    return dict(pixels=before_missing.size,
                baseline_no_surface_pixels=int(before_missing.sum()),
                probe_no_surface_pixels=int(after_missing.sum()),
                gained_surface_pixels=int(gained.sum()),
                gained_pixels_on_revealed_objects=int((gained & revealed_pixels).sum()),
                revealed_object_visible_pixels=int(revealed_pixels.sum()),
                lost_surface_pixels=int((~before_missing & after_missing).sum()),
                scope='no geometry hit in renderer, not a semantic hole label or ground-truth score')


def render_samples(folder, output, frames, reveal, variant):
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .render_camera import update_camera
    from .scene import pose_vector
    from .simulate import RigidEpisode
    demo = RigidEpisode(folder)
    renderer = None
    samples = {}
    try:
        model = demo.sim.mj_model
        for g in range(model.ngeom):
            if (model.body(int(model.geom_bodyid[g])).name or '').startswith(('left_', 'right_')):
                model.geom_group[g] = 4
        w, h = map(int, demo.episode['image_size'])
        cfg = replace(demo.env.cfg.viewer, width=w, height=h,
                      geom_group=(1, 1, 1, 0, 0, 1), site_group=(0,) * 6)
        renderer = OffscreenRenderer(model, cfg, demo.scene)
        renderer._model.vis.quality.offsamples = 0
        renderer.initialize()
        revealed_ids = [g for g in range(model.ngeom)
                        if model.geom(g).name in [f'{name}/visual' for name in reveal]]
        if variant == 'reveal' and not revealed_ids:
            raise ValueError('No requested visual geometry found in compiled scene')
        jobs = [(f'ego-{i:04d}', i, None) for i in frames]
        center = np.asarray(demo.cfg.get('viewer', {}).get('lookat', [0, 0, 0]))
        offset = demo.episode['camera'][demo.first, :3, 3] - center
        angle = float(np.degrees(np.arctan2(offset[1], offset[0]))) + 180
        jobs += [(f'orbit-{j}', demo.first, angle + j * 120) for j in range(3)]
        for key, i, azimuth in jobs:
            demo.set_tracking(i, reference=True)
            demo.set_object(pose_vector(demo.episode['object'][i]))
            demo.sim.forward()
            if azimuth is None:
                update_camera(renderer, demo.episode, i)
                renderer.update(demo.sim.data, camera='head/ego')
            else:
                renderer._cam.lookat[:] = center
                renderer._cam.azimuth = azimuth
                renderer._cam.elevation = -35
                renderer._cam.distance = 3.4
                renderer.update(demo.sim.data)
            rgb = renderer.render().copy()
            renderer._renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
            renderer._renderer.disable_segmentation_rendering()
            no_surface = labels[..., 0] < 0
            revealed = ((labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                        & np.isin(labels[..., 0], revealed_ids))
            name = f'{key}-{variant}.png'
            Image.fromarray(rgb).save(output / name)
            samples[key] = dict(rgb=rgb, missing=no_surface, revealed=revealed, frame=i,
                                time=float(demo.episode['t'][i]), image=name)
            print(f'{output.name}: {variant} {key}', flush=True)
    finally:
        if renderer is not None:
            renderer.close()
        demo.env.close()
    return samples


def probe(root, output, reveal):
    root, output = isolated_output(root, output)
    audit = read_json(output / 'audit.json')
    if audit['baseline'] != str(root):
        raise ValueError('Audit baseline does not match probe baseline')
    changed_before = [p for p, h in audit['baseline_sha256'].items() if sha256(p) != h]
    if changed_before:
        raise ValueError(f'Baseline changed since audit: {changed_before}')
    result = dict(schema='ego_sim.visibility_probe.v1', reveal_objects=reveal, episodes=[],
        source_sha256=sha256(__file__), probe_only=True, dynamics_test=False, hands_hidden=True,
        interpretation='Counterfactual surface visibility. Added visibility is not recovered or validated geometry.')
    for ep in read_json(root / 'parameters.json')['episodes']:
        folder = root / ep['id'] / 'mjlab'
        out = output / ep['id']
        out.mkdir()
        with np.load(folder / 'episode.npz') as data:
            valid = np.flatnonzero(np.isfinite(data['object']).all((1, 2)))
            frames = valid[np.linspace(0, len(valid) - 1, 3).round().astype(int)].tolist()
        before_cfg, after_cfg = out / 'baseline', out / 'reveal'
        clone_config(folder, before_cfg, [])
        clone_config(folder, after_cfg, reveal)
        before = render_samples(before_cfg, out, frames, reveal, 'baseline')
        after = render_samples(after_cfg, out, frames, reveal, 'reveal')
        rows = []
        w, h = before[next(iter(before))]['rgb'].shape[1::-1]
        sheet = Image.new('RGB', (4 * w, len(before) * (h + 26)), '#171717')
        for n, (key, old) in enumerate(before.items()):
            new = after[key]
            delta = coverage_delta(old['missing'], new['missing'], new['revealed'])
            row = dict(view=key, frame=old['frame'], time_s=old['time'], **delta)
            rows.append(row)
            source = folder.parent / 'capture/images' / f"{old['frame']:06d}.jpg"
            source_rgb = Image.open(source).convert('RGB').resize((w, h)) if key.startswith('ego') else Image.new('RGB', (w, h), '#222222')
            marked = old['rgb'].copy()
            marked[old['missing'] & ~new['missing']] = [255, 70, 150]
            panels = [source_rgb, Image.fromarray(old['rgb']), Image.fromarray(new['rgb']), Image.fromarray(marked)]
            labels = ['Source RGB' if key.startswith('ego') else 'Novel view; no source photo', 'Baseline', 'Reveal probe (not accepted)', 'Pink: new surface coverage']
            for col, (panel, label) in enumerate(zip(panels, labels)):
                sheet.paste(panel, (col * w, n * (h + 26)))
                ImageDraw.Draw(sheet).text((col * w + 4, n * (h + 26) + h + 5), f'{key}: {label}', fill='white')
        sheet.save(out / 'comparison.jpg', quality=94)
        result['episodes'].append(dict(id=ep['id'], samples=rows, sheet=f"{ep['id']}/comparison.jpg"))
    changed = [p for p, h in audit['baseline_sha256'].items() if sha256(p) != h]
    result['baseline_preservation'] = dict(files_checked=len(audit['baseline_sha256']), changed=changed, passed=not changed)
    write_json(output / 'visibility-probe.json', result)
    if changed:
        raise RuntimeError(f'Baseline changed: {changed}')
    print(json.dumps(result['baseline_preservation']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reveal', nargs='+', required=True, help='Names of collision-only static objects to reveal in the probe')
    a = p.parse_args()
    probe(a.run, a.output, a.reveal)
