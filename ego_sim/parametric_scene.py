"""Fit, build, and export reusable procedural furniture/prop scenes to mjlab.

The preview backend is explicitly not Blender. The Blender backend requires a
real Blender executable and records its version; it never silently falls back.
Every invocation writes a fresh output directory for reviewable iteration.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from .interaction_alignment import world_support
from .mesh_interaction import object_track
from .parametric_assets import export_preview, parts_for
from .parametric_fit import fit_furniture
from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .scene_diagnostics import read_npz
from .shared_world import verify_world

ROOT = Path(__file__).resolve().parents[1]


def resolve(path, base=ROOT):
    p = Path(path); return p if p.is_absolute() else base/p


def scene_config(assets):
    can = next(a for a in assets if a['kind'] == 'food_can'); p = can['parameters']
    static = []
    for asset in assets:
        if asset['kind'] == 'food_can': continue
        static.append(dict(name=asset['id'], shape='mesh', asset_npz=f"../../assets/{asset['id']}.npz",
                           position=asset['position'], quaternion=Rotation.from_euler('z', asset['yaw']).as_quat(scalar_first=True).tolist(),
                           mass_kg=1, friction=.6))
    return dict(object=dict(shape='mesh', asset_npz=f"../../assets/{can['id']}.npz",
        size_m=[p['radius']*2, p['radius']*2, p['height']], mass_kg=p['mass_kg'], friction=p['friction']),
        physical_scene=dict(static_objects=static), support=dict(size_m=[1, 1]),
        hand_tracking=True, calibrated_render_camera=True, render_background_mesh=False,
        appearance='procedural_lit', physics=dict(max_contacts=512, max_constraints=1536, timestep_s=.002),
        viewer=dict(distance=3.4, elevation=-35, azimuth=30, lookat=[0, .35, -.10]),
        replay=dict(default_background='纹理网格'),
        provenance=dict(geometry='editable procedural object assets', scale_measured=False,
                        trajectories='estimated reference playback, not demonstrated physical grasp'))


def export_episodes(parameters, output):
    assets = parameters['assets']; cfg = scene_config(assets); count = len(cfg['physical_scene']['static_objects'])
    if parameters.get('background'):
        cfg.update(background_asset_npz='../../assets/background.npz', render_background_mesh=True)
        for a in cfg['physical_scene']['static_objects']:
            if next(x for x in assets if x['id'] == a['name'])['kind'] == 'floor': a['collision_only'] = True
    can = next(a for a in assets if a['kind'] == 'food_can')['parameters']
    for ep in parameters['episodes']:
        source = Path(ep['source']); dest = output/ep['id']; folder = dest/'mjlab'; folder.mkdir(parents=True)
        data = read_npz(source/'mjlab/episode.npz'); report = json.loads((source/'reconstruction.json').read_text())
        corrections = np.array(report['support_constraints'].get('camera_corrections', np.zeros((len(data['t']), 3))))
        if corrections.shape != (len(data['t']), 3): raise ValueError('Invalid legacy camera correction shape')
        # Explicitly undo the disproven support snap in the legacy reference.
        for name in ('camera', 'head'): data[name] = data[name].copy(); data[name][:, :3, 3] -= corrections
        for name in ('hands', 'hand_vertices'): data[name] = data[name]-corrections[:, None, None, :]
        keys = read_npz(source/'object-keyframes.npz'); rows = []
        for i, t in enumerate(keys['t']):
            rows.append(dict(time=float(t), pose=keys['object_raw'][i], accepted=bool(keys['accepted'][i]), resting=bool(keys['resting'][i])))
        data['object'], data['object_state'], track = object_track(rows, data['t'], can['radius'], can['height'], 1.5)
        data['static_box_textures'] = np.full((count, 8, 8, 3), 200, np.uint8)
        np.savez_compressed(folder/'episode.npz', **data); write_json(folder/'scene.json', cfg)
        (dest/'capture').symlink_to((source/'capture').resolve(), target_is_directory=True)
        write_json(dest/'reconstruction.json', dict(status='reference_only_unvalidated_world_placement',
            source=str(source), unsupported_legacy_joint_shift_removed=True,
            maximum_removed_shift=float(np.linalg.norm(corrections, axis=1).max()),
            support_constraints=dict(groups=[], applied=False, placement_validated=False),
            human_grasp_dynamics_validated=False, object=track, metric_scale_measured=False))
    # A separate episode uses the original photo cameras, with no camera fitting.
    evidence = read_npz(parameters['photo_evidence']); n = len(evidence['camera']); photo = output/'photos'; folder = photo/'mjlab'
    folder.mkdir(parents=True); (photo/'capture/images').mkdir(parents=True)
    from PIL import Image
    for i, rgb in enumerate(evidence['rgb']): Image.fromarray(rgb).save(photo/f'capture/images/{i:06d}.jpg')
    poses = np.broadcast_to(np.eye(4), (n, 4, 4)).copy(); poses[:, :3, 3] = [0, 0, 10]
    np.savez_compressed(folder/'episode.npz', t=np.arange(n, dtype=float), object=poses, camera=evidence['camera'], head=evidence['camera'],
        hands=np.full((n, 2, 21, 3), np.nan), intrinsics=evidence['intrinsics'][0], intrinsics_per_frame=evidence['intrinsics'],
        image_size=evidence['rgb'].shape[2:0:-1], top_rgb=np.full((8, 8, 3), 200, np.uint8),
        static_box_textures=np.full((count, 8, 8, 3), 200, np.uint8))
    write_json(folder/'scene.json', cfg)


def build(parameters, output, backend, blender=None):
    ids = [a['id'] for a in parameters['assets']]
    if len(set(ids)) != len(ids): raise ValueError('Asset ids must be unique')
    from .shared_world import identifier
    for asset in parameters['assets']:
        identifier(asset['id'])
        if not np.isfinite([*asset['position'], asset['yaw']]).all(): raise ValueError('Nonfinite asset pose')
        for key, value in asset['parameters'].items():
            if isinstance(value, (int, float)) and not np.isfinite(value): raise ValueError(f'Nonfinite {key}')
            if key in ('length', 'depth', 'height', 'width', 'radius', 'rim_radius', 'top_thickness', 'thickness',
                       'tube_radius', 'leg_radius', 'seat_height', 'back_height', 'mass_kg') and value <= 0:
                raise ValueError(f'{key} must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    write_json(output/'parameters.json', parameters)
    blueprint = dict(schema='ego_sim.blender_blueprint.v1', assets=[dict(a, parts=parts_for(a)) for a in parameters['assets']])
    write_json(output/'blueprint.json', blueprint)
    report = dict(status='building', backend=backend, blender_executed=False, training_ready=False,
                  placement_validated=False, human_grasp_dynamics_validated=False, asset_reports=[])
    write_json(output/'build.json', report)
    try:
        if backend == 'blender':
            executable = blender or shutil.which('blender')
            if not executable: raise FileNotFoundError('Blender is required for --backend blender; no fallback is permitted')
            with (output/'blender.log').open('w') as log:
                subprocess.run([str(executable), '--background', '--factory-startup', '--python-exit-code', '1',
                    '--python', str(ROOT/'scripts/build_parametric_blender.py'), '--', str(output/'blueprint.json'),
                    str(output/'assets')], check=True, stdout=log, stderr=subprocess.STDOUT)
            exported = json.loads((output/'assets/blender-export.json').read_text())
            if not exported['blender_executed']: raise RuntimeError('Missing Blender execution proof')
            report.update(blender_executed=True, blender_version=exported['version'], asset_reports=exported['assets'])
        elif backend == 'preview':
            for asset in parameters['assets']:
                report['asset_reports'].append(dict(id=asset['id'], **export_preview(asset, output/'assets')))
        else: raise ValueError(backend)
        if parameters.get('background'):
            from .parametric_background import export
            report['background'] = export(parameters, output/'assets/background.npz')
        export_episodes(parameters, output)
        report['status'] = 'geometry_exported_interaction_unvalidated'
        report['assets_sha256'] = {str(p.relative_to(output)): sha256(p) for p in sorted((output/'assets').glob('*')) if p.is_file()}
        report['parameters_sha256'] = sha256(output/'parameters.json')
        sources = [Path(__file__), ROOT/'ego_sim/parametric_assets.py', ROOT/'ego_sim/parametric_fit.py',
            ROOT/'ego_sim/parametric_background.py', ROOT/'ego_sim/parametric_validate.py',
            ROOT/'ego_sim/scene.py', ROOT/'ego_sim/mesh_assets.py', ROOT/'scripts/build_parametric_blender.py']
        report['code_sha256'] = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
        for p in sources:
            dest = output/'source-snapshot'/p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
        inputs = [Path(parameters['photo_evidence'])]
        inputs += [Path(a['texture_source']) for a in parameters['assets'] if a.get('texture_source')]
        for e in parameters['episodes']:
            inputs.extend(Path(e['source'])/p for p in ['mjlab/episode.npz', 'object-keyframes.npz', 'reconstruction.json'])
        if parameters.get('background'):
            inputs.extend(Path(parameters['background'][k]) for k in ['surface', 'predictions', 'masks'])
        report['input_sha256'] = {str(p): sha256(p) for p in inputs}
    except Exception as e:
        report.update(status='failed', error=str(e)); write_json(output/'build.json', report); raise
    write_json(output/'build.json', report)
    return report


def fit(recipe_path, output):
    recipe_path = Path(recipe_path).resolve(); recipe = json.loads(recipe_path.read_text()); output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    world = resolve(recipe['world']); verify_world(world)
    support = world_support(world, recipe['support_profile'])
    assets, reports = fit_furniture(world, support, recipe['fit_profile'], output)
    can_source = resolve(recipe['can_asset']); observed_can = read_npz(can_source)
    extent = np.ptp(observed_can['collision_vertices_0'], axis=0)
    r, h = float((extent[0]+extent[1])/4), float(extent[2])
    reference = read_npz(resolve(recipe['episodes'][0]['source'])/'object-keyframes.npz')
    first = int(np.flatnonzero(reference['accepted'])[0]); pose = reference['object_raw'][first]
    assets.append(dict(id='can', kind='food_can', position=pose[:3, 3].tolist(), yaw=0.,
        quaternion=Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True).tolist(),
        scene_pose_source='first accepted ego estimate before the rejected support snap; world placement unvalidated',
        parameters=dict(recipe['can_priors'], radius=float(r), height=float(h)),
        texture_source=str(can_source), evidence='upstream multi-view rigid object fit; see source asset provenance',
        inferred_parts=['rim profile', 'pull tab detail', 'closed bottom', 'mass', 'friction']))
    lo, hi = support['floor_bounds']; center = (lo+hi)/2; size = hi-lo
    assets.append(dict(id='floor', kind='floor', position=[*center.tolist(), support['floor']], yaw=0.,
        parameters=dict(length=float(size[0]), depth=float(size[1]), thickness=.03),
        evidence='learned pointmap floor height and bounded extent', inferred_parts=['planarity']))
    parameters = dict(schema='ego_sim.parametric_scene.v1', units='model meters; metric scale unmeasured',
        world_from_photo=support['world'].tolist(), assets=assets, photo_evidence=str(output/'photo-evidence.npz'),
        episodes=[dict(id=e['id'], source=str(resolve(e['source']))) for e in recipe['episodes']],
        recipe=str(recipe_path), recipe_sha256=sha256(recipe_path),
        camera_policy='fixed original photo cameras; no joint object/camera snapping')
    if recipe.get('retain_observed_background', False):
        manifest = json.loads((world/'world.json').read_text())
        parameters['background'] = dict(surface=support['inputs']['surface'], masks=support['inputs']['instance_masks'],
            predictions=str(Path(support['inputs']['photo_run'])/'predictions.npz'), pixel_maps=manifest['source_to_prediction_pixels'])
    write_json(output/'parameters.json', parameters)
    write_json(output/'fit.json', dict(tables=reports, floor_height=support['floor'], metric_scale_measured=False,
        chair_fit='back plane and dimensions from multi-view points; hidden structure is a prior',
        cameras_changed=False, held_out_evaluation=False))
    return parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('fit'); p.add_argument('recipe', type=Path); p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('build'); p.add_argument('parameters', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--backend', choices=['blender', 'preview'], default='blender'); p.add_argument('--blender')
    args = parser.parse_args()
    if args.command == 'fit': fit(args.recipe, args.output)
    else: build(json.loads(args.parameters.read_text()), args.output, args.backend, args.blender)


if __name__ == '__main__': main()
