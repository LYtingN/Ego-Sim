"""Read-only, evidence-scoped audit of a parametric scene and its episodes.

Expected objects come from a reviewed manifest, not an invented detector result.
Native render probes are optional and run separately in the mjlab environment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def isolated_output(baseline, output):
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError('Diagnostic output must be separate from the baseline tree')
    return baseline, output


def inventory_check(assets, expected):
    counts = Counter(a['kind'] for a in assets)
    return [dict(item, present_count=counts[item['kind']],
                 missing_count=max(0, item['minimum_count'] - counts[item['kind']]),
                 scope='explicit object assets only; background fragments are not object assets')
            for item in expected]


def trajectory_check(data, declared_states=None):
    times = data['t']
    states = dict(zip(*np.unique(data['object_state'].astype(str), return_counts=True)))
    states = {k: int(v) for k, v in states.items()}
    valid = np.isfinite(data['object']).all(axis=(1, 2))
    increasing = bool(np.isfinite(times).all() and (np.diff(times) > 0).all())
    adjacent = valid[:-1] & valid[1:]
    speeds = (np.linalg.norm(np.diff(data['object'][:, :3, 3], axis=0), axis=1)[adjacent]
              / np.diff(times)[adjacent]) if increasing else np.array([])
    return dict(frames=len(times), strictly_increasing_times=increasing,
                sample_rate_hz=float(1 / np.median(np.diff(times))) if increasing and len(times) > 1 else None,
                finite_object_frames=int(valid.sum()), exported_state_counts=states,
                declared_state_counts=declared_states,
                declared_counts_match_export=states == declared_states if declared_states is not None else None,
                max_translation_speed_model_m_s=float(speeds.max()) if len(speeds) else None,
                speed_is_accuracy_score=False,
                inferred_tail_frames=states.get('inferred_stationary_tail', 0),
                interpolation_is_independent_observation=False)


def baseline_files(root):
    """Hash scene inputs plus reports; follow asset symlinks without copying meshes."""
    files = {root / 'parameters.json', root / 'build.json'}
    files.update(p for p in (root / 'assets').glob('*') if p.is_file())
    for ep in read_json(root / 'parameters.json')['episodes']:
        folder = root / ep['id']
        files.update(folder.glob('*.json'))
        files.update(folder.glob('*.npz'))
        files.update((folder / 'mjlab').glob('*.json'))
        files.add(folder / 'mjlab/episode.npz')
    return {str(p.resolve()): sha256(p) for p in sorted(files) if p.is_file()}


def audit(root, output, manifest):
    root, output = isolated_output(root, output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise ValueError('Use a new audit directory to retain previous evidence')
    params, build = read_json(root / 'parameters.json'), read_json(root / 'build.json')
    expectations = read_json(manifest)
    rows = []
    for ep in params['episodes']:
        folder = root / ep['id']
        cfg = read_json(folder / 'mjlab/scene.json')
        recon = read_json(folder / 'reconstruction.json') if (folder / 'reconstruction.json').exists() else {}
        support_path = folder / 'mjlab/reference-support-check.json'
        with np.load(folder / 'mjlab/episode.npz', allow_pickle=False) as data:
            trajectory = trajectory_check(data, recon.get('object', {}).get('state_counts'))
        rows.append(dict(id=ep['id'], trajectory=trajectory,
            collision_only_objects=[o['name'] for o in cfg.get('physical_scene', {}).get('static_objects', [])
                                    if o.get('collision_only')],
            provenance=cfg.get('provenance', {}),
            support_check=read_json(support_path) if support_path.exists() else None,
            static_iou_before=recon.get('static_iou_before_median'),
            static_iou_after=recon.get('static_iou_after_median')))
    flags = {k: v for k, v in build.items() if isinstance(v, bool)}
    report = dict(schema='ego_sim.scene_diagnostics.v1', baseline=str(root),
        manifest=str(Path(manifest).resolve()), manifest_sha256=sha256(manifest),
        review_method='interactive coding-agent review plus deterministic checks; no unattended VLM service',
        inventory=inventory_check(params['assets'], expectations.get('expected_objects', [])),
        reviewed_observations=expectations.get('observations', []),
        background=build.get('background', {}), background_sources=params.get('background', {}),
        existing_validation_claims=flags, existing_claims_reverified=False, episodes=rows,
        landing_review=read_json(root / 'landing-review.json') if (root / 'landing-review.json').exists() else None,
        baseline_sha256=baseline_files(root), source_sha256=sha256(__file__),
        evaluation_limits=['Image-mask agreement is not metric 3D ground truth.',
                           'Static support does not validate grasp, transport or release.',
                           'Inferred geometry and inferred poses must remain explicitly labelled.'])
    write_json(output / 'audit.json', report)
    print(json.dumps(dict(output=str(output), missing_objects=[x['kind'] for x in report['inventory'] if x['missing_count']],
                          stale_state_counts=[x['id'] for x in rows if x['trajectory']['declared_counts_match_export'] is False])))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--manifest', required=True, type=Path)
    a = p.parse_args()
    audit(a.run, a.output, a.manifest)
