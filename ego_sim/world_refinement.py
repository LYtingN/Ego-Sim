"""Bounded shared-asset fitting with fixed observations and per-view regression gates.

This CPU baseline fits scale and offset of an observed mesh. It does not invent
missing topology. Every candidate is checked against all registered observations;
failed candidates do not replace the committed asset or weaken the verifier.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .photo_texture import resize_transform


@dataclass(frozen=True)
class RefinementConfig:
    max_evaluations: int = 80
    max_dimension: int = 192
    verification_max_dimension: int = 512
    scale_fraction: float = .12
    offset_fraction: float = .06
    minimum_mean_gain: float = .005
    maximum_view_regression: float = .01
    target_iou: float = .8
    minimum_views: int = 2

    def validate(self):
        if (self.minimum_views < 2 or self.max_evaluations < 1 or self.max_dimension < 32
                or self.verification_max_dimension < self.max_dimension or not 0 < self.scale_fraction < .5
                or not 0 < self.offset_fraction < .5 or self.minimum_mean_gain <= 0
                or not 0 <= self.maximum_view_regression <= .05 or not 0 < self.target_iou <= 1):
            raise ValueError('Invalid bounded-refinement configuration')
        return asdict(self)


def validate_observations(obs):
    masks, valid = obs['masks'], obs['valid']
    if masks.ndim != 3 or masks.shape != valid.shape or len(masks) < 1:
        raise ValueError('Expected observed masks and visibility of shape [N,H,W]')
    for key in ('camera_to_world', 'object_to_world'):
        matrices = obs[key]
        if matrices.shape != (len(masks), 4, 4) or not np.isfinite(matrices).all():
            raise ValueError('Invalid observation poses')
        R = matrices[:, :3, :3]
        if (not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
                or not np.allclose(np.linalg.det(R), 1, atol=1e-4)
                or not np.allclose(matrices[:, 3], [0, 0, 0, 1])):
            raise ValueError('Observation poses must be rigid')
    from .world_registration import camera_matrix
    if obs['intrinsics'].shape != (len(masks), 3, 3): raise ValueError('Invalid observation intrinsics')
    for K in obs['intrinsics']: camera_matrix(K)
    if np.any((masks.astype(bool) & valid.astype(bool)).sum((1, 2)) < 4):
        raise ValueError('Every observation needs visible target pixels')


def render_silhouette(vertices, faces, K, camera_to_world, object_to_world, size):
    transform = np.linalg.inv(camera_to_world) @ object_to_world
    local = vertices @ transform[:3, :3].T + transform[:3, 3]
    mask = np.zeros(size[::-1], np.uint8)
    if not np.isfinite(local).all() or np.any(local[:, 2] <= 1e-5): return mask.astype(bool)
    uv = local @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    if np.max(np.abs(uv)) > 1e7: return mask.astype(bool)
    polygons = np.rint(uv[faces]).astype(np.int32)
    for tri in polygons:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask.astype(bool)


def evaluate(vertices, faces, observations, maximum=192):
    scores = []
    for i, target in enumerate(observations['masks']):
        h, w = target.shape
        factor = min(1., maximum / max(h, w)); size = (max(1, round(w * factor)), max(1, round(h * factor)))
        K = resize_transform((w, h), size) @ observations['intrinsics'][i]
        target = cv2.resize(target.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        valid = cv2.resize(observations['valid'][i].astype(np.uint8), size,
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        mask = render_silhouette(vertices, faces, K, observations['camera_to_world'][i],
                                 observations['object_to_world'][i], size)
        target &= valid; mask &= valid
        union = int((target | mask).sum())
        scores.append(float((target & mask).sum() / union) if union else 0.)
    return np.asarray(scores)


def acceptance(before, after, config):
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != after.shape or not len(before) or not np.isfinite(after).all():
        return False, 'invalid_verification_scores'
    if np.any(after < before - config.maximum_view_regression): return False, 'view_regression'
    if after.mean() - before.mean() < config.minimum_mean_gain: return False, 'insufficient_improvement'
    return True, 'all_views_rechecked'


def fit(vertices, faces, observations, config=None):
    config = config or RefinementConfig(); config.validate(); validate_observations(observations)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid candidate mesh')
    # The same full mesh and frozen view set are used for selection and verification.
    before = evaluate(vertices, faces, observations, config.max_dimension)
    verified_before = evaluate(vertices, faces, observations, config.verification_max_dimension)
    if len(before) < config.minimum_views:
        return vertices.copy(), {'accepted': False, 'reason': 'insufficient_multiview_evidence',
            'parameters': [0.] * 6, 'before_iou': verified_before.tolist(), 'after_iou': verified_before.tolist(),
            'evaluations': 1, 'candidate_trials': [], 'config': asdict(config), 'target_reached': False,
            'verification_scope': 'insufficient views for shared 3D shape correction',
            'topology_completed': False, 'training_ready': False}
    center = (vertices.min(0) + vertices.max(0)) / 2
    extent = np.maximum(np.ptp(vertices, axis=0), np.linalg.norm(np.ptp(vertices, axis=0)) * .01)
    parameter = np.zeros(6)
    bounds = np.array([config.scale_fraction] * 3 + [config.offset_fraction] * 3)
    def transform(p): return (vertices - center) * (1 + p[:3]) + center + p[3:] * extent
    current_scores = before.copy()
    current_verified = verified_before.copy()
    trials = []
    evaluations = 1
    for fraction in (1., .5, .25):
        for _ in range(2):
            improved = False
            for dimension in range(6):
                for direction in (-1, 1):
                    if evaluations >= config.max_evaluations: break
                    proposal = parameter.copy()
                    proposal[dimension] = np.clip(proposal[dimension] + direction * bounds[dimension] * fraction,
                                                   -bounds[dimension], bounds[dimension])
                    if np.array_equal(proposal, parameter): continue
                    scores = evaluate(transform(proposal), faces, observations, config.max_dimension)
                    evaluations += 1
                    passes, reason = acceptance(before, scores, config)
                    better = passes and scores.mean() > current_scores.mean() + 1e-6
                    verified_scores = None
                    if better:
                        verified_scores = evaluate(transform(proposal), faces, observations,
                                                   config.verification_max_dimension)
                        passes, reason = acceptance(verified_before, verified_scores, config)
                        better = passes and verified_scores.mean() > current_verified.mean() + 1e-6
                    trials.append({'parameters': proposal.tolist(), 'mean_iou': float(scores.mean()),
                                   'minimum_iou': float(scores.min()), 'selected': bool(better), 'reason': reason,
                                   'verification_iou': verified_scores.tolist() if verified_scores is not None else None})
                    if better:
                        parameter, current_scores = proposal, scores
                        current_verified = verified_scores
                        improved = True
            if not improved or evaluations >= config.max_evaluations: break
    candidate = transform(parameter)
    # Fresh, higher-resolution verification outside the search. No masks or
    # thresholds are changed to make a proposed edit pass.
    verified_candidate = evaluate(candidate, faces, observations, config.verification_max_dimension)
    accepted, reason = acceptance(verified_before, verified_candidate, config)
    after = verified_candidate if accepted else verified_before
    report = {'accepted': bool(accepted), 'reason': reason, 'parameters': parameter.tolist(),
              'before_iou': verified_before.tolist(), 'after_iou': after.tolist(),
              'candidate_iou': verified_candidate.tolist(), 'evaluations': evaluations,
              'candidate_trials': trials, 'config': asdict(config),
              'target_reached': bool(np.all(after >= config.target_iou)),
              'verification_scope': 'silhouette consistency with fixed predicted masks; no physics certification',
              'topology_completed': False, 'training_ready': False}
    return (candidate if accepted else vertices.copy()), report


def refine_world(world, config=None):
    world = Path(world).resolve(); config = config or RefinementConfig(); config.validate()
    from .shared_world import verify_world
    verify_world(world)
    lock = world / '.refinement.lock'
    with lock.open('x') as handle: handle.write('bounded shared asset refinement\n')
    try:
        registry_path = world / 'assets/registry.json'
        registry = json.loads(registry_path.read_text())
        reports = []
        for asset in registry['assets']:
            if 'mesh' not in asset: continue
            mesh_path, observations_path = world / asset['mesh'], world / asset['observations']
            if sha256(mesh_path) != asset['mesh_sha256'] or sha256(observations_path) != asset['observations_sha256']:
                raise ValueError('Committed mesh or trusted observations changed')
            with np.load(mesh_path, allow_pickle=False) as data:
                vertices, faces = data['vertices'], data['faces']
            with np.load(observations_path, allow_pickle=False) as data: obs = dict(data)
            candidate, report = fit(vertices, faces, obs, config)
            if sha256(mesh_path) != asset['mesh_sha256'] or sha256(observations_path) != asset['observations_sha256']:
                raise ValueError('Inputs changed during candidate verification')
            folder = mesh_path.parent
            attempt = len(list(folder.glob('refinement-*.json')))
            report.update(asset_id=asset['id'], input_mesh_sha256=asset['mesh_sha256'],
                          observations_sha256=asset['observations_sha256'],
                          implementation_sha256=sha256(Path(__file__)),
                          checked_capture_ids=sorted(set(obs['capture_ids'].tolist())))
            if report['accepted']:
                revision = asset['revision'] + 1
                destination = folder / f'mesh-v{revision:03d}.npz'
                if destination.exists(): raise FileExistsError(destination)
                np.savez_compressed(destination, vertices=candidate, faces=faces)
                asset.update(revision=revision, mesh=str(destination.relative_to(world)), mesh_sha256=sha256(destination))
                # A changed shape invalidates object tracks referencing the previous geometry.
                affected = []
                rechecked = []
                for path in sorted((world / 'episodes').glob('*/episode.json')):
                    episode = json.loads(path.read_text())
                    if asset['id'] in episode.get('objects', {}):
                        track = episode['objects'][asset['id']]
                        indices = np.flatnonzero(obs['capture_ids'] == episode['id'])
                        if len(indices):
                            scores = np.asarray(report['after_iou'])[indices]
                            track.update(asset_revision=revision, status='rechecked_observed_views',
                                rechecked_view_ids=obs['view_ids'][indices].tolist(), mask_iou=scores.tolist(),
                                needs_revalidation=len(indices) < track.get('localized_frames', len(indices)))
                            rechecked.append(episode['id'])
                        else:
                            track.update(needs_revalidation=True, status='stale_asset_revision')
                            affected.append(episode['id'])
                        write_json(path, episode)
                report['invalidated_episodes'] = affected
                report['rechecked_episodes'] = rechecked
                write_json(registry_path, registry)
            write_json(folder / f'refinement-{attempt:03d}.json', report)
            reports.append({k: report[k] for k in ('asset_id', 'accepted', 'reason', 'before_iou', 'after_iou')})
        write_json(world / 'refinement.json', {'assets': reports, 'training_ready': False})
        return reports
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('world', type=Path)
    parser.add_argument('--max-evaluations', type=int, default=80)
    args = parser.parse_args()
    print(json.dumps(refine_world(args.world, RefinementConfig(max_evaluations=args.max_evaluations)), indent=2))


if __name__ == '__main__': main()
