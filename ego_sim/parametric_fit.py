"""Fit editable furniture to fixed photo cameras, masks and learned pointmaps."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .scene_diagnostics import read_npz


def rectangle_corners(p):
    x, y, length, depth, angle = p
    c, s = np.cos(angle), np.sin(angle); R = np.array([[c, -s], [s, c]])
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*[length/2, depth/2]@R.T+[x, y]


def project(xyz, C, K):
    q = (xyz-C[:3, 3])@C[:3, :3]; uvz = q@K.T
    return uvz[:, :2]/np.maximum(uvz[:, 2:], 1e-8)


def perimeter(p, n=32):
    corners = rectangle_corners(p)
    return np.concatenate([a+(b-a)*np.linspace(0, 1, n, endpoint=False)[:, None]
                           for a, b in zip(corners, np.roll(corners, -1, axis=0))])


def silhouette_metrics(p, evidence):
    values = []
    corners = np.c_[rectangle_corners(p), np.zeros(4)]
    for e in evidence:
        target = e['target']; mask = np.zeros_like(target, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(project(corners, e['camera'], e['K'])).astype('int32'), 1)
        union = (mask.astype(bool)|target).sum(); intersection = (mask.astype(bool)&target).sum()
        values.append({'view': e['view'], 'iou': float(intersection/max(union, 1))})
    return values


def refine_rectangle(initial, evidence):
    """Only geometry changes: cameras remain immutable, preventing joint-shift gauges."""
    prepared = []
    for e in evidence:
        target = e['target'].astype('uint8')
        contours, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)[:, 0].astype(float)
        contour = contour[np.linspace(0, len(contour)-1, 100).astype(int)]
        edge = np.ones_like(target); cv2.drawContours(edge, contours, -1, 0, 1)
        prepared.append((e, contour, cv2.distanceTransform(edge, cv2.DIST_L2, 3)))

    def residual(p):
        boundary = np.c_[perimeter(p), np.zeros(128)]; terms = []
        for e, contour, distance in prepared:
            uv = project(boundary, e['camera'], e['K'])
            terms.extend([map_coordinates(distance, uv[:, ::-1].T, order=1, mode='nearest'),
                          cKDTree(uv).query(contour)[0]])
        terms.append((p-initial)/np.array([.05, .05, .08, .05, .05]))
        return np.concatenate(terms)

    delta = np.array([.12, .12, initial[2]*.20, initial[3]*.20, .12])
    fit = least_squares(residual, initial, bounds=(initial-delta, initial+delta),
                        loss='soft_l1', f_scale=2., diff_step=1e-3, max_nfev=100)
    before, after = silhouette_metrics(initial, evidence), silhouette_metrics(fit.x, evidence)
    accepted = np.mean([r['iou'] for r in after]) >= np.mean([r['iou'] for r in before])
    return (fit.x if accepted else initial), dict(before=before, after=after, accepted=bool(accepted),
        source='fixed-camera tabletop mask boundary optimization', held_out=False,
        cameras_changed=False, metric_scale_measured=False, evaluations=fit.nfev)


def fit_furniture(world, support, profile, output):
    inputs = support['inputs']; pred = read_npz(Path(inputs['photo_run'])/'predictions.npz')
    masks = read_npz(inputs['instance_masks']); world_json = json.loads((Path(world)/'world.json').read_text())
    W = support['world']; xyz = pred['pts3d']@W[:3, :3].T+W[:3, 3]
    cams = W@pred['camera_poses']; K = pred['intrinsics']; rgb = np.uint8(np.clip(pred['img_no_norm']*255, 0, 255))
    all_masks = []
    for i in range(len(cams)):
        all_masks.append([cv2.warpPerspective(m.astype('uint8'), np.array(world_json['source_to_prediction_pixels'][i]),
            xyz.shape[2:0:-1], flags=cv2.INTER_NEAREST).astype(bool) for m in masks['masks'][i]])
    all_masks = np.asarray(all_masks); candidates = []
    for i in range(len(cams)):
        hsv = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2HSV)
        for j, key in enumerate(masks['ids']):
            if not str(key).startswith('table_'): continue
            target = all_masks[i, j] & pred['mask'][i, ..., 0].astype(bool)
            target &= (np.abs(xyz[i, ..., 2]) < profile['table_plane_tolerance'])
            target &= (hsv[..., 1] < profile['white_saturation']) & (hsv[..., 2] > profile['white_value'])
            if target.sum() < 200: continue
            xy = xyz[i][target, :2]; lo, hi = np.quantile(xy, [.02, .98], axis=0)
            xy = xy[((xy >= lo)&(xy <= hi)).all(1)]
            (x, y), (a, b), degrees = cv2.minAreaRect(xy.astype('float32'))
            angle = np.deg2rad(degrees)
            if a < b: a, b = b, a; angle += np.pi/2
            angle = (angle+np.pi/2)%np.pi-np.pi/2
            # Reject multi-object masks and tiny false detections before association.
            if not (profile['table_min_depth'] < b < profile['table_max_depth'] and a*b > .25): continue
            candidates.append(dict(view=i, source_id=str(key), p=np.array([x, y, a, b, angle]),
                                   camera=cams[i], K=K[i], target=target))
    groups = []
    for e in sorted(candidates, key=lambda x: (x['view'], x['source_id'])):
        for g in groups:
            if np.linalg.norm(e['p'][:2]-np.median([a['p'][:2] for a in g], axis=0)) < profile['association_distance']:
                g.append(e); break
        else: groups.append([e])
    groups = [g for g in groups if len(set(e['view'] for e in g)) >= profile['min_table_views']]
    if len(groups) != profile['expected_tables']:
        raise ValueError(f"Expected {profile['expected_tables']} tables; found {len(groups)} multi-view groups")
    assets, reports, archive = [], [], {}
    for i, group in enumerate(sorted(groups, key=lambda g: np.median([x['p'][1] for x in g]))):
        initial = np.median([e['p'] for e in group], axis=0)
        # Rectangle orientation has pi periodicity; median must not straddle that seam.
        initial[4] = np.angle(np.mean(np.exp(2j*np.array([e['p'][4] for e in group]))))/2
        fitted, report = refine_rectangle(initial, group)
        x, y, length, depth, yaw = fitted
        params = dict(profile['table_priors'], length=float(length), depth=float(depth), height=-support['floor'])
        assets.append(dict(id=f'table_{i}', kind='training_table', position=[float(x), float(y), 0.], yaw=float(yaw),
                           parameters=params, evidence='photo pointmap + multi-view tabletop silhouette',
                           inferred_parts=['underside_rail', 'columns', 'modesty_panel', 'feet', 'casters']))
        report.update(asset=f'table_{i}', initial=initial.tolist(), fitted=fitted.tolist(),
                      sources=[{'view': e['view'], 'mask_id': e['source_id']} for e in group])
        reports.append(report)
        for e in group: archive[f'table_{i}_view_{e["view"]}'] = e['target']
    # The main chair must appear in several views; peripheral single-view chairs
    # remain outside the reconstruction inventory instead of inventing an identity.
    chair_points = []
    for j, key in enumerate(masks['ids']):
        if not str(key).startswith('chair_'): continue
        if sum(all_masks[:, j].sum((1, 2)) > 200) < profile['min_chair_views']: continue
        for i in range(len(cams)):
            valid = all_masks[i, j] & pred['mask'][i, ..., 0].astype(bool)
            valid &= rgb[i].mean(-1) < 110
            chair_points.append(xyz[i][valid])
    points = np.concatenate(chair_points); points = points[np.isfinite(points).all(1)]
    floor = support['floor']; upper = points[(points[:, 2] > -.16)&(points[:, 2] < .12)]
    if len(upper) < 100: raise ValueError('Insufficient multi-view chair back evidence')
    center = np.median(upper[:, :2], axis=0); _, _, axes = np.linalg.svd(upper[:, :2]-center, full_matrices=False)
    width_axis = axes[0]; width = np.diff(np.quantile((upper[:, :2]-center)@width_axis, [.025, .975]))[0]
    lower = points[(points[:, 2] > floor+.30)&(points[:, 2] < floor+.55)]
    forward = np.array([-width_axis[1], width_axis[0]])
    if forward@(np.median(lower[:, :2], axis=0)-center) < 0: width_axis *= -1; forward *= -1
    depth = profile['chair_priors']['depth_to_width']*width
    seat_z = float(np.median(lower[:, 2])); height = float(np.quantile(upper[:, 2], .98)-floor)
    params = dict(profile['chair_priors'], width=float(width), depth=float(depth),
                  seat_height=seat_z-floor, back_height=height)
    location = center+forward*depth*.43
    assets.append(dict(id='chair_0', kind='caster_chair', position=[*location.tolist(), floor],
                       yaw=float(np.arctan2(width_axis[1], width_axis[0])), parameters=params,
                       evidence='multi-view dark chair pointmap, robust back-plane PCA',
                       inferred_parts=['hidden seat extent', 'tubes', 'casters', 'armrests', 'mesh-fabric approximation']))
    for asset in assets:
        if asset['kind'] != 'training_table': continue
        local_y = np.array([-np.sin(asset['yaw']), np.cos(asset['yaw'])])
        side = np.sign((location-np.array(asset['position'][:2]))@local_y)
        asset['parameters']['panel_offset'] = float(-side*abs(asset['parameters']['panel_offset']))
    archive.update(camera=cams, intrinsics=K, rgb=rgb, world_from_photo=W)
    np.savez_compressed(Path(output)/'photo-evidence.npz', **archive)
    return assets, reports
