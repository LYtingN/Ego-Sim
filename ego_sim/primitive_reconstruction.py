"""First-pass rigid primitive fitting from RGB predictions, without source CAD.

Supported priors are upright cylinders, rectangular tables and open trays.
Dimensions and poses are fitted; thickness, hidden legs and material dynamics
are explicitly assumed. This is a diagnostic backend, not general mesh recovery.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .replay_data import camera_at_times


def plane(points):
    import open3d as o3d
    o3d.utility.random.seed(0)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    coefficients, ids = cloud.segment_plane(distance_threshold=.012, ransac_n=3,
                                            num_iterations=1000)
    return np.asarray(coefficients), points[ids]


def rectangle(points):
    lo, hi = np.quantile(points[:, :2], [.02, .98], axis=0)
    xy = points[:, :2][((points[:, :2] >= lo) & (points[:, :2] <= hi)).all(1)]
    (x, y), (w, h), angle = cv2.minAreaRect(xy.astype('float32'))
    return np.array([x, y]), np.array([w, h]), np.deg2rad(angle)


def silhouette(vertices, camera, K, samples=80):
    local = (vertices-camera[:3, 3]) @ camera[:3, :3]
    uvz = local @ K.T
    uv = (uvz[:, :2]/np.maximum(uvz[:, 2:3], .01)).astype('float32')
    hull = cv2.convexHull(uv)[:, 0].astype(float)
    edges = np.roll(hull, -1, axis=0)-hull
    lengths = np.linalg.norm(edges, axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    query = np.linspace(0, cumulative[-1], samples, endpoint=False)
    ids = np.minimum(np.searchsorted(cumulative, query, side='right')-1, len(hull)-1)
    return hull[ids]+edges[ids]*((query-cumulative[ids])/np.maximum(lengths[ids], 1e-9))[:, None]


def cylinder(radius, height):
    a = np.arange(64)*2*np.pi/64
    ring = np.column_stack([radius*np.cos(a), radius*np.sin(a)])
    return np.concatenate([np.column_stack([ring, np.full(64, z)]) for z in [-height/2, height/2]])


def mask_contour(mask):
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0]
    return contour[np.linspace(0, len(contour)-1, 80).astype(int)]


def fit(run, recipe_path):
    recipe = json.loads(recipe_path.read_text())
    selection_path = run/'source-selection.json'
    source_info = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    out = run/'mjlab'
    out.mkdir(exist_ok=False)
    pred = dict(np.load(run/'dense-calibrated/predictions.npz'))
    masks_data = np.load(run/'dense-calibrated/instance_masks.npz')
    prompts = json.loads((run/'semantic-prompts.json').read_text())
    all_masks, identities = masks_data['masks'], masks_data['ids'].tolist()
    temporal = np.load(run/'temporal/masks.npz')['masks']
    records = json.loads((run/'capture/frames.json').read_text())
    times = np.array([r['t'] for r in records])
    images = [run/'capture/images'/r['image'] for r in records]
    sample_ids = [r['source_frame'] for r in json.loads((run/'dense-calibrated/sampled_frames.json').read_text())]
    height, width = pred['depth_z'].shape[1:3]
    K = np.asarray(json.loads((run/'intrinsics.json').read_text()))

    def masks_for(label, i):
        indices = [identities.index(x['id']) for x in prompts['views'][i]['instances'] if x['label'] == label]
        return all_masks[i, indices].any(0) if indices else np.zeros(temporal.shape[1:], bool)

    def points_for(mask, i):
        small = cv2.warpPerspective(mask.astype('uint8'), pred['image_transforms'][i],
                                    (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        valid = small & pred['mask'][i, ..., 0].astype(bool)
        points = pred['pts3d'][i][valid]
        points = points[np.isfinite(points).all(1)]
        return points[::max(1, len(points)//6000)]

    first_table = points_for(masks_for(recipe['support_labels'][0], 0), 0)
    coefficients, table_points = plane(first_table)
    normal = coefficients[:3]
    center = np.median(table_points, axis=0)
    if normal @ (pred['camera_poses'][0, :3, 3]-center) < 0:
        normal = -normal
    xaxis = pred['camera_poses'][0, :3, 0].copy()
    xaxis -= normal*(xaxis@normal)
    xaxis /= np.linalg.norm(xaxis)
    world = np.eye(4)
    world[:3, :3] = np.stack([xaxis, np.cross(normal, xaxis), normal])
    world[:3, 3] = -world[:3, :3]@center
    pred['pts3d'] = pred['pts3d'] @ world[:3, :3].T + world[:3, 3]
    pred['camera_poses'] = world @ pred['camera_poses']
    cameras = camera_at_times(pred['t'], pred['camera_poses'], times)

    static, textures, inventory = [], [], []
    def add(name, shape, position, size, color, yaw=0.):
        static.append({'name': name, 'shape': shape, 'position': np.asarray(position).tolist(),
                       'size_m': np.asarray(size).tolist(), 'quaternion': Rotation.from_euler('z', yaw).as_quat(scalar_first=True).tolist(),
                       'mass_kg': 1., 'friction': .6})
        textures.append(np.broadcast_to(np.uint8(color), (256, 256, 3)).copy())

    table_heights = []
    for j, label in enumerate(recipe['support_labels']):
        # The strongest single-view plane supplies one coherent table; no manual edits.
        choices = []
        for i in range(len(pred['t'])):
            mask = masks_for(label, i)
            points = points_for(mask, i)
            if len(points) < 100:
                continue
            coeff, inliers = plane(points)
            if abs(coeff[2]) < .85:
                continue
            choices.append((len(inliers), i, mask, inliers))
        if not choices:
            inventory.append({'label': label, 'status': 'not_reconstructed'})
            continue
        _, i, mask, points = max(choices, key=lambda x: x[0])
        xy, size, yaw = rectangle(points)
        z = float(np.median(points[:, 2]))
        table_heights.append(z)
        color = np.median(np.array(Image.open(run/'dense-calibrated/images'/f'{i:06d}.png'))[mask], axis=0)
        thickness = recipe['priors']['table_thickness_m']
        add(f'table{j}_top', 'box', [*xy, z-thickness/2], [*size, thickness], color, yaw)
        floor = min(0., z)-recipe['priors']['table_height_m']
        leg_h = z-thickness-floor
        for n, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
            offset = Rotation.from_euler('z', yaw).apply([sx*size[0]*.43, sy*size[1]*.43, 0])
            add(f'table{j}_leg{n}', 'box', [*(xy+offset[:2]), floor+leg_h/2],
                [.025, .025, leg_h], color*.8, yaw)
        inventory.append({'label': label, 'source_view': i, 'status': 'fitted',
                          'limits': 'visible extent only; thickness and hidden legs assumed'})

    # Open trays are compound boxes: the interior is never a solid convex hull.
    tray_label = recipe.get('tray_label')
    candidates = []
    if tray_label:
        for i, view in enumerate(prompts['views']):
            for item in view['instances']:
                if item['label'] != tray_label:
                    continue
                x0, y0, x1, y1 = item['box']
                if min(x0, y0) < 4 or x1 > temporal.shape[2]-4 or y1 > temporal.shape[1]-4:
                    continue
                mask = all_masks[i, identities.index(item['id'])]
                points = points_for(mask, i)
                if len(points) > 100:
                    candidates.append((item['detection_score'], i, mask, points))
    if candidates:
        _, i, mask, points = max(candidates, key=lambda x: x[0])
        xy, size, yaw = rectangle(points)
        low, high = np.quantile(points[:, 2], [.08, .97])
        wall = recipe['priors']['tray_wall_thickness_m']
        tray_h = max(high-low, wall*3)
        color = np.median(np.array(Image.open(run/'dense-calibrated/images'/f'{i:06d}.png'))[mask], axis=0)
        add('tray_bottom', 'box', [*xy, low-wall/2], [*size, wall], color, yaw)
        for axis in range(2):
            for sign in [-1, 1]:
                offset = np.zeros(3); offset[axis] = sign*(size[axis]-wall)/2
                position = np.r_[xy, low+tray_h/2] + Rotation.from_euler('z', yaw).apply(offset)
                wall_size = np.r_[size, tray_h]; wall_size[axis] = wall
                add(f'tray_wall{axis}_{sign}', 'box', position, wall_size, color, yaw)
        inventory.append({'label': tray_label, 'source_view': i, 'status': 'fitted_open_tray',
                          'limits': 'planar walls and constant thickness assumed'})

    # Fit one complete cylinder, then track its pose with the same fixed dimensions.
    object_points = [points_for(temporal[index], i) for i, index in enumerate(sample_ids)]
    if len(object_points[0]) < 20:
        raise ValueError('Initial object is not sufficiently observed')
    cloud = object_points[0]
    c0 = np.median(cloud, axis=0)
    r0 = max(np.linalg.norm(np.ptp(cloud[:, :2], axis=0))/2.8, .008)
    h0 = max(float(np.quantile(cloud[:, 2], .95)), .02)
    first_contour = mask_contour(temporal[0])
    contour_tree = cKDTree(first_contour)

    def initial_error(p):
        x, y, radius, h = p
        vertices = cylinder(radius, h)+[x, y, h/2]
        uv = silhouette(vertices, cameras[0], K)
        distance = contour_tree.query(uv)[0]
        reverse = cKDTree(uv).query(first_contour)[0]
        return np.r_[distance, reverse, (np.array([x, y])-c0[:2])*20]

    initial = least_squares(initial_error, [*c0[:2], r0, h0],
                            bounds=([-10, -10, .005, .01], [10, 10, .5, 1.]),
                            diff_step=1e-3, max_nfev=100, loss='soft_l1')
    x, y, radius, object_h = initial.x
    vertices = cylinder(radius, object_h)
    object_color = np.median(np.array(Image.open(images[0]))[temporal[0]], axis=0).astype('uint8')
    centers = np.array([np.median(p, axis=0) if len(p) >= 20 else [np.nan]*3 for p in object_points])
    valid_centers = np.isfinite(centers).all(1)
    center_prior = np.stack([np.interp(times, pred['t'][valid_centers], centers[valid_centers, axis])
                             for axis in range(3)], axis=1)
    poses = np.full((len(times), 4, 4), np.nan)
    pose = np.array([x, y, object_h/2, 0., 0.])
    scores = []
    for i, mask in enumerate(temporal):
        contour = mask_contour(mask)
        if contour is None or mask.sum() < 30:
            scores.append({'frame': i, 'status': 'missing'}); continue
        distance = cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, 3)
        camera = cameras[i]
        prior_depth = float((center_prior[i]-camera[:3, 3]) @ camera[:3, 2])
        previous = pose.copy()

        def motion_error(p):
            rot = Rotation.from_rotvec([p[3], p[4], 0]).as_matrix()
            projected = silhouette(vertices@rot.T+p[:3], camera, K)
            outside = map_coordinates(distance, projected[:, ::-1].T, order=1, mode='nearest')
            reverse = cKDTree(projected).query(contour)[0]
            depth = (p[:3]-camera[:3, 3]) @ camera[:3, 2]
            return np.r_[outside, reverse, (depth-prior_depth)*80,
                         (p[:3]-previous[:3])*8, (p[3:]-previous[3:])*2]

        result = least_squares(motion_error, pose, diff_step=1e-3, max_nfev=45, loss='soft_l1', f_scale=3.)
        pose = result.x
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_rotvec([pose[3], pose[4], 0]).as_matrix()
        matrix[:3, 3] = pose[:3]
        poses[i] = matrix
        projected = silhouette(vertices@matrix[:3, :3].T+pose[:3], camera, K)
        rendered = np.zeros_like(mask, dtype='uint8')
        cv2.fillConvexPoly(rendered, projected.round().astype('int32'), 1)
        iou = float((rendered.astype(bool)&mask).sum()/max(1, (rendered.astype(bool)|mask).sum()))
        scores.append({'frame': i, 'mask_iou_fit_diagnostic': iou, 'status': 'estimated'})
        if i % 30 == 0:
            print(f'Cylinder fitting {i}/{len(times)} IoU={iou:.3f}', flush=True)

    # A camera is a head proxy. No unobserved human wrists or finger joints are fabricated.
    hands = np.full((len(times), 2, 21, 3), np.nan)
    cfg = {'object': {'shape': 'cylinder', 'size_m': [radius*2, radius*2, object_h],
                      'mass_kg': recipe['priors']['mass_kg'], 'friction': recipe['priors']['friction']},
           'support': {'size_m': [1., 1.]},
           'physical_scene': {'floor_z_m': min([0., *table_heights])-recipe['priors']['table_height_m'],
                              'static_objects': static},
           'calibrated_render_camera': True, 'hand_tracking': False,
           'replay': {'comparison_panels': True, 'default_background': '实体场景',
                      'notice': '自动拟合试跑：相机代理轨迹，无手部/机器人重建。自由物理仅演示碰撞；抓取执行未验证。'},
           'provenance': {'reference_trajectories_used': False, 'source_is_synthetic': source_info.get('source_is_synthetic'),
                          'head': 'MapAnything RGB camera estimate, not anatomical head',
                          'hands': 'not estimated; no ViDiHand and no recorded robot state imported',
                          'geometry': 'MapAnything + Grounding DINO + SAM2 + primitive fitting; NOT full Real2Gym',
                          'manual_geometry_corrections': False, 'training_status': 'diagnostic only',
                          'priors': recipe['priors'], 'scene_ground_truth_imported': False}}
    np.savez_compressed(out/'episode.npz', t=times, camera=cameras, head=cameras, hands=hands,
                        object=poses, object_observed=np.isfinite(poses).all((1, 2)),
                        intrinsics=K, image_size=[temporal.shape[2], temporal.shape[1]],
                        distortion=np.zeros(4), xyz=np.empty((0, 3)), rgb=np.empty((0, 3), 'uint8'),
                        top_rgb=np.broadcast_to(object_color, (256, 256, 3)),
                        static_box_textures=np.stack(textures))
    (out/'scene.json').write_text(json.dumps(cfg, indent=2)+'\n')
    report = {'frames': len(times), 'duration_s': float(times[-1]), 'inventory': inventory,
              'object_size_m': cfg['object']['size_m'], 'fit_diagnostics': scores,
              'source': 'RGB + recorded intrinsics only', 'manual_geometry_corrections': False,
              'independent_validation': False, 'training_ready': False,
              'limits': ['parametric shape priors', 'estimated scale', 'no hands/robot reconstruction',
                         'no native grasp execution', 'no 3DGS'],
              'source_is_synthetic': source_info.get('source_is_synthetic')}
    (out/'quality.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['frames', 'duration_s', 'object_size_m', 'training_ready']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path); p.add_argument('recipe', type=Path)
    a = p.parse_args(); fit(a.run, a.recipe)
