"""Remove replaced furniture from an observed background mesh, retaining its atlas."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .scene_diagnostics import read_npz


def export(parameters, output):
    source = parameters['background']; data = read_npz(source['surface']); pred = read_npz(source['predictions'])
    masks = read_npz(source['masks']); W = np.array(parameters['world_from_photo'])
    v = data['bg_xyz']@W[:3, :3].T+W[:3, 3]; faces = data['bg_tri']; triangles = v[faces]
    center = triangles.mean(1); remove = np.zeros(len(faces), bool)
    # Clip only the fitted furniture neighbourhood. This keeps unrelated chairs.
    vicinity = np.zeros(len(faces), bool)
    for asset in parameters['assets']:
        p = asset['parameters']
        if asset['kind'] == 'training_table': bounds = [p['length']/2+.06, p['depth']/2+.06]; zlo, zhi = -p['height']-.02, .08
        elif asset['kind'] == 'caster_chair': bounds = [p['width']*.7, p['depth']*.85]; zlo, zhi = -.02, p['back_height']+.04
        else: continue
        local = (center-asset['position'])@Rotation.from_euler('z', asset['yaw']).as_matrix()
        inside = (np.abs(local[:, :2]) < bounds).all(1)&(local[:, 2] > zlo)&(local[:, 2] < zhi)
        vicinity |= inside
    indices = [j for j, k in enumerate(masks['ids']) if str(k).startswith(('table_', 'chair_'))]
    for i, C in enumerate(pred['camera_poses']):
        ids = np.flatnonzero((data['bg_texture_view'] == i)&vicinity)
        if not len(ids): continue
        raw = data['bg_xyz'][faces[ids]].mean(1); local = (raw-C[:3, 3])@C[:3, :3]
        uvz = local@pred['intrinsics'][i].T; uv = uvz[:, :2]/np.maximum(uvz[:, 2:], 1e-8)
        small = cv2.warpPerspective(masks['masks'][i, indices].any(0).astype('uint8'),
                                   np.array(source['pixel_maps'][i]), pred['pts3d'].shape[2:0:-1], flags=cv2.INTER_NEAREST)
        small = cv2.dilate(small, np.ones((5, 5), np.uint8))
        xy = np.rint(uv).astype(int); valid = (xy[:, 0] >= 0)&(xy[:, 0] < small.shape[1])&(xy[:, 1] >= 0)&(xy[:, 1] < small.shape[0])
        remove[ids[valid]] = small[xy[valid, 1], xy[valid, 0]] > 0
    # Plane points within a tabletop are unequivocally the replaced support.
    for asset in parameters['assets']:
        if asset['kind'] != 'training_table': continue
        p = asset['parameters']; local = (center-asset['position'])@Rotation.from_euler('z', asset['yaw']).as_matrix()
        remove |= (np.abs(local[:, :2]) < [p['length']/2+.025, p['depth']/2+.025]).all(1)&(np.abs(local[:, 2]) < .055)
    keep = faces[~remove]; vertices, inverse = np.unique(keep, return_inverse=True)
    np.savez_compressed(output, bg_xyz=v[vertices], bg_tri=inverse.reshape(-1, 3).astype('int32'),
                        bg_uv=data['bg_uv'][vertices], bg_rgb=data['bg_rgb'])
    report = dict(source=source['surface'], original_faces=len(faces), removed_furniture_faces=int(remove.sum()),
                  retained_faces=len(keep), collision=False, method='source-view semantics within fitted furniture bounds',
                  limitations='background remains an observed, incomplete mesh; removal may leave occluded holes')
    Path(output).with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
