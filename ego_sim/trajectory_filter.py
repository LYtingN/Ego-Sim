"""Gap-aware interpolation and time-domain smoothing with explicit provenance."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


def filter_positions(times, positions, query, max_gap=.65, sigma=.1, max_speed=6.):
    times, raw, query = np.asarray(times), np.asarray(positions, float), np.asarray(query)
    if times.ndim!=1 or query.ndim!=1 or raw.shape!=(len(times),3) or not len(times) or not len(query):
        raise ValueError('Expected nonempty times, query times and N x 3 positions')
    if not np.isfinite(times).all() or not np.isfinite(query).all() or max_gap<=0 or sigma<0 or max_speed<=0:
        raise ValueError('Invalid filtering times or settings')
    if np.any(np.diff(times) <= 0) or np.any(np.diff(query) <= 0):
        raise ValueError('Times must be strictly increasing')
    valid = np.isfinite(raw).all(-1)
    rejected = np.zeros(len(times), bool)
    ids = np.flatnonzero(valid)
    for left, middle, right in zip(ids[:-2], ids[1:-1], ids[2:]):
        if times[right]-times[left] > 2*max_gap:
            continue
        speeds = [np.linalg.norm(raw[middle]-raw[left])/(times[middle]-times[left]),
                  np.linalg.norm(raw[right]-raw[middle])/(times[right]-times[middle])]
        bridge = np.linalg.norm(raw[right]-raw[left])/(times[right]-times[left])
        if min(speeds) > max_speed and bridge < max_speed/2:
            rejected[middle] = True
    valid &= ~rejected
    ids = np.flatnonzero(valid)
    values = np.full((len(query), 3), np.nan)
    labels = np.full(len(query), 'missing', dtype='<U20')
    segments = np.full(len(query), -1, int)
    for segment, chunk in enumerate(np.split(ids, np.flatnonzero(np.diff(times[ids]) > max_gap)+1)):
        if not len(chunk):
            continue
        selected = (query >= times[chunk[0]]-1e-9) & (query <= times[chunk[-1]]+1e-9)
        if len(chunk) == 1:
            selected &= np.isclose(query, times[chunk[0]], atol=1e-6, rtol=0)
        if not selected.any():
            continue
        q = query[selected]
        values[selected] = np.column_stack([np.interp(q, times[chunk], raw[chunk, a]) for a in range(3)])
        labels[selected] = 'interpolated'
        segments[selected] = segment
        exact = np.min(np.abs(q[:, None]-times[chunk]), axis=1) < 1e-6
        labels[np.flatnonzero(selected)[exact]] = 'observed'
    interpolated = values.copy()
    if sigma > 0 and len(query) > 1:
        for segment in np.unique(segments[segments >= 0]):
            selected = np.flatnonzero(segments == segment)
            if len(selected) >= 3:
                values[selected] = gaussian_filter1d(values[selected], sigma/np.median(np.diff(query)), axis=0, mode='nearest')
    return dict(values=values, unsmoothed=interpolated, source_valid=valid, source_rejected=rejected,
                status=labels, segment=segments, smoothing_displacement=np.linalg.norm(values-interpolated, axis=-1))


def pose_interpolation(times, poses, query):
    times, poses, query = np.asarray(times), np.asarray(poses), np.asarray(query)
    if len(times)<2 or poses.shape!=(len(times),4,4) or not len(query):
        raise ValueError('At least two poses and one query are required')
    if not np.isfinite(poses).all() or not np.isfinite(times).all() or not np.isfinite(query).all() or np.any(np.diff(times)<=0) or np.any(np.diff(query)<0):
        raise ValueError('Invalid pose samples or non-increasing times')
    if query[0] < times[0]-1e-8 or query[-1] > times[-1]+1e-8:
        raise ValueError('No pose extrapolation outside observed interval')
    result = np.tile(np.eye(4), (len(query), 1, 1))
    result[:, :3, :3] = Slerp(times, Rotation.from_matrix(poses[:, :3, :3]))(np.clip(query, times[0], times[-1])).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(query, times, poses[:, a, 3]) for a in range(3)])
    return result
