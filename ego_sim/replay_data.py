"""Prepare a common-world replay without extending unobserved object motion."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp



def reference_paths(episode, cfg):
    paths={'head':episode['head'][:,:3,3],
           'left':episode['hands'][:,0,0], 'right':episode['hands'][:,1,0]}
    if cfg.get('object',{}).get('shape','none')!='none' and cfg.get('object_motion')!='scene_initialization':
        points=episode['object'][:,:3,3]
        if np.isfinite(points).all(-1).any():paths['object']=points
    return paths


def camera_at_times(times, cameras, query):
    if np.any(np.diff(times) <= 0) or query[0] < times[0] - 1e-6 or query[-1] > times[-1] + 1e-6:
        raise ValueError("Camera keyframes must cover the requested replay")
    query = np.clip(query, times[0], times[-1])
    result = np.tile(np.eye(4), (len(query), 1, 1))
    result[:, :3, :3] = Slerp(times, Rotation.from_matrix(cameras[:, :3, :3]))(query).as_matrix()
    for axis in range(3):
        result[:, axis, 3] = np.interp(query, times, cameras[:, axis, 3])
    return result


def extend_tracks(episode, hand, geometry, hand_scale=1.):
    """Use saved world cameras for the full hand clip; missing box poses stay NaN."""
    times = hand["t"]
    camera = camera_at_times(geometry["t"], geometry["camera_poses"], times)
    to_world = lambda points: (np.einsum("tij,thkj->thki", camera[:, :3, :3], points * hand_scale)
                               + camera[:, None, None, :3, 3])
    valid = hand["valid"].astype(bool)
    hands, vertices = to_world(hand["hands_camera"]), to_world(hand["vertices_camera"])
    hands[~valid], vertices[~valid] = np.nan, np.nan
    objects = np.full((len(times), 4, 4), np.nan)
    # Match timestamps, never copy an observed prop beyond its tracked interval.
    for t, pose in zip(episode["t"], episode["object"]):
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > 1e-4:
            raise ValueError("Object and hand timestamps do not match")
        objects[i] = pose
    return {"t": times, "camera": camera, "head": camera.copy(), "hands": hands,
            "hand_vertices": vertices, "hand_valid": valid, "hand_faces": hand["faces"],
            "object": objects}


def load_tracks(run, episode):
    keys = ("t", "camera", "head", "hands", "hand_vertices", "hand_valid", "hand_faces", "object")
    tracks = {key: episode[key] for key in keys if key in episode}
    hand_path, geometry_path = run.parent / "vidihand/hands.npz", run / "gaussian-input.npz"
    cfg=json.loads((run / "scene.json").read_text())
    provenance = cfg.get("provenance", {})
    if hand_path.exists() and geometry_path.exists():
        with np.load(hand_path) as hand, np.load(geometry_path) as geometry:
            if len(hand["t"]) > len(episode["t"]):
                tracks = extend_tracks(episode, hand, geometry, provenance.get("hand_scale_factor", 1.))
    report = {"frames": len(tracks["t"]), "duration_s": float(tracks["t"][-1]),
              "object_interval_end_s": float(episode["t"][-1]),
              "object_pose_frames": int(np.isfinite(tracks["object"]).all((1, 2)).sum()),
              "head": provenance.get("head", "saved episode head"),
              "reference_trajectories_used": provenance.get("reference_trajectories_used", True),
              "coordinate_frame": "same mjlab world as the scene",
              "hand_trails": "left and right wrist (OpenPose joint 0); all 21 joints shown at current frame"}
    if provenance.get('hands') == 'raw MANO translation proxy':
        report['hand_trails'] = 'raw MANO translation proxies; no decoded wrist or finger joints'
    if cfg.get('full_hand_tracking'):
        report['hand_trails']='video-estimated 21 joints and MANO orientation; saved wrist positions retained; gaps labelled'
    elif cfg.get('three_point_tracking'):
        report['hand_trails']='decoded wrist joints with explicit interpolation/smoothing status; no finger reconstruction'
    if cfg.get('object',{}).get('shape')=='none' or cfg.get('object_motion')=='scene_initialization':
        report['object_pose_frames']=0
    if cfg.get('object_motion')=='scene_initialization':
        report['object_initialization']=cfg['object_initialization']
    return tracks, report

