"""Read source samples from a frozen episode without rerunning motion models."""

from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion.playback import camera_at_times
from ego_sim.perception.texture import source_camera_transform


def enabled(cfg):
    """Detect whether this request reuses frozen observations."""
    return cfg["rigid_motion"].get("source_mode", "registration") == "frozen_baseline"


def source_paths(cfg, identity):
    """Resolve source files for frozen observations."""
    folder = Path(cfg["baseline_scene"]) / identity / "mjlab"
    return [folder / "episode.npz", folder / "full-hand.npz", folder / "scene.json"]


def held_out_frames(settings, identity, source_frames):
    """Resolve holdouts to immutable frame IDs before selecting any sample subset."""
    frames = np.asarray(source_frames)
    stride = settings.get("validation_stride", 5)
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 3:
        raise ValueError("validation_stride must include the existing holdout offset 2")
    held = set(map(int, frames[np.arange(len(frames)) % stride == 2]))
    held.update(settings.get("evaluation_source_frames", {}).get(identity, []))
    # Retain legacy explicit subset-index prompts, but resolve them once to IDs.
    selected = settings.get("source_sample_indices", {}).get(identity, list(range(len(frames))))
    for index in settings.get("evaluation_indices", {}).get(identity, []):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(selected):
            raise ValueError("Evaluation index is outside the selected source samples")
        held.add(int(frames[selected[index]]))
    return held


def selected_hand_samples(settings, identity, hand):
    """Select real video ordinals, interpolating frozen hand points only for mask prompts."""
    ordinals = settings.get("source_frame_ordinals", {}).get(identity)
    if ordinals is None:
        indices = np.asarray(
            settings.get("source_sample_indices", {}).get(identity, list(range(len(hand["source_t"]))))
        )
        if (
            indices.ndim != 1
            or not len(indices)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or np.any(indices >= len(hand["source_t"]))
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError("Select ordered, unique frozen source sample indices")
        return dict(
            t=hand["source_t"][indices],
            source_frame=hand["source_frame"][indices],
            source_sample_index=indices,
            source_sample_brackets=np.column_stack([indices, indices]),
            hand_prompt_interpolated=np.zeros(len(indices), bool),
            camera_status=hand["source_camera_status"][indices],
            hand_valid=hand["source_valid"][indices],
            hand_joints_world=hand["source_joints_world"][indices],
        )
    if identity in settings.get("source_sample_indices", {}) or settings.get("evaluation_indices", {}).get(identity):
        raise ValueError("Explicit video ordinals cannot combine with sample-index selection or evaluation indices")
    frames = np.asarray(ordinals)
    source = np.asarray(hand["source_frame"])
    times = np.asarray(hand["source_t"])
    if (
        source.ndim != 1
        or not len(source)
        or not np.issubdtype(source.dtype, np.integer)
        or source[0] < 0
        or times.shape != source.shape
        or not np.isfinite(times).all()
        or np.any(np.diff(source) <= 0)
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Frozen source frame/time anchors must be ordered and finite")
    if (
        frames.ndim != 1
        or not len(frames)
        or not np.issubdtype(frames.dtype, np.integer)
        or np.any(np.diff(frames) <= 0)
        or frames[0] < source[0]
        or frames[-1] > source[-1]
    ):
        raise ValueError("Select ordered, unique video ordinals inside frozen source support; no extrapolation")
    right = np.searchsorted(source, frames)
    exact = source[right] == frames
    left = np.where(exact, right, right - 1)
    weights = (frames - source[left]) / np.maximum(source[right] - source[left], 1)
    joints = np.array(hand["source_joints_world"][left], copy=True)
    added = ~exact
    joints[added] = (
        hand["source_joints_world"][left[added]] * (1 - weights[added, None, None, None])
        + hand["source_joints_world"][right[added]] * weights[added, None, None, None]
    )
    valid = np.array(hand["source_valid"][left], copy=True)
    valid[added] &= hand["source_valid"][right[added]] & np.isfinite(joints[added]).all((-1, -2))
    joints[added[:, None] & ~valid] = np.nan
    statuses = np.asarray(
        [
            str(hand["source_camera_status"][i]) if same else "interpolated_frozen_camera"
            for i, same in zip(left, exact, strict=False)
        ]
    )
    return dict(
        t=np.interp(frames, source, times),
        source_frame=frames,
        source_sample_index=np.where(exact, right, -1),
        source_sample_brackets=np.column_stack([left, right]),
        hand_prompt_interpolated=added,
        camera_status=statuses,
        hand_valid=valid,
        hand_joints_world=joints,
    )


def samples(cfg, identity):
    """Load the requested subset of source samples."""
    if not enabled(cfg):
        raw = read_npz(Path(cfg["rigid_motion"]["registration"]) / identity / "registered.npz")
        held = held_out_frames(cfg["rigid_motion"], identity, raw["source_frame"])
        return dict(raw, held_out=np.array([int(f) in held for f in raw["source_frame"]]))
    episode_path, hand_path, scene_path = source_paths(cfg, identity)
    ep = read_npz(episode_path)
    hand = read_npz(hand_path)
    selected = selected_hand_samples(cfg["rigid_motion"], identity, hand)
    t, frames = selected["t"], selected["source_frame"]
    if (
        t.ndim != 1
        or not len(t)
        or frames.shape != t.shape
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not np.issubdtype(frames.dtype, np.integer)
        or np.any(frames < 0)
        or np.any(np.diff(frames) <= 0)
        or t[0] < ep["t"][0]
        or t[-1] > ep["t"][-1]
    ):
        raise ValueError("Frozen source samples must be ordered and inside camera support")
    size = np.asarray(cfg["rigid_motion"]["observation_image_size"])
    if size.shape != (2,) or not np.issubdtype(size.dtype, np.integer) or np.any(size < 16):
        raise ValueError("Declare a positive observation_image_size in source aspect ratio")
    scene = read_json(scene_path)
    transform = source_camera_transform(size, ep["image_size"], scene.get("replay", {}).get("source_preprocessing"))
    Ks = ep.get("intrinsics_per_frame", np.broadcast_to(ep["intrinsics"], (len(ep["t"]), 3, 3)))
    intrinsics = np.array([[[np.interp(time, ep["t"], Ks[:, r, c]) for c in range(3)] for r in range(3)] for time in t])
    intrinsics = np.linalg.solve(transform, intrinsics)
    camera = camera_at_times(ep["t"], ep["camera"], t)
    held = held_out_frames(cfg["rigid_motion"], identity, hand["source_frame"])
    return dict(
        selected,
        image_size=size,
        intrinsics=intrinsics,
        camera=camera,
        held_out=np.array([int(f) in held for f in frames]),
    )


def image_folder(cfg, identity, observations):
    """Find the RGB folder associated with an episode."""
    if enabled(cfg):
        return Path(observations) / identity / "images"
    return Path(cfg["rigid_motion"]["registration"]) / identity / "capture/images"


def prepare_images(cfg, output):
    """Decode exact source ordinals; record model time and decoded PTS separately."""
    from ego_sim.motion.pose_initialization import source_frames

    root = Path(output) / "source-rgb"
    root.mkdir()
    rows = []
    for video in cfg["videos"]:
        identity = video["id"]
        raw = samples(cfg, identity)
        dest = root / identity
        dest.mkdir()
        lookup = {int(f): i for i, f in enumerate(raw["source_frame"])}
        size = tuple(raw["image_size"].tolist())
        for frame, rgb, pts in source_frames(video["path"], raw["source_frame"]):
            source_camera_transform(rgb.shape[1::-1], size)  # Reject aspect changes/crops.
            index = lookup[frame]
            path = dest / f"{index:06d}.jpg"
            Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS).save(path, quality=98)
            rows.append(
                dict(
                    episode=identity,
                    index=index,
                    source_sample_index=int(raw["source_sample_index"][index]),
                    source_frame=int(frame),
                    time=float(raw["t"][index]),
                    source_sample_brackets=raw["source_sample_brackets"][index].tolist(),
                    hand_prompt_interpolated=bool(raw["hand_prompt_interpolated"][index]),
                    decoded_pts_s=pts,
                    file=str(path.relative_to(output)),
                    sha256=sha256(path),
                )
            )
    write_json(
        root / "images.json",
        dict(
            schema="ego_sim.frozen_source_rgb.v1",
            rows=rows,
            camera_refitted=False,
            hands_refitted=False,
            extra_frame_time=(
                "linear interpolation between frozen source frame/time anchors; decoded PTS recorded separately"
            ),
            interpolated_hand_scope="occlusion-mask prompts only; exported hand trajectories unchanged",
        ),
    )
    return root


def hand_boxes(raw, index):
    """Project existing hand estimates solely to prompt an occlusion mask."""
    C = raw["camera"][index]
    K = raw["intrinsics"][index]
    size = raw["image_size"]
    result = []
    for joints, valid in zip(raw["hand_joints_world"][index], raw["hand_valid"][index], strict=False):
        camera = (joints - C[:3, 3]) @ C[:3, :3]
        if not valid or not np.isfinite(camera).all() or np.any(camera[:, 2] <= 0):
            continue
        projected = camera @ K.T
        uv = projected[:, :2] / projected[:, 2:]
        box = np.r_[np.maximum(uv.min(0), 0), np.minimum(uv.max(0), size - 1)]
        if np.all(box[2:] - box[:2] >= 3):
            result.append(box.astype("float32"))
    return result
