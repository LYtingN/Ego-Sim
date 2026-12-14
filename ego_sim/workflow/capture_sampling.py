"""Make explicit evaluation copies on captured times without refitting estimates."""

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz, replace_episode, sha256, write_json_atomic

STATIC_KEYS = {"intrinsics", "image_size", "top_rgb", "static_box_textures", "hand_faces"}


def sample_arrays(data, query):
    """Linear positions and shortest-arc rotations; missing endpoints remain missing."""
    times = np.asarray(data["t"], float)
    query = np.asarray(query, float)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or query.ndim != 1
        or not len(query)
        or not np.isfinite(query).all()
        or np.any(np.diff(query) <= 0)
    ):
        raise ValueError("Sampling requires finite, strictly increasing timelines")
    if query[0] < times[0] or query[-1] > times[-1]:
        raise ValueError("Capture times must be inside frozen estimate support; no extrapolation")
    right = np.minimum(np.searchsorted(times, query, side="left"), len(times) - 1)
    exact = times[right] == query
    left = np.maximum(right - 1, 0)
    left[exact] = right[exact]
    span = times[right] - times[left]
    weight = np.divide(query - times[left], span, out=np.zeros_like(query), where=span > 0)
    result = {}
    for key, value in data.items():
        value = np.asarray(value)
        if key in STATIC_KEYS or not value.ndim or value.shape[0] != len(times):
            result[key] = value.copy()
            continue
        a, b = value[left], value[right]
        if value.dtype.kind == "b":
            sampled = a & b
            if key == "object_observed":
                sampled &= exact.reshape((-1,) + (1,) * (value.ndim - 1))
        elif value.dtype.kind in "iuUS":
            sampled = np.where((weight <= 0.5).reshape((-1,) + (1,) * (value.ndim - 1)), a, b)
        elif value.dtype.kind == "f":
            w = weight.reshape((-1,) + (1,) * (value.ndim - 1))
            sampled = a * (1 - w) + b * w
            matrix = value.shape[-2:] == (4, 4)
            quaternion = key.endswith("_quat_wxyz") and value.shape[-1] == 4
            if matrix or quaternion:
                ra, rb = (a[..., :3, :3], b[..., :3, :3]) if matrix else (a, b)
                suffix = (3, 3) if matrix else (4,)
                fa, fb = ra.reshape((-1,) + suffix), rb.reshape((-1,) + suffix)
                valid = np.isfinite(fa).reshape(len(fa), -1).all(1) & np.isfinite(fb).reshape(len(fb), -1).all(1)
                if quaternion:
                    valid &= (np.linalg.norm(fa, axis=-1) > 0) & (np.linalg.norm(fb, axis=-1) > 0)
                rotations = np.full_like(fa, np.nan)
                if valid.any():
                    r0 = Rotation.from_matrix(fa[valid]) if matrix else Rotation.from_quat(fa[valid], scalar_first=True)
                    r1 = Rotation.from_matrix(fb[valid]) if matrix else Rotation.from_quat(fb[valid], scalar_first=True)
                    alpha = np.repeat(weight, len(fa) // len(query))[valid]
                    rotation = r0 * Rotation.from_rotvec((r0.inv() * r1).as_rotvec() * alpha[:, None])
                    rotations[valid] = rotation.as_matrix() if matrix else rotation.as_quat(scalar_first=True)
                if matrix:
                    sampled[..., :3, :3] = rotations.reshape(ra.shape)
                else:
                    sampled = rotations.reshape(a.shape)
            sampled[exact] = a[exact]
            sampled = sampled.astype(value.dtype)
        else:
            raise ValueError("Unsupported sampled array dtype: " + key)
        result[key] = sampled
    result["t"] = query.copy()
    return result


def validate(folder, specification, base):
    """Bind requested capture indices to the existing full-hand source inventory."""
    hand = read_npz(folder / "full-hand.npz")
    episode = read_npz(folder / "episode.npz")
    indices = np.asarray(specification["indices"])
    if (
        indices.ndim != 1
        or not len(indices)
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= len(hand["source_t"]))
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError("Declare ordered, unique captured sample indices")
    query = hand["source_t"][indices]
    if query[0] < episode["t"][0] or query[-1] > episode["t"][-1]:
        raise ValueError("Capture times must be inside frozen estimate support; no extrapolation")
    if not np.isfinite(query).all() or np.any(np.diff(query) <= 0):
        raise ValueError("Captured source times must be finite and ordered")
    images = {}
    for row in specification.get("images", []):
        index = row["capture_index"]
        if not isinstance(index, int) or isinstance(index, bool) or index not in indices or index in images:
            raise ValueError("Image overrides must identify distinct selected capture indices")
        path = (base / row["source"]).resolve()
        if sha256(path) != row["sha256"]:
            raise ValueError("Captured evaluation image hash differs")
        if row["source_frame"] != int(hand["source_frame"][index]):
            raise ValueError("Captured evaluation image source frame differs")
        images[index] = path
    return indices, query, hand["source_frame"][indices], images


def apply(source, destination, specification, base):
    """Sample a frozen reference at declared capture times."""
    indices, query, frames, overrides = validate(source, specification, base)
    original = read_npz(source / "episode.npz")
    sampled = sample_arrays(original, query)
    sampled.update(source_capture_index=indices, source_capture_t=query.copy(), source_frame=frames)
    replace_episode(destination, sampled)
    capture = destination.parent / "capture/images"
    capture.mkdir(parents=True)
    bindings = {}
    for index in indices:
        target = capture / f"{int(index):06d}.jpg"
        old = source.parent / "capture/images" / target.name
        if int(index) in overrides:
            raw = overrides[int(index)]
            with Image.open(raw) as image:
                image.convert("RGB").save(target, quality=98, subsampling=0)
            bindings[str(raw)] = sha256(raw)
        else:
            target.symlink_to(old.resolve())
            bindings[str(old.resolve())] = sha256(old)
    nearest = np.array([int(np.argmin(abs(original["t"] - t))) for t in query])
    report = dict(
        method="linear positions, shortest-arc rotations at captured times; no refit or extrapolation",
        scope="Evaluation copy of source reference; auxiliary full-hand estimates retain their original timeline",
        source_episode_sha256=sha256(source / "episode.npz"),
        source_inventory_sha256=sha256(source / "full-hand.npz"),
        capture_indices=indices.tolist(),
        source_frame=frames.tolist(),
        times_s=query.tolist(),
        maximum_nearest_time_difference_s=float(abs(original["t"][nearest] - query).max()),
        generated_episode_sha256=sha256(destination / "episode.npz"),
        image_sources_sha256=bindings,
    )
    write_json_atomic(destination / "capture-sampling.json", report)
    return report
