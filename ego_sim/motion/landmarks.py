"""Common exchange contract for a camera center and two palm centers, in world metres."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def nearest(t, query):
    """Nearest supported timestamp. Break ties toward the earlier sample."""
    t = np.asarray(t, float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected finite, strictly increasing timestamps")
    query = np.asarray(query, float)
    if not np.isfinite(query).all():
        raise ValueError("Invalid query times")
    j = np.searchsorted(t, query).clip(0, len(t) - 1)
    i = np.maximum(j - 1, 0)
    return np.where(abs(t[i] - query) <= abs(t[j] - query), i, j)


@dataclass
class Landmarks:
    t: np.ndarray
    xyz: np.ndarray
    sources: np.ndarray

    def __post_init__(self):
        self.t = np.asarray(self.t, float)
        self.xyz = np.asarray(self.xyz, float)
        self.sources = np.asarray(self.sources, str)
        nearest(self.t, self.t)
        if self.xyz.shape != (len(self.t), 3, 3) or self.sources.shape != (len(self.t), 3):
            raise ValueError("Expected camera, left palm, right palm for each time")
        missing = np.isnan(self.xyz).all(-1)
        if not (self.valid | missing).all() or (missing != (self.sources == "missing")).any():
            raise ValueError("Coordinates and missing flags disagree")

    @property
    def valid(self):
        return np.isfinite(self.xyz).all(-1)

    def write_csv(self, path):
        with Path(path).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "t_s",
                    *(f"{k}_{a}_m" for k in ("camera", "left", "right") for a in "xyz"),
                    "camera_source",
                    "left_source",
                    "right_source",
                ]
            )
            for t, points, source in zip(self.t, self.xyz, self.sources, strict=True):
                writer.writerow([t, *(v if np.isfinite(v) else "" for v in points.ravel().round(6)), *source])

    def summary(self):
        return {
            k: dict(
                valid=int(self.valid[:, j].sum()),
                missing=int((~self.valid[:, j]).sum()),
                sources={str(v): int((self.sources[:, j] == v).sum()) for v in np.unique(self.sources[:, j])},
            )
            for j, k in enumerate(("camera", "left", "right"))
        }


def from_episode(episode, world=None):
    """Estimate palm midway from wrist to mean non-thumb MCP. Never replace gaps with the wrist."""
    t = episode["t"]
    cam = episode["camera"][:, :3, 3]
    joints = episode["hands"]
    palm = 0.5 * (joints[:, :, 0] + joints[:, :, [5, 9, 13, 17]].mean(axis=2))
    xyz = np.concatenate([cam[:, None], palm], axis=1)
    sources = np.full((len(t), 3), "camera_pose", dtype="U64")
    sources[:, 1:] = episode.get("hand_status", "reference")
    if "hand_valid" in episode:
        xyz[:, 1:][~np.asarray(episode["hand_valid"], bool)] = np.nan
    if world is not None:
        xyz = xyz @ world[:3, :3].T + world[:3, 3]
    invalid = ~np.isfinite(xyz).all(-1) | (sources == "missing")
    xyz[invalid] = np.nan
    sources[invalid] = "missing"
    return Landmarks(t, xyz, sources)


def captures(episode):
    """Return capture index, timestamp and nearest trajectory index, including dense timelines."""
    t = episode["t"]
    index = episode.get("source_capture_index", np.arange(len(t)))
    stamps = episode.get("source_capture_t", t)
    if len(index) != len(t) or len(stamps) != len(t) or np.any(np.diff(index) < 0):
        raise ValueError("Capture mapping out of order")
    keys, starts, inverse = np.unique(index, return_index=True, return_inverse=True)
    times = stamps[starts]
    if not np.array_equal(times[inverse.ravel()], stamps) or np.any(np.diff(times) <= 0):
        raise ValueError("Inconsistent capture timestamps")
    return keys, times, nearest(t, times)
