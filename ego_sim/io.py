"""Artifact IO, hashes and isolated scene copies."""

import hashlib
import json
from pathlib import Path

import numpy as np

EPISODE_REFERENCES = (
    "three-point.npz",
    "three-point.csv",
    "full-hand.npz",
    "full-hand.csv",
    "object-motion.npz",
    "object-motion.csv",
    "task-trajectory.npz",
    "task-planning.json",
    "source-reference.npz",
    "contact-correction.npz",
    "hand-object-trajectory.npz",
)


def read_npz(path):
    """Load an array archive without unpickling objects."""
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_json(path):
    """Read a JSON document from disk."""
    return json.loads(Path(path).read_text())


def write_json(path, data):
    """Serialize a JSON document to disk."""
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256(path):
    """Compute a file digest without loading the whole file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_video_splits(videos):
    """Check the fit and validation split by original sequence."""
    groups = {}
    for video in videos:
        split = video["split"]
        if split not in {"fit", "validation"}:
            raise ValueError("Each video requires an explicit fit or validation split")
        group = video.get("source_sequence") or str(Path(video["path"]).resolve())
        if group in groups and groups[group] != split:
            raise ValueError("One source sequence cannot enter both fit and validation: " + group)
        groups[group] = split
    return dict(
        independent_validation={"fit", "validation"} <= set(groups.values()),
        fit_sequences=sum(s == "fit" for s in groups.values()),
        validation_sequences=sum(s == "validation" for s in groups.values()),
    )


def isolated_output(baseline, output):
    """Reject output directories that overlap the baseline tree."""
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    if output == baseline or baseline in output.parents or output in baseline.parents:
        raise ValueError("Diagnostic output must be separate from the baseline tree")
    return baseline, output


def write_json_atomic(path, value):
    """Replace a JSON document using a sibling temporary file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def scene_assets(cfg):
    """Enumerate task and scene assets."""
    physical = cfg.get("physical_scene", {})
    return [cfg["object"], *physical.get("static_objects", []), *physical.get("moving_objects", [])]


def clone_config(folder, output, reveal):
    """Copy scene configuration and rebase its dependencies."""
    cfg = read_json(folder / "scene.json")
    for obj in scene_assets(cfg):
        if "asset_npz" in obj:
            obj["asset_npz"] = str((folder / obj["asset_npz"]).resolve())
    for key in ["background_asset_npz", "gaussian_asset_npz"]:
        if cfg.get(key):
            cfg[key] = str((folder / cfg[key]).resolve())
    static = cfg.get("physical_scene", {}).get("static_objects", [])
    for name in reveal:
        matches = [obj for obj in static if obj["name"] == name]
        if len(matches) != 1 or not matches[0].get("collision_only"):
            raise ValueError(f"{name}: expected exactly one collision-only static object")
        matches[0]["collision_only"] = False
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "scene.json", cfg)
    (output / "episode.npz").symlink_to((folder / "episode.npz").resolve())
    return cfg


def clone_episode(source, destination, *, references=EPISODE_REFERENCES, capture=True):
    """Create a fresh mjlab folder, linking only the sidecars inherited by this stage."""
    cfg = clone_config(source, destination, [])
    for name in references:
        if Path(name).name != name:
            raise ValueError(f"Expected a sidecar filename: {name}")
        if name in {"scene.json", "episode.npz"}:
            continue
        path = source / name
        if path.is_file():
            (destination / name).symlink_to(path.resolve())
    images = source.parent / "capture"
    if capture and images.is_dir():
        (destination.parent / "capture").symlink_to(images.resolve(), target_is_directory=True)
    return cfg


def replace_episode(destination, arrays):
    """Detach the inherited link before writing. Never overwrite an existing trajectory."""
    path = destination / "episode.npz"
    if not path.is_symlink():
        raise ValueError("Replacing episode data requires a fresh clone")
    path.unlink()
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
