"""Read and bind replay sources independently of video rendering."""

import re

import cv2
import numpy as np

from ego_sim.io import read_json, sha256
from ego_sim.perception.texture import source_camera_transform
from ego_sim.viewer.bundle import status


def reference_frame(scene, key, mode=None):
    raw = scene.folder.parent / "capture/images" / f"{key:06d}.jpg"
    source = cv2.imread(str(raw))
    if source is None:
        raise ValueError(f"Unreadable image {raw}")
    size = (scene.w, scene.h)
    transform = source_camera_transform(
        source.shape[1::-1], size, scene.cfg["replay"].get("source_preprocessing", mode)
    )
    valid = cv2.warpAffine(np.ones(source.shape[:2], np.uint8), transform[:2], size, flags=cv2.INTER_NEAREST) > 0
    return cv2.warpAffine(source, transform[:2], size)[:, :, ::-1].copy(), valid


def slug(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid review ID")
    return name


def snapshot(base, view):
    result = source_snapshot(base, view)
    if "world" in view:
        from ego_sim.worlds.cli import verify

        world = (base / view["world"]).resolve()
        artifacts = verify(world)
        if read_json(world / "provenance.json")["source"] != result:
            raise ValueError("Authored world and replay refer to different sources")
        result = dict(source=result, world=artifacts)
    return result


def source_snapshot(base, view):
    if "bundle" in view:
        root = (base / view["bundle"]).resolve()
        if not (root / "bundle.json").is_file():
            raise ValueError(
                f"Missing replay bundle at {root}. Supply a local bundle or follow examples/synthetic/README.md."
            )
        digest = sha256(root / "bundle.json")
        report = status(root)
        if not report["complete"] or sha256(root / "bundle.json") != digest:
            raise ValueError("Incomplete or changing bundle")
        source = dict(bundle_sha256=digest, episodes=report["episodes"])
        if "episode_ids" in view:
            source["episode_ids"] = list(episodes(base, view)[0])
        return source
    folder = (base / view["scene"]).resolve()
    env = (base / view["environment"]).resolve()
    files = {f"env/{p.relative_to(env)}": p for p in env.rglob("*") if p.is_file()}
    files.update({p: folder / p for p in ["scene.json", "episode.npz"]})
    files.update({f"images/{p.name}": p for p in (folder.parent / "capture/images").glob("*.jpg")})
    return dict(files={k: sha256(p) for k, p in files.items()})


def episodes(base, view):
    """Resolve the same episode IDs for authoring, depth checks and playback."""
    if "bundle" in view:
        bundle = (base / view["bundle"]).resolve()
        rows = read_json(bundle / "gallery.json")["episodes"]
        paths = {slug(row["id"]): bundle / row["scene"] for row in rows}
        if len(paths) != len(rows) or not paths:
            raise ValueError("Expected unique episodes in a nonempty bundle")
        if "episode_ids" in view:
            ids = view["episode_ids"]
            if not isinstance(ids, list) or not ids or not all(isinstance(k, str) and k in paths for k in ids):
                raise ValueError("Expected a nonempty list of known episode IDs")
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate episode IDs")
            paths = {k: paths[k] for k in ids}
        return paths, None
    if "episode_ids" in view:
        raise ValueError("Episode selection requires a replay bundle")
    scene = (base / view["scene"]).resolve()
    return {slug(scene.parent.name): scene}, (base / view["environment"]).resolve()


def check_output(base, view, output):
    for field in ("bundle", "scene", "environment", "world"):
        if field in view:
            root = (base / view[field]).resolve()
            if output.resolve().is_relative_to(root.parent if field == "scene" else root):
                raise ValueError("Output inside source")
