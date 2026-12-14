"""Export self-contained playback bundles with original evidence and file hashes."""

import argparse
import io
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np

from ego_sim.io import read_json, scene_assets, sha256, write_json
from ego_sim.viewer import gallery as reference_gallery


def local(root, value):
    """Resolve a dependency within the playback bundle."""
    path = root / value
    if Path(value).is_absolute() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Bundle path escapes release: " + str(value))
    return path


def asset_fields(cfg):
    """Enumerate the asset paths stored in a scene."""
    for obj in scene_assets(cfg):
        if "asset_npz" in obj:
            yield obj, "asset_npz"
    for key in ["background_asset_npz", "gaussian_asset_npz"]:
        if cfg.get(key):
            yield cfg, key


def export(source, output):
    """Export a self-contained reference playback bundle."""
    source, output = source.resolve(), output.absolute()
    if output.exists() or output.is_symlink() or output.is_relative_to(source):
        raise ValueError("Use a fresh directory outside the source gallery")
    if not reference_gallery.status(source)["complete"]:
        raise ValueError("Only complete, verified reference galleries can be exported")
    cfg = read_json(source / "gallery.json")
    output.mkdir(parents=True)
    originals = {"gallery.json": (source / "gallery.json").read_bytes()}
    previous = source / "evidence/source-bindings.tar.gz"
    if previous.is_file():
        originals["previous-source-bindings.tar.gz"] = previous.read_bytes()
    transfers = []
    archive_seen = set()

    def copy_file(src, dst):
        src = src.resolve()
        digest = sha256(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        if sha256(dst) != digest or sha256(src) != digest:
            raise ValueError("File changed during export: " + str(src))
        transfers.append(dict(source=str(src), target=str(dst.relative_to(output)), sha256=digest))
        return digest

    for row in cfg["episodes"]:
        identity = row["id"]
        if Path(identity).name != identity or identity in {".", ".."}:
            raise ValueError("Invalid episode ID")
        src = source / row["scene"]
        dst = output / "episodes" / identity / "mjlab"
        dst.mkdir(parents=True)
        scene = read_json(src / "scene.json")
        originals[f"{identity}/scene.json"] = (src / "scene.json").read_bytes()
        if "provenance" in scene:
            scene["provenance"] = dict(
                archive="evidence/source-bindings.tar.gz",
                member=f"{identity}/scene.json",
                sha256=sha256(src / "scene.json"),
            )
        tracked = []
        for obj, field in asset_fields(scene):
            asset = (src / obj[field]).resolve()
            target = output / "assets" / (sha256(asset) + asset.suffix)
            copy_file(asset, target)
            obj[field] = os.path.relpath(target, dst)
            tracked.append(target)
        names = {
            "episode.npz",
            "task-trajectory.npz",
            "hand-object-trajectory.npz",
            "source-reference.npz",
            "full-hand.npz",
            "gaussian-input.npz",
            "gaussians/gaussians.npz",
        }
        for key in ["surface_contact", "task_trajectory"]:
            if scene.get(key, {}).get("file"):
                names.add(scene[key]["file"])
        for name in sorted(names):
            target = local(dst, name)
            if (src / name).exists():
                copy_file(src / name, target)
                tracked.append(target)
            elif name == "episode.npz" or any(
                scene.get(k, {}).get("file") == name for k in ["surface_contact", "task_trajectory"]
            ):
                raise ValueError("Missing playback input: " + str(src / name))
        # Optional legacy hand extension is a real playback dependency too.
        if (src.parent / "vidihand/hands.npz").exists():
            target = dst.parent / "vidihand/hands.npz"
            copy_file(src.parent / "vidihand/hands.npz", target)
            tracked.append(target)
        write_json(dst / "scene.json", scene)
        tracked.append(dst / "scene.json")
        with np.load(src / "episode.npz", allow_pickle=False) as episode:
            indices = episode.get("source_capture_index", np.arange(len(episode["t"])))
        missing = []
        for index in sorted(set(map(int, indices))):
            relative = f"capture/images/{index:06d}.jpg"
            rgb = src.parent / relative
            if rgb.exists():
                target = dst.parent / relative
                copy_file(rgb, target)
                tracked.append(target)
            else:
                missing.append(index)
        row["missing_source_rgb_indices"] = missing
        # Keep original source JSON/metrics verbatim, without live historical
        # path references causing the maintenance graph to retain old runs.
        for name, digest in row["sources_sha256"].items():
            original = (source / name).resolve()
            if sha256(original) != digest:
                raise ValueError("Source changed while exporting: " + str(original))
            if original.suffix == ".json" and digest not in archive_seen:
                originals["sources/" + digest + ".json"] = original.read_bytes()
                archive_seen.add(digest)
        if row.get("comparison"):
            target = local(output, row["comparison"])
            copy_file(source / row["comparison"], target)
            tracked.append(target)
        row["scene"] = str(dst.relative_to(output))
        row["sources_sha256"] = {str(p.relative_to(output)): sha256(p) for p in sorted(set(tracked))}
        for suffix in [".mp4", ".jpg"]:
            copy_file(source / "movies" / (identity + suffix), output / "movies" / (identity + suffix))
        meta_path = source / "movies" / (identity + ".json")
        originals[f"{identity}/movie.json"] = meta_path.read_bytes()
        meta = read_json(meta_path)
        meta["sources_sha256"] = row["sources_sha256"]
        meta["packaged_without_rerender"] = True
        write_json(output / "movies" / (identity + ".json"), meta)
    cfg["self_contained"] = True
    write_json(output / "gallery.json", cfg)
    reference_gallery.write_page(output)
    # Viewer launcher uses the installed repo, whereas every scene datum is local.
    (output / "launch.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'exec "${MJLAB_PYTHON:-python}" -m ego_sim preview serve "$demo_dir" '
        '--port "${2:-8788}" ${1:+--episode "$1"}\n'
    )
    originals["transfers.json"] = json.dumps(transfers, ensure_ascii=False, indent=2).encode()
    archive = output / "evidence/source-bindings.tar.gz"
    archive.parent.mkdir()
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in sorted(originals.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    # Verify the provenance archive before using it as the surviving source ledger.
    with tarfile.open(archive) as tar:
        for name, data in originals.items():
            if tar.extractfile(name).read() != data:
                raise ValueError("Evidence archive mismatch: " + name)
    write_json(
        output / "bundle.json",
        dict(
            schema="ego_sim.demo_bundle.v1",
            reference_only=True,
            reconstruction_accepted=False,
            scope=(
                "Playback release; upstream fitting caches retired separately. Original captures/models are external."
            ),
            files_sha256={str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()},
        ),
    )
    return status(output)


def status(output):
    """Verify playback evidence and report automatic checks separately."""
    output = output.resolve()
    manifest = read_json(output / "bundle.json")
    if manifest["schema"] != "ego_sim.demo_bundle.v1":
        raise ValueError("Invalid demo bundle")
    declared = [output / name for name in manifest["files_sha256"]]
    links = {str(p) for path in declared for p in [path, *path.parents] if p.is_relative_to(output) and p.is_symlink()}
    if links:
        raise ValueError("Bundle contains declared symlinks: " + str(sorted(links)))
    for name, digest in manifest["files_sha256"].items():
        if sha256(local(output, name)) != digest:
            raise ValueError("Bundle file changed: " + name)
    cfg = read_json(output / "gallery.json")
    for row in cfg["episodes"]:
        scene_dir = local(output, row["scene"])
        for name in row["sources_sha256"]:
            local(output, name)
        scene = read_json(scene_dir / "scene.json")
        for obj, field in asset_fields(scene):
            resolved = (scene_dir / obj[field]).resolve()
            if (
                not resolved.is_relative_to(output)
                or not resolved.is_file()
                or str(resolved.relative_to(output)) not in manifest["files_sha256"]
            ):
                raise ValueError("External/missing mesh dependency: " + str(resolved))
        for key in ["surface_contact", "task_trajectory"]:
            if scene.get(key, {}).get("file"):
                path = local(scene_dir, scene[key]["file"])
                if not path.is_file():
                    raise ValueError("Missing trajectory: " + str(path))
        proof = row.get("review", {})
        if (
            proof.get("trajectory_sha256")
            and sha256(scene_dir / scene["surface_contact"]["file"]) != proof["trajectory_sha256"]
        ):
            raise ValueError("Native review trajectory binding changed: " + row["id"])
    result = reference_gallery.status(output)
    return dict(
        **result, self_contained=True, external_run_dependencies=[], verified_files=len(manifest["files_sha256"])
    )


def export_asset_index(scene):
    """Write an index of the assets used by each episode."""
    scene = Path(scene)
    params = read_json(scene / "parameters.json")
    assets = {}
    episodes = []
    if (scene / "assets").exists():
        raise ValueError("Asset index requires a fresh export; never rewrite an accepted asset folder")
    for entry in params["episodes"]:
        folder = scene / entry["id"] / "mjlab"
        cfg = read_json(folder / "scene.json")
        references = {}
        objects = scene_assets(cfg)[1:]
        dynamic = cfg.get("object", {})
        if dynamic.get("asset_npz"):
            objects.append(dict(dynamic, name=dynamic.get("asset_id", Path(dynamic["asset_npz"]).stem)))
        for obj in objects:
            if obj.get("asset_npz"):
                references[obj.get("asset_id", obj["name"])] = (folder / obj["asset_npz"]).resolve()
        if cfg.get("background_asset_npz"):
            references["background"] = (folder / cfg["background_asset_npz"]).resolve()
        for name, path in references.items():
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
                raise ValueError("Unsafe asset identity")
            digest = sha256(path)
            if name in assets and assets[name]["sha256"] != digest:
                raise ValueError(f"Shared-scene asset identity has different geometry: {name}")
            assets[name] = dict(source=str(path), sha256=digest, file=f"{name}.npz")
        episodes.append(dict(id=entry["id"], assets=sorted(references)))
    dest = scene / "assets"
    dest.mkdir()
    for value in assets.values():
        (dest / value["file"]).symlink_to(value["source"])
    write_json(
        dest / "index.json",
        dict(
            schema="ego_sim.scene_assets.v1",
            assets=assets,
            episodes=episodes,
            scope="same immutable meshes as scene.json; no geometry or scale modification",
        ),
    )
    params["asset_index"] = "assets/index.json"
    write_json(scene / "parameters.json", params)
    return assets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("export")
    q.add_argument("source", type=Path)
    q.add_argument("output", type=Path)
    q = sub.add_parser("status")
    q.add_argument("output", type=Path)
    args = p.parse_args()
    result = export(args.source, args.output) if args.action == "export" else status(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
