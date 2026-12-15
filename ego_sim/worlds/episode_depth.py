"""Cross-check a frozen replay against RGB plane sweeps on explicitly identified fit clips."""

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion.landmarks import captures
from ego_sim.perception.texture import resize_transform
from ego_sim.viewer.point_review import reference_frame, slug, snapshot
from ego_sim.viewer.point_scene import CV_GL, PointScene
from ego_sim.worlds.sweep import filter_views, sources, sweep


def estimate(images, cameras, k):
    c = cameras[:, :3, 3]
    r = cameras[:, :3, :3]
    pairs = [sources(c, r, i) for i in range(len(c))]
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    z = np.stack([sweep(gray, c, r, k, i, ids) for i, ids in enumerate(pairs)])
    votes = np.stack([filter_views(z, c, r, k, i, ids) for i, ids in enumerate(pairs)])
    return z, votes


def unproject(z, valid, k, pose):
    y, x = np.nonzero(valid)
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T
    return pose[:3, 3] + (rays * z[y, x, None]) @ pose[:3, :3].T


def metrics(deltas):
    if not len(deltas):
        return dict(matches=0)
    return dict(matches=len(deltas), median_m=float(np.median(deltas)), within_10cm=float((deltas <= 0.1).mean()))


def depth_check(scene, mode, output):
    keys, times, ids = captures(scene.episode)
    size = (scene.w // 2, scene.h // 2)
    intrinsics = scene.episode["intrinsics_per_frame"][ids]
    k = resize_transform((scene.w, scene.h), size) @ np.median(intrinsics, axis=0)
    maps = k @ np.linalg.inv(intrinsics)
    cameras = scene.cameras[ids] @ CV_GL
    colors = []
    for key, warp in zip(keys, maps, strict=True):
        image, valid = reference_frame(scene, key, mode)
        image[~valid] = 0
        colors.append(cv2.warpPerspective(image, warp, size))
    # Keep the sweep in the original camera frame so rotating an assembly cannot change support.
    z, votes = estimate(colors, scene.episode["camera"][ids], k)
    data = {key: [] for key in ("xyz", "rgb", "capture", "votes", "error", "geom")}
    far = scene.model.stat.extent * scene.model.vis.map.zfar
    with mj.Renderer(scene.model, scene.h, scene.w) as renderer:
        for j, i in enumerate(ids):
            scene.set_frame(i)
            renderer.update_scene(scene.data, camera="ego", scene_option=scene.options)
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            geom = renderer.render()[:, :, 0].astype("f")
            renderer.disable_segmentation_rendering()
            keep = (votes[j] >= 1) & np.any(colors[j] != 0, axis=-1)

            def sample(a, j=j, keep=keep):
                return cv2.warpPerspective(a, maps[j], size, flags=cv2.INTER_NEAREST)[keep]

            pred = sample(depth)
            data["xyz"].append(unproject(z[j], keep, k, cameras[j]).astype("f"))
            data["rgb"].append(colors[j][keep])
            data["capture"].append(np.full(len(pred), keys[j], np.int32))
            data["votes"].append(votes[j][keep])
            data["geom"].append(sample(geom).astype(int))
            data["error"].append(np.where((pred > 0) & (pred < far * 0.999), abs(pred - z[j][keep]), np.nan))
    data = {key: np.concatenate(a) for key, a in data.items()}
    names = {}
    for g in np.unique(data["geom"]):
        if g >= 0:
            idx = scene.model.geom_dataid[g]
            if idx >= 0:
                names[int(g)] = scene.model.mesh(idx).name
    np.savez_compressed(output, **data, capture_keys=keys, capture_times=times)
    err = data["error"]
    overlap = np.isfinite(err)
    parts = {name: metrics(err[overlap & (data["geom"] == g)]) for g, name in names.items()}
    return dict(
        captures=len(ids),
        pixels=z.size,
        raw=int((z > 0).sum()),
        checked=len(err),
        overlap=metrics(err[overlap]),
        assets=parts,
        geom_names=names,
        sha256=sha256(output),
    )


def fit_ids(manifest):
    splits = {}
    for row in manifest["frames"]:
        name = row["episode"]
        if splits.setdefault(name, row["split"]) != row["split"]:
            raise ValueError("Conflicting episode splits")
    return {name for name, split in splits.items() if split == "fit"}


def run(request, scene_id, manifest, output):
    base = request.resolve().parent
    (view,) = [v for v in read_json(request) if v["id"] == scene_id]
    bundle = (base / view["bundle"]).resolve()
    if output.resolve().is_relative_to(bundle):
        raise ValueError("Keep depth diagnostics outside source")
    authored = (base / view["world"]).resolve() if "world" in view else None
    if authored and output.resolve().is_relative_to(authored):
        raise ValueError("Keep diagnostics outside authored scene")
    before = snapshot(base, view)
    split_sha = sha256(manifest)
    allowed = fit_ids(read_json(manifest))
    episodes = read_json(bundle / "gallery.json")["episodes"]
    selected = [row for row in episodes if row["id"] in allowed]
    if not selected:
        raise ValueError("No matching fit episodes")
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for row in selected:
        name = slug(row["id"])
        print(name, flush=True)
        report[name] = depth_check(
            PointScene(bundle / row["scene"], authored=authored),
            view.get("source_preprocessing"),
            output / f"{name}.npz",
        )
        print(report[name]["overlap"], flush=True)
    if before != snapshot(base, view) or split_sha != sha256(manifest):
        raise ValueError("Inputs changed")
    write_json(output / "summary.json", dict(inputs=before, manifest_sha256=split_sha, view=view, episodes=report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("scene")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.request, args.scene, args.manifest, args.output)
