"""Complement rectified stereo using RGB plane sweep including forward translations."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ego_sim.worlds import stereo, sweep
from ego_sim.worlds.cli import check_split, digest, verify


def fuse(root, world, first, out):
    a = json.loads((first / "pairs.json").read_text())
    old = verify(world)
    if (
        check_split(root) != a["split"]
        or digest(first / "depth.npz") != a["depth"]
        or old["observed.npz"] != a["observed"]
        or digest(Path(stereo.__file__)) != a["algorithm"]
    ):
        raise ValueError("Unbound RGB or previous stereo result")
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    p = np.load(world / "observed.npz")
    c, r, k, ids = [p[name] for name in ("camera_centers", "rotations", "K", "frames")]
    k[:2] /= 3
    imgs = [cv2.GaussianBlur(cv2.imread(str(root / f"fit/{i:05d}.png"), 0), (5, 5), 1)[::3, ::3].copy() for i in ids]
    pairs = [sweep.sources(c, r, i) for i in range(len(ids))]

    def run(i):
        z = sweep.sweep(imgs, c, r, k, i, pairs[i])
        if i % 20 == 0:
            print(i, np.count_nonzero(z), flush=True)
        return z

    with ThreadPoolExecutor(3) as pool:
        z = np.stack(list(pool.map(run, range(len(ids)))))
    prior = np.load(first / "depth.npz")["depth"]
    agreement = (abs(z - prior) < 0.02 + 0.025 * z) & (prior > 0) & (z > 0)
    consensus = np.where(prior > 0, prior, z)
    checks = np.stack([sweep.filter_views(consensus, c, r, k, i, pairs[i]) for i in range(len(ids))])
    depth = np.where((checks >= 1) | agreement, consensus, 0)
    np.savez_compressed(out / "depth.npz", depth=depth, reprojections=checks, stereo=prior > 0, frames=ids, stride=3)
    report = dict(
        split=check_split(root),
        observed=old["observed.npz"],
        depth=digest(out / "depth.npz"),
        first=digest(first / "pairs.json"),
        opencv=cv2.__version__,
        algorithm=digest(Path(sweep.__file__)),
        source=digest(Path(__file__)),
        pixels=int((depth > 0).sum()),
        anchors=int((depth > 0).any(axis=(1, 2)).sum()),
        stereo_only=int(((prior > 0) & (z == 0) & (depth > 0)).sum()),
        both=int(agreement.sum()),
        neighbors={str(i): ids[row].tolist() for i, row in zip(ids, pairs, strict=True)},
    )
    if report["split"] != a["split"]:
        raise ValueError("Changed source")
    (out / "pairs.json").write_text(json.dumps(report, indent=2))
    print(report["pixels"])


if __name__ == "__main__":
    fuse(*map(Path, sys.argv[1:]))
