"""Fuse RGB matches. Store pixel-aligned depth estimates and contributing camera indices."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ego_sim.worlds import stereo
from ego_sim.worlds.cli import check_split, digest, verify


def compute(root, world, out):
    old = verify(world)
    inputs = check_split(root)
    if (
        inputs != json.loads((world / "provenance.json").read_text())["split_sha256"]
        or old["observed.npz"] != "e8ccc9b9b8321ae3abd6fa3212ae05869e32c14866c7decd2c8c70a58bf79e14"
    ):
        raise ValueError("Unexpected map or RGB input")
    out.mkdir(parents=True, exist_ok=False)
    p = np.load(world / "observed.npz")
    c, r, k, ids = [p[name] for name in ("camera_centers", "rotations", "K", "frames")]
    imgs = [cv2.imread(str(root / f"fit/{i:05d}.png"), 0) for i in ids]
    cv2.setNumThreads(1)
    shape = (len(ids), 144, 256)
    depth = np.zeros(shape, "f")
    support = np.zeros(shape, "uint8")
    pairs = [stereo.neighbors(c, r, i) for i in range(len(ids))]

    def run(i):
        if len(pairs[i]) >= 2:
            rows = [stereo.pair(imgs[i], imgs[j], c, r, k, i, j) for j in pairs[i]]
            depth[i], support[i] = stereo.consensus(rows)
        if i % 20 == 0:
            print(i, np.count_nonzero(depth[i]), flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, range(len(ids))))
    if check_split(root) != inputs or verify(world) != old:
        raise ValueError("Input changed")
    np.savez_compressed(out / "depth.npz", depth=depth, support=support, frames=ids, stride=3)
    report = dict(
        split=inputs,
        observed=old["observed.npz"],
        depth=digest(out / "depth.npz"),
        opencv=cv2.__version__,
        algorithm=digest(Path(stereo.__file__)),
        source=digest(Path(__file__)),
        pixels=int((depth > 0).sum()),
        contributors="Anchor plus at least two consistent matches from these neighbor frame IDs",
        neighbors={str(i): ids[row].tolist() for i, row in zip(ids, pairs, strict=True)},
    )
    (out / "pairs.json").write_text(json.dumps(report, indent=2))
    print(report["pixels"])


if __name__ == "__main__":
    compute(*map(Path, sys.argv[1:]))
