"""Export head-camera and palm centers from RGB poses, sparse image picks and motion priors."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation

from ego_sim.worlds.cli import check_split, digest, verify

from .motion import motion
from .textile import initial_origins, load_fits


def rays(views):
    return Rotation.from_quat(np.roll([v["quat"] for v in views], -1, axis=1)).as_matrix()


def constrain(prior, c, r, focal, keys):
    """Smooth acceleration prior, orthogonal residual to marked rays, soft depth from action prior."""
    n = len(c)
    weights = np.ones(n)
    keys = sorted((int(t), uv) for t, uv in keys.items())
    targets = prior.copy()
    for i, uv in keys:
        ray = r[i] @ np.array([(uv[0] - 144) / focal, (81 - uv[1]) / focal, -1])
        ray /= np.linalg.norm(ray)
        distance = np.clip(ray @ (prior[i] - c[i]), 0.38, 1.03)
        targets[i] = c[i] + distance * ray
        weights[i] = 14
    diff = np.diff(np.eye(n), n=2, axis=0)
    return solve(np.diag(weights) + 1.8 * (diff.T @ diff), weights[:, None] * targets, assume_a="pos")


def build(world, root, cloth, out):
    files = verify(world)
    split = check_split(root)
    if split != json.loads((world / "provenance.json").read_text())["split_sha256"]:
        raise ValueError("Different RGB split")
    markers = Path(__file__).with_name("palms.json")
    marks = json.loads(markers.read_text())
    source = json.loads((world / "cameras.json").read_text())
    views = [source[f"{i:05d}.png"] for i in range(len(source))]
    prior = motion(views, initial_origins(world), load_fits(world, cloth))
    c = np.array([v["pos"] for v in views])
    r = rays(views)
    focal = 81 / np.tan(np.radians(views[0]["fovy"] / 2))
    points = [c]
    diagnostics = {}
    for key, side in [("left", "-1"), ("right", "1")]:
        raw = np.array(prior["hand" + side])[:, :3]
        keys = marks[key]
        for t in keys:
            if not (root / "fit" / f"{int(t):05d}.png").is_file():
                raise ValueError("Annotation outside fit images")
        hand = constrain(raw, c, r, focal, keys)
        points.append(hand)
        frames = np.array(list(map(int, keys)))

        def error(x, frames=frames, keys=keys):
            q = np.einsum("ni,nij->nj", (x - c)[frames], r[frames])
            pred = q[:, :2] * [focal, -focal] / np.maximum(0.01, -q[:, 2:]) + [144, 81]
            diff = np.linalg.norm(pred - np.array(list(keys.values())), axis=1) * 768 / 288
            return dict(
                behind=int((q[:, 2] >= 0).sum()),
                median_px=float(np.median(diff)),
                p90_px=float(np.percentile(diff, 90)),
            )

        diagnostics[key] = dict(marked=len(keys), prior=error(raw), fit=error(hand))
    out.mkdir(exist_ok=False, parents=True)
    xyz = np.stack(points, axis=1)
    with (out / "points.csv").open("x") as f:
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
        for i, row in enumerate(xyz):
            writer.writerow(
                [
                    i / 5,
                    *row.ravel().round(6),
                    views[i]["source"],
                    *("ray+prior" if str(i) in marks[key] else "prior" for key in ("left", "right")),
                ]
            )
    dynamic = {k: prior[k] for k in ("fridge_bottle", "henley", "rolls", "redpen")}
    np.savez_compressed(out / "tracks.npz", xyz=xyz, **dynamic)
    report = dict(
        scene=files["scene.xml"],
        cameras=files["cameras.json"],
        split=split,
        cloth=digest(cloth),
        picks=digest(markers),
        source=digest(Path(__file__)),
        tracks=digest(out / "tracks.npz"),
        csv=digest(out / "points.csv"),
        order=["camera optical center", "left palm", "right palm"],
        unit="m",
        fps=5,
        frames=len(c),
        time="i/5 s. No extrapolation to the missing frame 563.",
        axes="MJCF world, Z up, assumed scale",
        diagnostic="Fit residuals only in 768x432. Both palms have inferred depth even where a 2D point was marked.",
        reprojection=diagnostics,
    )
    (out / "tracks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
