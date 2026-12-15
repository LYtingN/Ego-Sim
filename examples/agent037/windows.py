"""Native coverage in both dense windows and omitted RGB times. No optimizer."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from ego_sim.worlds.cli import digest, verify

from .evaluate import render


def score(run, source, out):
    files = verify(run)
    views = json.loads((run / "cameras.json").read_text())
    a = mj.MjModel.from_xml_path(str(run / "scene.xml"))
    d = mj.MjData(a)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    splits = json.loads((source / "split.json").read_text())
    results = {"scene_sha256": files["scene.xml"]}
    with mj.Renderer(a, 288, 512, max_geom=10000) as renderer:
        for group, ids in [("office", range(0, 29, 2)), ("fridge", range(84, 113, 2)), ("omitted", range(3, 564, 5))]:
            data = []
            for i in ids:
                key = f"{i:05d}.png"
                f = source.parent / "aura037" / "ego" / key
                if splits[key][0] != digest(f) or (group == "omitted" and splits[key][1] != "test"):
                    raise ValueError("Unexpected score frame")
                with Image.open(f) as img:
                    ref = np.asarray(img.convert("RGB").resize((512, 288), Image.Resampling.LANCZOS))
                if key in views:
                    rgb, group_map, _ = render(a, d, renderer, opt, views[key])
                    hit = float(np.mean(group_map != 3))
                    pose = views[key]["source"]
                else:
                    rgb = np.zeros_like(ref)
                    hit = 0
                    pose = "missing"
                data.append(dict(id=i, pose=pose, coverage=hit, rgb_mae_255=float(abs(rgb.astype(float) - ref).mean())))
            results[group] = dict(
                frames=data,
                coverage=float(np.mean([row["coverage"] for row in data])),
                rgb_mae_255=float(np.mean([row["rgb_mae_255"] for row in data])),
            )
            print(group, results[group]["coverage"], results[group]["rgb_mae_255"])
    with out.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
