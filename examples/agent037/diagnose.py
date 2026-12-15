"""Read-only diagnostic by visible layer. Reference layers never enter the world builder."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from ego_sim.worlds.cli import verify

from .evaluate import ROOT, SOURCE, reference, render


def inspect(run, out):
    bindings = verify(run)
    times = json.loads((ROOT / "data/aura-ego/measure.json").read_text())["times"]
    m = mj.MjModel.from_xml_path(str(run / "scene.xml"))
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    poses = json.loads((run / "cameras.json").read_text())
    summary = {}
    with mj.Renderer(m, 288, 512, max_geom=6000) as renderer:
        for t in range(112):
            idx = times.index(float(t))
            key, _, _, ref, _ = reference(t, idx)
            with Image.open(SOURCE / "layers" / f"{idx:05d}.png") as im:
                labels = np.array(im.convert("RGB").resize((512, 288), Image.Resampling.NEAREST))
            _, pred, z = render(m, d, renderer, opt, poses[key])
            for group, color in [
                ("floor", (255, 0, 0)),
                ("envelope", (0, 255, 0)),
                ("room", (0, 0, 255)),
                ("props", (0, 255, 255)),
                ("avatar", (255, 0, 255)),
            ]:
                mask = np.all(labels == color, axis=2)
                errors = abs(z[mask] - ref[mask])
                values = summary.setdefault(group, np.zeros(4))
                values += np.array([len(errors), np.sum(pred[mask] == 0), np.sum(errors <= 0.1), errors.sum()])
    res = {
        k: dict(
            count=int(n),
            fraction_of_frame=n / (512 * 288 * 112),
            predicted_shell=s / n,
            within_10cm=good / n,
            mae_m=e / n,
        )
        for k, (n, s, good, e) in summary.items()
    }
    data = dict(
        scene_sha256=bindings["scene.xml"],
        note="Only exact flat label colors. Mixed antialias pixels excluded from this breakdown only.",
        layers=res,
    )
    with out.open("x") as f:
        json.dump(data, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    inspect(*map(Path, sys.argv[1:]))
