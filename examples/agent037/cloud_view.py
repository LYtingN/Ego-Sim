"""Local three-point viewer. Display fused RGB samples separately from authored solids."""

import argparse
import base64
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ego_sim.worlds.cli import verify

from .exhibit import meshes, shapes, write_page
from .trails import FPS, STAGES, paths


def thin(xyz, rgb):
    # One sample per centimetre cube. Retain observed positions, not centers of invisible cells.
    quant = np.floor(xyz * 100).astype(np.int64)
    _, indices = np.unique(quant @ [1, 8192, 8192**2], return_index=True)
    loc = np.round(xyz[indices] * 1000).astype("<i2")
    color = rgb[indices].astype("uint8")
    return dict(
        xyz=base64.b64encode(loc.tobytes()).decode(), rgb=base64.b64encode(color.tobytes()).decode(), count=len(indices)
    )


def export(world, tracks, dest, vendor):
    files = verify(world)
    if files.get("dense.npz") is None:
        raise ValueError("Missing dense samples")
    ts, points, actions = paths(world, tracks)
    dense = np.load(world / "dense.npz")
    cloud = thin(dense["xyz"], dense["rgb"])
    m = mj.MjModel.from_xml_path(str(world / "scene.xml"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    origins = {name: d.body(name).xpos.copy() for name in ("henley", "rolls", "fridge_door", "fridge_bottle")}
    textures = {
        key: base64.b64encode((world / image).read_bytes()).decode()
        for key, image in [("oak", "floor.png"), ("lab_walnut", "lab-walnut.png")]
    }
    data = dict(
        scene=files["scene.xml"],
        parts=shapes(m, d, origins),
        meshes=meshes(m),
        textures=textures,
        cloud=cloud,
        points=points.round(5).tolist(),
        duration=ts[-1],
        fps=FPS,
        chapters=STAGES,
        hinge=origins["fridge_door"].tolist(),
        actions={k: v.round(6).tolist() for k, v in actions.items()},
    )
    write_page(data, vendor, dest, "paths.html")
    print(json.dumps({"scene": files["scene.xml"], "cloud": cloud["count"], "duration": ts[-1]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("world", "tracks", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--vendor", type=Path, default=Path("third_party/Pi4/viewer/vendor"))
    args = parser.parse_args()
    export(args.world, args.tracks, args.dest, args.vendor)
