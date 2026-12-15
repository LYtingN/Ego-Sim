"""Export the candidate and an independently rerun controller trial to an offline viewer."""

import argparse
import base64
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.worlds.cli import check_split, digest, verify

from . import sequence
from .motion import pose
from .stride import clear_path, sweep
from .textile import load_fits


def shapes(m, d, origins):
    """Batch-friendly visual shapes in local coordinates of animated groups."""
    records = []
    for i in range(m.ngeom):
        if m.geom_group[i] >= 3:
            continue
        name = m.geom(i).name
        body = int(m.geom_bodyid[i])
        while body and m.body(body).name not in origins:
            body = int(m.body_parentid[body])
        layer = m.body(body).name if body else "fixed"
        if name.startswith(("lid", "light", "vent", "acoustic", "joist", "bulkhead")):
            layer = "ceiling"
        p = d.geom_xpos[i].copy()
        r = d.geom_xmat[i].reshape(3, 3)
        if body:
            inv = d.xmat[body].reshape(3, 3).T
            p = inv @ (p - d.xpos[body])
            r = inv @ r
        size = m.geom_size[i].copy()
        typ = m.geom_type[i]
        if typ == mj.mjtGeom.mjGEOM_SPHERE:
            size[:] = size[0]
            kind = "sphere"
        elif typ == mj.mjtGeom.mjGEOM_CYLINDER:
            kind = "cylinder"
            size[:] = [size[0], size[0], size[1]]
        elif typ == mj.mjtGeom.mjGEOM_BOX:
            kind = "box"
        elif typ == mj.mjtGeom.mjGEOM_MESH:
            kind = "mesh" + str(m.geom_dataid[i])
            size[:] = 1
        else:
            raise ValueError(f"Unknown geometry {name}")
        mat = int(m.geom_matid[i])
        tex = m.mat(mat).name if mat >= 0 else ""
        color = m.geom_rgba[i] if mat < 0 else m.mat_rgba[mat]
        records.append(
            [layer, kind, tex, name, np.r_[p, Rotation.from_matrix(r).as_quat(), size, color].round(6).tolist()]
        )
    return records


def meshes(m):
    result = {}
    for i in range(m.nmesh):
        a, b = int(m.mesh_vertadr[i]), int(m.mesh_faceadr[i])
        result["mesh" + str(i)] = [
            np.round(m.mesh_vert[a : a + m.mesh_vertnum[i]].astype(float), 6).ravel().tolist(),
            m.mesh_face[b : b + m.mesh_facenum[i]].ravel().tolist(),
        ]
    return result


def contact_trace(world, arm, chain):
    binding = verify(world)
    checks = json.loads((chain / "results.json").read_text())
    if checks["scene_sha256"] != binding["scene.xml"] or checks["policy_sha256"] != digest(arm / "policy.npz"):
        raise ValueError("controller and world do not match")
    if checks["traces"]["trace.npz"] != digest(chain / "trace.npz"):
        raise ValueError("changed trial")
    m, anchor = sequence.install(world / "scene.xml")
    result, trace = sequence.run(m, anchor, np.load(arm / "policy.npz"))
    saved = np.load(chain / "trace.npz")
    if not result["success"] or not all(np.allclose(trace[k], saved[k], rtol=0, atol=1e-8) for k in ("qpos", "stats")):
        raise ValueError("Cannot reproduce recorded trial")
    return m, trace


def data(world, arm, chain, cloth):
    binding = verify(world)
    m, trace = contact_trace(world, arm, chain)
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    physical = [
        "fridge_door",
        "fridge_bottle",
        "platform",
        "upper",
        "lower",
        "end_effector",
        "carriage",
        "finger0",
        "finger1",
    ]
    origins = {name: d.body(name).xpos.copy() for name in [*physical, "rolls", "henley"]}
    geometry = shapes(m, d, origins)
    poses = json.loads((world / "cameras.json").read_text())
    views = [poses[f"{i:05d}.png"] for i in range(len(poses))]
    demo = clear_path(world, views, origins, load_fits(world, cloth))
    dense, _, _ = sweep(world, demo, views)
    for key in ("pelvis", "spine", "thigh1", "thigh-1", "shin1", "shin-1", "foot1", "foot-1"):
        demo[key] = np.round(dense[key], 7).tolist()
    ids = [m.body(k).id for k in physical]
    pos, rot = [], []
    for q in trace["qpos"]:
        d.qpos[:] = q
        mj.mj_forward(m, d)
        pos.append(d.xpos[ids])
        rot.append(d.xmat[ids])
    trial = {name: pose(np.array(pos)[:, j], np.array(rot)[:, j].reshape(-1, 3, 3)) for j, name in enumerate(physical)}
    textures = {
        name: base64.b64encode((world / image).read_bytes()).decode()
        for name, image in [("oak", "floor.png"), ("lab_walnut", "lab-walnut.png")]
    }
    return dict(
        parts=geometry,
        meshes=meshes(m),
        demo=demo,
        trial=trial,
        angles=trace["stats"][::20, 1].tolist(),
        lifts=trace["stats"][::20, 2].tolist(),
        textures=textures,
        fov=views[0]["fovy"],
        scene=binding["scene.xml"],
    )


def side_by_side(root, world):
    """Local-only JPEG previews from the same integer-second fit images as scoring."""
    import io

    from PIL import Image

    if check_split(root) != json.loads((world / "provenance.json").read_text())["split_sha256"]:
        raise ValueError("Unexpected fit references")
    previews = []
    for i in range(112):
        stream = io.BytesIO()
        with Image.open(root / "fit" / f"{5 * i:05d}.png") as src:
            src.convert("RGB").save(stream, format="JPEG", quality=90)
        previews.append(base64.b64encode(stream.getvalue()).decode())
    return previews


def build(world, arm, chain, cloth, vendor, output, root=None):
    if output.exists():
        raise FileExistsError(output)
    content = data(world, arm, chain, cloth)
    content["reference"] = side_by_side(root, world) if root else []
    write_page(content, vendor, output, "viewer.html")


def write_page(content, vendor, output, template):
    base = Path(__file__).parent
    html = (base / template).read_text().replace("__STAGE__", (base / "stage.html").read_text())
    payload = json.dumps(content, separators=(",", ":"), allow_nan=False)
    for k in ("core", "module"):
        src = (vendor / f"three.{k}.min.js").read_bytes()
        html = html.replace(f"__{k.upper()}__", base64.b64encode(src).decode())
    with output.open("x", encoding="utf-8") as f:
        f.write(html.replace("__DATA__", payload.replace("<", r"\u003c")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "arm", "chain", "cloth", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--vendor", type=Path, default=Path("third_party/Pi4/viewer/vendor"))
    p.add_argument("--local-fit", type=Path, help="Include original RGB previews locally. Do not distribute.")
    a = p.parse_args()
    build(a.world, a.arm, a.chain, a.cloth, a.vendor, a.output, a.local_fit)
