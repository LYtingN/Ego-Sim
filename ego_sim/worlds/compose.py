"""Compose editable, passive MJCF candidates from frozen replays and declared structural priors."""

import os
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion.landmarks import captures
from ego_sim.viewer.point_review import reference_frame, slug, snapshot
from ego_sim.viewer.point_scene import PointScene

from .builder import World, vec
from .clearance import audit
from .interior import asset, components, hinged_panel
from .palette import correction


def transform(obj):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(obj["quaternion"], scalar_first=True).as_matrix()
    m[:3, 3] = obj["position"]
    return m


def import_environment(world, env, out):
    world.root = ET.parse(env / "scene.xml").getroot()
    world.node = world.root.find("worldbody")
    world.asset = world.root.find("asset")
    for parent in (world.node, world.asset):
        for child in list(parent):
            if child.get("name") == "observed":
                parent.remove(child)
    for node in world.asset:
        if name := node.get("file"):
            if Path(name).name != name:
                raise ValueError("Expected flat environment assets")
            shutil.copyfile(env / name, out / name)


def assemble(world, scene, env, cfg, out):
    if env:
        import_environment(world, env, out)
        return {}
    layout = scene.cfg["physical_scene"]
    objects = {o["name"]: o for o in layout["static_objects"]}
    T = np.linalg.inv(transform(objects[cfg["anchor"]]))
    colors = cfg.get("colors", {})
    for key in cfg["retain"]:
        o = objects[key]
        asset(world, out, slug(key), scene.folder / o["asset_npz"], T @ transform(o), color=colors.get(key))
    tracks = {"prop": scene.cfg["object"], **{o["name"]: o for o in layout.get("moving_objects", [])}}
    for key, o in tracks.items():
        pose = T @ scene.actors[key][0]
        if not np.isfinite(pose).all():
            raise ValueError("Missing initial pose")
        pose[2, 3] += cfg.get("rest_offset", {}).get(key, 0)
        asset(world, out, slug(key), scene.folder / o["asset_npz"], pose, o["mass_kg"], colors.get(key))
    for item in cfg.get("hinges", []):
        hinged_panel(world, item)
    ET.SubElement(
        world.node,
        "camera",
        name="ego",
        resolution=vec([scene.w, scene.h]),
        sensorsize=vec([scene.w, scene.h]),
        focalpixel=vec(scene.lens[0, :2]),
        pos=vec((T @ scene.episode["camera"][0])[:3, 3]),
        quat=vec(Rotation.from_matrix((T @ scene.cameras[0])[:3, :3]).as_quat(scalar_first=True)),
    )
    return dict(world_from_source=T.tolist(), hinges={p["name"]: p["reference"] for p in cfg.get("hinges", [])})


def fit_colors(world, scene, view, fit, out):
    """Use Aura's per-geometry robust RGB update with per-frame calibrated cameras."""
    samples = defaultdict(list)
    keys, _, indices = captures(scene.episode)
    if not fit or set(fit) - set(keys) or len(set(fit)) != len(fit):
        raise ValueError("Expected a non-empty set of known fit captures")
    m = scene.model
    with mj.Renderer(m, scene.h, scene.w) as r:
        for key, i in zip(keys, indices, strict=True):
            if key not in fit:
                continue
            scene.set_frame(i)
            target, valid = reference_frame(scene, key, view.get("source_preprocessing"))
            r.update_scene(scene.data, camera="ego", scene_option=scene.options)
            diff = target.astype(float) - r.render()
            r.enable_segmentation_rendering()
            ids = r.render()[:, :, 0].astype("f")
            r.disable_segmentation_rendering()
            mask = valid & (ids >= 0) & (cv2.erode(ids, None) == cv2.dilate(ids, None))
            visible = ids[mask].astype(int)
            order = np.argsort(visible)
            residual = diff[mask]
            for rows in np.split(order, np.flatnonzero(np.diff(visible[order])) + 1):
                if len(rows) < 16:
                    continue
                g = visible[rows[0]]
                if m.geom_group[g] <= 1 and m.geom_rgba[g, 3] >= 0.99:
                    samples[m.geom(g).name].append(np.median(residual[rows], axis=0))
    report = {}
    for node in world.node.iter("geom"):
        key = node.get("name")
        if key in samples and (delta := correction(samples[key])) is not None:
            if node.get("material"):
                # Only the private candidate's per-asset image, never the source.
                name = node.get("material")
                path = out / (slug(name) + ".png")
                if not path.is_file():
                    continue
                im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                im[:, :, :3] = np.clip(im[:, :, :3] + delta[::-1], 0, 255).astype("uint8")
                if not cv2.imwrite(str(path), im):
                    raise OSError(path)
            else:
                rgba = m.geom(key).rgba.copy()
                rgba[:3] = np.clip(rgba[:3] + delta / 255, 0.01, 1)
                node.set("rgba", vec(rgba))
            report[key] = dict(views=len(samples[key]), rgb_offset=delta.tolist())
    return report


def passive(model, seconds=2):
    """No playback, mocap targets or policy inputs. Detect unstable rest configurations."""
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    ids = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
    start = d.xpos.copy()
    mj.mj_step(model, d, nstep=round(seconds / model.opt.timestep))
    if not np.isfinite(d.qpos).all() or d.time < seconds - model.opt.timestep:
        raise ValueError("Simulation reset")
    return dict(
        seconds=seconds,
        contacts=d.ncon,
        free_body_drift_m={
            model.body(b).name: float(np.linalg.norm(d.xpos[b] - start[b])) for b in model.jnt_bodyid[ids]
        },
        terminal_speed=float(np.linalg.norm(d.qvel)),
    )


def build_one(base, view, cfg, out):
    before = snapshot(base, view)
    env = None
    if "bundle" in view:
        root = (base / view["bundle"]).resolve()
        paths = {r["id"]: root / r["scene"] for r in read_json(root / "gallery.json")["episodes"]}
        folder = paths[cfg["fit_episode"]]
    else:
        folder = (base / view["scene"]).resolve()
        env = (base / view["environment"]).resolve()
        if folder.parent.name != cfg["fit_episode"]:
            raise ValueError("Episode mismatch")
    if not cfg["observations"] or not cfg["priors"]:
        raise ValueError("Missing provenance")
    for item in cfg["components"]:
        slug(item["name"])
    world = World(view["id"])
    out.mkdir()
    scene = PointScene(folder, env)
    binding = assemble(world, scene, env, cfg, out)
    crops = {p["capture"] for p in cfg["components"] if p.get("texture") == "patch"}
    if not crops.issubset(set(cfg["fit"])):
        raise ValueError("Texture sampling outside fit split")
    frames = {k: reference_frame(scene, k, view.get("source_preprocessing"))[0] for k in crops}
    components(world, out, cfg["components"], frames)
    eye = np.asarray(cfg["orbit"]["eye"])
    target = np.asarray(cfg["orbit"]["target"])
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x)
    ET.SubElement(
        world.node,
        "camera",
        name="overview",
        pos=vec(eye),
        xyaxes=vec([*x, *np.cross(z, x)]),
        fovy=str(cfg["orbit"]["fov"]),
    )
    write_json(out / "binding.json", binding)
    xml = out / "scene.xml"
    xml.write_text(world.xml())
    if cfg.get("settle"):
        initial = mj.MjModel.from_xml_path(str(xml))
        d = mj.MjData(initial)
        mj.mj_step(initial, d, nstep=round(2 / initial.opt.timestep))
        for key in cfg["settle"]:
            node = next(e for e in world.node.iter("body") if e.get("name") == key)
            idx = initial.joint(key + "-joint").qposadr[0]
            node.set("pos", vec(d.qpos[idx : idx + 3]))
            node.set("quat", vec(d.qpos[idx + 3 : idx + 7]))
        xml.write_text(world.xml())
    fit = cfg["fit"]
    colors = fit_colors(world, PointScene(folder, env, out), view, fit, out)
    write_json(out / "appearance.json", colors)
    xml.write_text(world.xml())
    model = mj.MjModel.from_xml_path(str(xml))
    checks = dict(
        clearance=audit(model),
        passive=passive(model),
        geoms=model.ngeom,
        joints=model.njnt,
        fit_views=len(fit),
        corrected_geoms=len(colors),
    )
    write_json(out / "checks.json", checks)
    if before != snapshot(base, view):
        raise ValueError("Source changed during authoring")
    code = [Path(__file__).with_name(n + ".py") for n in ["builder", "palette", "compose", "interior"]]
    write_json(
        out / "provenance.json",
        dict(
            source=before,
            recipe=cfg,
            source_view=view,
            mujoco=mj.__version__,
            code={f.name: sha256(f) for f in code},
            status="candidate",
            scope="Reference and passive rest only",
        ),
    )
    write_json(out / "artifacts.json", {p.name: sha256(p) for p in sorted(out.iterdir())})
    print(view["id"], len(checks["clearance"]), checks["passive"], len(colors), flush=True)


def compose(request, output):
    spec = read_json(request)
    path = (request.resolve().parent / spec["replays"]).resolve()
    views = {v["id"]: v for v in read_json(path)}
    base = path.parent
    for key in spec["scenes"]:
        for field in ("bundle", "scene", "environment"):
            if field in views[key]:
                root = (base / views[key][field]).resolve()
                if output.resolve().is_relative_to(root.parent if field == "scene" else root):
                    raise ValueError("Output inside source")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for key, cfg in spec["scenes"].items():
        view = views[key].copy()
        build_one(base, view, cfg, output / slug(key))
        for field in ("bundle", "scene", "environment"):
            if field in view:
                view[field] = os.path.relpath((base / view[field]).resolve(), output)
        view.update(world=key, cutaway=True, up=[0, 0, 1])
        view.update(cfg["orbit"])
        rows.append(view)
    write_json(output / "replay.json", rows)
