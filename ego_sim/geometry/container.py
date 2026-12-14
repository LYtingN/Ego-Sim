"""Fit an independent tapered container to observed masks and shared cameras.

Only fitting videos determine shape or texture. Hidden walls, thickness and lid
angle are explicit priors. This operation never alters camera or actor tracks."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.validation.fusion import make_evaluation


def corners(parameters, floor):
    """Construct container corners from geometric parameters."""
    x, y, yaw, w, d, h, taper = parameters
    base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    v = np.vstack([np.c_[base * [w, d] * taper / 2, np.zeros(4)], np.c_[base * [w, d] / 2, np.full(4, h)]])
    return v @ Rotation.from_euler("z", yaw).as_matrix().T + [x, y, floor]


def projected_hull(vertices, camera, K):
    """Project the visible convex outline."""
    p = (vertices - camera[:3, 3]) @ camera[:3, :3]
    q = p @ K.T
    if np.any(p[:, 2] <= 0.01):
        raise ValueError("Container projects behind a camera")
    return cv2.convexHull((q[:, :2] / q[:, 2:]).astype("float32"))[:, 0]


def boundary_distance(points, hull):
    """Measure image boundary discrepancies."""
    a = hull
    b = np.roll(hull, -1, axis=0)
    edge = b - a
    diff = points[:, None] - a
    alpha = np.clip(np.sum(diff * edge, axis=-1) / np.maximum(np.sum(edge * edge, axis=-1), 1e-9), 0, 1)
    return np.linalg.norm(diff - alpha[:, :, None] * edge, axis=-1).min(1)


def container_mesh(p, floor, thickness=0.006, lid_degrees=18):
    """Build the container surface from fitted dimensions."""
    x, y, yaw, w, d, h, taper = p
    ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
    bottom = ring * np.array([w, d]) * taper / 2
    top = ring * np.array([w, d]) / 2
    inside_bottom = ring * (np.array([w, d]) * taper / 2 - thickness)
    inside_top = ring * (np.array([w, d]) / 2 - thickness)
    parts = []
    for i in range(4):
        j = (i + 1) % 4
        points = np.vstack(
            [
                np.c_[bottom[[i, j]], np.zeros(2)],
                np.c_[top[[i, j]], np.full(2, h)],
                np.c_[inside_bottom[[i, j]], np.zeros(2)],
                np.c_[inside_top[[i, j]], np.full(2, h)],
            ]
        )
        parts.append(trimesh.convex.convex_hull(points))
    base = trimesh.creation.box([w * taper, d * taper, thickness])
    base.apply_translation([0, 0, thickness / 2])
    parts.append(base)
    for pos, size in [
        ([0, -d / 2, h - 0.012], [w + 0.014, 0.018, 0.025]),
        ([0, d / 2, h - 0.012], [w + 0.014, 0.018, 0.025]),
        ([-w / 2, 0, h - 0.012], [0.018, d, 0.025]),
        ([w / 2, 0, h - 0.012], [0.018, d, 0.025]),
    ]:
        m = trimesh.creation.box(size)
        m.apply_translation(pos)
        parts.append(m)
    lid = trimesh.creation.box([w - 0.025, d - 0.025, 0.008])
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("x", lid_degrees, degrees=True).as_matrix()
    transform[:3, 3] = [0, 0, h - (d - 0.025) / 2 * np.sin(np.deg2rad(lid_degrees)) - 0.01]
    lid.apply_transform(transform)
    parts.append(lid)
    combined = trimesh.util.concatenate(parts)
    return combined, parts


def fit(request, output):
    """Fit container geometry to the supplied views."""
    cfg = read_json(request)
    ref = cfg["object_refinement"]
    flow = Path(ref["evidence_run"])
    state = read_json(flow / "workflow.json")

    def evidence(operation):
        row = state["steps"][operation][-1]
        if row["status"] != "complete":
            raise ValueError(f"Incomplete container evidence: {operation}")
        folder = flow / row["output"]
        for name, digest in row["artifacts_sha256"].items():
            if sha256(folder / name) != digest:
                raise ValueError(f"Changed container evidence: {operation}/{name}")
        return folder

    views = evidence("views.prepare")
    masks = evidence("masks.segment")
    depth = evidence("depth.infer")
    registration = evidence("camera.register")
    baseline = Path(cfg["baseline_scene"])
    params = read_json(baseline / "parameters.json")
    W = np.array(params["world_from_photo"])
    source = baseline / params["episodes"][0]["id"] / "mjlab"
    scene = read_json(source / "scene.json")
    floor = ref.get("floor_z")
    if floor is None:
        candidates = [
            x for x in scene["physical_scene"]["static_objects"] if x.get("name") == ref.get("support_asset", "floor")
        ]
        if len(candidates) != 1:
            raise ValueError("Provide floor_z or a unique support asset")
        floor = float(candidates[0]["position"][2])
    sampling = read_json(views / "sampling.json")["rows"]
    camera = read_npz(registration / "camera.npz")
    masks_raw = read_npz(masks / "instance_masks.npz")
    det = read_json(masks / "detections.json")
    labels = {x["id"]: x["label"] for v in det["views"] for x in v["instances"]}
    selected = [j for j, name in enumerate(masks_raw["ids"]) if labels[str(name)] == ref["label"]]
    if not selected:
        raise ValueError("Requested container was not segmented")
    observations = []
    clouds = []
    for i, row in enumerate(sampling):
        mask = masks_raw["masks"][i, selected].any(0)
        if not camera["accepted"][i] or mask.sum() < 100:
            continue
        C = W @ camera["camera_to_world"][i]
        K = camera["intrinsics"][i]
        boundary = max(
            cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea
        )[:, 0]
        boundary = boundary[np.linspace(0, len(boundary) - 1, 96).astype(int)]
        observations.append(dict(index=i, split=row["split"], mask=mask, C=C, K=K, boundary=boundary))
        if row["split"] == "fit":
            pred = read_npz(depth / f"{i:06d}.npz")
            ys, xs = np.where(mask & pred["valid"])
            p = np.stack([xs, ys, np.ones(len(xs))], 1) @ np.linalg.inv(K).T
            p *= pred["depth"][ys, xs, None] * camera["depth_scale"][i]
            clouds.append(p @ C[:3, :3].T + C[:3, 3])
    training = [o for o in observations if o["split"] == "fit"]
    if len(training) < 3 or not any(o["split"] == "validation" for o in observations):
        raise ValueError("Need fitting and independent validation masks")
    points = np.concatenate(clouds)
    median = np.median(points, axis=0)
    direction = median[:2] - np.mean([o["C"][:2, 3] for o in training], axis=0)
    direction /= np.linalg.norm(direction)
    initial = np.r_[
        median[:2] + direction * 0.08, np.arctan2(direction[1], direction[0]) - np.pi / 2, 0.30, 0.27, 0.48, 0.84
    ]
    # A scene-provided orientation prior may resolve weak side-view ambiguity.
    if ref.get("yaw_prior") is not None:
        initial[2] = ref["yaw_prior"]
    low = np.r_[initial[:2] - 0.22, initial[2] - 1.0, 0.16, 0.14, 0.30, 0.65]
    high = np.r_[initial[:2] + 0.22, initial[2] + 1.0, 0.50, 0.50, 0.65, 1.0]

    def residual(p):
        v = corners(p, floor)
        out = []
        for o in training:
            hull = projected_hull(v, o["C"], o["K"])
            out.append(boundary_distance(o["boundary"], hull))
        # Weak priors keep poorly observed depth and taper bounded.
        out.append(np.array([(p[4] - 0.27) / 0.15, (p[6] - 0.84) / 0.15]))
        return np.concatenate(out)

    def jac(p):
        e = np.eye(len(p)) * 1e-4
        return np.column_stack([(residual(p + d) - residual(p - d)) / (2e-4) for d in e])

    result = least_squares(residual, initial, jac=jac, bounds=(low, high), loss="soft_l1", f_scale=2, max_nfev=160)
    p = result.x
    vertices = corners(p, floor)
    scores = []
    for o in observations:
        mask = np.zeros(o["mask"].shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(projected_hull(vertices, o["C"], o["K"])).astype("int32"), 1)
        scores.append(
            dict(
                sample=o["index"],
                split=o["split"],
                iou=float((mask.astype(bool) & o["mask"]).sum() / np.maximum((mask.astype(bool) | o["mask"]).sum(), 1)),
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    mesh, parts = container_mesh(p, floor, ref.get("wall_thickness", 0.006), ref.get("lid_angle_degrees", 18))
    R = Rotation.from_euler("z", p[2]).as_matrix()
    world = np.asarray(mesh.vertices) @ R.T + [p[0], p[1], floor]
    # Face-wise projected observed texture; unseen faces use a documented palette.
    triangles = world[np.asarray(mesh.faces)]
    centers = triangles.mean(1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    count = len(training)
    h, w = training[0]["mask"].shape
    columns = int(np.ceil(np.sqrt(count)))
    atlas_rows = int(np.ceil(count / columns))
    atlas = np.full((h * atlas_rows, w * columns, 3), 225, np.uint8)
    atlas_views = []
    rgbrows = read_json(views / "sampling.json")["rows"]
    for j, o in enumerate(training):
        rgb = np.asarray(Image.open(views / rgbrows[o["index"]]["image"]).convert("RGB"))
        atlas[(j // columns) * h : (j // columns + 1) * h, (j % columns) * w : (j % columns + 1) * w] = rgb
        atlas_views.append(o["index"])
    score = np.array(
        [
            np.sum(normals * (o["C"][:3, 3] - centers), axis=1)
            / np.maximum(np.linalg.norm(o["C"][:3, 3] - centers, axis=1), 1e-9)
            for o in training
        ]
    )
    chosen = np.argmax(score, axis=0)
    uv = np.zeros((len(mesh.faces), 3, 2))
    for j, o in enumerate(training):
        ids = np.flatnonzero(chosen == j)
        q = (triangles[ids] - o["C"][:3, 3]) @ o["C"][:3, :3] @ o["K"].T
        pixels = q[..., :2] / q[..., 2:]
        uv[ids, :, 0] = (np.clip(pixels[..., 0], 0, w - 1) + j % columns * w + 0.5) / atlas.shape[1]
        uv[ids, :, 1] = 1 - (np.clip(pixels[..., 1], 0, h - 1) + j // columns * h + 0.5) / atlas.shape[0]
    # Hidden back/bottom/lid underside have no photographic texture evidence.
    hidden = score.max(0) < 0.1
    uv[hidden] = [0.9999, 0.0001]
    atlas[-2:, -2:] = 225
    data = dict(
        vertices=np.asarray(mesh.vertices)[np.asarray(mesh.faces)].reshape(-1, 3).astype("float32"),
        faces=np.arange(len(mesh.faces) * 3).reshape(-1, 3).astype("int32"),
        uv=uv.reshape(-1, 2).astype("float32"),
        texture=atlas,
    )
    for i, part in enumerate(parts):
        data[f"collision_vertices_{i}"] = np.asarray(part.vertices).astype("float32")
        data[f"collision_faces_{i}"] = np.asarray(part.faces).astype("int32")
    np.savez_compressed(output / "container.npz", **data)
    # Remove the fragmented object only inside the fitted 3D neighborhood and
    # with a semantic vote from fitting views. Unrelated geometry stays intact.
    bg = read_npz(source / scene["background_asset_npz"])
    center = bg["bg_xyz"][bg["bg_tri"]].mean(1)
    local = (center - [p[0], p[1], floor]) @ R
    vicinity = (
        (np.abs(local[:, :2]) < [p[3] / 2 + 0.06, p[4] / 2 + 0.06]).all(1)
        & (local[:, 2] > 0.008)
        & (local[:, 2] < p[5] + 0.05)
    )
    votes = np.zeros(len(center), int)
    for o in training:
        q = (center - o["C"][:3, 3]) @ o["C"][:3, :3] @ o["K"].T
        xy = np.rint(q[:, :2] / np.maximum(q[:, 2:], 1e-9)).astype(int)
        inside = vicinity & (q[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        ids = np.flatnonzero(inside)
        votes[ids] += o["mask"][xy[ids, 1], xy[ids, 0]]
    remove = vicinity & (votes >= 2)
    np.savez_compressed(output / "background.npz", **dict(bg, bg_tri=bg["bg_tri"][~remove]))
    # Keep all original episodes; only replace background fragments and add one asset.
    from ego_sim.io import clone_episode, replace_episode

    for episode in params["episodes"]:
        src = baseline / episode["id"] / "mjlab"
        dst = output / "scene" / episode["id"] / "mjlab"
        new = clone_episode(src, dst, references=())
        new["background_asset_npz"] = str((output / "background.npz").resolve())
        new["physical_scene"]["static_objects"].append(
            dict(
                name=ref["asset_id"],
                shape="mesh",
                asset_npz=str((output / "container.npz").resolve()),
                position=[float(p[0]), float(p[1]), floor],
                quaternion=Rotation.from_euler("z", p[2]).as_quat(scalar_first=True).tolist(),
                mass_kg=ref.get("mass_kg", 1.0),
                friction=0.6,
                material_emission=ref.get("material_emission", 0.45),
            )
        )
        old = read_npz(src / "episode.npz")
        extra = np.zeros((1, *old["static_box_textures"].shape[1:]), "uint8")
        old["static_box_textures"] = np.concatenate([old["static_box_textures"], extra])
        replace_episode(dst, old)
        write_json(dst / "scene.json", new)
    updated = dict(params)
    updated["assets"] = [
        *params.get("assets", []),
        dict(
            id=ref["asset_id"],
            kind="tapered_container",
            position=[float(p[0]), float(p[1]), floor],
            yaw=float(p[2]),
            parameters=dict(width=float(p[3]), depth=float(p[4]), height=float(p[5]), bottom_ratio=float(p[6])),
        ),
    ]
    write_json(output / "scene/parameters.json", updated)
    record = dict(
        schema="ego_sim.container_fit.v1",
        parameters=p.tolist(),
        floor_z=floor,
        scores=scores,
        median_fit_iou=float(np.median([x["iou"] for x in scores if x["split"] == "fit"])),
        median_validation_iou=float(np.median([x["iou"] for x in scores if x["split"] == "validation"])),
        removed_background_faces=int(remove.sum()),
        asset=str((output / "container.npz").resolve()),
        source_baseline=str(baseline),
        texture_views=atlas_views,
        source_evidence=str(flow),
        inferred_parts=[
            "hidden walls and bottom",
            "wall thickness",
            "fixed lid angle; lid articulation not reconstructed",
        ],
        metric_scale_measured=False,
        actor_trajectories_changed=False,
        passed=False,
    )
    write_json(output / "fit.json", record)
    print(json.dumps(record), flush=True)


def render(folder, object_name):
    """Render the fitted shape for inspection."""
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.viewer.rendering import update_camera
    from ego_sim.viewer.simulation import RigidEpisode

    demo = RigidEpisode(folder)
    renderer = None
    rgb = []
    masks = []
    missing = []
    try:
        model = demo.sim.mj_model
        ids = [
            g
            for g in range(model.ngeom)
            if (model.body(int(model.geom_bodyid[g])).name or "").startswith(object_name + "/")
        ]
        cfg = replace(demo.env.cfg.viewer, width=384, height=216, geom_group=(1, 0, 1, 0, 0, 1), site_group=(0,) * 6)
        renderer = OffscreenRenderer(model, cfg, demo.scene)
        renderer._model.vis.quality.offsamples = 0
        renderer.initialize()
        for i in range(len(demo.episode["t"])):
            demo.set_tracking(i, reference=True)
            demo.sim.forward()
            update_camera(renderer, demo.episode, i)
            renderer.update(demo.sim.data, camera="head/ego")
            pixels = renderer.render().copy()
            renderer._renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
            renderer._renderer.disable_segmentation_rendering()
            rgb.append(pixels)
            masks.append(np.isin(labels[..., 0], ids))
            missing.append(labels[..., 0] < 0)
            Image.fromarray(pixels).save(folder / f"{i:04d}.jpg", quality=94)
    finally:
        if renderer is not None:
            renderer.close()
        demo.env.close()
    return np.array(rgb), np.array(masks), np.array(missing)


def review(request, candidate, output):
    """Evaluate the fitted container against source evidence."""
    cfg = read_json(request)
    ref = cfg["object_refinement"]
    flow = Path(ref["evidence_run"])
    op = flow / "operations"
    output.mkdir(parents=True, exist_ok=False)
    ids = make_evaluation(
        request,
        op / "views.prepare/000",
        op / "masks.segment/000",
        op / "camera.register/000",
        candidate,
        output / "before",
        "baseline",
    )
    candidate_request = output / "candidate-request.json"
    write_json(candidate_request, dict(cfg, baseline_scene=str((candidate / "scene").resolve())))
    make_evaluation(
        candidate_request,
        op / "views.prepare/000",
        op / "masks.segment/000",
        op / "camera.register/000",
        candidate,
        output / "after",
        "baseline",
    )
    before, _, miss_before = render(output / "before", ref["asset_id"])
    after, predicted, miss_after = render(output / "after", ref["asset_id"])
    raw = read_npz(op / "masks.segment/000/instance_masks.npz")
    det = read_json(op / "masks.segment/000/detections.json")
    labels = {x["id"]: x["label"] for v in det["views"] for x in v["instances"]}
    indices = [j for j, name in enumerate(raw["ids"]) if labels[str(name)] == ref["label"]]
    samples = read_json(op / "views.prepare/000/sampling.json")["rows"]
    rows = []
    selected = [j for j, i in enumerate(ids) if samples[i]["split"] == "validation"]
    sheet = Image.new("RGB", (384 * 3, 240 * len(selected)), "#18222b")
    n = 0
    for j, i in enumerate(ids):
        sample = samples[i]
        mask = cv2.resize(
            raw["masks"][i, indices].any(0).astype("uint8"), (384, 216), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        rgb = np.array(Image.open(op / "views.prepare/000" / sample["image"]).resize((384, 216)))
        a = np.abs(rgb.astype(float) - before[j]).mean(2)
        b = np.abs(rgb.astype(float) - after[j]).mean(2)
        vicinity = cv2.dilate(mask.astype("uint8"), np.ones((9, 9), "uint8")).astype(bool)
        row = dict(
            sample=int(i),
            episode=sample["episode"],
            split=sample["split"],
            object_iou=float((predicted[j] & mask).sum() / max((predicted[j] | mask).sum(), 1)),
            object_rgb_mae_before=float(a[mask].mean()),
            object_rgb_mae_after=float(b[mask].mean()),
            lost_coverage_outside_object=int((~miss_before[j] & miss_after[j] & ~vicinity).sum()),
            outside_object_rgb_change=float(np.abs(after[j].astype(float) - before[j]).mean(2)[~vicinity].mean()),
        )
        rows.append(row)
        if j in selected:
            for k, pixels in enumerate([rgb, before[j], after[j]]):
                sheet.paste(Image.fromarray(pixels), (k * 384, n * 240))
            ImageDraw.Draw(sheet).text(
                (5, n * 240 + 219),
                f"{sample['episode']} | source / fragmented baseline / independent container",
                fill="white",
            )
            n += 1
    sheet.save(output / "comparison.jpg", quality=94)
    held = [r for r in rows if r["split"] == "validation"]
    passed = bool(
        len(held) == len([s for s in samples if s["split"] == "validation"])
        and all(
            r["object_iou"] >= ref.get("minimum_validation_iou", 0.80)
            and r["object_rgb_mae_after"] < r["object_rgb_mae_before"]
            and r["lost_coverage_outside_object"] == 0
            and r["outside_object_rgb_change"] < 2.0
            for r in held
        )
    )
    report = dict(
        schema="ego_sim.container_review.v1",
        rows=rows,
        automatic_gates_passed=passed,
        visual_review_required=True,
        candidate=str(candidate.resolve()),
        scene=str((candidate / "scene").resolve()),
        fit_sha256=sha256(candidate / "fit.json"),
        scope="visible container shape and appearance; hidden structure and fixed lid are priors",
        dynamics_validated=False,
    )
    write_json(output / "review.json", report)
    print({"automatic_gates_passed": passed, "validation": held}, flush=True)


def _main_default():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    fit(a.request.resolve(), a.output.resolve())


def _main_review():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["request", "candidate", "output"]:
        p.add_argument(key, type=Path)
    review(**vars(p.parse_args()))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "review":
        sys.argv.pop(1)
        _main_review()
    else:
        _main_default()
