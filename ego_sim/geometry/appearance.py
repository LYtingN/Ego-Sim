"""Fit background Gaussians while preserving collision geometry and motion."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.io import clone_episode, read_json, read_npz, sha256, validate_video_splits, write_json


def background_inputs(cfg):
    """Verify input evidence for the upstream background."""
    from ego_sim.geometry.fusion_registration import registered_inputs

    return registered_inputs(cfg, cfg["appearance"]["background_run"], require_depth=reconstructs(cfg["appearance"]))


def reconstructs(settings):
    """Identify requests that reconstruct Gaussian geometry."""
    mode = settings.get("mode", "surface")
    if mode not in {"surface", "reconstruction"}:
        raise ValueError("Appearance mode must be surface or reconstruction")
    return mode == "reconstruction"


def source_files(cfg):
    """Collect appearance inputs and model dependencies."""
    from ego_sim.scene_workflow import file_hashes

    return {folder / name for folder in background_inputs(cfg).values() for name in file_hashes(folder)}


def observations(cfg):
    """Load image observations for appearance fitting."""
    import cv2

    from ego_sim.perception.texture import resize_transform

    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    W = np.asarray(params["world_from_photo"])
    views = []
    width = int(cfg["appearance"].get("width", 384))
    if width < 64 or width > 2048:
        raise ValueError("Appearance width must be between 64 and 2048")

    def add(rgb, mask, K, C, episode, source, index, depth=None):
        if (
            rgb.ndim != 3
            or rgb.shape[-1] != 3
            or mask.shape != rgb.shape[:2]
            or not np.isfinite(rgb).all()
            or np.any((rgb < 0) | (rgb > 1))
            or not mask.any()
        ):
            raise ValueError("Finite RGB and nonempty static masks required")
        h, w = mask.shape
        size = (min(w, width), round(h * min(w, width) / w))
        A = resize_transform((w, h), size)
        pose = W @ C
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0
        ):
            raise ValueError("Appearance cameras must be rigid camera-to-world transforms")
        views.append(
            dict(
                rgb=cv2.resize(rgb.astype("float32"), size, interpolation=cv2.INTER_AREA),
                mask=cv2.resize(mask.astype("uint8"), size, interpolation=cv2.INTER_NEAREST).astype(bool),
                K=A @ K,
                pose=pose,
                episode=episode["id"],
                split=episode["split"],
                source=str(source),
                index=int(index),
            )
        )
        if depth is not None:
            views[-1]["depth"] = cv2.resize(depth.astype("float32"), size, interpolation=cv2.INTER_NEAREST)

    videos = {v["id"]: v for v in cfg["videos"]}
    paths = background_inputs(cfg)
    camera = read_npz(paths["camera.register"] / "camera.npz")
    rows = read_json(paths["views.prepare"] / "sampling.json")["rows"]
    masks = read_npz(paths["masks.segment"] / "exclusion_masks.npz")["fusion"]
    depth_rows = read_json(paths["depth.infer"] / "depth.json")["rows"] if "depth.infer" in paths else None
    world_scale = np.linalg.norm(W[:3, :3], axis=0)
    if depth_rows is not None and (not np.allclose(world_scale, world_scale[0]) or world_scale[0] <= 0):
        raise ValueError("Depth requires a uniform photo-to-world scale")
    for i, row in enumerate(rows):
        if not camera["accepted"][i]:
            continue
        path = paths["views.prepare"] / row["image"]
        rgb = np.asarray(Image.open(path).convert("RGB")) / 255.0
        if row["split"] != videos[row["episode"]]["split"] or camera["split"][i] != row["split"]:
            raise ValueError("Appearance view split differs from registered source")
        C = camera["camera_to_world"][i].copy()
        depth = None
        if depth_rows is not None:
            record = depth_rows[i]
            depth_path = paths["depth.infer"] / record["file"]
            if record["sample_index"] != i or sha256(depth_path) != record["sha256"]:
                raise ValueError("Depth evidence changed")
            d = read_npz(depth_path)
            if d["depth"].shape != rgb.shape[:2]:
                raise ValueError("Depth and RGB pixels differ")
            depth = np.where(d["valid"] & np.isfinite(d["depth"]) & (d["depth"] > 0), d["depth"], 0)
            depth = depth * camera["depth_scale"][i] * world_scale[0]
            C[:3, :3] /= world_scale[0]
        add(rgb, ~masks[i], camera["intrinsics"][i], C, videos[row["episode"]], path, i, depth)
    if sum(v["split"] == "fit" for v in views) < 2:
        raise ValueError("At least two fitting views required")
    return views


def surface_gaussians(mesh):
    """Initialize Gaussian primitives from a surface."""
    triangles = mesh["bg_xyz"][mesh["bg_tri"]]
    means = triangles.mean(1)
    delta = triangles - means[:, None]
    covariance = np.einsum("nki,nkj->nij", delta, delta) / 12
    values, axes = np.linalg.eigh(covariance)
    good = values[:, 1] > 1e-12
    values, axes, means = values[good], axes[good], means[good]
    axes[:, :, 0] *= np.where(np.linalg.det(axes) < 0, -1, 1)[:, None]
    values[:, 0] = values[:, 1] * 0.01
    scales = np.sqrt(np.maximum(values, 1e-12)) * 1.5
    uv = mesh["bg_uv"][mesh["bg_tri"]].mean(1)[good]
    texture = mesh["bg_rgb"]
    h, w = texture.shape[:2]
    pixels = np.rint(uv * np.array([w - 1, h - 1])).astype(int)
    pixels = np.clip(pixels, 0, [w - 1, h - 1])
    colors = texture[h - 1 - pixels[:, 1], pixels[:, 0]] / 255.0
    return dict(
        means=means,
        quats=Rotation.from_matrix(axes).as_quat(scalar_first=True),
        scales=scales,
        colors=colors,
        opacities=np.full(len(means), 0.8),
    )


def supported_gaussians(data, views, *, depth_consistency=False):
    """Select Gaussians supported by observations."""
    support = np.zeros(len(data["means"]), int)
    for v in views:
        if v["split"] != "fit":
            continue
        local = (data["means"] - v["pose"][:3, 3]) @ v["pose"][:3, :3]
        projected = local @ v["K"].T
        pixels = np.rint(projected[:, :2] / np.maximum(projected[:, 2:], 1e-8)).astype(int)
        h, w = v["mask"].shape
        valid = (
            (local[:, 2] > 1e-6) & (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
        )
        ids = np.flatnonzero(valid)
        x, y = pixels[ids].T
        visible = v["mask"][y, x].copy()
        if depth_consistency:
            depth = v["depth"][y, x]
            visible &= (depth > 0) & (np.abs(local[ids, 2] - depth) <= 0.05 * depth)
        support[ids] += visible
    selected = support >= 2
    if not selected.any():
        raise ValueError("No surface anchors have two unmasked fitting views")
    return {k: v[selected] for k, v in data.items()}


def depth_gaussians(views):
    """Construct Gaussian seeds from depth observations."""
    batches = []
    for v in views:
        if v["split"] != "fit":
            continue
        y, x = np.mgrid[0 : v["depth"].shape[0] : 4, 0 : v["depth"].shape[1] : 4]
        good = v["mask"][y, x] & (v["depth"][y, x] > 0)
        x, y = x[good], y[good]
        z = v["depth"][y, x]
        local = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(v["K"]).T * z[:, None]
        radius = z * 4 / np.sqrt(v["K"][0, 0] * v["K"][1, 1])
        batches.append(
            dict(
                means=local @ v["pose"][:3, :3].T + v["pose"][:3, 3],
                quats=np.tile(Rotation.from_matrix(v["pose"][:3, :3]).as_quat(scalar_first=True), (len(x), 1)),
                scales=radius[:, None] * np.array([0.75, 0.75, 0.075]),
                colors=v["rgb"][y, x],
                opacities=np.full(len(x), 0.5),
            )
        )
    if not batches:
        raise ValueError("No fitting depth views")
    data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    return supported_gaussians(data, views, depth_consistency=True)


def fit_reconstruction(initial, views, steps):
    """Optimize Gaussian geometry from input views."""
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy

    values = {k: torch.as_tensor(v, dtype=torch.float32, device="cuda") for k, v in initial.items()}
    extent = float(torch.linalg.vector_norm(values["means"].std(0)).clamp_min(0.01))
    values["scales"] = values["scales"].log()
    for k in ["colors", "opacities"]:
        values[k] = torch.logit(values[k].clamp(0.01, 0.99))
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in values.items()})
    rates = dict(means=0.00016 * extent, quats=0.001, scales=0.005, colors=0.03, opacities=0.03)
    optimizers = {k: torch.optim.Adam([v], lr=rates[k], eps=1e-15) for k, v in params.items()}
    strategy = DefaultStrategy(
        refine_start_iter=200, refine_stop_iter=int(steps * 0.8), reset_every=steps + 1, prune_scale3d=1.0, verbose=True
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=extent)
    training = [
        {
            k: torch.as_tensor(v[k], dtype=torch.bool if k == "mask" else torch.float32, device="cuda")
            for k in ["rgb", "mask", "K", "pose", "depth"]
        }
        for v in views
        if v["split"] == "fit"
    ]
    history = []
    for step in range(1, steps + 1):
        v = training[(step - 1) % len(training)]
        h, w = v["mask"].shape
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        rendered, alpha, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=params["scales"].exp(),
            opacities=params["opacities"].sigmoid(),
            colors=params["colors"].sigmoid(),
            viewmats=torch.linalg.inv(v["pose"])[None],
            Ks=v["K"][None],
            width=w,
            height=h,
            render_mode="RGB+ED",
            packed=False,
        )
        mask = v["mask"]
        depth_mask = mask & (v["depth"] > 0)
        rgb_loss = (rendered[0, ..., :3][mask] - v["rgb"][mask]).abs().mean()
        relative_depth = (rendered[0, ..., 3][depth_mask] - v["depth"][depth_mask]) / v["depth"][depth_mask]
        depth_loss = torch.nn.functional.smooth_l1_loss(relative_depth, torch.zeros_like(relative_depth), beta=0.05)
        loss = rgb_loss + 0.1 * depth_loss + 0.05 * (1 - alpha[0, ..., 0][mask]).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Gaussian reconstruction objective")
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
        strategy.grow_grad2d = 2e-4 if len(params["means"]) < 100000 else float("inf")
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if not len(params["means"]):
            raise ValueError("Reconstruction pruned all Gaussians")
        if step % 100 == 0 or step == steps:
            row = dict(
                iteration=step,
                loss=float(loss.detach()),
                rgb_loss=float(rgb_loss.detach()),
                depth_loss=float(depth_loss.detach()),
                gaussian_count=len(params["means"]),
            )
            history.append(row)
            print(row, flush=True)
    result = {k: v.detach().cpu().numpy() for k, v in params.items()}
    result["scales"] = np.exp(result["scales"])
    for k in ["colors", "opacities"]:
        result[k] = params[k].sigmoid().detach().cpu().numpy()
    return result, history


def fit(request, output):
    """Fit the requested appearance representation."""
    import gsplat
    import torch
    from gsplat import rasterization

    cfg = read_json(request)
    s = cfg["appearance"]
    reconstruction = reconstructs(s)
    views = observations(cfg)
    steps = int(s.get("iterations", 1000))
    if not 1 <= steps <= 100000:
        raise ValueError("Positive finite appearance iteration budget required")
    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian fitting requires CUDA")
    torch.manual_seed(int(s.get("seed", 0)))
    torch.set_num_threads(int(cfg.get("threads", 4)))
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    assets = []
    for row in params["episodes"]:
        folder = base / row["id"] / "mjlab"
        model = read_json(folder / "scene.json")
        assets.append((folder / model["background_asset_npz"]).resolve())
    if len({sha256(p) for p in assets}) != 1:
        raise ValueError("Appearance fitting requires one shared observed background")
    initial = (
        depth_gaussians(views) if reconstruction else supported_gaussians(surface_gaussians(read_npz(assets[0])), views)
    )
    if reconstruction and len(initial["means"]) > 100000:
        indices = np.linspace(0, len(initial["means"]) - 1, 100000, dtype=int)
        initial = {k: v[indices] for k, v in initial.items()}
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "initial.npz", **initial)
    if reconstruction:
        values, history = fit_reconstruction(initial, views, steps)
    else:
        tensors = {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in initial.items()}
        colors = torch.nn.Parameter(torch.logit(tensors["colors"].clamp(0.01, 0.99)))
        opacity = torch.nn.Parameter(torch.logit(tensors["opacities"]))
        scale = torch.nn.Parameter(torch.zeros_like(tensors["scales"]))
        optimizer = torch.optim.Adam([dict(params=[colors, opacity], lr=0.03), dict(params=[scale], lr=0.005)])
        selected = [v for v in views if v["split"] == "fit"]
        training = []
        for v in selected:
            training.append(
                {
                    k: torch.tensor(v[k], dtype=torch.bool if k == "mask" else torch.float32, device="cuda")
                    for k in ["rgb", "mask", "K", "pose"]
                }
            )
        history = []
        for step in range(steps):
            v = training[step % len(training)]
            h, w = v["mask"].shape
            optimizer.zero_grad(set_to_none=True)
            rgb, alpha, _ = rasterization(
                means=tensors["means"],
                quats=tensors["quats"],
                scales=tensors["scales"] * torch.exp(scale.clamp(-1, 1)),
                opacities=opacity.sigmoid(),
                colors=colors.sigmoid(),
                viewmats=torch.linalg.inv(v["pose"])[None],
                Ks=v["K"][None],
                width=w,
                height=h,
            )
            loss = (
                (rgb[0][v["mask"]] - v["rgb"][v["mask"]]).abs().mean()
                + 0.05 * (1 - alpha[0, ..., 0][v["mask"]]).mean()
                + 0.001 * scale.square().mean()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Gaussian appearance objective")
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step == steps - 1:
                row = dict(iteration=step + 1, loss=float(loss.detach()))
                history.append(row)
                print(row, flush=True)
        values = dict(
            initial,
            colors=colors.sigmoid().detach().cpu().numpy(),
            opacities=opacity.sigmoid().detach().cpu().numpy(),
            scales=(tensors["scales"] * torch.exp(scale.clamp(-1, 1))).detach().cpu().numpy(),
        )
    target = output / "gaussians.npz"
    np.savez_compressed(target, **values)
    scene = output / "scene"
    scene.mkdir()
    episodes = []
    for row in params["episodes"]:
        identity = row["id"]
        src = base / identity / "mjlab"
        dest = scene / identity / "mjlab"
        model = clone_episode(src, dest)
        model["gaussian_asset_npz"] = str(target.resolve())
        model.setdefault("provenance", {})["gaussian_appearance"] = dict(
            method="depth-constrained adaptive 3DGS" if reconstruction else "surface-anchored 3DGS",
            geometry_optimized=reconstruction,
            visibility="native observed-mesh proxy",
            collision_geometry_changed=False,
            reference_trajectories_changed=False,
            independent_validation=validate_video_splits(cfg["videos"])["independent_validation"],
        )
        write_json(dest / "scene.json", model)
        episodes.append(dict(row, scene=str((dest / "scene.json").resolve())))
    write_json(scene / "parameters.json", dict(params, episodes=episodes))
    write_json(
        output / "fit.json",
        dict(
            scene=str(scene.resolve()),
            gsplat_version=gsplat.__version__,
            torch_version=torch.__version__,
            gaussian_count=len(values["means"]),
            iterations=steps,
            history=history,
            asset_sha256=sha256(target),
            initialized_from_sha256=sha256(assets[0]),
            views=[{k: v[k] for k in ["episode", "split", "source", "index"]} for v in views],
            fitting_views=sum(v["split"] == "fit" for v in views),
            validation_views_used_for_fitting=0,
            geometry_optimized=reconstruction,
            depth_source="registered monocular predictions, not measured geometry" if reconstruction else None,
            initial_gaussian_count=len(initial["means"]),
        ),
    )


def native_background(cfg, views):
    """Load the native scene background."""
    from dataclasses import replace

    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.viewer.rendering import update_camera
    from ego_sim.viewer.simulation import RigidEpisode

    base = Path(cfg["baseline_scene"])
    episode = read_json(base / "parameters.json")["episodes"][0]["id"]
    demo = RigidEpisode(base / episode / "mjlab")
    renderer = None
    size = None
    frames = []
    try:
        for v in views:
            h, w = v["mask"].shape
            if size != (w, h):
                if renderer is not None:
                    renderer.close()
                settings = replace(
                    demo.env.cfg.viewer, width=w, height=h, geom_group=(0, 0, 1, 0, 0, 0), site_group=(0,) * 6
                )
                renderer = OffscreenRenderer(demo.sim.mj_model, settings, demo.scene)
                renderer.initialize()
                size = (w, h)
            demo.set_camera(v["pose"])
            demo.sim.forward()
            update_camera(renderer, dict(intrinsics_per_frame=[v["K"]], image_size=[w, h]), 0)
            renderer.update(demo.sim.data, camera="head/ego")
            frames.append(renderer.render().copy() / 255.0)
    finally:
        if renderer is not None:
            renderer.close()
        demo.env.close()
    return frames


def review(request, fitted, output):
    """Compare native and fitted appearance against the target views."""
    from ego_sim.viewer.splats import GaussianAppearance

    cfg = read_json(request)
    views = observations(cfg)
    output.mkdir(parents=True, exist_ok=False)
    initial = GaussianAppearance(read_npz(fitted / "initial.npz"))
    result = GaussianAppearance(read_npz(fitted / "gaussians.npz"))
    native = native_background(cfg, views)
    rows = []
    sheets = []
    for i, v in enumerate(views):
        h, w = v["mask"].shape
        a, aa = initial.render(v["pose"], v["K"], w, h)
        b, ba = result.render(v["pose"], v["K"], w, h)
        hybrid = np.clip(b + (1 - ba) * native[i], 0, 1)
        metric = dict(
            native_mae=float(np.abs(native[i][v["mask"]] - v["rgb"][v["mask"]]).mean()),
            hybrid_mae=float(np.abs(hybrid[v["mask"]] - v["rgb"][v["mask"]]).mean()),
            initial_mae=float(np.abs(a[v["mask"]] - v["rgb"][v["mask"]]).mean()),
            mae=float(np.abs(b[v["mask"]] - v["rgb"][v["mask"]]).mean()),
            psnr=float(-10 * np.log10(max(np.square(b[v["mask"]] - v["rgb"][v["mask"]]).mean(), 1e-12))),
            alpha_coverage=float((ba[..., 0][v["mask"]] >= 0.95).mean()),
        )
        metric["hybrid_mae_change"] = metric["hybrid_mae"] - metric["native_mae"]
        sheet = Image.new("RGB", (w * 5, h + 24), "#17212c")
        for j, pixels in enumerate([v["rgb"], native[i], a, b, hybrid]):
            rgb = np.clip(pixels * 255, 0, 255).astype("uint8")
            rgb[~v["mask"]] //= 4
            sheet.paste(Image.fromarray(rgb), (j * w, 0))
        ImageDraw.Draw(sheet).text(
            (5, h + 4),
            (
                f"{v['episode']} / {v['split']} / MAE {metric['native_mae']:.3f} "
                f"-> {metric['hybrid_mae']:.3f} / source - "
                "native mesh - initial GS - fitted GS - hybrid"
            ),
            fill="white",
        )
        path = output / f"view-{i:03d}.jpg"
        sheet.save(path, quality=94)
        sheets.append(sheet)
        rows.append(
            dict(
                episode=v["episode"],
                split=v["split"],
                source=v["source"],
                index=v["index"],
                **metric,
                comparison=path.name,
                comparison_sha256=sha256(path),
                passed=metric["mae"] <= 0.10 and metric["alpha_coverage"] >= 0.95 and metric["hybrid_mae_change"] <= 0,
            )
        )
    canvas = Image.new("RGB", (max(x.width for x in sheets), sum(x.height for x in sheets)))
    y = 0
    for sheet in sheets:
        canvas.paste(sheet, (0, y))
        y += sheet.height
    canvas.save(output / "comparison.jpg", quality=94)
    validation = validate_video_splits(cfg["videos"])
    held = [r for r in rows if r["split"] == "validation"]
    independent = validation["independent_validation"] and bool(held)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.appearance_review.v1",
            scene=str((fitted / "scene").resolve()),
            rows=rows,
            validation=validation,
            automatic_gates_passed=independent and all(r["passed"] for r in held),
            episodes=[
                dict(
                    id=v["id"],
                    automatic_checks_passed=independent
                    and any(r["episode"] == v["id"] for r in rows)
                    and all(r["passed"] for r in rows if r["episode"] == v["id"]),
                )
                for v in cfg["videos"]
            ],
            scope="Masked image appearance only; no metric scale, complete geometry, contact or dynamics acceptance.",
            geometry_optimized=read_json(fitted / "fit.json")["geometry_optimized"],
            validation_views_used_for_fitting=False,
            gaussian_asset_sha256=sha256(fitted / "gaussians.npz"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in [("fit", ["request", "output"]), ("review", ["request", "fitted", "output"])]:
        q = sub.add_parser(action)
        for field in fields:
            q.add_argument(field, type=Path)
    args = vars(p.parse_args())
    globals()[args.pop("action")](**args)
