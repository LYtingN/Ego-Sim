"""Source-camera instance comparisons for editable scene revisions."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, sha256


def mask_paths(value):
    """Normalize one or more mask paths."""
    return [Path(p) for p in (value if isinstance(value, list) else [value] if value else [])]


def ignore_masks(paths, shape):
    """Combine exclusion masks at the observed resolution."""
    result = np.zeros(shape, bool)
    for path in paths:
        mask = np.asarray(Image.open(path).convert("L")) > 0
        if mask.shape != shape:
            raise ValueError("Masks must match source-image dimensions")
        result |= mask
    return result


def mask_metrics(predicted, observed, ignore=None):
    """Measure silhouette IoU on visible pixels."""
    predicted, observed = np.asarray(predicted, bool), np.asarray(observed, bool)
    valid = np.ones(observed.shape, bool) if ignore is None else ~np.asarray(ignore, bool)
    if predicted.shape != observed.shape or valid.shape != observed.shape:
        raise ValueError("Masks must share source-image dimensions")
    if not (observed & valid).any():
        raise ValueError("No visible observed instance pixels to evaluate")
    intersection = int((predicted & observed & valid).sum())
    union = int(((predicted | observed) & valid).sum())
    return dict(
        iou=intersection / union,
        observed_pixels=int((observed & valid).sum()),
        predicted_pixels=int((predicted & valid).sum()),
    )


def source_image(folder, frame):
    """Resolve a captured frame without nearest-time substitution."""
    from ego_sim.io import read_npz

    data = read_npz(folder / "episode.npz")
    if not isinstance(frame, int) or isinstance(frame, bool) or not 0 <= frame < len(data["t"]):
        raise ValueError("Invalid observation frame")
    if abs(data.get("source_capture_t", data["t"])[frame] - data["t"][frame]) > 1e-6:
        raise ValueError("Instance checks require a captured frame, not a neighboring RGB sample")
    index = int(data.get("source_capture_index", np.arange(len(data["t"])))[frame])
    return folder.parent / "capture/images" / f"{index:06d}.jpg"


def observation_coverage(cfg, comparisons):
    """Check that every declared scene instance has an observation."""
    expected = set()
    for video in cfg["videos"]:
        identity = video["id"]
        layout = cfg["assembly"]["episodes"][identity]
        expected.update((identity, item["name"]) for item in [*layout.get("static", []), *layout.get("moving", [])])
        if layout.get("object"):
            expected.add((identity, "object"))
    checked = {(row["episode"], row["instance"]) for row in comparisons}
    missing = [dict(episode=episode, instance=instance) for episode, instance in sorted(expected - checked)]
    return dict(
        complete=bool(expected) and not missing,
        expected_instances=len(expected),
        missing=missing,
        scope="Declared assembly participants only; source-scene inventory still requires visual review",
    )


def compare_instances(cfg, preview, output):
    """Compare native instance segmentation with source masks."""
    observations = cfg["assembly"].get("observations", [])
    if not observations:
        return []
    import cv2
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.perception.texture import source_camera_transform
    from ego_sim.viewer.gallery import ReferenceState
    from ego_sim.viewer.rendering import update_camera, update_hand_meshes
    from ego_sim.viewer.scene import PARK, pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    splits = {v["id"]: v["split"] for v in cfg["videos"]}
    rows = []
    known = {(o["episode"], o["instance"], o["frame"]) for o in observations}
    if len(known) != len(observations):
        raise ValueError("Duplicate instance observations")
    if not {o["episode"] for o in observations} <= set(splits):
        raise ValueError("Observation episode is absent from the request")
    for episode in splits:
        selected = [(i, o) for i, o in enumerate(observations) if o["episode"] == episode]
        if not selected:
            continue
        folder = preview / "episodes" / episode / "mjlab"
        model_cfg = read_json(folder / "scene.json")
        from ego_sim.io import scene_assets

        names = {"object", *[a["name"] for a in scene_assets(model_cfg)[1:]]}
        if not {o["instance"] for _, o in selected} <= names:
            raise ValueError("Observation names an unknown scene instance")
        demo = RigidEpisode(folder)
        renderer = None
        try:
            data = demo.episode
            model = demo.sim.mj_model
            sampler = ReferenceState(folder, data)
            width, height = map(int, data["image_size"])
            if "hand_vertices" in data:
                for g in range(model.ngeom):
                    if (model.body(int(model.geom_bodyid[g])).name or "").startswith(("left_", "right_")):
                        model.geom_group[g] = 4
            settings = replace(
                demo.env.cfg.viewer,
                width=width,
                height=height,
                geom_group=(1, 1, int(model_cfg.get("render_background_mesh", True)), 1, 0, 1),
                site_group=(0,) * 6,
                enable_shadows=False,
            )
            renderer = OffscreenRenderer(model, settings, demo.scene)
            renderer._model.vis.quality.offsamples = 0
            renderer.initialize()
            for number, observation in selected:
                frame = observation["frame"]
                rgb_path = source_image(folder, frame)
                source = np.asarray(Image.open(rgb_path).convert("RGB"))
                target = np.asarray(Image.open(observation["mask"]).convert("L")) > 0
                ignored = mask_paths(observation.get("ignore_mask"))
                ignore = ignore_masks(ignored, target.shape)
                if target.shape != source.shape[:2] or (ignore is not None and ignore.shape != target.shape):
                    raise ValueError("Masks must match source-image dimensions")
                transform = source_camera_transform(
                    source.shape[1::-1], (width, height), model_cfg.get("replay", {}).get("source_preprocessing")
                )
                valid = (
                    cv2.warpPerspective(
                        np.ones(target.shape, np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST
                    )
                    > 0
                )
                ignore = (
                    cv2.warpPerspective(ignore.astype("uint8"), transform, (width, height), flags=cv2.INTER_NEAREST) > 0
                    if ignore is not None
                    else np.zeros((height, width), bool)
                ) | ~valid
                source = cv2.warpPerspective(source, transform, (width, height))
                target = (
                    cv2.warpPerspective(target.astype("uint8"), transform, (width, height), flags=cv2.INTER_NEAREST) > 0
                )
                minimum = observation["min_iou"]
                if not 0 < minimum <= 1:
                    raise ValueError("Declare min_iou in (0, 1]")
                i, pose, visual = sampler.sample(data["t"][frame])
                demo.set_tracking(i, reference=True)
                demo.set_camera(data["camera"][i])
                demo.set_object(pose_vector(pose) if np.isfinite(pose).all() else [*PARK, 1, 0, 0, 0])
                demo.sim.forward()
                update_hand_meshes(renderer, visual, 0)
                update_camera(renderer, data, i)
                renderer.update(demo.sim.data, camera="head/ego")
                pixels = renderer.render().copy()
                renderer._renderer.enable_segmentation_rendering()
                labels = renderer.render().copy()
                renderer._renderer.disable_segmentation_rendering()
                instance = observation["instance"]
                ids = [
                    g
                    for g in range(model.ngeom)
                    if (model.body(int(model.geom_bodyid[g])).name or "").startswith(instance + "/")
                ]
                if not ids:
                    raise ValueError("Instance has no native geometry: " + instance)
                predicted = np.isin(labels[..., 0], ids) & (labels[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                metrics = mask_metrics(predicted, target, ignore)
                overlay = source.copy()
                overlay[target] = (0.45 * overlay[target] + 0.55 * np.array([0, 220, 100])).astype("uint8")
                overlay[predicted] = (0.45 * overlay[predicted] + 0.55 * np.array([240, 90, 40])).astype("uint8")
                sheet = Image.new("RGB", (width * 3, height + 28), "#17212c")
                for j, rgb in enumerate([source, pixels, overlay]):
                    sheet.paste(Image.fromarray(rgb), (width * j, 0))
                ImageDraw.Draw(sheet).text(
                    (6, height + 5),
                    (
                        f"{episode} / {instance} / frame {frame} / "
                        f"{splits[episode]} / IoU {metrics['iou']:.3f} "
                        "| source / native / mask overlay"
                    ),
                    fill="white",
                )
                path = output / f"instance-{number:03d}.jpg"
                sheet.save(path, quality=94)
                paths = [rgb_path, Path(observation["mask"]), *ignored]
                rows.append(
                    dict(
                        episode=episode,
                        instance=instance,
                        frame=frame,
                        split=splits[episode],
                        **metrics,
                        min_iou=minimum,
                        passed=metrics["iou"] >= minimum,
                        comparison=path.name,
                        comparison_sha256=sha256(path),
                        sources_sha256={str(p.resolve()): sha256(p) for p in paths},
                    )
                )
        finally:
            if renderer is not None:
                renderer.close()
            demo.env.close()
    return rows


def validate_observations(obs):
    """Check calibrated mask observations for shape and rigid transforms."""
    masks, valid = obs["masks"], obs["valid"]
    if masks.ndim != 3 or masks.shape != valid.shape or len(masks) < 1:
        raise ValueError("Expected observed masks and visibility of shape [N,H,W]")
    for key in ("camera_to_world", "object_to_world"):
        matrices = obs[key]
        if matrices.shape != (len(masks), 4, 4) or not np.isfinite(matrices).all():
            raise ValueError("Invalid observation poses")
        R = matrices[:, :3, :3]
        if (
            not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(R), 1, atol=1e-4)
            or not np.allclose(matrices[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError("Observation poses must be rigid")
    from ego_sim.geometry.registration import camera_matrix

    if obs["intrinsics"].shape != (len(masks), 3, 3):
        raise ValueError("Invalid observation intrinsics")
    for K in obs["intrinsics"]:
        camera_matrix(K)
    if np.any((masks.astype(bool) & valid.astype(bool)).sum((1, 2)) < 4):
        raise ValueError("Every observation needs visible target pixels")


def render_silhouette(vertices, faces, K, camera_to_world, object_to_world, size):
    """Rasterize a mesh at a supplied camera and object pose."""
    import cv2

    transform = np.linalg.inv(camera_to_world) @ object_to_world
    local = vertices @ transform[:3, :3].T + transform[:3, 3]
    mask = np.zeros(size[::-1], np.uint8)
    if not np.isfinite(local).all() or np.any(local[:, 2] <= 1e-5):
        return mask.astype(bool)
    uv = local @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    if np.max(np.abs(uv)) > 1e7:
        return mask.astype(bool)
    polygons = np.rint(uv[faces]).astype(np.int32)
    for tri in polygons:
        cv2.fillConvexPoly(mask, tri, 1)
    return mask.astype(bool)
