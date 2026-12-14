"""Native mjlab before/after review of a background candidate on held-out videos."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import (
    clone_episode,
    read_json,
    read_npz,
    scene_assets,
    sha256,
    validate_video_splits,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.perception.texture import resize_transform


def export_candidate(request, candidate, output):
    """Export a candidate scene for native rendering."""
    cfg = read_json(request)
    baseline = Path(cfg["baseline_scene"])
    params = read_json(baseline / "parameters.json")
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    for ep in params["episodes"]:
        src = baseline / ep["id"] / "mjlab"
        dst = output / ep["id"] / "mjlab"
        scene = clone_episode(src, dst)
        scene["background_asset_npz"] = str((candidate / "background.npz").resolve())
        scene.setdefault("provenance", {})["background"] = (
            "photo baseline plus validated-camera video surface candidate; native acceptance pending"
        )
        write_json(dst / "scene.json", scene)
        episodes.append(
            dict(id=ep["id"], scene=str((dst / "scene.json").resolve()), episode_sha256=sha256(dst / "episode.npz"))
        )
    write_json(
        output / "scene-manifest.json",
        dict(
            schema="ego_sim.composed_scene.v1",
            baseline=str(baseline),
            candidate=str(candidate.resolve()),
            candidate_sha256=sha256(candidate / "candidate.json"),
            episodes=episodes,
            native_acceptance=False,
            interactive_grasp_validated=False,
        ),
    )
    write_json(output / "parameters.json", dict(params, episodes=episodes))
    return episodes


def make_evaluation(request, views, masks, registration, candidate, output, variant):
    """Build the validation observations for a fused scene."""
    cfg = read_json(request)
    baseline = Path(cfg["baseline_scene"])
    params = read_json(baseline / "parameters.json")
    ep = baseline / params["episodes"][0]["id"] / "mjlab"
    scene = read_json(ep / "scene.json")
    for obj in scene_assets(scene):
        if obj.get("asset_npz"):
            obj["asset_npz"] = str((ep / obj["asset_npz"]).resolve())
    scene["background_asset_npz"] = (
        str((candidate / "background.npz").resolve())
        if variant == "candidate"
        else str((ep / scene["background_asset_npz"]).resolve())
    )
    scene["hand_tracking"] = False
    scene.get("physical_scene", {}).pop("moving_objects", None)
    samples = read_json(views / "sampling.json")["rows"]
    camera = read_npz(registration / "camera.npz")
    selected = np.flatnonzero(camera["accepted"])
    W = np.asarray(params["world_from_photo"])
    n = len(selected)
    base = read_npz(ep / "episode.npz")
    objects = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    objects[:, :3, 3] = [0, 0, 10]
    K = np.array([resize_transform(samples[i]["size"], [384, 216]) @ camera["intrinsics"][i] for i in selected])
    poses = W @ camera["camera_to_world"][selected]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "scene.json", scene)
    np.savez_compressed(
        output / "episode.npz",
        t=np.arange(n, dtype=float),
        camera=poses,
        head=poses,
        object=objects,
        hands=np.full((n, 2, 21, 3), np.nan),
        intrinsics=K[0],
        intrinsics_per_frame=K,
        image_size=[384, 216],
        top_rgb=base["top_rgb"],
        static_box_textures=base["static_box_textures"],
    )
    return selected


def render(folder):
    """Render the validation views."""
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.viewer.rendering import update_camera
    from ego_sim.viewer.simulation import RigidEpisode

    demo = RigidEpisode(folder)
    renderer = None
    rgb, missing = [], []
    try:
        config = replace(demo.env.cfg.viewer, width=384, height=216, geom_group=(1, 0, 1, 0, 0, 1), site_group=(0,) * 6)
        renderer = OffscreenRenderer(demo.sim.mj_model, config, demo.scene)
        renderer._model.vis.quality.offsamples = 0
        renderer.initialize()
        for i in range(len(demo.episode["t"])):
            demo.set_tracking(i, reference=True)
            demo.set_camera(demo.episode["camera"][i])
            demo.sim.forward()
            update_camera(renderer, demo.episode, i)
            renderer.update(demo.sim.data, camera="head/ego")
            pixels = renderer.render().copy()
            renderer._renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
            renderer._renderer.disable_segmentation_rendering()
            rgb.append(pixels)
            missing.append(labels[..., 0] < 0)
            Image.fromarray(pixels).save(folder / f"{i:04d}.jpg", quality=94)
    finally:
        if renderer is not None:
            renderer.close()
        demo.env.close()
    return np.array(rgb), np.array(missing)


def validation_checks(records, samples, gates):
    """Evaluate the declared fusion gates."""
    held = [r for r in records if r["split"] == "validation"]
    expected = {i for i, r in enumerate(samples) if r["split"] == "validation"}
    missing = sorted(expected - {r["sample"] for r in held})
    threshold = gates.get("max_existing_mae_increase", 1.0)
    minimum = gates.get("min_gained_pixels_per_validation_view", 100)
    passed = bool(
        held
        and not missing
        and all(
            r["gained_pixels"] >= minimum
            and r["lost_pixels"] == 0
            and r["existing_surface_mae_change"] <= threshold
            and r["full_roi_mae_after"] < r["full_roi_mae_before"]
            for r in held
        )
    )
    return dict(
        automatic_gates_passed=passed,
        validation_views=len(held),
        missing_validation_samples=missing,
        thresholds=dict(max_existing_mae_increase=threshold, min_gained_pixels_per_validation_view=minimum),
    )


def review(request, views, masks, registration, candidate, output):
    """Collect numerical and native visual evidence for the fusion candidate."""
    cfg = read_json(request)
    episodes = export_candidate(request, candidate, output / "scene")
    ids = make_evaluation(request, views, masks, registration, candidate, output / "baseline", "baseline")
    make_evaluation(request, views, masks, registration, candidate, output / "candidate", "candidate")
    before, miss_before = render(output / "baseline")
    after, miss_after = render(output / "candidate")
    samples = read_json(views / "sampling.json")["rows"]
    exclusions = read_npz(masks / "exclusion_masks.npz")["fusion"]
    records = []
    picks = np.unique(
        np.r_[
            np.flatnonzero([samples[i]["split"] == "validation" for i in ids]),
            np.linspace(0, len(ids) - 1, 4).round().astype(int),
        ]
    )
    sheet = Image.new("RGB", (384 * 4, 244 * len(picks)), "#18222b")
    sheet_row = 0
    for j, i in enumerate(ids):
        source = np.array(Image.open(views / samples[i]["image"]).convert("RGB").resize((384, 216)))
        allowed = ~cv2.resize(exclusions[i].astype("uint8"), (384, 216), interpolation=cv2.INTER_NEAREST).astype(bool)
        covered = allowed & ~miss_before[j]
        old_error = np.abs(source.astype(float) - before[j]).mean(2)
        new_error = np.abs(source.astype(float) - after[j]).mean(2)
        gained = allowed & miss_before[j] & ~miss_after[j]
        lost = allowed & ~miss_before[j] & miss_after[j]
        row = dict(
            sample=int(i),
            episode=samples[i]["episode"],
            split=samples[i]["split"],
            baseline_missing_in_roi=int((allowed & miss_before[j]).sum()),
            candidate_missing_in_roi=int((allowed & miss_after[j]).sum()),
            gained_pixels=int(gained.sum()),
            lost_pixels=int(lost.sum()),
            existing_surface_mae_before=float(old_error[covered].mean()),
            existing_surface_mae_after=float(new_error[covered].mean()),
            existing_surface_mae_change=float(new_error[covered].mean() - old_error[covered].mean()),
            full_roi_mae_before=float(old_error[allowed].mean()),
            full_roi_mae_after=float(new_error[allowed].mean()),
        )
        records.append(row)
        if j in picks:
            marked = after[j].copy()
            marked[gained] = [255, 40, 150]
            for k, (pixels, name) in enumerate(
                zip(
                    [source, before[j], after[j], marked],
                    ["Source", "Baseline", "Fusion candidate", "Pink: gained ROI coverage"],
                    strict=False,
                )
            ):
                sheet.paste(Image.fromarray(pixels), (k * 384, sheet_row * 244))
                ImageDraw.Draw(sheet).text(
                    (k * 384 + 4, sheet_row * 244 + 220),
                    f"{samples[i]['episode']} {samples[i]['split']}: {name}",
                    fill="white",
                )
            sheet_row += 1
    sheet.save(output / "comparison.jpg", quality=94)
    checks = validation_checks(records, samples, cfg.get("acceptance", {}))
    validation = validate_video_splits(cfg["videos"])
    checks["automatic_gates_passed"] &= validation["independent_validation"] and validation["fit_sequences"] >= 2
    report = dict(
        schema="ego_sim.native_fusion_review.v1",
        rows=records,
        **checks,
        validation=validation,
        visual_review_required=True,
        promoted=False,
        scope="background coverage and RGB consistency in semantic ROI; not true depth or dynamic grasp accuracy",
        source=str(candidate.resolve()),
        scene=str((output / "scene").resolve()),
        background_sha256=sha256(candidate / "background.npz"),
        episodes=episodes,
        geometry_source="video fitting split only",
        limitations=[
            "Validation cameras use photo localization and predicted intrinsics.",
            "No single RGB metric establishes correct hidden geometry.",
            "Hands and can hidden in both diagnostic renders.",
        ],
    )
    write_json(output / "review.json", report)
    print(json.dumps(checks), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["request", "views", "masks", "registration", "candidate", "output"]:
        p.add_argument(key, type=Path)
    review(**vars(p.parse_args()))
