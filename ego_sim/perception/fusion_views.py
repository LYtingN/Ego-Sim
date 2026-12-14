"""Prepare and segment scene-fusion views from declared videos, splits and exclusions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ego_sim.io import read_json, sha256
from ego_sim.io import write_json_atomic as write_json


def select_rows(rows, intervals, maximum):
    """Select fitting and validation views from the inventory."""
    if maximum < 1:
        raise ValueError("max_views_per_video must be positive")
    if any(len(x) != 2 or not np.isfinite(x).all() or x[0] < 0 or x[1] <= x[0] for x in intervals):
        raise ValueError("Invalid background observation interval")
    eligible = [r for r in rows if not intervals or any(lo <= r["time_s"] <= hi for lo, hi in intervals)]
    if not eligible:
        return []
    ids = np.unique(np.linspace(0, len(eligible) - 1, min(maximum, len(eligible))).round().astype(int))
    return [eligible[i] for i in ids]


def prepare(request, output):
    """Materialize the selected RGB observations."""
    cfg = read_json(request)
    inventory = Path(cfg["inventory"])
    listing = read_json(inventory / "inventory.json")
    if listing["status"] != "complete":
        raise ValueError("Require complete video inventory")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rows, sources, skipped = [], {}, []
    for video in cfg["videos"]:
        path = Path(video["path"]).resolve()
        matches = [v for v in listing["videos"] if Path(v["source"]).resolve() == path]
        if len(matches) != 1:
            raise ValueError(f"Video missing or ambiguous in inventory: {path}")
        match = matches[0]
        if sha256(path) != match["sha256"]:
            raise ValueError(f"Source video changed: {path}")
        sources[str(path)] = match["sha256"]
        sample = read_json(inventory / match["sampling"])
        selected = select_rows(
            sample["rows"], video.get("background_intervals_s", []), cfg.get("max_views_per_video", 3)
        )
        if not selected:
            skipped.append(video["id"])
        for row in selected:
            original = inventory / Path(match["sampling"]).parent / row["image"]
            if sha256(original) != row["sha256"]:
                raise ValueError(f"Sampled RGB changed: {original}")
            index = len(rows)
            target = output / "images" / f"{index:06d}.png"
            Image.open(original).convert("RGB").save(target)
            rows.append(
                dict(
                    row,
                    sample_index=index,
                    image=f"images/{target.name}",
                    sha256=sha256(target),
                    source_image=str(original),
                    source_image_sha256=row["sha256"],
                    source_video=str(path),
                    episode=video["id"],
                    split=video["split"],
                )
            )
    if skipped:
        raise ValueError(
            f"No samples in configured intervals for {skipped};"
            " increase inventory sampling density or "
            "correct the intervals"
        )
    if len(rows) < 2 or not any(r["split"] == "fit" for r in rows):
        raise ValueError("Need at least two views including a fitting view")
    if len({tuple(r["size"]) for r in rows}) != 1:
        raise ValueError("Fusion view batch requires a common pixel grid; normalize sizes in inventory")
    report = dict(
        schema="ego_sim.fusion_views.v1",
        rows=rows,
        source_sha256=sources,
        request_sha256=sha256(request),
        inventory_sha256=sha256(inventory / "inventory.json"),
        skipped_videos=skipped,
        time_source="original decoded PTS per independent episode",
        source_size=rows[0]["size"],
        selected_for_fusion=False,
        status="prepared_for_masking_depth_and_registration",
    )
    write_json(output / "sampling.json", report)
    print(json.dumps({"prepared_views": len(rows), "skipped_videos": skipped}), flush=True)
    return report


def exclusions(masks, ids, prompts, labels, dilation):
    """Determine which masks exclude pixels from fusion."""
    identity_labels = {o["id"]: o["label"] for view in prompts["views"] for o in view["instances"]}
    indices = [i for i, identity in enumerate(ids) if identity_labels[str(identity)] in labels]
    selected = masks[:, indices].any(1) if indices else np.zeros((len(masks), *masks.shape[-2:]), bool)
    if dilation:
        selected = np.array(
            [
                cv2.dilate(m.astype("uint8"), np.ones((2 * dilation + 1, 2 * dilation + 1), np.uint8)).astype(bool)
                for m in selected
            ]
        )
    return selected


def segment_views(request, folder):
    """Segment the prepared views."""
    from ego_sim.perception.segmentation import detect, segment, settings_for

    cfg = read_json(request)
    settings = settings_for(cfg)
    labels = cfg["segmentation"]["labels"]
    selected = cfg["segmentation"].get("prompts")
    if selected:
        prompts = read_json(selected)
        images = sorted((folder / "images").glob("*.png"))
        if prompts.get("image_sha256") != [sha256(p) for p in images]:
            raise ValueError("Reviewed prompts must bind the exact source images and order")
        if any(item["label"] not in labels for view in prompts["views"] for item in view["instances"]):
            raise ValueError("Reviewed prompt labels differ from the segmentation request")
        write_json(folder / "detections.json", prompts)
    else:
        prompts = detect(
            folder,
            folder / "detections.json",
            labels=tuple(labels),
            threshold=settings.get("threshold", 0.25),
            backend=settings["backend"],
            checkpoint=settings["checkpoint"],
            device=settings.get("device"),
        )
    segment(
        folder,
        prompts,
        Path(settings["checkpoint"]),
        threads=cfg.get("threads", 4),
        backend=settings["backend"],
        device=settings.get("device"),
    )
    return compose_masks(request, folder, folder)


def compose_masks(request, folder, output):
    """Retained static instances override replacements, but human/moving masks take priority."""
    cfg = read_json(request)
    prompts = read_json(folder / "detections.json")
    with np.load(folder / "instance_masks.npz") as data:
        masks, ids = data["masks"], data["ids"]
    radius = cfg["segmentation"].get("dilation_px", 4)
    values = {
        name: exclusions(masks, ids, prompts, cfg["segmentation"][f"{name}_exclude"], radius)
        for name in ["registration", "fusion"]
    }
    retained = exclusions(masks, ids, prompts, cfg["segmentation"].get("fusion_keep", []), 0)
    hard = exclusions(masks, ids, prompts, cfg["segmentation"].get("hard_exclude", []), radius)
    recovered = values["fusion"] & retained & ~hard
    values["fusion"] = (values["fusion"] & ~retained) | hard
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "exclusion_masks.npz", **values)
    report = dict(
        schema="ego_sim.fusion_masks.v2",
        sampling_sha256=sha256(folder / "sampling.json"),
        request_sha256=sha256(request),
        exclusions={name: cfg["segmentation"][f"{name}_exclude"] for name in values},
        retained_labels=cfg["segmentation"].get("fusion_keep", []),
        hard_excluded_labels=cfg["segmentation"].get("hard_exclude", []),
        retained_overlap_pixels=recovered.sum((1, 2)).tolist(),
        excluded_fractions={name: values[name].mean((1, 2)).tolist() for name in values},
        label_counts={
            label: sum(o["label"] == label for view in prompts["views"] for o in view["instances"])
            for label in cfg["segmentation"]["labels"]
        },
        instance_identity="unverified across views",
        instance_sources={
            str(folder / name): sha256(folder / name) for name in ["detections.json", "instance_masks.npz"]
        },
        artifacts_sha256={"exclusion_masks.npz": sha256(output / "exclusion_masks.npz")},
    )
    write_json(output / "masks.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["prepare", "segment", "compose"])
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--instances", type=Path, help="Existing instance segmentation for compose")
    a = p.parse_args()
    if a.operation == "compose":
        if a.instances is None:
            p.error("compose requires --instances")
        compose_masks(a.request, a.instances, a.output)
    else:
        (prepare if a.operation == "prepare" else segment_views)(a.request, a.output)
