"""Track reviewed instance seeds with the selected segmentation backend."""

import argparse
import shutil
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json
from ego_sim.motion import frozen_sources
from ego_sim.perception.segmentation import settings_for
from ego_sim.perception.texture import padded_transform
from ego_sim.workflow.snapshot import snapshot

HUMAN = {"hand", "arm", "person", "wearer", "bystander"}
SEED_SETTINGS = [
    "target_label",
    "seed_views",
    "detection_threshold",
    "detector",
    "device",
    "seeds",
    "source_mode",
    "observation_image_size",
    "source_sample_indices",
    "source_frame_ordinals",
]


def candidate_views(masks, ids, prompts, target_label, proximity_fraction=0.03):
    """Select image views eligible for mask estimation."""
    labels = {item["id"]: item["label"] for view in prompts["views"] for item in view["instances"]}
    humans = [j for j, name in enumerate(ids) if labels[name] in HUMAN]
    targets = [j for j, name in enumerate(ids) if labels[name] == target_label]
    candidates = []
    for i, per_instance in enumerate(masks):
        human = per_instance[humans].any(0) if humans else np.zeros(per_instance.shape[1:], bool)
        distance = cv2.distanceTransform((~human).astype(np.uint8), cv2.DIST_L2, 3) if human.any() else None
        for j in targets:
            target = per_instance[j]
            visible = target & ~human
            if not target.any():
                continue
            proximity = float(np.percentile(distance[target], 25)) if distance is not None else None
            supported = proximity is not None and proximity <= proximity_fraction * min(target.shape)
            candidates.append(
                {
                    "sample_index": i,
                    "mask_index": j,
                    "detector_id": ids[j],
                    "mask_pixels": int(target.sum()),
                    "visible_pixels": int(visible.sum()),
                    "hand_proximity_px": proximity,
                    "interaction_candidate": supported,
                    "contact_confirmed": False,
                    "identity_verified": False,
                }
            )
    return candidates, humans


def hand_supported_candidates(instances, prompts, target_label):
    """Find candidate observations supported by the hand track."""
    rows, _ = candidate_views(instances["masks"], instances["ids"].tolist(), prompts, target_label)
    for row in rows:
        y, x = np.nonzero(instances["masks"][row["sample_index"], row["mask_index"]])
        extent = max(np.ptp(x), np.ptp(y), 1)
        # Contact proximity must scale with the object, not the whole image.
        # A large held object has many interior pixels far from the hand edge.
        gap = row["hand_proximity_px"]
        row["hand_gap_fraction"] = float(gap / extent) if gap is not None else None
        row["interaction_candidate"] = bool(gap is not None and gap / extent <= 0.15)
    return rows


def source_files(cfg):
    """Enumerate motion observation inputs."""
    settings = cfg["rigid_motion"]
    if frozen_sources.enabled(cfg):
        paths = [Path(settings_for(cfg)["checkpoint"])]
        for video in cfg["videos"]:
            frozen_sources.samples(cfg, video["id"])
            path = Path(video["path"])
            if video.get("sha256") and sha256(path) != video["sha256"]:
                raise ValueError("Source video changed")
            paths.extend([path, *frozen_sources.source_paths(cfg, video["id"])])
        return {str(p.resolve()): sha256(p) for p in paths}
    root = Path(settings["registration"])
    paths = [Path(settings_for(cfg)["checkpoint"]), root / "registration.json"]
    for video in cfg["videos"]:
        folder = root / video["id"]
        paths.append(folder / "registered.npz")
        paths.extend(sorted((folder / "capture/images").glob("*.jpg")))
        raw = Path(settings["inference"]) / video["id"] / "geometry/frames"
        paths.extend(sorted(raw.glob("*.npz")))
    return {str(p.resolve()): sha256(p) for p in paths}


def verify_image_observation_reuse(cfg, original, report):
    """Verify image inputs and segmentation settings before reusing masks with changed cameras."""
    if source_files(original) != report["source_sha256"]:
        raise ValueError("Original observation inputs changed")
    if frozen_sources.enabled(cfg) or frozen_sources.enabled(original):
        raise ValueError("Frozen observation inputs changed; create new observations")
    keys = SEED_SETTINGS
    new, old = cfg["rigid_motion"], original["rigid_motion"]
    if any(new.get(k) != old.get(k) for k in keys):
        raise ValueError("Segmentation configuration differs")
    verify_segmentation_settings(cfg, original)
    before = {v["id"]: v for v in original["videos"]}
    after = {v["id"]: v for v in cfg["videos"]}
    if before.keys() != after.keys():
        raise ValueError("Observation video inventory differs")
    identities = []
    for identity in after:
        if sha256(before[identity]["path"]) != sha256(after[identity]["path"]):
            raise ValueError("Observation source video differs")
        previous = Path(old["registration"]) / identity
        current = Path(new["registration"]) / identity
        a = read_npz(previous / "registered.npz")
        b = read_npz(current / "registered.npz")
        if any(not np.array_equal(a[k], b[k]) for k in ["t", "source_frame"]):
            raise ValueError("Observation source timestamps or frame indices differ")
        pairs = [
            (previous / "capture/images", current / "capture/images", "*.jpg"),
            (
                Path(old["inference"]) / identity / "geometry/frames",
                Path(new["inference"]) / identity / "geometry/frames",
                "*.npz",
            ),
        ]
        fingerprints = []
        for left, right, pattern in pairs:
            first = {p.name: sha256(p) for p in left.glob(pattern)}
            second = {p.name: sha256(p) for p in right.glob(pattern)}
            if not first or first != second:
                raise ValueError("Observation RGB or raw inference frames differ")
            fingerprints.append(first)
        identities.append(
            dict(
                id=identity,
                source_video_sha256=sha256(after[identity]["path"]),
                rgb_sha256=fingerprints[0],
                raw_inference_sha256=fingerprints[1],
            )
        )
    return dict(
        mode="verified_image_inputs_after_camera_change",
        episodes=identities,
        original_source_manifest_verified=True,
        world_camera_poses_reused=False,
    )


def verify_segmentation_settings(cfg, original):
    """Check segmentation inputs against the requested backend."""
    new, old = settings_for(cfg), settings_for(original)
    if {k: v for k, v in new.items() if k != "checkpoint"} != {k: v for k, v in old.items() if k != "checkpoint"}:
        raise ValueError("Segmentation backend or settings differ")
    if sha256(new["checkpoint"]) != sha256(old["checkpoint"]):
        raise ValueError("Segmentation checkpoint differs")


def observe(request, output):
    """Produce image observations for rigid motion fitting."""
    import torch

    from ego_sim.perception.segmentation import detect, segment
    from ego_sim.perception.segmentation import image_predictor as make_image_predictor

    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    segmentation = settings_for(cfg)
    backend = segmentation["backend"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "request.json").write_bytes(Path(request).read_bytes())
    sources = source_files(cfg)
    registration = (
        frozen_sources.prepare_images(cfg, output) if frozen_sources.enabled(cfg) else Path(settings["registration"])
    )

    def images_for(identity):
        return registration / identity if frozen_sources.enabled(cfg) else registration / identity / "capture/images"

    resumed = None
    resume = settings.get("resume_from")
    resume_hashes = {}
    if resume:
        resume = Path(resume)
        resumed = read_json(resume / "observations.json")
        original_cfg = read_json(resume / "request.json")
        original = original_cfg["rigid_motion"]
        verify_segmentation_settings(cfg, original_cfg)
        if any(resumed["source_sha256"].get(p) != h for p, h in sources.items()) or any(
            original.get(k) != settings.get(k) for k in [*SEED_SETTINGS, "checkpoint"]
        ):
            raise ValueError("Partial observation cache has different inputs or segmentation settings")
        resume_hashes[str(resume / "observations.json")] = sha256(resume / "observations.json")
        resume_hashes[str(resume / "request.json")] = sha256(resume / "request.json")
    manifest = dict(
        schema="ego_sim.rigid_observations.v1",
        status="running",
        request_sha256=sha256(request),
        source_sha256=sources,
        code_sha256=snapshot(output),
        episodes=[],
        contact_confirmed=False,
        seed_policy="hand distance normalized by object extent; manual image review still required",
        resume_from=str(resume) if resume else None,
        resume_sha256=resume_hashes,
    )
    write_json(output / "observations.json", manifest)
    seedfolder = output / "seed-views"
    (seedfolder / "images").mkdir(parents=True)
    samples = []
    ranges = {}
    device = segmentation.get("device", "cpu")
    checkpoint = segmentation["checkpoint"]
    for video in cfg["videos"]:
        folder = images_for(video["id"])
        raw = frozen_sources.samples(cfg, video["id"])
        indices = np.unique(
            np.linspace(0, len(raw["t"]) - 1, min(len(raw["t"]), settings.get("seed_views", 12))).round().astype(int)
        )
        ranges[video["id"]] = []
        for index in indices:
            i = len(samples)
            ranges[video["id"]].append(i)
            Image.open(folder / f"{index:06d}.jpg").save(seedfolder / f"images/{i:06d}.png")
            samples.append(dict(episode=video["id"], index=int(index), time=float(raw["t"][index])))
    write_json(seedfolder / "samples.json", samples)
    labels = [settings["target_label"], "hand", "arm"]
    seeds = settings.get("seeds", {})
    if seeds and set(seeds) != {v["id"] for v in cfg["videos"]}:
        raise ValueError("Explicit seeds must identify every requested episode")
    reuse_seeds = not seeds and resume is not None and (resume / "seed-views/instance_masks.npz").exists()
    if seeds:
        write_json(seedfolder / "explicit-seeds.json", seeds)
    elif reuse_seeds:
        old = resume / "seed-views"
        old_samples = read_json(old / "samples.json")
        selected = []
        for i, row in enumerate(samples):
            if row not in old_samples:
                raise ValueError("Partial seed sample times differ")
            previous = old_samples.index(row)
            selected.append(previous)
            if sha256(seedfolder / f"images/{i:06d}.png") != sha256(old / f"images/{previous:06d}.png"):
                raise ValueError("Partial seed RGB differs")
        for name in ["detections.json", "instance_masks.npz", "samples.json"]:
            resume_hashes[str(old / name)] = sha256(old / name)
        prompts = read_json(old / "detections.json")
        prompts["views"] = [prompts["views"][i] for i in selected]
        prompts["raw_detections"] = [prompts["raw_detections"][i] for i in selected]
        write_json(seedfolder / "detections.json", prompts)
        prior = read_npz(old / "instance_masks.npz")
        active_ids = {o["id"] for view in prompts["views"] for o in view["instances"]}
        keep = [i for i, name in enumerate(prior["ids"]) if name in active_ids]
        np.savez_compressed(
            seedfolder / "instance_masks.npz", masks=prior["masks"][selected][:, keep], ids=prior["ids"][keep]
        )
    else:
        prompts = detect(
            seedfolder,
            seedfolder / "detections.json",
            tuple(labels),
            settings.get("detection_threshold", 0.25),
            settings.get("detector", "IDEA-Research/grounding-dino-tiny"),
            seedfolder / "detection-checkpoints",
            settings.get("reuse_detection_checkpoints"),
            backend=backend,
            checkpoint=checkpoint,
            device=device,
        )
        segment(
            seedfolder, prompts, Path(checkpoint), threads=settings.get("threads", 4), backend=backend, device=device
        )
    instances = read_npz(seedfolder / "instance_masks.npz") if not seeds else None
    candidates = hand_supported_candidates(instances, prompts, settings["target_label"]) if not seeds else []
    write_json(output / "seed-candidates.json", candidates)
    torch.set_num_threads(settings.get("threads", 4))
    if backend == "sam3":
        from ego_sim.perception.sam3 import video_predictor as make_video_predictor

        video_predictor = make_video_predictor(checkpoint, device)
    else:
        from sam2.build_sam import build_sam2_video_predictor

        video_predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint, device=device)
    image_predictor = make_image_predictor(checkpoint, device, backend)
    context = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
    with torch.inference_mode(), context:
        for video in cfg["videos"]:
            identity = video["id"]
            folder = images_for(identity)
            raw = frozen_sources.samples(cfg, identity)
            dest = output / identity
            dest.mkdir()
            (dest / "images").symlink_to(folder.resolve(), target_is_directory=True)
            oldrow = next((r for r in resumed["episodes"] if r["id"] == identity), None) if resumed else None
            if oldrow:
                previous = resume / identity
                if sha256(previous / "masks.npz") != oldrow["masks_sha256"]:
                    raise ValueError("Completed partial masks changed")
                for name, expected in oldrow.get("rgb_sha256", {}).items():
                    if sha256(dest / "images" / name) != expected:
                        raise ValueError("Resumed source RGB differs")
                for name in ["masks.npz", "target-masks.npz", "review.jpg"]:
                    resume_hashes[str(previous / name)] = sha256(previous / name)
                    (dest / name).symlink_to((previous / name).resolve())
                manifest["episodes"].append(
                    dict(oldrow, reused_from=str(previous), seed_policy="retained reviewed prior seed")
                )
                write_json(output / "observations.json", manifest)
                continue
            if seeds:
                chosen = seeds[identity]
                index = int(chosen["index"])
                if not 0 <= index < len(raw["t"]) or not chosen.get("observation"):
                    raise ValueError("An explicit seed needs a source sample and visual observation")
                rgb = np.array(Image.open(dest / f"images/{index:06d}.jpg").convert("RGB"))
                box = np.asarray(chosen["box_xyxy"], dtype=np.float32)
                if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                    raise ValueError("Invalid source-image seed box")
                image_predictor.set_image(rgb)
                result, _, _ = image_predictor.predict(box=box, multimask_output=False)
                seed = result[0].astype(bool)
            else:
                supported = [
                    r
                    for r in candidates
                    if r["sample_index"] in ranges[identity]
                    and r["interaction_candidate"]
                    and r["visible_pixels"] >= 100
                ]
                if not supported:
                    raise ValueError(f"{identity}: no hand-supported target seed; inspect detections")
                chosen = max(supported, key=lambda r: r["visible_pixels"])
                sample = samples[chosen["sample_index"]]
                index = sample["index"]
                seed = instances["masks"][chosen["sample_index"], chosen["mask_index"]]
            n = len(raw["t"])
            masks = np.zeros((n, *seed.shape), bool)
            human = np.zeros_like(masks)
            partial = (
                next((r for r in resumed.get("partial_targets", []) if r["id"] == identity), None) if resumed else None
            )
            if partial:
                path = resume / identity / "target-masks.npz"
                if sha256(path) != partial["sha256"]:
                    raise ValueError("Partial target masks changed")
                cached = read_npz(path)
                if (
                    not np.array_equal(cached["t"], raw["t"])
                    or not np.array_equal(cached["source_frame"], raw["source_frame"])
                    or cached["masks"].shape != masks.shape
                ):
                    raise ValueError("Partial target timeline or pixel grid differs")
                masks = cached["masks"]
                resume_hashes[str(path)] = sha256(path)
                chosen = {"source": "reused bidirectional target masks from interrupted worker", "path": str(path)}
                index = None
            else:
                write_json(dest / "tracking-seed.json", dict(chosen=chosen, index=index))
                if backend == "sam3":
                    from ego_sim.perception.sam3 import track

                    masks = track(video_predictor, dest / "images", n, index, seed, settings["target_label"])
                else:
                    state = video_predictor.init_state(
                        str(dest / "images"), offload_video_to_cpu=True, offload_state_to_cpu=True
                    )
                    video_predictor.add_new_mask(state, frame_idx=index, obj_id=1, mask=seed)
                    for reverse in (False, True):
                        for i, ids, logits in video_predictor.propagate_in_video(
                            state, start_frame_idx=index, reverse=reverse
                        ):
                            masks[i] = (logits[ids.index(1), 0] > 0).cpu().numpy()
                    del state
            np.savez_compressed(dest / "target-masks.npz", masks=masks, t=raw["t"], source_frame=raw["source_frame"])
            # Independent hand segmentation uses the existing detector's boxes.
            # It is only an occlusion allowance, never a can position proxy.
            for i in range(n):
                if frozen_sources.enabled(cfg):
                    boxes = frozen_sources.hand_boxes(raw, i)
                else:
                    frame = read_npz(Path(settings["inference"]) / identity / f"geometry/frames/{i:06d}.npz")
                    valid = np.asarray(frame["hand_mask"]).reshape(-1).astype(bool)
                    inverse = np.linalg.inv(padded_transform(seed.shape[::-1], frame["rgb"].shape[1::-1]))
                    boxes = []
                    for box in np.asarray(frame["bbox"]).reshape(-1, 4)[valid]:
                        box = np.array([box[:2], box[2:]]) @ inverse[:2, :2].T + inverse[:2, 2]
                        if np.all(box[1] - box[0] >= 3):
                            boxes.append(box.ravel().astype("float32"))
                if boxes:
                    rgb = np.array(Image.open(dest / f"images/{i:06d}.jpg").convert("RGB"))
                    image_predictor.set_image(rgb)
                    for box in boxes:
                        result, _, _ = image_predictor.predict(box=box, multimask_output=False)
                        human[i] |= result[0].astype(bool)
                human[i] &= ~masks[i]
                if i % 10 == 0:
                    print(f"{identity}: occlusion {i}/{n}", flush=True)
            np.savez_compressed(
                dest / "masks.npz", masks=masks, human=human, t=raw["t"], source_frame=raw["source_frame"]
            )
            picks = np.unique(np.linspace(0, n - 1, 12).round().astype(int))
            sheet = Image.new("RGB", (1280, 202 * 3), "#18222b")
            for cell, i in enumerate(picks):
                rgb = np.array(Image.open(dest / f"images/{i:06d}.jpg"))
                rgb[masks[i]] = (rgb[masks[i]] * 0.5 + [110, 20, 35]).clip(0, 255).astype("uint8")
                x, y = cell % 4 * 320, cell // 4 * 202
                sheet.paste(Image.fromarray(rgb).resize((320, 180)), (x, y))
                ImageDraw.Draw(sheet).text(
                    (x + 4, y + 182), f"{identity} {raw['t'][i]:.2f}s | {int(masks[i].sum())} px", fill="white"
                )
            sheet.save(dest / "review.jpg", quality=94)
            row = dict(
                id=identity,
                seed=chosen,
                seed_frame=index,
                frames=n,
                nonempty=int(masks.any((1, 2)).sum()),
                masks_sha256=sha256(dest / "masks.npz"),
                backend=backend,
                identity="one seed, bidirectional " + backend + "; visual review required",
            )
            if frozen_sources.enabled(cfg):
                row["rgb_sha256"] = {p.name: sha256(p) for p in sorted((dest / "images").glob("*.jpg"))}
            manifest["episodes"].append(row)
            write_json(output / "observations.json", manifest)
            print(f"{identity}: tracked {n} source frames", flush=True)
    if backend == "sam3":
        video_predictor.shutdown()
    if frozen_sources.enabled(cfg):
        manifest["source_rgb_sha256"] = sha256(output / "source-rgb/images.json")
        manifest["hand_prompt_source"] = "frozen world hand joints projected by frozen cameras; segmentation only"
    if any(sha256(p) != h for p, h in sources.items()):
        raise ValueError("Observation inputs changed during inference")
    if any(sha256(p) != h for p, h in resume_hashes.items()):
        raise ValueError("Partial observation inputs changed during inference")
    manifest["status"] = "complete"
    write_json(output / "observations.json", manifest)
    return manifest


def freeze_partial(source, output):
    """Snapshot only completed, hash-checked episodes and completed seed masks."""
    report = read_json(source / "observations.json")
    if not any((source / "seed-views" / name).exists() for name in ["instance_masks.npz", "explicit-seeds.json"]):
        raise ValueError("Seed inference is incomplete")
    for row in report["episodes"]:
        if sha256(source / row["id"] / "masks.npz") != row["masks_sha256"]:
            raise ValueError("Completed masks changed")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "request.json", output / "request.json")
    (output / "seed-views").symlink_to((source / "seed-views").resolve(), target_is_directory=True)
    (output / "source-snapshot").symlink_to((source / "source-snapshot").resolve(), target_is_directory=True)
    for row in report["episodes"]:
        (output / row["id"]).symlink_to((source / row["id"]).resolve(), target_is_directory=True)
    done = {r["id"] for r in report["episodes"]}
    partial = []
    for path in source.glob("*/target-masks.npz"):
        identity = path.parent.name
        if identity in done:
            continue
        (output / identity).mkdir()
        (output / identity / "target-masks.npz").symlink_to(path.resolve())
        partial.append(dict(id=identity, sha256=sha256(path)))
    write_json(
        output / "observations.json",
        dict(report, status="partial_snapshot", snapshot_origin=str(source.resolve()), partial_targets=partial),
    )


def collect(request, output):
    """Join independently completed episodes, never interpolate between clips."""
    cfg = read_json(request)
    sources = source_files(cfg)
    parts = {}
    episodes = {}
    covered = set()
    for name in cfg["rigid_motion"]["observation_parts"]:
        root = Path(name)
        report = read_json(root / "observations.json")
        original = read_json(root / "request.json")["rigid_motion"]
        if report["status"] not in {"complete", "partial_snapshot"}:
            raise ValueError("Freeze a partial writer before collection")
        if any(original.get(k) != cfg["rigid_motion"].get(k) for k in [*SEED_SETTINGS, "checkpoint"]):
            raise ValueError("Observation parts have different segmentation settings")
        if any(sources[p] != h for p, h in report["source_sha256"].items() if p in sources):
            raise ValueError("Observation part inputs differ")
        covered.update(set(sources) & set(report["source_sha256"]))
        parts[str(root.resolve())] = sha256(root / "observations.json")
        for row in report["episodes"]:
            if row["id"] in episodes:
                raise ValueError("Duplicate episode in observation collection")
            if sha256(root / row["id"] / "masks.npz") != row["masks_sha256"]:
                raise ValueError("Observation masks changed")
            episodes[row["id"]] = (root, row)
    if set(episodes) != {v["id"] for v in cfg["videos"]}:
        raise ValueError("Require exactly one observation result per requested video")
    if covered != set(sources):
        raise ValueError("Observation parts do not cover every required source hash")
    output.mkdir(parents=True, exist_ok=False)
    (output / "request.json").write_bytes(Path(request).read_bytes())
    rows = []
    for video in cfg["videos"]:
        root, row = episodes[video["id"]]
        (output / video["id"]).symlink_to((root / video["id"]).resolve(), target_is_directory=True)
        rows.append(dict(row, observation_part=str(root.resolve())))
    write_json(
        output / "observations.json",
        dict(
            schema="ego_sim.rigid_observations.v1",
            status="complete",
            request_sha256=sha256(request),
            source_sha256=sources,
            parts=parts,
            episodes=rows,
            code_sha256=snapshot(output),
            contact_confirmed=False,
            identity="per-video seeded SAM2; independent episode clocks retained",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--action", choices=["observe", "freeze_partial", "collect"], default="observe")
    a = p.parse_args()
    try:
        globals()[a.action](a.request, a.output)
    except BaseException as error:
        if a.action == "observe" and (a.output / "observations.json").exists():
            report = read_json(a.output / "observations.json")
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(a.output / "observations.json", report)
        raise
