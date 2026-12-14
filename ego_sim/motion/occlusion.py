"""Re-estimate hand occlusion from MANO image prompts, retaining target masks."""

import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.perception.texture import padded_transform


def hand_path(cfg, video):
    """Resolve the evidence for the hand trajectory."""
    return Path(video.get("hand_decoded", Path(cfg["rigid_motion"]["inference"]) / video["id"] / "hands")) / "hands.npz"


def source_files(cfg):
    """Collect source evidence for occlusion refinement."""
    options = cfg["rigid_motion"].get("occlusion_refinement", {})
    paths = {hand_path(cfg, v) for v in cfg["videos"] if v["id"] in options.get("episodes", [])}
    if options.get("prompts"):
        paths.add(Path(options["prompts"]))
    return paths


def reviewed_prompts(cfg):
    """Read manually reviewed segmentation prompts."""
    settings = cfg["rigid_motion"]
    options = settings["occlusion_refinement"]
    result = {}
    for row in read_json(options["prompts"]) if options.get("prompts") else []:
        identity, index, side = row["episode"], row["index"], row["side"]
        key = (identity, index, side)
        if identity not in options["episodes"] or side not in (0, 1) or index < 0 or key in result:
            raise ValueError("Invalid or duplicate hand occlusion prompt")
        image = Path(settings["registration"]) / identity / f"capture/images/{index:06d}.jpg"
        if sha256(image) != row["image_sha256"]:
            raise ValueError("Hand occlusion prompt source image changed")
        points = np.asarray(row["points"], dtype="float32")
        labels = np.asarray(row["labels"])
        box = np.asarray(row["box_xyxy"], dtype="float32")
        with Image.open(image) as source:
            size = np.array(source.size)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or labels.shape != (len(points),)
            or not np.isin(labels, [0, 1]).all()
            or not (labels == 1).any()
            or box.shape != (4,)
            or not np.isfinite(points).all()
            or not np.isfinite(box).all()
            or (points < 0).any()
            or (points >= size).any()
            or (box[:2] < 0).any()
            or (box[2:] > size).any()
            or (box[2:] <= box[:2]).any()
        ):
            raise ValueError("Hand occlusion prompts must use finite source-image pixels")
        result[key] = (points, labels.astype("int32"), box)
    return result


def image_prompts(joints, K, transform, box, target):
    """Only predicted palm points outside the target can be positive prompts."""
    if not np.isfinite(joints).all() or (joints[:, 2] <= 0).any():
        return None
    p = joints @ K.T
    uv = p[:, :2] / p[:, 2:]
    uv = uv @ transform[:2, :2].T + transform[:2, 2]
    h, w = target.shape
    box = np.asarray(box).reshape(2, 2) @ transform[:2, :2].T + transform[:2, 2]
    box = np.clip(box, [0, 0], [w - 1, h - 1])
    palm = uv[[0, 5, 9, 13, 17]]
    pixel = np.rint(palm).astype(int)
    inside = ((pixel >= [0, 0]) & (pixel < [w, h])).all(1)
    palm = palm[inside]
    pixel = pixel[inside]
    keep = ~target[pixel[:, 1], pixel[:, 0]] if len(pixel) else np.zeros(0, bool)
    palm = palm[keep]
    if not len(palm) or (box[1] - box[0] < 3).any():
        return None
    negative = []
    contours, _ = cv2.findContours(target.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        distance = cv2.distanceTransform(target.astype("uint8"), cv2.DIST_L2, 5)
        for _ in range(4):
            y, x = np.unravel_index(int(distance.argmax()), distance.shape)
            if distance[y, x] < 2:
                break
            if np.linalg.norm(palm - [x, y], axis=1).min() > 8:
                negative.append([x, y])
            cv2.circle(distance, (x, y), max(6, int(distance[y, x])), 0.0, -1)
    hull = cv2.convexHull(np.rint(uv).astype("int32"))
    for corner in [box[0], box[1], [box[0, 0], box[1, 1]], [box[1, 0], box[0, 1]]]:
        point = np.asarray(corner, dtype=float)
        if cv2.pointPolygonTest(hull, tuple(point), True) < -12:
            negative.append(point.tolist())
    points = np.concatenate([palm, np.asarray(negative).reshape(-1, 2)], axis=0).astype("float32")
    labels = np.r_[np.ones(len(palm), np.int32), np.zeros(len(negative), np.int32)]
    return points, labels, box.ravel().astype("float32")


def choose_mask(masks, scores, points, labels, box, target):
    """Select a connected hand hypothesis with explicit prompt/area diagnostics."""
    h, w = target.shape
    pix = np.rint(points).astype(int)
    pix = np.clip(pix, [0, 0], [w - 1, h - 1])
    b = box.reshape(2, 2)
    pad = (b[1] - b[0]) * 0.2
    lo = np.maximum(0, np.floor(b[0] - pad).astype(int))
    hi = np.minimum([w, h], np.ceil(b[1] + pad).astype(int))
    allowed = np.zeros_like(target)
    allowed[lo[1] : hi[1], lo[0] : hi[0]] = True
    candidates = []
    for mask, score in zip(masks, scores, strict=False):
        # SAM2's numpy API may return binary masks as float32.
        mask = np.asarray(mask, dtype=bool)
        clipped = mask & allowed & ~target
        _, components = cv2.connectedComponents(clipped.astype("uint8"))
        positive_ids = np.unique(components[pix[labels == 1, 1], pix[labels == 1, 0]])
        positive_ids = positive_ids[positive_ids != 0]
        selected = np.isin(components, positive_ids) if len(positive_ids) else np.zeros_like(target)
        hits = selected[pix[:, 1], pix[:, 0]]
        positive = float(hits[labels == 1].mean())
        negative = float(hits[labels == 0].mean()) if (labels == 0).any() else 0.0
        outside = float((mask & ~allowed).sum() / max(mask.sum(), 1))
        value = 2 * positive - 2 * negative + 0.3 * float(score) - outside
        candidates.append(
            (
                value,
                selected,
                dict(
                    positive_fraction=positive,
                    negative_fraction=negative,
                    outside_prompt_region_fraction=outside,
                    predicted_iou=float(score),
                    pixels=int(selected.sum()),
                ),
            )
        )
    _, mask, report = max(candidates, key=lambda x: x[0])
    report["supported"] = bool(report["positive_fraction"] >= 0.5 and report["pixels"] >= 20)
    return mask, report


def refine(request, source, output):
    """Refine masks near occluding hands while preserving raw observations."""
    import torch

    from ego_sim.perception.segmentation import image_predictor, settings_for

    cfg = read_json(request)
    settings = cfg["rigid_motion"]
    options = settings["occlusion_refinement"]
    selected = set(options["episodes"])
    known = {v["id"] for v in cfg["videos"]}
    if not selected <= known:
        raise ValueError("Unknown occlusion refinement episode")
    overrides = reviewed_prompts(cfg)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(request, output / "request.json")
    original = read_json(source / "observations.json")
    manifest = dict(
        original,
        request_sha256=sha256(request),
        episodes=[],
        refined_from=str(source.resolve()),
        refined_from_sha256=sha256(source / "observations.json"),
        occlusion_settings=options,
        occlusion_source_sha256={str(p.resolve()): sha256(p) for p in source_files(cfg)},
        status="running",
    )
    torch.set_num_threads(settings.get("threads", 4))
    segmentation = settings_for(cfg)
    predictor = image_predictor(segmentation["checkpoint"], segmentation.get("device", "cpu"), segmentation["backend"])
    for video in cfg["videos"]:
        identity = video["id"]
        prior = next(r for r in original["episodes"] if r["id"] == identity)
        if identity not in selected:
            (output / identity).symlink_to((source / identity).resolve(), target_is_directory=True)
            manifest["episodes"].append(prior)
            continue
        src = source / identity
        dest = output / identity
        dest.mkdir()
        old = read_npz(src / "masks.npz")
        decoded = read_npz(hand_path(cfg, video))
        if not np.allclose(decoded["t"], old["t"], atol=1e-6, rtol=0):
            raise ValueError("Hand and target timestamps differ")
        human = np.zeros_like(old["human"])
        rows = []
        n = len(human)
        picks = set(np.unique(np.linspace(0, n - 1, 12).round().astype(int)).tolist())
        picks.update(options.get("review_indices", {}).get(identity, []))
        picks.update(i for name, i, side in overrides if name == identity)
        tiles = []
        with torch.inference_mode():
            for i in range(n):
                frame = read_npz(Path(settings["inference"]) / identity / f"geometry/frames/{i:06d}.npz")
                source_image = Path(settings["registration"]) / identity / f"capture/images/{i:06d}.jpg"
                rgb = np.array(Image.open(source_image).convert("RGB"))
                predictor.set_image(rgb)
                transform = np.linalg.inv(padded_transform(rgb.shape[1::-1], frame["rgb"].shape[1::-1]))
                reports = []
                for side, original_side in enumerate([1, 0]):
                    prompts = overrides.get((identity, i, side))
                    reviewed = prompts is not None
                    if prompts is None:
                        if not decoded["valid"][i, side]:
                            continue
                        prompts = image_prompts(
                            decoded["hands_camera"][i, side],
                            frame["intrinsics"],
                            transform,
                            frame["bbox"][original_side],
                            old["masks"][i],
                        )
                    if prompts is None:
                        continue
                    points, labels, box = prompts
                    masks, scores, _ = predictor.predict(
                        point_coords=points, point_labels=labels, box=box, multimask_output=True
                    )
                    mask, report = choose_mask(masks, scores, points, labels, box, old["masks"][i])
                    report.update(
                        side=side,
                        points=points.tolist(),
                        labels=labels.tolist(),
                        prompt_source="reviewed" if reviewed else "mano",
                    )
                    if report["supported"]:
                        human[i] |= mask
                    reports.append(report)
                if not reports or not any(r["supported"] for r in reports):
                    human[i] = old["human"][i]
                    state = "retained_original_no_prompt_support"
                else:
                    state = "prompted_sam"
                rows.append(
                    dict(
                        index=i,
                        time=float(old["t"][i]),
                        state=state,
                        hands=reports,
                        original_pixels=int(old["human"][i].sum()),
                        refined_pixels=int(human[i].sum()),
                    )
                )
                if i in picks:
                    tile = Image.new("RGB", (1152, 250), "#18222b")
                    for c, mask in enumerate([None, old["human"][i], human[i]]):
                        overlay = rgb.copy()
                        if mask is not None:
                            overlay[mask] = (overlay[mask] * 0.4 + np.array([60, 140, 255]) * 0.6).astype("uint8")
                        tile.paste(Image.fromarray(overlay).resize((384, 224)), (384 * c, 0))
                    ImageDraw.Draw(tile).text(
                        (4, 228),
                        (
                            f"{identity} i={i} t={old['t'][i]:.3f}s | "
                            "source / old human / prompted human; target "
                            "unchanged"
                        ),
                        fill="white",
                    )
                    tiles.append(tile)
                if i % 10 == 0:
                    print(f"{identity}: prompted occlusion {i}/{n}", flush=True)
        np.savez_compressed(dest / "masks.npz", **dict(old, human=human, human_original=old["human"]))
        (dest / "target-masks.npz").symlink_to((src / "target-masks.npz").resolve())
        sheet = Image.new("RGB", (1152, 250 * len(tiles)), "#18222b")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (0, 250 * i))
        sheet.save(dest / "review.jpg", quality=94)
        write_json(
            dest / "occlusion.json",
            dict(
                rows=rows,
                target_masks_unchanged=bool(np.array_equal(old["masks"], read_npz(dest / "masks.npz")["masks"])),
            ),
        )
        manifest["episodes"].append(
            dict(
                prior,
                masks_sha256=sha256(dest / "masks.npz"),
                occlusion="Hand-prompted SAM; source visual review required",
            )
        )
        write_json(output / "observations.json", manifest)
    manifest["status"] = "complete"
    write_json(output / "observations.json", manifest)
