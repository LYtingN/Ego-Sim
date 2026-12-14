"""Selectable GroundingDINO/SAM 2 or SAM 3 masks with retained detections."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

DEFAULT_LABELS = ("cup", "bottle", "plate", "bowl", "box", "tool", "hand", "arm", "person")
BACKENDS = ("grounded_sam2", "sam3")


def settings_for(cfg):
    """The top-level segmentation switch also applies to rigid observations."""
    legacy = cfg.get("rigid_motion", {})
    settings = dict(cfg.get("segmentation", {}))
    settings.setdefault("backend", "grounded_sam2")
    if settings["backend"] not in BACKENDS:
        raise ValueError("Unknown segmentation backend: " + str(settings["backend"]))
    for key in ("checkpoint", "device"):
        if key not in settings and key in legacy:
            settings[key] = legacy[key]
    return settings


def image_predictor(checkpoint, device, backend="grounded_sam2"):
    """Construct the configured image segmentation predictor."""
    if backend == "sam3":
        from ego_sim.perception.sam3 import ImagePredictor

        return ImagePredictor(checkpoint, device)
    if backend != "grounded_sam2":
        raise ValueError("Unknown segmentation backend: " + str(backend))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint), device=device))


def grounded_category(phrase, labels):
    """Resolve shortened grounding phrases only when the noun is unambiguous."""
    words = str(phrase).lower().replace(".", " ").split()
    exact = [label for label in labels if " " + label.lower() + " " in " " + " ".join(words) + " "]
    if exact:
        return max(exact, key=len)
    shortened = [label for label in labels if label.lower().split()[-1] in words]
    return shortened[0] if len(shortened) == 1 else None


def detect(
    folder,
    output,
    labels=DEFAULT_LABELS,
    threshold=0.25,
    model_path="IDEA-Research/grounding-dino-tiny",
    checkpoint_dir=None,
    reuse_checkpoints=None,
    *,
    backend="grounded_sam2",
    checkpoint=None,
    device=None,
):
    """Find candidate boxes for the requested labels."""
    if backend == "sam3":
        from ego_sim.perception.sam3 import detect as detect_sam3

        if reuse_checkpoints:
            raise ValueError("SAM 3 cannot reuse GroundingDINO detector checkpoints")
        if checkpoint is None:
            raise ValueError("Provide the local SAM 3 checkpoint")
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        return detect_sam3(folder, output, labels, threshold, checkpoint, device)
    if backend != "grounded_sam2":
        raise ValueError("Unknown segmentation backend: " + str(backend))
    import torch
    from torchvision.ops import batched_nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path).to(device).eval()
    text = ". ".join(labels) + "."
    paths = sorted((folder / "images").glob("*.png"))
    views = []
    raw = []
    previous = {}
    serial = 0
    image_size = None
    with torch.inference_mode():
        for i, path in enumerate(paths):
            image = Image.open(path).convert("RGB")
            image_size = list(image.size)
            cached = Path(reuse_checkpoints) / f"{i:06d}.json" if reuse_checkpoints else None
            if cached is not None and cached.exists():
                from ego_sim.io import sha256

                row = json.loads(cached.read_text())
                if (
                    row["image_sha256"] != sha256(path)
                    or row["labels"] != list(labels)
                    or row["threshold"] != threshold
                    or row["model"] != model_path
                    or row["model_revision"] != getattr(model.config, "_commit_hash", None)
                ):
                    raise ValueError("Partial detector cache differs from the current image, model or settings")
                detections = row["raw"]
            else:
                inputs = processor(images=image, text=text, return_tensors="pt").to(device)
                prediction = model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    prediction,
                    inputs.input_ids,
                    threshold=threshold,
                    text_threshold=0.25,
                    target_sizes=[image.size[::-1]],
                )[0]
                names = result.get("text_labels", result.get("labels", []))
                detections = []
                for name, box, score in zip(names, result["boxes"], result["scores"], strict=False):
                    category = grounded_category(name, labels)
                    if category is not None:
                        detections.append(
                            {
                                "label": category,
                                "grounded_phrase": str(name),
                                "box": box.tolist(),
                                "score": float(score),
                            }
                        )
                if detections:
                    boxes = torch.tensor([d["box"] for d in detections])
                    scores = torch.tensor([d["score"] for d in detections])
                    classes = torch.tensor([labels.index(d["label"]) for d in detections])
                    ids = batched_nms(boxes, scores, classes, 0.5).tolist()
                    detections = [detections[j] for j in ids]
            current = {}
            items = []
            for label in labels:
                objects = [d for d in detections if d["label"] == label]
                old = [(key, value) for key, value in previous.items() if value["label"] == label]
                assignments = {}
                if objects and old:
                    a = np.array([(np.array(d["box"][:2]) + d["box"][2:]) / 2 for d in objects])
                    b = np.array([(np.array(v["box"][:2]) + v["box"][2:]) / 2 for _, v in old])
                    cost = np.linalg.norm((a[:, None] - b[None]) / np.array(image.size), axis=-1)
                    rows, cols = linear_sum_assignment(cost)
                    assignments = {int(r): old[c][0] for r, c in zip(rows, cols, strict=False) if cost[r, c] < 0.6}
                for j, detection in enumerate(objects):
                    identity = assignments.get(j)
                    if identity is None:
                        identity = f"{label}_{serial}"
                        serial += 1
                    current[identity] = detection
                    items.append(
                        {
                            "id": identity,
                            "label": label,
                            "box": detection["box"],
                            "detection_score": detection["score"],
                            "prompt_source": "Grounding DINO",
                        }
                    )
            previous = current
            views.append({"instances": items})
            raw.append(detections)
            if checkpoint_dir is not None:
                from ego_sim.io import sha256

                checkpoint_dir = Path(checkpoint_dir)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                (checkpoint_dir / f"{i:06d}.json").write_text(
                    json.dumps(
                        dict(
                            image_sha256=sha256(path),
                            image_size=list(image.size),
                            labels=list(labels),
                            threshold=threshold,
                            model=model_path,
                            model_revision=getattr(model.config, "_commit_hash", None),
                            view={"instances": items},
                            raw=detections,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
            print(f"Automatic detection view {i}: {len(items)} instances", flush=True)
    if not paths:
        raise ValueError("No sampled video images")
    record = {
        "image_size": image_size,
        "views": views,
        "exclusion_dilation_px": 3,
        "method": "Grounding DINO; image-space category/center matching",
        "model": model_path,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "labels": list(labels),
        "threshold": threshold,
        "device": device,
        "manual_corrections": False,
        "raw_detections": raw,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    return record


def segment(folder, prompts, checkpoint, threads=8, *, backend="grounded_sam2", device=None):
    """Produce masks from the supplied detection evidence."""
    from ego_sim.io import sha256

    paths = sorted((folder / "images").glob("*.png"))
    views = views_from_prompts(prompts, len(paths))
    hashes = [sha256(p) for p in paths]
    if "image_sha256" in prompts and prompts["image_sha256"] != hashes:
        raise ValueError("Segmentation prompts belong to different source images")
    if not paths:
        raise ValueError("No sampled images")
    if backend not in BACKENDS:
        raise ValueError("Unknown segmentation backend: " + str(backend))
    if prompts.get("backend", backend) != backend:
        raise ValueError("Detection backend differs from segmentation")
    checkpoint_hash = sha256(checkpoint)
    cached = None
    if backend == "sam3":
        from ego_sim.perception.sam3 import detection_masks

        cached = detection_masks(folder, prompts, checkpoint, hashes)
    import torch

    torch.set_num_threads(threads)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    predictor = None
    instance_ids = sorted({item["id"] for view in views for item in view["instances"]})
    instance_masks = []
    masks, scores = [], []
    canvas = Image.new("RGB", (320 * 4, 202 * ((len(paths) + 3) // 4)), "#161616")
    with torch.inference_mode():
        for i, path in enumerate(paths):
            rgb = np.array(Image.open(path).convert("RGB"))
            if list(rgb.shape[1::-1]) != prompts["image_size"]:
                raise ValueError("Prompts must use the source image pixel coordinates")
            image_set = False
            per_instance = np.zeros((len(instance_ids), *rgb.shape[:2]), bool)
            view_scores = {}
            for item in views[i]["instances"]:
                if item.get("absent", False):
                    continue
                arguments = {"multimask_output": False}
                if item.get("points"):
                    arguments.update(point_coords=np.float32(item["points"]), point_labels=np.int32(item["labels"]))
                if "box" in item:
                    arguments["box"] = np.float32(item["box"])
                index = item.get("sam3_mask_index")
                raw = prompts.get("raw_detections", [])
                unchanged = (
                    cached is not None
                    and isinstance(index, int)
                    and not isinstance(index, bool)
                    and i < len(raw)
                    and 0 <= index < len(raw[i])
                    and not item.get("points")
                    and item.get("box") == raw[i][index]["box"]
                    and item.get("label") == raw[i][index]["label"]
                )
                if unchanged:
                    mask = cached[f"masks_{i}"][index].astype(np.uint8)
                    score = [raw[i][index]["score"]]
                else:
                    if predictor is None:
                        predictor = image_predictor(checkpoint, device, backend)
                    if not image_set:
                        predictor.set_image(rgb)
                        image_set = True
                    result, score, _ = predictor.predict(**arguments)
                    mask = result[0].astype(np.uint8)
                if mask.shape != rgb.shape[:2]:
                    raise ValueError("Predicted masks must match source images")
                if "clip_box" in item:
                    x0, y0, x1, y1 = map(int, item["clip_box"])
                    clipped = np.zeros_like(mask)
                    clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
                    mask = clipped
                if "exclude_polygon" in item:
                    cv2.fillConvexPoly(mask, np.int32(item["exclude_polygon"]), 1)
                per_instance[instance_ids.index(item["id"])] = mask.astype(bool)
                view_scores[item["id"]] = float(score[0])
            instance_masks.append(per_instance)
            mask = per_instance.any(0).astype(np.uint8)
            radius = int(prompts.get("exclusion_dilation_px", 3))
            if radius:
                mask = cv2.dilate(mask, np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8))
            mask = mask.astype(bool)
            masks.append(mask)
            scores.append(view_scores)
            viz = rgb.copy()
            viz[mask] = (viz[mask] * 0.45 + np.array([200, 25, 70]) * 0.55).astype(np.uint8)
            picture = Image.fromarray(viz).resize((320, 180))
            canvas.paste(picture, ((i % 4) * 320, (i // 4) * 202))
            ImageDraw.Draw(canvas).text(
                ((i % 4) * 320 + 4, (i // 4) * 202 + 184), f"View {i} | excluded dynamics", fill="white"
            )
            print(f"{backend} view {i}: excluded {mask.mean():.1%}", flush=True)
    if hashes != [sha256(p) for p in paths] or checkpoint_hash != sha256(checkpoint):
        raise ValueError("Segmentation inputs changed during inference")
    np.savez_compressed(folder / "dynamic_masks.npz", masks=np.stack(masks))
    np.savez_compressed(folder / "instance_masks.npz", masks=np.stack(instance_masks), ids=np.asarray(instance_ids))
    mask_files = []
    (folder / "masks").mkdir(exist_ok=True)
    for path, row in zip(paths, instance_masks, strict=False):
        files = {}
        for j, identity in enumerate(instance_ids):
            target = folder / "masks" / f"{path.stem}-{j:03d}.png"
            Image.fromarray(row[j].astype("uint8") * 255).save(target)
            files[identity] = dict(path=str(target.relative_to(folder)), sha256=sha256(target))
        mask_files.append(dict(image=path.name, instances=files))
    canvas.save(folder / "segmentation.jpg")
    (folder / "segmentation.json").write_text(
        json.dumps(
            {
                "method": "SAM 3 text/visual prompts"
                if backend == "sam3"
                else "SAM 2.1 tiny, prompted image inference",
                "device": device,
                "backend": backend,
                "instance_scores": scores,
                "instance_ids": instance_ids,
                "prompts": prompts,
                "images_sha256": hashes,
                "checkpoint_sha256": checkpoint_hash,
                "mask_files": mask_files,
                "source": "https://github.com/facebookresearch/" + ("sam3" if backend == "sam3" else "sam2"),
            },
            indent=2,
        )
        + "\n"
    )


def views_from_prompts(prompts, count):
    """Convert the legacy box annotation format without image-region constants."""
    if "views" in prompts:
        views = prompts["views"]
    else:
        views = []
        for corners in prompts.get("box_top", []):
            corners = np.asarray(corners, float)
            items = [
                {
                    "id": "object",
                    "points": [corners.mean(0).tolist()],
                    "labels": [1],
                    "box": np.r_[corners.min(0) - 5, corners.max(0) + 5].tolist(),
                    "exclude_polygon": corners.tolist(),
                }
            ]
            points = prompts.get("body_points", [])
            if points:
                items.append(
                    {"id": "wearer", "points": points + [corners.mean(0).tolist()], "labels": [1] * len(points) + [0]}
                )
            if prompts.get("bystander_point") is not None:
                item = {"id": "bystander", "points": [prompts["bystander_point"]], "labels": [1]}
                item.update(prompts.get("bystander_prompt", {}))
                items.append(item)
            views.append({"instances": items})
    if len(views) != count:
        raise ValueError("One prompt view is required per sampled image")
    for view in views:
        ids = []
        for item in view["instances"]:
            ids.append(item["id"])
            if item.get("absent", False):
                continue
            points = np.asarray(item.get("points", []))
            labels = np.asarray(item.get("labels", []))
            if points.size and (points.ndim != 2 or points.shape[1] != 2 or labels.shape != (len(points),)):
                raise ValueError("Point prompts require Nx2 pixels and N foreground/background labels")
            if not points.size and "box" not in item:
                raise ValueError("An observed instance needs points or a pixel bounding box")
            if not np.isfinite(points).all() or not np.isin(labels, [0, 1]).all():
                raise ValueError("Invalid SAM prompt values")
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate instance ID in a view")
    return views


def _main_default():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--labels", nargs="+", default=list(DEFAULT_LABELS))
    p.add_argument("--backend", choices=BACKENDS, default="grounded_sam2")
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    detect(
        a.folder,
        a.output,
        labels=tuple(a.labels),
        threshold=a.threshold,
        model_path=a.model,
        backend=a.backend,
        checkpoint=a.checkpoint,
    )


def _main_segment():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument(
        "--images", type=Path, help="Prepare a new folder from an image directory or hash-bound photo selection"
    )
    parser.add_argument("--model", type=Path, default=Path("models/sam2/sam2.1_hiera_tiny.pt"))
    parser.add_argument("--backend", choices=BACKENDS, default="grounded_sam2")
    args = parser.parse_args()
    if args.images:
        from ego_sim.perception.photos import prepare

        prepare(args.images, args.folder)
    segment(args.folder, json.loads(args.prompts.read_text()), args.model, backend=args.backend)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "segment":
        sys.argv.pop(1)
        _main_segment()
    else:
        _main_default()
