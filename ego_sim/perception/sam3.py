"""Optional SAM 3 adapters; model code and weights are installed separately."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from ego_sim.io import read_npz, sha256
from ego_sim.io import write_json_atomic as write_json


def numpy(value):
    """Detach model output and convert it to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        # NumPy has no native bfloat16 dtype; preserve other tensor dtypes.
        if str(getattr(value, "dtype", None)) == "torch.bfloat16":
            value = value.float()
        return value.numpy()
    return np.asarray(value)


class ImagePredictor:
    """Keep source-pixel SAM point/box semantics for existing occlusion callers."""

    def __init__(self, checkpoint, device, threshold=0.25):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if not Path(checkpoint).is_file():
            raise FileNotFoundError("SAM 3 requires a local checkpoint; download it before inference")
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint), device=device, load_from_HF=False, enable_inst_interactivity=True
        )
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=threshold)
        self.state = None

    def set_image(self, rgb):
        # The upstream numpy path expects CHW; PIL makes HWC semantics explicit.
        image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.asarray(rgb))
        self.state = self.processor.set_image(image.convert("RGB"))

    def predict(self, **kwargs):
        if self.state is None:
            raise ValueError("Set the image before predicting")
        return self.model.predict_inst(self.state, **kwargs)

    def text(self, label):
        if self.state is None:
            raise ValueError("Set the image before prompting")
        self.processor.reset_all_prompts(self.state)
        result = self.processor.set_text_prompt(prompt=label, state=self.state)
        masks = numpy(result["masks"])
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        boxes, scores = numpy(result["boxes"]), numpy(result["scores"]).reshape(-1)
        if masks.ndim != 3 or boxes.shape != (len(masks), 4) or scores.shape != (len(masks),):
            raise ValueError("Unexpected SAM 3 image output shapes")
        if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
            raise ValueError("Nonfinite SAM 3 detections")
        return masks.astype(bool), boxes, scores


def detect(folder, output, labels, threshold, checkpoint, device):
    """Preserve text detections and their exact masks, bound to images/weights."""
    paths = sorted((folder / "images").glob("*.png"))
    if not paths or not labels or len(set(labels)) != len(labels):
        raise ValueError("Provide source images and unique labels")
    hashes = [sha256(p) for p in paths]
    checkpoint_hash = sha256(checkpoint)
    predictor = ImagePredictor(checkpoint, device, threshold)
    views, raw, arrays, sizes = [], [], {}, []
    previous, serial = {}, 0
    for i, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        sizes.append(list(image.size))
        if sizes[-1] != sizes[0]:
            raise ValueError("Segmentation batches must share source-image dimensions")
        predictor.set_image(image)
        detections, items, current, masks = [], [], {}, []
        for label in labels:
            found, boxes, scores = predictor.text(label)
            if found.shape[1:] != (image.height, image.width):
                raise ValueError("SAM 3 masks must use source-image pixels")
            old = [(key, val) for key, val in previous.items() if val["label"] == label]
            assignments = {}
            if len(boxes) and old:
                a = (boxes[:, :2] + boxes[:, 2:]) / 2
                b = np.array([(np.array(v["box"][:2]) + v["box"][2:]) / 2 for _, v in old])
                cost = np.linalg.norm((a[:, None] - b[None]) / image.size, axis=-1)
                rows, cols = linear_sum_assignment(cost)
                assignments = {int(r): old[c][0] for r, c in zip(rows, cols, strict=False) if cost[r, c] < 0.6}
            for j, (mask, box, score) in enumerate(zip(found, boxes, scores, strict=False)):
                identity = assignments.get(j)
                if identity is None:
                    identity = f"{label}_{serial}"
                    serial += 1
                index = len(masks)
                masks.append(mask)
                detection = dict(
                    label=label, grounded_phrase=label, box=box.tolist(), score=float(score), mask_index=index
                )
                current[identity] = detection
                detections.append(detection)
                items.append(
                    dict(
                        id=identity,
                        label=label,
                        box=box.tolist(),
                        detection_score=float(score),
                        prompt_source="SAM 3 text",
                        sam3_mask_index=index,
                    )
                )
        arrays[f"masks_{i}"] = np.stack(masks) if masks else np.zeros((0, image.height, image.width), bool)
        previous = current
        views.append(dict(instances=items))
        raw.append(detections)
    if hashes != [sha256(p) for p in paths] or sha256(checkpoint) != checkpoint_hash:
        raise ValueError("SAM 3 inputs changed during detection")
    mask_path = folder / "detection_masks.npz"
    np.savez_compressed(mask_path, **arrays)
    record = dict(
        image_size=sizes[0],
        image_sha256=hashes,
        views=views,
        raw_detections=raw,
        backend="sam3",
        method="SAM 3 text; image-space category/center matching",
        labels=list(labels),
        threshold=threshold,
        device=device,
        model="facebook/sam3",
        checkpoint_sha256=checkpoint_hash,
        exclusion_dilation_px=3,
        manual_corrections=False,
        detection_masks=dict(path=mask_path.name, sha256=sha256(mask_path)),
        instance_identity="unverified across views",
    )
    write_json(output, record)
    return record


def detection_masks(folder, prompts, checkpoint, hashes):
    """A cached text mask cannot survive a changed image, model or visual prompt."""
    if "detection_masks" not in prompts:
        return None
    if prompts.get("backend") != "sam3" or prompts.get("image_sha256") != hashes:
        raise ValueError("SAM 3 detection masks belong to different images or backend")
    if prompts.get("checkpoint_sha256") != sha256(checkpoint):
        raise ValueError("SAM 3 detection checkpoint changed")
    binding = prompts["detection_masks"]
    path = (folder / binding["path"]).resolve()
    if not path.is_relative_to(folder.resolve()) or sha256(path) != binding["sha256"]:
        raise ValueError("SAM 3 detection masks changed or escaped their folder")
    return read_npz(path)


def video_predictor(checkpoint, device):
    """Create the configured SAM 3 video predictor."""
    if device != "cuda":
        raise ValueError("SAM 3 video inference requires device=cuda")
    if not Path(checkpoint).is_file():
        raise FileNotFoundError("SAM 3 requires a local checkpoint")
    # Single-process class: no multi-GPU worker, process group or localhost port.
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor

    return Sam3VideoPredictor(checkpoint_path=str(checkpoint))


def track(predictor, images, count, seed_index, seed_mask, text):
    """Condition one tracker identity on the seed selected by text/visual prompts."""
    if not 0 <= seed_index < count or not np.asarray(seed_mask).any():
        raise ValueError("Video tracking requires a nonempty seed at a valid frame")
    response = predictor.handle_request(
        dict(type="start_session", resource_path=str(images), offload_video_to_cpu=True, offload_state_to_cpu=True)
    )
    session = response["session_id"]
    try:
        identity = 1
        response = predictor.handle_request(
            dict(
                type="add_mask",
                session_id=session,
                frame_index=seed_index,
                obj_id=identity,
                mask=np.asarray(seed_mask, bool),
            )
        )

        def unpack(result):
            ids = numpy(result["out_obj_ids"]).tolist()
            masks = numpy(result["out_binary_masks"])
            if masks.shape != (len(ids), *seed_mask.shape) or len(ids) != len(set(ids)):
                raise ValueError("Unexpected SAM 3 video mask shape or duplicate identity")
            return ids, masks.astype(bool)

        ids, masks = unpack(response["outputs"])
        if identity not in ids or not (masks[ids.index(identity)] & seed_mask).any():
            raise ValueError("SAM 3 did not initialize the requested seed identity")
        selected = ids.index(identity)
        result = np.zeros((count, *seed_mask.shape), bool)
        result[seed_index] = masks[selected]
        seen = {seed_index}
        for response in predictor.handle_stream_request(
            dict(
                type="propagate_in_video",
                session_id=session,
                propagation_direction="both",
                start_frame_index=seed_index,
            )
        ):
            index = response["frame_index"]
            if not isinstance(index, int) or not 0 <= index < count:
                raise ValueError("SAM 3 video returned an invalid frame index")
            ids, masks = unpack(response["outputs"])
            # An absent instance stays missing; never switch to a different ID.
            result[index] = masks[ids.index(identity)] if identity in ids else False
            seen.add(index)
        if seen != set(range(count)):
            raise ValueError("SAM 3 video propagation did not cover every sampled frame")
        return result
    finally:
        predictor.handle_request(dict(type="close_session", session_id=session))
