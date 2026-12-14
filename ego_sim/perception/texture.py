"""Texture observed geometry from EXIF-oriented photos using integer pixel centers."""

import json
import math

import numpy as np
from PIL import Image


def resize_transform(source_size, target_size):
    """PIL resize in pixel-center coordinates, including the half-pixel shift."""
    sx, sy = np.asarray(target_size, float) / source_size
    return np.array([[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]])


def padded_transform(source_size, model_size):
    """Exact resize pixel centers plus padding used by upstream preprocessing."""
    w, h = source_size
    mw, mh = model_size
    s = min(mw / w, mh / h)
    tw, th = round(w * s), round(h * s)
    A = resize_transform(source_size, (tw, th))
    A[:2, 2] += [(mw - tw) // 2, (mh - th) // 2]
    return A


def source_camera_transform(source_size, camera_size, mode=None):
    """Map source pixels to the calibrated rendering frame."""
    if mode == "resize_pad":
        return padded_transform(source_size, camera_size)
    if mode not in {None, "resize"}:
        raise ValueError("Unknown source pixel preprocessing")
    if mode is None and not np.isclose(source_size[0] / source_size[1], camera_size[0] / camera_size[1]):
        raise ValueError("Declare source_preprocessing when source and camera aspect ratios differ")
    return resize_transform(source_size, camera_size)


def preprocessing_transform(source_size, target_size, backend):
    """Compute the transform for image preprocessing."""
    if backend == "Pi4":
        return resize_transform(source_size, target_size)
    if backend == "MapAnything":
        # Match the pinned load_images -> crop_resize_if_necessary path, which
        # resizes to integer dimensions, then uses an integer centered crop.
        # The upstream camera helper uses a floating scale instead; that matrix
        # is not the exact transform of the RGB pixels after integer rounding.
        scale = max(np.asarray(target_size) / source_size) + 1e-8
        resized = np.floor(np.asarray(source_size) * scale).astype(int)
        transform = resize_transform(source_size, resized)
        transform[:2, 2] -= (resized - target_size) // 2
        return transform
    raise ValueError(f"Unknown preprocessing for {backend}; provide source_to_prediction_pixels")


def input_transforms(run, predictions):
    """Recover the transforms of the input views."""
    rows = json.loads((run / "inputs.json").read_text())
    n, h, w = predictions["img_no_norm"].shape[:3]
    if len(rows) != n:
        raise ValueError("Input manifest and prediction view counts differ")
    if "source_to_prediction_pixels" in predictions:
        transforms = predictions["source_to_prediction_pixels"]
    else:
        info = json.loads((run / "inference.json").read_text())
        backend = info["backend"]
        if (
            backend == "Pi4"
            and info.get("preprocessing", {}).get("resize") != "shared first-image aspect ratio; patch-aligned resize"
        ):
            raise ValueError("Unrecognized legacy Pi4 preprocessing")
        if backend == "MapAnything" and info.get("configuration", {}).get("resize_mode") != "longest_side":
            raise ValueError("Unrecognized legacy MapAnything preprocessing")
        transforms = np.array([preprocessing_transform(row["size"], (w, h), backend) for row in rows])
    transforms = np.asarray(transforms)
    if (
        transforms.shape != (n, 3, 3)
        or not np.isfinite(transforms).all()
        or np.any(np.abs(np.linalg.det(transforms)) < 1e-12)
    ):
        raise ValueError("Invalid source-to-prediction pixel transforms")
    return rows, transforms


def source_views(surface, predictions):
    """Read explicit view IDs, or decode the legacy four-column texture atlas."""
    n, h, w = predictions["img_no_norm"].shape[:3]
    faces = surface["bg_tri"]
    if "bg_texture_view" in surface:
        ids = np.asarray(surface["bg_texture_view"])
    else:
        rows = math.ceil(n / 4)
        if surface["bg_rgb"].shape[:2] != (rows * h, 4 * w):
            raise ValueError("Legacy atlas layout unknown; explicit texture view IDs required")
        uv = surface["bg_uv"][faces]
        columns = np.floor(uv[..., 0] * 4).astype(int)
        tile_rows = np.floor((1 - uv[..., 1]) * rows).astype(int)
        views = tile_rows * 4 + columns
        if not np.all(views == views[:, :1]):
            raise ValueError("A triangle crosses texture source tiles")
        ids = views[:, 0]
    if ids.shape != (len(faces),) or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= n)):
        raise ValueError("Invalid triangle texture view IDs")
    return ids


def retexture(run, predictions, surface, max_image_size=2048, max_atlas_size=8192):
    """Return a new atlas and UVs without changing observed geometry."""
    if max_image_size < 16 or max_atlas_size < 32:
        raise ValueError("Texture image/atlas limits must be at least 16/32 pixels")
    rows, transforms = input_transforms(run, predictions)
    ids = source_views(surface, predictions)
    n = len(rows)
    columns = math.ceil(math.sqrt(n))
    atlas_rows = math.ceil(n / columns)
    gutter = 2
    max_cell_w = max_atlas_size // columns - 2 * gutter
    max_cell_h = max_atlas_size // atlas_rows - 2 * gutter
    if min(max_cell_w, max_cell_h) < 2:
        raise ValueError("Too many views for the texture atlas limit")
    sizes = []
    for row in rows:
        w, h = row["size"]
        scale = min(1.0, max_image_size / max(w, h), max_cell_w / w, max_cell_h / h)
        sizes.append((max(1, int(w * scale)), max(1, int(h * scale))))
    cell_w = max(s[0] for s in sizes) + 2 * gutter
    cell_h = max(s[1] for s in sizes) + 2 * gutter
    atlas = np.zeros((atlas_rows * cell_h, columns * cell_w, 3), np.uint8)
    triangles = surface["bg_xyz"][surface["bg_tri"]]
    uv = np.empty((*triangles.shape[:2], 2))
    for i, (row, size, transform) in enumerate(zip(rows, sizes, transforms, strict=False)):
        with Image.open(run / "images" / row["image"]) as image:
            if list(image.size) != row["size"]:
                raise ValueError(f"Prepared photo size changed: {row['image']}")
            pixels = np.array(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))
        x0, y0 = (i % columns) * cell_w, (i // columns) * cell_h
        padded = np.pad(pixels, ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        atlas[y0 : y0 + padded.shape[0], x0 : x0 + padded.shape[1]] = padded
        selected = np.flatnonzero(ids == i)
        pose, K = predictions["camera_poses"][i], predictions["intrinsics"][i]
        local = (triangles[selected] - pose[:3, 3]) @ pose[:3, :3]
        projected = local @ K.T
        if np.any(projected[..., 2] <= 0):
            raise ValueError("Texture source camera sees a triangle behind it")
        projected /= projected[..., 2:3]
        to_texture = resize_transform(row["size"], size) @ np.linalg.inv(transform)
        tex = projected @ to_texture.T
        tex = tex[..., :2] / tex[..., 2:3]
        if not np.isfinite(tex).all() or np.any(tex < -0.51) or np.any(tex > np.array(size) - 0.49):
            raise ValueError("Texture projection falls outside the source photo")
        uv[selected, :, 0] = (tex[..., 0] + x0 + gutter + 0.5) / atlas.shape[1]
        uv[selected, :, 1] = 1 - (tex[..., 1] + y0 + gutter + 0.5) / atlas.shape[0]
    # Duplicate seam vertices if the input mesh used shared vertices.
    result = dict(
        surface,
        bg_xyz=triangles.reshape(-1, 3),
        bg_tri=np.arange(triangles.size // 3).reshape(-1, 3),
        bg_uv=uv.reshape(-1, 2),
        bg_rgb=atlas,
        bg_texture_view=ids,
    )
    report = {
        "source": "EXIF-oriented original photos",
        "image_sizes": sizes,
        "atlas_size": list(atlas.shape[1::-1]),
        "gutter_pixels": gutter,
        "geometry_changed": False,
        "source_view_choices_changed": False,
        "source_to_prediction_pixels": transforms.tolist(),
        "max_image_size": max_image_size,
        "max_atlas_size": max_atlas_size,
    }
    return result, report


def prediction_masks(prediction, instance_masks, pixel_space="source"):
    """Collect masks in the prediction coordinate system."""
    import cv2

    masks = np.asarray(instance_masks, bool)
    n, h, w = prediction["depth_z"].shape[:3]
    if masks.ndim != 4 or masks.shape[0] != n:
        raise ValueError("Instance masks must have shape [views, instances, height, width]")
    if pixel_space == "prediction":
        if masks.shape[2:] != (h, w):
            raise ValueError("Prediction-space masks have incorrect dimensions")
        return masks.copy()
    if pixel_space != "source":
        raise ValueError("Unknown mask pixel space")
    transforms = prediction.get("source_to_prediction_pixels")
    if transforms is None:
        raise ValueError("Source-to-prediction pixel transforms are required for masks")
    out = np.empty((n, masks.shape[1], h, w), bool)
    for i in range(n):
        for j in range(masks.shape[1]):
            out[i, j] = cv2.warpPerspective(
                masks[i, j].astype(np.uint8), transforms[i], (w, h), flags=cv2.INTER_NEAREST
            ).astype(bool)
    return out
