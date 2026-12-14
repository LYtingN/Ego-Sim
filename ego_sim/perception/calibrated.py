"""Import metric RGB-D and camera poses into the existing photo interchange."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.io import read_json, sha256, write_json


def capture_inputs(cfg, video):
    """Resolve the files required by a calibrated capture."""
    source = Path(video["calibrated_capture"])
    report = read_json(source)
    reference = Path(cfg["photo_reference"]) / "calibration.json"
    photo = read_json(reference)
    if (
        report.get("schema") != "ego_sim.adt_capture_output.v1"
        or report["units"] != "metres"
        or photo["units"] != "metres"
        or report["coordinate_frame"] != photo["coordinate_frame"]
        or photo["source_sha256"].get(str(source.resolve())) != sha256(source)
    ):
        raise ValueError("Calibrated capture must be bound to the same metric photo world")
    if sha256(video["path"]) != report["source_video_sha256"]:
        raise ValueError("Calibrated capture belongs to a different video")
    times = np.asarray([r["t"] for r in report["rows"]])
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Ordered capture timestamps required")
    hashes = {
        **report["source_sha256"],
        **report["code_snapshot_sha256"],
        str(source.resolve()): sha256(source),
        str(reference.resolve()): sha256(reference),
    }
    for row in report["rows"]:
        for key in ["frame", "image"]:
            hashes[str((source.parent / row[key]).resolve())] = row[key + "_sha256"]
    for path, digest in hashes.items():
        if sha256(path) != digest:
            raise ValueError("Calibrated capture evidence changed: " + path)
    return report, hashes


def capture_track(cfg, video, indices, times):
    """Read camera observations for a capture."""
    from ego_sim.geometry.registration import camera_matrix
    from ego_sim.io import read_npz

    report, hashes = capture_inputs(cfg, video)
    folder = Path(video["calibrated_capture"]).parent
    indices = np.asarray(indices)
    if (
        indices.dtype.kind not in "iu"
        or indices.shape != np.asarray(times).shape
        or np.any(indices < 0)
        or np.any(indices >= len(report["rows"]))
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError("Motion frames must index the calibrated source video in order")
    cameras = []
    intrinsics = []
    for index, t in zip(indices, times, strict=False):
        row = report["rows"][int(index)]
        frame = read_npz(folder / row["frame"])
        if abs(row["t"] - t) > 1e-6 or abs(float(frame["t"]) - row["t"]) > 1e-9:
            raise ValueError("Motion and calibrated capture timestamps differ")
        C = frame["camera"]
        R = C[:3, :3]
        if (
            C.shape != (4, 4)
            or not np.isfinite(C).all()
            or not np.allclose(C[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1)
        ):
            raise ValueError("Rigid calibrated camera-to-world poses required")
        cameras.append(C)
        intrinsics.append(camera_matrix(frame["intrinsics"]))
    return dict(
        camera=np.asarray(cameras),
        intrinsics=np.asarray(intrinsics),
        image_size=report["image_size"],
        source_sha256=hashes,
        scope="Publisher calibrated camera observations; not estimated camera accuracy",
    )


def inputs(source):
    """List source dependencies for the calibrated import."""
    cfg = read_json(source)
    metadata = cfg["calibration"]
    if metadata["units"] != "metres" or not metadata["coordinate_frame"] or not metadata["depth_kind"]:
        raise ValueError("Declare metric units, coordinate frame and depth provenance")
    hashes = {str(source.resolve()): sha256(source)}
    frames = []
    for row in cfg["images"]:
        item = row["calibration"]
        path = (source.resolve().parent / item["source"]).resolve()
        if sha256(path) != item["sha256"]:
            raise ValueError("Calibrated frame changed: " + str(path))
        frames.append(path)
        hashes[str(path)] = item["sha256"]
    for item in metadata.get("evidence", []):
        path = (source.resolve().parent / item["source"]).resolve()
        if sha256(path) != item["sha256"]:
            raise ValueError("Calibration evidence changed: " + str(path))
        hashes[str(path)] = item["sha256"]
    return metadata, frames, hashes


def pointmap(depth, camera, intrinsic):
    """Recover camera-space points from calibrated measurements."""
    y, x = np.indices(depth.shape)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(intrinsic).T
    return (rays * depth[..., None]) @ camera[:3, :3].T + camera[:3, 3]


def import_views(source, output, profile):
    """Import selected calibrated views."""
    from ego_sim.perception.photos import prepare, validate_predictions

    metadata, frames, hashes = inputs(source)
    rows = prepare(source, output, profile)
    fields = {
        key: [] for key in ["pts3d", "depth_z", "mask", "camera_poses", "intrinsics", "img_no_norm", "gravity_world"]
    }
    excluded_ids = metadata.get("exclude_instance_ids", [])
    for row, path in zip(rows, frames, strict=False):
        with np.load(path, allow_pickle=False) as frame:
            depth = frame["depth_z"]
            camera = frame["camera"]
            K = frame["intrinsics"]
            gravity = frame["gravity_world"]
            rgb = np.asarray(Image.open(output / "images" / row["image"]).convert("RGB")) / 255.0
            if depth.shape != rgb.shape[:2] or camera.shape != (4, 4) or K.shape != (3, 3):
                raise ValueError("Calibrated depth, RGB and camera dimensions must agree")
            if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1e-6:
                raise ValueError("A finite nonzero world gravity vector is required")
            valid = np.isfinite(depth) & (depth > 0)
            if excluded_ids:
                labels = frame["instance_labels"]
                if labels.shape != depth.shape:
                    raise ValueError("Instance labels must match source pixels")
                valid &= ~np.isin(labels, excluded_ids)
            values = dict(
                pts3d=pointmap(depth, camera, K),
                depth_z=depth[..., None],
                mask=valid[..., None],
                camera_poses=camera,
                intrinsics=K,
                img_no_norm=rgb,
                gravity_world=gravity,
            )
            for key, value in values.items():
                fields[key].append(value)
    pred = {k: np.asarray(v) for k, v in fields.items()}
    if not np.allclose(pred["gravity_world"], pred["gravity_world"][0], atol=1e-5):
        raise ValueError("Calibrated views must share one world gravity frame")
    pred["source_to_prediction_pixels"] = np.broadcast_to(np.eye(3), (len(rows), 3, 3)).copy()
    validation = validate_predictions(pred, len(rows))
    if any(not row["pointmap_matches_pinhole_within_2px_p95"] for row in validation["views"]):
        raise ValueError("Calibrated pointmaps must match source pinhole pixels")
    if inputs(source)[2] != hashes:
        raise ValueError("Calibration changed during import")
    np.savez_compressed(output / "predictions.npz", **pred)
    write_json(
        output / "calibration.json",
        dict(metadata, source_sha256=hashes, gravity_world=pred["gravity_world"][0].tolist(), inference_executed=False),
    )
    write_json(
        output / "inference.json",
        dict(
            status="complete",
            backend="Calibrated RGB-D",
            validation=validation,
            scope="Imported metric geometry; no camera or depth estimation",
            source_sha256=hashes,
        ),
    )


def world_transform(pred):
    """Transform calibrated measurements into the scene frame."""
    world = np.eye(4)
    if "gravity_world" not in pred:
        world[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
        return world
    gravity = np.asarray(pred["gravity_world"])
    if (
        gravity.ndim != 2
        or gravity.shape[1] != 3
        or not len(gravity)
        or not np.isfinite(gravity).all()
        or np.linalg.norm(gravity[0]) < 1e-6
        or not np.allclose(gravity, gravity[0], atol=1e-5)
    ):
        raise ValueError("One world gravity direction required")
    up = -gravity[0] / np.linalg.norm(gravity[0])
    axis = np.eye(3)[np.argmin(np.abs(up))]
    right = axis - np.dot(axis, up) * up
    right /= np.linalg.norm(right)
    world[:3, :3] = np.stack([right, np.cross(up, right), up])
    return world


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--profile", required=True, type=Path)
    a = p.parse_args()
    import_views(a.images, a.output, a.profile)
