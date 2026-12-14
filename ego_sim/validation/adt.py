"""Decode calibrated ADT RGB/depth/poses without inventing MANO or scene geometry."""

import argparse
import os
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.io import read_json, read_npz, sha256, write_json


def object_tracks(frames, objects, world, times):
    """Load annotated object motion for the capture."""
    from ego_sim.motion.filtering import pose_interpolation

    source_t = np.asarray([float(f["t"]) for f in frames])
    tracks = {}
    for item in objects:
        poses = []
        for frame in frames:
            indices = np.flatnonzero(frame["object_ids"] == item["instance_id"])
            if len(indices) != 1:
                raise ValueError("One annotated object instance required per frame")
            pose = frame["object_poses"][indices[0]]
            R = pose[:3, :3]
            if (
                not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(R), 1)
            ):
                raise ValueError("Object motion requires finite rigid annotated poses")
            poses.append(world @ pose)
        tracks[item["name"]] = pose_interpolation(source_t, poses, times)
    return tracks


def object_scene(request, output):
    """Construct the scene with the supplied object meshes."""
    import trimesh

    from ego_sim import io
    from ego_sim.geometry import mesh
    from ego_sim.io import EPISODE_REFERENCES, clone_episode, replace_episode
    from ego_sim.motion import filtering
    from ego_sim.perception import calibrated
    from ego_sim.validation.assembly import ignore_masks
    from ego_sim.validation.hot3d import snapshot_code

    cfg = read_json(request)

    def resolve(p):
        return (request.resolve().parent / p).resolve()

    capture = resolve(cfg["capture"])
    base = resolve(cfg["baseline_scene"])
    identity = cfg["episode"]
    report, hashes = calibrated.capture_inputs(
        dict(photo_reference=str(resolve(cfg["photo_reference"]))),
        dict(path=str(capture / "source.mp4"), calibrated_capture=str(capture / "capture.json")),
    )
    params = read_json(base / "parameters.json")
    world = np.asarray(params["world_from_photo"])
    if params.get("source_sha256", {}).get(str(capture / "capture.json")) != sha256(capture / "capture.json"):
        raise ValueError("Baseline motion must be bound to this calibrated capture")
    frames = [read_npz(capture / row["frame"]) for row in report["rows"]]
    if not np.allclose(
        world, calibrated.world_transform(dict(gravity_world=np.asarray([f["gravity_world"] for f in frames])))
    ):
        raise ValueError("Object annotations and baseline must use the same calibrated world transform")
    src = base / identity / "mjlab"
    data = read_npz(src / "episode.npz")
    objects = cfg["objects"]
    names = [o["name"] for o in objects]
    ids = [o["instance_id"] for o in objects]
    if (
        len(names) != len(set(names))
        or len(ids) != len(set(ids))
        or names.count("object") != 1
        or any(
            not n or Path(n).name != n or n in {".", "..", "head"} or n.startswith(("left_", "right_")) for n in names
        )
    ):
        raise ValueError("Declare unique safe object names and exactly one main object")
    if any((src / n).exists() for n in ["task-trajectory.npz", "hand-object-trajectory.npz"]):
        raise ValueError("Cannot replace objects beneath a derived task/contact reference")
    tracks = object_tracks(frames, objects, world, data["t"])
    hashes.update(params.get("source_sha256", {}))
    hashes.update(
        {
            str(p.resolve()): sha256(p)
            for p in [
                request,
                base / "parameters.json",
                src / "scene.json",
                src / "episode.npz",
                *[src / n for n in EPISODE_REFERENCES if (src / n).exists()],
            ]
        }
    )
    selected = cfg["frames"]
    if (
        len(selected) < 2
        or len(set(selected)) != len(selected)
        or any(type(i) is not int or not 0 <= i < len(frames) for i in selected)
    ):
        raise ValueError("Select distinct supported object fitting frames")
    masks = []
    rgb = []
    for i in selected:
        paths = [resolve(p) for p in cfg.get("texture_exclude", {}).get(str(i), [])]
        hashes.update({str(p): sha256(p) for p in paths})
        masks.append(~ignore_masks(paths, frames[i]["depth_z"].shape))
        rgb.append(np.asarray(Image.open(capture / report["rows"][i]["image"]).convert("RGB")) / 255.0)
    for p, digest in hashes.items():
        if sha256(p) != digest:
            raise ValueError("Object source changed: " + p)
    output.mkdir(parents=True, exist_ok=False)
    (output / "assets").mkdir()
    (output / "masks").mkdir()
    hashes.update(
        snapshot_code(
            [__file__, io.__file__, mesh.__file__, calibrated.__file__, filtering.__file__], output / "source-snapshot"
        )
    )
    rows = []
    for item in objects:
        name = item["name"]
        pred = {k: [] for k in ["pts3d", "depth_z", "mask", "camera_poses", "intrinsics"]}
        for i in selected:
            frame = frames[i]
            j = int(np.flatnonzero(frame["object_ids"] == item["instance_id"])[0])
            camera = np.linalg.inv(frame["object_poses"][j]) @ frame["camera"]
            depth = frame["depth_z"]
            valid = (frame["instance_labels"] == item["instance_id"]) & np.isfinite(depth) & (depth > 0)
            values = dict(
                pts3d=calibrated.pointmap(depth, camera, frame["intrinsics"]),
                depth_z=depth[..., None],
                mask=valid[..., None],
                camera_poses=camera,
                intrinsics=frame["intrinsics"],
            )
            for k, v in values.items():
                pred[k].append(v)
        pred = {k: np.asarray(v) for k, v in pred.items()}
        pred.update(img_no_norm=np.asarray(rgb), texture_mask=np.asarray(masks))
        surface, details = mesh.make_dense_mesh(pred, **cfg["fusion"])
        asset = output / "assets" / f"{name}.glb"
        visual = trimesh.visual.texture.TextureVisuals(uv=surface["bg_uv"], image=Image.fromarray(surface["bg_rgb"]))
        trimesh.Trimesh(surface["bg_xyz"], surface["bg_tri"], visual=visual, process=False).export(asset)
        for i in cfg["observation_frames"]:
            Image.fromarray((frames[i]["instance_labels"] == item["instance_id"]).astype("uint8") * 255).save(
                output / "masks" / f"{name}-{i:06d}.png"
            )
        rows.append(
            dict(
                name=name, instance_id=item["instance_id"], asset=str(asset.resolve()), sha256=sha256(asset), **details
            )
        )
        print(f"{name}: {details['surface_triangles']} observed triangles", flush=True)
    dest = output / "scene" / identity / "mjlab"
    model = clone_episode(src, dest)
    for name, poses in tracks.items():
        key = "object" if name == "object" else "object_pose_" + name
        if name != "object" and key in data:
            raise ValueError("Cannot overwrite an existing moving trajectory")
        data[key] = poses
    data["object_observed"] = np.min(np.abs(data["t"][:, None] - np.asarray([f["t"] for f in frames])), axis=1) < 1e-8
    data["object_state"] = np.where(data["object_observed"], "publisher_pose_annotation", "interpolated_annotation")
    replace_episode(dest, data)
    model["object_motion"] = "publisher_pose_annotation; interpolation between captures"
    model.setdefault("provenance", {})["adt_objects"] = dict(
        request_sha256=sha256(request),
        metric_scale_measured=True,
        geometry=report["depth_kind"],
        camera_and_hand_reference_preserved=True,
        dynamic_grasp=False,
    )
    write_json(dest / "scene.json", model)
    write_json(
        output / "scene/parameters.json",
        dict(
            params,
            source_sha256=hashes,
            episodes=[
                dict(
                    id=identity,
                    scene=str((dest / "scene.json").resolve()),
                    trajectory_sha256=sha256(dest / "episode.npz"),
                )
            ],
        ),
    )
    write_json(
        output / "objects.json",
        dict(
            objects=rows,
            source_sha256=hashes,
            scope=(
                "Publisher depth/pose annotations; observed surfaces "
                "only. Collision completion is a separate assembly "
                "step."
            ),
            reconstruction_accepted=False,
        ),
    )
    return dict(objects=len(rows), scene=str((output / "scene").resolve()))


def photo_selection(request, output):
    """Select calibrated images for reconstruction."""
    cfg = read_json(request)
    capture = (request.resolve().parent / cfg["capture"]).resolve()
    report = read_json(capture / "capture.json")
    if report["schema"] != "ego_sim.adt_capture_output.v1":
        raise ValueError("Completed ADT capture required")
    indices = cfg["frames"]
    if (
        len(indices) < 2
        or len(set(indices)) != len(indices)
        or any(type(i) is not int or not 0 <= i < len(report["rows"]) for i in indices)
    ):
        raise ValueError("Select at least two distinct available capture frames")
    excluded = cfg.get("exclude_instance_ids", [])
    if any(str(i) not in report["instances"] for i in excluded):
        raise ValueError("Unknown excluded instance")
    sources = {
        **report["source_sha256"],
        **report["code_snapshot_sha256"],
        str(capture / "capture.json"): sha256(capture / "capture.json"),
    }
    sources[str(request.resolve())] = sha256(request)
    for path, digest in sources.items():
        if sha256(path) != digest:
            raise ValueError("Capture evidence changed: " + path)

    def binding(path, digest):
        if sha256(path) != digest:
            raise ValueError("Capture frame changed: " + str(path))
        return dict(source=os.path.relpath(path, output.resolve().parent), sha256=digest)

    images = []
    for i in indices:
        row = report["rows"][i]
        item = binding(capture / row["image"], row["image_sha256"])
        item["calibration"] = binding(capture / row["frame"], row["frame_sha256"])
        images.append(item)
    if output.exists():
        raise FileExistsError("Use a fresh calibrated photo selection")
    write_json(
        output,
        dict(
            schema="ego_sim.photo_inputs.v1",
            images=images,
            calibration=dict(
                units=report["units"],
                coordinate_frame=report["coordinate_frame"],
                depth_kind=report["depth_kind"],
                exclude_instance_ids=excluded,
                evidence=[binding(Path(p), h) for p, h in sources.items()],
            ),
        ),
    )
    return dict(images=len(images), output=str(output))


def decode(request, output):
    """Decode the requested ADT observations."""
    import av
    from projectaria_tools.core import calibration
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects.adt import (
        AriaDigitalTwinDataPathsProvider,
        AriaDigitalTwinDataProvider,
        AriaDigitalTwinSkeletonProvider,
    )

    from ego_sim import io
    from ego_sim.validation.hot3d import snapshot_code

    cfg = read_json(request)
    if cfg.get("schema") != "ego_sim.adt_capture.v1":
        raise ValueError("Expected ADT capture request")
    source = (request.resolve().parent / cfg["sequence"]).resolve()
    size = cfg["size"]
    focal = float(cfg["focal_px"])
    stride = cfg.get("stride", 1)
    if not isinstance(size, int) or size < 2 or not np.isfinite(focal) or focal <= 0:
        raise ValueError("Positive image size and pinhole focal length required")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("Positive integer stride required")
    provider = AriaDigitalTwinDataProvider(AriaDigitalTwinDataPathsProvider(str(source)).get_datapaths())
    stream = StreamId("214-1")
    timestamps = np.asarray(provider.get_aria_device_capture_timestamps_ns(stream), np.int64)
    if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Ordered RGB capture times required")
    raw = provider.get_aria_camera_calibration(stream)
    linear = calibration.get_linear_camera_calibration(
        size, size, focal, "camera-rgb", raw.get_transform_device_camera()
    )
    upright = calibration.rotate_camera_calib_cw90deg(linear)
    K = np.eye(3)
    K[0, 0], K[1, 1] = upright.get_focal_lengths()
    K[:2, 2] = upright.get_principal_point()
    extrinsic = upright.get_transform_device_camera().to_matrix()
    instances = read_json(source / "instances.json")
    objects = [int(k) for k, v in instances.items() if v["instance_type"] == "object"]
    associations = read_json(source / "skeleton_aria_association.json")["SkeletonMetadata"]
    serial = read_json(source / "metadata.json")["serial"]
    wearers = [r for r in associations if r["AssociatedDeviceSerial"] == serial]
    if len(wearers) != 1:
        raise ValueError("One source skeleton associated with this device required")
    skeleton = int(wearers[0]["SkeletonId"])
    files = [
        source / n
        for n in [
            "video.vrs",
            "depth_images.vrs",
            "segmentations.vrs",
            "aria_trajectory.csv",
            "scene_objects.csv",
            "3d_bounding_box.csv",
            "instances.json",
            "metadata.json",
            "skeleton_aria_association.json",
            wearers[0]["SkeletonName"] + ".json",
        ]
    ] + [request.resolve()]
    hashes = {str(p): sha256(p) for p in files}
    output.mkdir(parents=True, exist_ok=False)
    code = snapshot_code([__file__, io.__file__], output / "source-snapshot")
    for name in ["frames", "images"]:
        (output / name).mkdir()
    write_json(output / "request.json", cfg)
    lower, upper = provider.get_start_time_ns(), provider.get_end_time_ns()
    tolerance = int(np.median(np.diff(timestamps)) / 2)
    rows = []
    skipped = []
    origin = None
    container = av.open(str(output / "source.mp4"), "w")
    video = container.add_stream("libx264", rate=Fraction(1_000_000_000, int(np.median(np.diff(timestamps)) * stride)))
    video.width = video.height = size
    video.pix_fmt = "yuv420p"
    video.time_base = Fraction(1, 1_000_000)
    video.codec_context.time_base = video.time_base
    try:
        for index in range(0, len(timestamps), stride):
            stamp = int(timestamps[index])
            if not lower <= stamp <= upper:
                skipped.append(dict(source_frame=index, reason="outside_ground_truth_bounds"))
                continue
            values = dict(
                rgb=provider.get_aria_image_by_timestamp_ns(stamp, stream),
                pose=provider.get_aria_3d_pose_by_timestamp_ns(stamp),
                depth=provider.get_depth_image_by_timestamp_ns(stamp, stream),
                labels=provider.get_segmentation_image_by_timestamp_ns(stamp, stream),
                objects=provider.get_object_3d_boundingboxes_by_timestamp_ns(stamp),
                skeleton=provider.get_skeleton_by_timestamp_ns(stamp, skeleton),
            )
            if not all(v.is_valid() and abs(v.dt_ns()) <= tolerance for v in values.values()):
                skipped.append(dict(source_frame=index, reason="missing_or_unsynchronized_annotation"))
                continue
            if origin is None:
                origin = stamp
            t = (stamp - origin) / 1e9
            rgb = calibration.distort_by_calibration(values["rgb"].data().to_numpy_array(), linear, raw)
            rgb = np.rot90(rgb, -1).copy()
            depth = calibration.distort_depth_by_calibration(values["depth"].data().to_numpy_array(), linear, raw)
            depth = np.rot90(depth, -1).astype("float32") / 1000
            labels = calibration.distort_label_by_calibration(values["labels"].data().to_numpy_array(), linear, raw)
            labels = np.rot90(labels, -1).copy()
            pose = values["pose"].data()
            camera = pose.transform_scene_device.to_matrix() @ extrinsic
            boxes = values["objects"].data()
            object_poses = np.full((len(objects), 4, 4), np.nan)
            bounds = np.full((len(objects), 6), np.nan)
            for j, identity in enumerate(objects):
                if identity in boxes:
                    object_poses[j] = boxes[identity].transform_scene_object.to_matrix()
                    bounds[j] = boxes[identity].aabb
            frame = output / "frames" / f"{len(rows):06d}.npz"
            image = output / "images" / f"{len(rows):06d}.jpg"
            np.savez_compressed(
                frame,
                t=t,
                source_timestamp_ns=stamp,
                source_frame=index,
                camera=camera,
                intrinsics=K,
                depth_z=depth,
                instance_labels=labels,
                joints_world=values["skeleton"].data().joints,
                object_ids=np.asarray(objects, np.int64),
                object_poses=object_poses,
                object_bounds_local=bounds,
                gravity_world=pose.gravity_world,
            )
            Image.fromarray(rgb).save(image, quality=95)
            encoded = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            encoded.pts = round(t * 1_000_000)
            encoded.time_base = video.time_base
            for packet in video.encode(encoded):
                container.mux(packet)
            rows.append(
                dict(
                    source_frame=index,
                    t=t,
                    source_timestamp_ns=stamp,
                    annotation_dt_ns={k: int(v.dt_ns()) for k, v in values.items()},
                    frame=str(frame.relative_to(output)),
                    frame_sha256=sha256(frame),
                    image=str(image.relative_to(output)),
                    image_sha256=sha256(image),
                )
            )
        for packet in video.encode():
            container.mux(packet)
    finally:
        container.close()
    if len(rows) < 2:
        raise ValueError("Insufficient synchronized frames")
    if hashes != {str(p): sha256(p) for p in files}:
        raise ValueError("Source changed during capture import")
    report = dict(
        schema="ego_sim.adt_capture_output.v1",
        source_sequence=source.name,
        source_time_origin_ns=origin,
        source_sha256=hashes,
        code_snapshot_sha256=code,
        projectaria_tools_version=version("projectaria-tools"),
        rows=rows,
        skipped=skipped,
        image_size=[size, size],
        intrinsics=K.tolist(),
        source_video_sha256=sha256(output / "source.mp4"),
        skeleton_id=skeleton,
        joint_labels=AriaDigitalTwinSkeletonProvider.get_joint_labels(),
        instances=instances,
        coordinate_frame="ADT scene",
        units="metres",
        time_axis="seconds from first exported RGB capture",
        image_model="clockwise upright rectified pinhole",
        depth_kind="publisher ground truth, not sensor depth",
        depth_body_occlusion="absent; exclude visible people before RGB texture fusion",
        hand_geometry="51-joint body skeleton; no MANO surfaces or fingertip labels",
        reconstruction_accepted=False,
        scope="Calibrated input adapter; no reconstruction or contact fitting",
    )
    write_json(output / "capture.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    schema = read_json(a.request).get("schema")
    if schema == "ego_sim.adt_photos.v1":
        print(photo_selection(a.request, a.output))
    elif schema == "ego_sim.adt_objects.v1":
        print(object_scene(a.request, a.output))
    else:
        result = decode(a.request, a.output)
        print(f"Decoded {len(result['rows'])} frames; skipped {len(result['skipped'])}; no reconstruction acceptance")
