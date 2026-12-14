"""Import synchronized capture cameras and hands; room geometry is a separate stage."""

import argparse
import inspect
import tarfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.geometry.scan import colored_surface as triangle_surface
from ego_sim.io import read_json, sha256, write_json


def matched_indices(source, query, tolerance_ns=10000):
    """Match observation indices across input streams."""
    source = np.asarray(source, np.int64)
    query = np.asarray(query, np.int64)
    if source.ndim != 1 or query.ndim != 1 or not len(source) or np.any(np.diff(source) <= 0):
        raise ValueError("Source timestamps must strictly increase")
    if tolerance_ns < 0:
        raise ValueError("Negative timestamp tolerance")
    upper = np.searchsorted(source, query).clip(0, len(source) - 1)
    lower = (upper - 1).clip(0, len(source) - 1)
    index = np.where(np.abs(source[lower] - query) <= np.abs(source[upper] - query), lower, upper)
    valid = np.abs(source[index] - query) <= tolerance_ns
    return index, valid


def pose_rows(path):
    """Read the available pose samples."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line and not line.startswith("#")]
    stamps = np.asarray([int(Path(r[0]).stem) for r in rows], np.int64)
    values = np.asarray([r[1:] for r in rows], float)
    if values.shape != (len(rows), 7) or not np.isfinite(values).all():
        raise ValueError("Finite camera poses required")
    if not np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1, atol=1e-5):
        raise ValueError("Camera quaternions must be normalized")
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, 3] = values[:, :3]
    poses[:, :3, :3] = Rotation.from_quat(values[:, 3:]).as_matrix()
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Camera timestamps must strictly increase")
    return stamps, poses


def sensor_from_body(calibration, camera):
    """Resolve the sensor transform in body coordinates."""
    if camera not in ["cam0", "cam1", "cam2", "cam3"]:
        raise ValueError("Unknown physical camera")
    pose = np.asarray(calibration["cam0"]["T_c_b"], float)
    for i in range(1, int(camera[-1]) + 1):
        pose = np.asarray(calibration[f"cam{i}"]["T_cn_cnm1"]) @ pose
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(pose[:3, :3]) < 0
    ):
        raise ValueError("Expected rigid sensor extrinsics")
    return pose


def register_hand(joints, vertices, rotation, camera, sensor_from_virtual):
    """Register hand observations in the capture frame."""
    local = joints @ sensor_from_virtual[:3, :3].T + sensor_from_virtual[:3, 3]
    transform = camera @ sensor_from_virtual
    return (
        joints @ transform[:3, :3].T + transform[:3, 3],
        vertices @ transform[:3, :3].T + transform[:3, 3],
        transform[:3, :3] @ rotation,
        local,
    )


def colored_surface(path):
    """Build a colored surface from calibrated measurements."""
    from plyfile import PlyData

    mesh = PlyData.read(str(path))
    v = mesh["vertex"]
    xyz = np.column_stack([v[k] for k in ["x", "y", "z"]])
    colors = np.column_stack([v[k] for k in ["red", "green", "blue"]])
    faces = np.stack(mesh["face"]["vertex_indices"])
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.isfinite(xyz).all()
        or faces.min() < 0
        or faces.max() >= len(xyz)
    ):
        raise ValueError("Finite colored triangle mesh required")
    unused = len(xyz) - len(np.unique(faces))
    if unused:
        raise ValueError(
            f"Mixed mesh/point-cloud input: {unused}/{len(xyz)} "
            "vertices have no surface faces; inspect "
            "geometry semantics before importing a room"
        )
    return triangle_surface(xyz, faces, colors / 255.0)


def import_capture(request, output):
    """Import the synchronized public capture."""
    import av
    import h5py

    from ego_sim.motion.hands import JOINT_NAMES, MANO_NAMES, SIDES, palm_frames, quaternions
    from ego_sim.validation.hot3d import snapshot_code
    from ego_sim.workflow.bootstrap import inspection_view

    cfg = read_json(request)
    base = request.resolve().parent
    if cfg.get("schema") != "ego_sim.xperience_capture.v1":
        raise ValueError("Expected Xperience capture request")
    mapping = (base / cfg["mapping"]).resolve()
    mocap = (base / cfg["mocap"]).resolve()
    camera = cfg["camera"]
    a, b = read_json(mapping / "metadata.json"), read_json(mocap / "metadata.json")
    calibration = read_json(mapping / "calibration.json")
    alignment = calibration["alignment"]
    if (
        a["capture_uuid"] != b["capture_uuid"]
        or not alignment["registered_to_shared_world"]
        or alignment["world_frame"] != "slam_metric"
        or alignment["up_axis"] != "+Z"
    ):
        raise ValueError("Mapping and motion must share one declared SLAM capture frame")
    lens = calibration["cameras"][camera]
    K = np.asarray(lens["K"], float)
    size = (lens["width"], lens["height"])
    if (
        lens["camera_model"] != "pinhole"
        or lens["distortion_model"] != "none"
        or lens["D"]
        or K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or abs(K[0, 1]) > 1e-8
        or lens["extrinsics"]["convention"] != "camera_to_world"
    ):
        raise ValueError("Rectified calibrated cameras required")
    poses = mapping / lens["extrinsics"]["poses"]
    stamps, cameras = pose_rows(poses)
    interval = np.asarray(cfg["interval_s"], float)
    if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] >= interval[1]:
        raise ValueError("Ordered finite interval required")
    elapsed = (stamps - stamps[0]) / 1e9
    selected = np.flatnonzero((elapsed >= interval[0]) & (elapsed <= interval[1]))
    if len(selected) < 2:
        raise ValueError("Select at least two captured images")
    source_paths = [
        request.resolve(),
        mapping / "metadata.json",
        mapping / "calibration.json",
        poses,
        mapping / "rgb.tar",
        mocap / "metadata.json",
        mocap / "calibration.json",
        mocap / "poses/f_slam.txt",
        mocap / "full_body_mocap.hdf5",
        mocap / "hand_mocap_opt.hdf5",
    ]
    sources = {str(p): sha256(p) for p in source_paths}
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    folder = scene / "clip/mjlab"
    folder.mkdir(parents=True)
    images = folder.parent / "capture/images"
    images.mkdir(parents=True)
    t = (stamps[selected] - stamps[selected[0]]) / 1e9
    C = cameras[selected]
    n = len(t)
    joints = np.full((n, 2, 21, 3), np.nan)
    vertices = np.full((n, 2, 778, 3), np.nan)
    camera_joints = np.full_like(joints, np.nan)
    wrist = np.full((n, 2, 3, 3), np.nan)
    fingers = np.full((n, 2, 15, 3, 3), np.nan)
    valid = np.zeros((n, 2), bool)
    slam = np.loadtxt(mocap / "poses/f_slam.txt")
    body_rotation = Rotation.from_quat(slam[:, 4:8]).as_matrix()
    motion_calibration = read_json(mocap / "calibration.json")
    E = np.asarray(motion_calibration["cam01"]["T_c0_b"])
    virtual_rotation = body_rotation @ E[:3, :3].T
    sensor = sensor_from_body(motion_calibration, camera)
    if not np.allclose(sensor, sensor_from_body(calibration["original_sensor_calibration"], camera), atol=1e-8):
        raise ValueError("Mapping and motion sensor calibrations disagree")
    sensor_from_virtual = sensor @ np.linalg.inv(E)
    audit = []
    with h5py.File(mocap / "hand_mocap_opt.hdf5") as f, h5py.File(mocap / "full_body_mocap.hdf5") as body:
        h = f["stereo_opt_mano"]
        hand_stamps = np.array([int(Path(x.decode()).stem) for x in h["img_names"][:]], np.int64)
        if (
            len(hand_stamps) != len(slam)
            or len(body["timestamps_ns"]) != len(hand_stamps)
            or np.max(np.abs(body["timestamps_ns"][:] - hand_stamps)) > 10000
        ):
            raise ValueError("Body and hand time axes disagree")
        if np.max(np.abs(slam[:, 0] - hand_stamps / 1e9)) > 1e-5:
            raise ValueError("SLAM and hand time axes disagree")
        indices, matched = matched_indices(hand_stamps, stamps[selected])
        scales = np.array([h["s_scale"].attrs[k] for k in ["L", "R"]])
        shapes = np.tile(h["beta"][:], (2, 1))
        faces = np.stack([f["merged/mano_faces_" + side][:] for side in SIDES])
        for i, j in enumerate(indices):
            row = dict(
                source_timestamp_ns=int(stamps[selected[i]]),
                motion_timestamp_ns=int(hand_stamps[j]),
                matched=bool(matched[i]),
            )
            errors = []
            changes = []
            if matched[i]:
                for s, (side, key) in enumerate(zip(SIDES, ["L", "R"], strict=False)):
                    track = h["hands"][key]
                    detections = f["merged/detections_" + side + "_wrt_cam"]
                    stamp = str(hand_stamps[j])
                    if not track["valid"][j] or stamp not in detections:
                        continue
                    d = detections[stamp]
                    local = d["keypoints_3d"][0]
                    world = track["joints_world"][j]
                    R = virtual_rotation[j]
                    error = float(np.linalg.norm((local - local[0]) @ R.T + world[0] - world, axis=-1).max())
                    if not np.isfinite(error) or error > 1e-5:
                        raise ValueError("Hand world/local geometry or orientation disagrees")
                    joints[i, s], vertices[i, s], wrist[i, s], camera_joints[i, s] = register_hand(
                        local, d["verts"][0], track["R_global"][j], C[i], sensor_from_virtual
                    )
                    fingers[i, s] = track["R_hand"][j]
                    valid[i, s] = True
                    errors.append(error)
                    changes.extend(np.linalg.norm(joints[i, s] - world, axis=-1).tolist())
            row.update(
                valid_hands=valid[i].tolist(),
                local_world_max_error=max(errors) if errors else None,
                mapping_vs_mocap_joint_distance_median_m=float(np.median(changes)) if changes else None,
            )
            if matched[i]:
                motion_camera = np.eye(4)
                motion_camera[:3, :3] = body_rotation[j]
                motion_camera[:3, 3] = slam[j, 1:4]
                motion_camera = motion_camera @ np.linalg.inv(sensor)
                row["camera_translation_difference_m"] = float(np.linalg.norm(C[i, :3, 3] - motion_camera[:3, 3]))
                row["camera_rotation_difference_deg"] = float(
                    np.degrees(Rotation.from_matrix(C[i, :3, :3] @ motion_camera[:3, :3].T).magnitude())
                )
            audit.append(row)
    expected = {f"{stamps[k]}.{camera}.jpg": i for i, k in enumerate(selected)}
    found = set()
    with tarfile.open(mapping / "rgb.tar", "r") as archive:
        for entry in archive:
            if entry.name not in expected:
                continue
            if not entry.isfile() or entry.name in found:
                raise ValueError("Duplicate or invalid source image member")
            i = expected[entry.name]
            path = images / f"{i:06d}.jpg"
            path.write_bytes(archive.extractfile(entry).read())
            found.add(entry.name)
            with Image.open(path) as image:
                if image.size != size:
                    raise ValueError("RGB dimensions differ from calibration")
            audit[i]["image_sha256"] = sha256(path)
    if found != set(expected):
        raise ValueError("Missing source images in RGB archive")
    parked = np.tile(np.eye(4), (n, 1, 1))
    parked[:, :3, 3] = [0, 0, 10]
    np.savez_compressed(
        folder / "episode.npz",
        t=t,
        camera=C,
        head=C,
        object=parked,
        hands=joints,
        hand_vertices=vertices,
        hand_faces=faces,
        intrinsics=K,
        intrinsics_per_frame=np.tile(K, (n, 1, 1)),
        image_size=size,
        source_timestamp_ns=stamps[selected],
        source_frame=selected,
        source_capture_index=np.arange(n),
        source_capture_t=t,
        hand_valid=valid,
        top_rgb=np.zeros((8, 8, 3), np.uint8),
        static_box_textures=np.empty((0, 8, 8, 3), np.uint8),
    )
    np.savez_compressed(
        folder / "full-hand.npz",
        t=t,
        hand_names=SIDES,
        joint_names=JOINT_NAMES,
        mano_joint_names=MANO_NAMES,
        joints_world=joints,
        wrist_rotmat=wrist,
        finger_local_rotmat=fingers,
        wrist_quat_wxyz=quaternions(wrist),
        palm_quat_wxyz=quaternions(palm_frames(joints)),
        finger_local_quat_wxyz=quaternions(fingers),
        valid=valid,
        source_t=t,
        source_frame=selected,
        source_valid=valid,
        source_joints_camera=camera_joints,
        source_joints_world=joints,
        shape_betas=shapes,
        inherited_scale=scales,
        evidence_kind="dataset_annotation",
        coordinate_frame="mapping camera world",
        units="metres",
        quaternion_order="wxyz",
    )
    with av.open(str(scene / "source.mp4"), "w") as writer:
        stream = writer.add_stream("libx264", rate=30)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "22"}
        for i, stamp in enumerate(t):
            frame = av.VideoFrame.from_image(Image.open(images / f"{i:06d}.jpg"))
            frame.pts = round(stamp * 1000000)
            frame.time_base = Fraction(1, 1000000)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    write_json(
        folder / "scene.json",
        dict(
            object=dict(shape="none", size_m=[0, 0, 0], mass_kg=1.0, friction=0.0),
            physical_scene=dict(static_objects=[]),
            support=dict(size_m=[0, 0]),
            hand_tracking=False,
            full_hand_tracking=True,
            calibrated_render_camera=True,
            render_background_mesh=False,
            appearance="baked_rgb",
            viewer=inspection_view(C[:, :3, 3], C[0]),
            replay=dict(notice="Capture cameras and hand annotations only; room, object and contact stages remain."),
            provenance=dict(
                geometry="none; mapping debug geometry is not imported",
                head="camera proxy",
                hands="Camera-local stereo annotations registered by mapping cameras; per-hand sizes retained",
                metric_scale="publisher SLAM scale",
                dynamic_grasp=False,
            ),
        ),
    )
    picks = np.unique(np.linspace(0, n - 1, min(8, n)).round().astype(int))
    sheet = Image.new("RGB", (640, 478 * len(picks)), "#18222b")
    for row, i in enumerate(picks):
        image = Image.open(images / f"{i:06d}.jpg").convert("RGB")
        draw = ImageDraw.Draw(image)
        for side, color in enumerate(["lime", "orange"]):
            if not valid[i, side]:
                continue
            q = camera_joints[i, side] @ K.T
            uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
            for (x, y), z in zip(uv, q[:, 2], strict=False):
                if z > 0 and 0 <= x < size[0] and 0 <= y < size[1]:
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        image.thumbnail((640, 454))
        sheet.paste(image, (0, row * 478))
        ImageDraw.Draw(sheet).text(
            (4, row * 478 + 457), f"RGB + camera annotations / source {elapsed[selected[i]]:.3f}s", fill="white"
        )
    sheet.save(output / "projection.jpg", quality=94)
    code = snapshot_code(
        [
            __file__,
            *[inspect.getfile(f) for f in [quaternions, inspection_view, snapshot_code, write_json, triangle_surface]],
        ],
        output / "source-snapshot",
    )
    if any(sha256(p) != digest for p, digest in sources.items()):
        raise ValueError("Source changed during capture import")
    write_json(
        scene / "parameters.json",
        dict(
            schema="ego_sim.calibrated_scene.v1",
            episodes=[dict(id="clip")],
            source_sha256={**sources, **code},
            source_sequence="ropedia-ai/Ropedia-Xperience-2:" + a["capture_uuid"],
            source_time_origin_ns=int(stamps[selected[0]]),
            scope="Mapping cameras and registered camera-local hands; no room or object geometry",
            geometry_available=False,
            reconstruction_accepted=False,
        ),
    )
    report = dict(
        scene=str(scene.resolve()),
        frames=n,
        source_interval_s=elapsed[selected[[0, -1]]].tolist(),
        time_matches=int(sum(r["matched"] for r in audit)),
        valid_hands=valid.sum(0).tolist(),
        rows=audit,
        source_sha256=sources,
        projection_sha256=sha256(output / "projection.jpg"),
        independent_validation=False,
        reconstruction_accepted=False,
        scope="Temporal and coordinate consistency only; scene geometry requires a separate registered scan",
    )
    write_json(output / "audit.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = import_capture(args.request, args.output)
    print(
        {
            k: report[k]
            for k in ["scene", "frames", "source_interval_s", "time_matches", "valid_hands", "reconstruction_accepted"]
        }
    )
