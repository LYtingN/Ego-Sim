"""Check calibrated HOT3D inputs against the existing projection and MANO interfaces."""

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json


def snapshot_code(paths, output):
    """Copy and hash the implementation files used by the audit."""
    import shutil

    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for i, path in enumerate(sorted(set(Path(p).resolve() for p in paths))):
        dest = output / f"{i:02d}-{path.name}"
        shutil.copy2(path, dest)
        hashes[str(dest.resolve())] = sha256(dest)
    return hashes


def decode_mask(row):
    """Decode a published segmentation mask."""
    runs = np.asarray(row["rle"], dtype=np.int64)
    size = int(row["height"]) * int(row["width"])
    if runs.ndim != 1 or len(runs) % 2:
        raise ValueError("Expected start/length RLE pairs")
    starts = runs[::2] - 1
    ends = starts + runs[1::2]
    if (starts < 0).any() or (ends > size).any() or (ends <= starts).any():
        raise ValueError("Mask runs exceed the source image")
    mask = np.zeros(size, np.uint8)
    for start, end in zip(starts, ends, strict=False):
        mask[start:end] = 1
    return mask.reshape(row["height"], row["width"])


def annotation_masks(objects, hands, stream, mapping):
    """Separate visible annotations from amodal silhouettes."""
    masks = {}
    foreground = np.zeros(mapping.shape[:2], bool)

    def warp(row):
        return cv2.remap(decode_mask(row), mapping, None, cv2.INTER_NEAREST) > 0

    for identity, instances in objects.items():
        if len(instances) != 1:
            raise ValueError("Instance mask export requires unambiguous object IDs")
        row = instances[0]
        if stream not in row["masks_amodal"]:
            continue
        amodal = warp(row["masks_amodal"][stream])
        foreground |= amodal
        visible = warp(row["masks_modal"][stream]) if stream in row.get("masks_modal", {}) else np.zeros_like(amodal)
        masks[identity] = (amodal, amodal & ~visible)
    for hand in hands.values():
        box = hand.get("boxes_amodal", {}).get(stream)
        if box:
            x0, y0, x1, y1 = box
            x, y = mapping.transpose(2, 0, 1)
            foreground |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return masks, foreground


def rectification(camera, size):
    """Build a camera remapping for rectified views."""
    scale = size / camera.width
    width, height = size, round(camera.height * scale)
    focal = np.asarray(camera.f) * scale
    center = (np.asarray(camera.c) + 0.5) * scale - 0.5
    K = np.array([[focal[0], 0, center[0]], [0, focal[1], center[1]], [0, 0, 1.0]])
    y, x = np.indices((height, width))
    rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
    pixels = camera.eye_to_window(rays.reshape(-1, 3)).reshape(height, width, 2)
    return K, pixels.astype("float32")


def mano_roundtrip(model_path, betas, poses):
    """Check the round trip through the supplied MANO model."""
    import smplx
    import torch

    from ego_sim.contact.geometry import mano_world
    from ego_sim.perception.hand_decoder import OPENPOSE, TIPS

    layer = smplx.create(str(model_path), "mano", use_pca=True, is_rhand=True, num_pca_comps=15)
    theta = torch.tensor([p["thetas"] for p in poses], dtype=torch.float32)
    wrist = torch.tensor([p["wrist_xform"] for p in poses], dtype=torch.float32)
    shape = torch.tensor(np.tile(betas, (len(poses), 1)), dtype=torch.float32)
    with torch.inference_mode():
        source = layer(
            betas=shape, global_orient=wrist[:, :3], hand_pose=theta, transl=wrist[:, 3:], return_full_pose=True
        )
        joints = torch.cat([source.joints, source.vertices[:, TIPS]], 1)[:, OPENPOSE]
        rotations = torch.tensor(
            Rotation.from_rotvec(source.full_pose.numpy().reshape(-1, 3)).as_matrix().reshape(len(poses), 16, 3, 3),
            dtype=torch.float32,
        )
        native = smplx.MANOLayer(str(model_path.parent), is_rhand=True, use_pca=False)
        recovered, vertices = mano_world(native, rotations, shape, joints[:, 0], 1.0, 1)
    return dict(
        joints=joints.numpy(),
        vertices=source.vertices.numpy(),
        rotations=rotations.numpy(),
        faces=layer.faces,
        roundtrip_vertex_error_m=np.linalg.norm(vertices.numpy() - source.vertices.numpy(), axis=-1),
        roundtrip_joint_error_m=np.linalg.norm(recovered.numpy() - joints.numpy(), axis=-1),
    )


def umetrack_surface(model, pose):
    """Reconstruct a surface from the UmeTrack annotation."""
    import torch
    from hand_tracking_toolkit.hand_models.umetrack_hand_model import UmeTrackHandPose, forward_kinematics

    source = pose["T_world_from_wrist"]
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(source["quaternion_wxyz"], scalar_first=True).as_matrix()
    transform[:3, 3] = source["translation_xyz"]
    hand = UmeTrackHandPose(
        torch.tensor(0), torch.tensor(pose["joint_angles"]), torch.tensor(transform, dtype=torch.float32)
    )
    with torch.inference_mode():
        _, vertices, faces = forward_kinematics(hand, model)
    return vertices.numpy(), faces.numpy()


def audit(request, output):
    """Check calibrated HOT3D observations and export their evidence."""
    import torch
    import trimesh
    from hand_tracking_toolkit.camera import from_json

    from ego_sim.contact.geometry import TriangleSurface
    from ego_sim.contact.objective import mask_iou
    from ego_sim.motion.rigid import mesh_mask

    cfg = read_json(request)
    base = request.resolve().parent
    clip = (base / cfg["clip"]).resolve()
    mesh_path = (base / cfg["object_mesh"]).resolve()
    mano = (base / cfg["mano"]).resolve()
    if output.exists():
        raise ValueError("Use a fresh audit output directory")
    if cfg.get("hand", "right") != "right":
        raise ValueError("This roundtrip audit requires native MANO_RIGHT; mirrored left is not ground truth")
    torch.set_num_threads(2)
    mesh = trimesh.load(mesh_path, force="mesh", process=True)
    surface = TriangleSurface(mesh.triangles, require_closed=False)
    extra_ids = cfg.get("scene_object_ids", [])
    if len(set(extra_ids)) != len(extra_ids) or cfg["object_id"] in extra_ids:
        raise ValueError("Additional scene object IDs must be unique")
    tracks = {str(i): [] for i in extra_ids}
    output.mkdir(parents=True)
    (output / "images").mkdir()
    rows = []
    tiles = []
    payload = []
    review_inputs = output / "review-inputs"
    for name in ["images", "masks"]:
        (review_inputs / name).mkdir(parents=True)
    sources = {str(p): sha256(p) for p in [request.resolve(), clip, mesh_path, mano]}
    code = {str(Path(__file__).resolve()): sha256(__file__)}
    from ego_sim.contact import geometry, objective

    for module in [geometry, objective]:
        code[str(Path(module.__file__).resolve())] = sha256(module.__file__)
    import hand_tracking_toolkit.camera as camera_module

    for path in Path(camera_module.__file__).parent.rglob("*.py"):
        code[str(path)] = sha256(path)
    code_snapshot = snapshot_code(code, output / "source-snapshot")
    with tarfile.open(clip) as tar:

        def read(name):
            return json.load(tar.extractfile(name))

        indices = sorted(int(n.split(".")[0]) for n in tar.getnames() if n.endswith(".info.json"))
        selected = cfg.get("frames", indices)
        if not selected or sorted(set(selected)) != selected or not set(selected) <= set(indices):
            raise ValueError("Select increasing unique source frame indices")
        source_hands = [read(f"{i:06d}.hands.json") for i in selected]
        poses = [p["right"]["mano_pose"] for p in source_hands]
        shapes = read("__hand_shapes.json__")
        betas = shapes["mano"]
        context = {}
        context_model = None
        if shapes.get("umetrack", {}).get("mesh_vertices"):
            from hand_tracking_toolkit.hand_models.umetrack_hand_model import from_json as umetrack_model

            context_model = umetrack_model(shapes["umetrack"])
            context = dict(
                visual_left_vertices=np.full((len(selected), len(context_model.mesh_vertices), 3), np.nan, np.float32),
                visual_left_faces=context_model.mesh_triangles.numpy().astype(np.int32),
            )
        hand = mano_roundtrip(mano, betas, poses)
        stream = cfg.get("stream", "214-1")
        review = set(cfg.get("review_frames", selected[:: max(1, len(selected) // 6)]))
        for j, i in enumerate(selected):
            key = f"{i:06d}"
            info = read(key + ".info.json")
            camera = from_json(read(key + ".cameras.json")[stream])
            objects_all = read(key + ".objects.json")
            objects = objects_all[str(cfg["object_id"])]
            if len(objects) != 1:
                raise ValueError("Select an unambiguous object instance")
            for identity, track in tracks.items():
                instances = objects_all.get(identity, [])
                if len(instances) != 1:
                    raise ValueError("Scene object must have one annotated pose in every frame: " + identity)
                value = instances[0]["T_world_from_object"]
                transform = np.eye(4)
                transform[:3, :3] = Rotation.from_quat(value["quaternion_wxyz"], scalar_first=True).as_matrix()
                transform[:3, 3] = value["translation_xyz"]
                track.append(transform)
            obj = objects[0]
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(
                obj["T_world_from_object"]["quaternion_wxyz"], scalar_first=True
            ).as_matrix()
            pose[:3, 3] = obj["T_world_from_object"]["translation_xyz"]
            K, mapping = rectification(camera, cfg.get("image_width", 512))
            h, w = mapping.shape[:2]
            rgb = np.asarray(Image.open(tar.extractfile(key + f".image_{stream}.jpg")).convert("RGB"))
            image = cv2.remap(rgb, mapping, None, cv2.INTER_LINEAR)
            amodal = cv2.remap(decode_mask(obj["masks_amodal"][stream]), mapping, None, cv2.INTER_NEAREST) > 0
            vertices = np.asarray(mesh.vertices) @ pose[:3, :3].T + pose[:3, 3]
            C = camera.T_world_from_eye
            left = (source_hands[j].get("left") or {}).get("umetrack_pose")
            if context_model is not None and left:
                context["visual_left_vertices"][j], context["visual_left_faces"] = umetrack_surface(context_model, left)
            iou = mask_iou(vertices, mesh.faces, C, K, amodal, np.zeros_like(amodal))
            local = (hand["vertices"][j] - pose[:3, 3]) @ pose[:3, :3]
            distance = surface.unsigned_distance(local)
            camera_joints = (hand["joints"][j] - C[:3, 3]) @ C[:3, :3]
            source_pixels = camera.eye_to_window(camera_joints)
            direct = camera_joints @ K.T
            direct = direct[:, :2] / direct[:, 2:]
            rays = np.column_stack([direct, np.ones(len(direct))]) @ np.linalg.inv(K).T
            projected_error = float(np.linalg.norm(camera.eye_to_window(rays) - source_pixels, axis=-1).max())
            row = dict(
                index=i,
                timestamp_ns=info["image_timestamps_ns"][stream],
                sequence_id=info["sequence_id"],
                amodal_iou=iou,
                rectification_roundtrip_max_px=projected_error,
                nearest_skin_distance_m=float(distance.min()),
                skin_distance_p10_m=float(np.quantile(distance, 0.1)),
                contact_interval_declared=cfg.get("contact_frames", [1, 0])[0]
                <= i
                <= cfg.get("contact_frames", [1, 0])[1],
            )
            rows.append(row)
            payload.append((C, pose, K, camera_joints, distance, amodal))
            Image.fromarray(image).save(output / "images" / f"{key}.jpg", quality=94)
            row["image_sha256"] = sha256(output / "images" / f"{key}.jpg")
            if i in review:
                Image.open(output / "images" / f"{key}.jpg").save(review_inputs / "images" / f"{key}.png")
                masks, foreground = annotation_masks(objects_all, source_hands[j], stream, mapping)
                for identity, (target, ignored) in masks.items():
                    for suffix, mask in [("", target), ("-ignore", ignored)]:
                        Image.fromarray(mask.astype("uint8") * 255).save(
                            review_inputs / "masks" / f"object-{int(identity):06d}-{key}{suffix}.png"
                        )
                Image.fromarray(foreground.astype("uint8") * 255).save(
                    review_inputs / "masks" / f"foreground-{key}.png"
                )
                rendered = mesh_mask(
                    dict(camera=C, K=K, mask=amodal), pose, dict(vertices=mesh.vertices, faces=mesh.faces)
                )
                overlay = image.copy()
                for mask, color in [(amodal, (40, 220, 90)), (rendered, (255, 160, 30))]:
                    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, contours, -1, color, 1)
                for pixel in direct:
                    if np.isfinite(pixel).all() and np.max(abs(pixel)) < 100000:
                        cv2.circle(overlay, tuple(np.rint(pixel).astype(int)), 2, (60, 170, 255), -1)
                if context and np.isfinite(context["visual_left_vertices"][j]).all():
                    mask = mesh_mask(
                        dict(camera=C, K=K, mask=amodal),
                        np.eye(4),
                        dict(vertices=context["visual_left_vertices"][j], faces=context["visual_left_faces"]),
                    )
                    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, contours, -1, (220, 80, 220), 1)
                tile = Image.new("RGB", (w * 2, h + 28), "#18232b")
                tile.paste(Image.fromarray(image), (0, 0))
                tile.paste(Image.fromarray(overlay), (w, 0))
                ImageDraw.Draw(tile).text(
                    (4, h + 5),
                    f"{i}: IoU {iou:.3f}; green=dataset, orange=mesh, blue=MANO, purple=context hand",
                    fill="white",
                )
                tiles.append(tile)
            if j % 30 == 0:
                print(f"Calibrated audit {j}/{len(selected)}", flush=True)
    stamps = np.array([r["timestamp_ns"] for r in rows], np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Source timestamps must increase")
    np.savez_compressed(
        output / "observations.npz",
        frame_index=selected,
        timestamp_ns=stamps,
        t=stamps / 1e9,
        camera=np.stack([p[0] for p in payload]),
        object=np.stack([p[1] for p in payload]),
        intrinsics=np.stack([p[2] for p in payload]),
        joints_camera=np.stack([p[3] for p in payload]),
        unsigned_skin_distance=np.stack([p[4] for p in payload]),
        amodal_masks=np.stack([p[5] for p in payload]),
        betas=betas,
        image_size=[w, h],
        **hand,
        **context,
        **{f"object_pose_{k}": np.stack(v) for k, v in tracks.items()},
    )
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), "#18232b")
    for j, tile in enumerate(tiles):
        sheet.paste(tile, (0, j * tile.height))
    sheet.save(output / "comparison.jpg", quality=94)
    report = dict(
        schema="ego_sim.calibrated_input_audit.v1",
        source_sha256=sources,
        review_inputs_sha256={str(p.resolve()): sha256(p) for p in review_inputs.rglob("*") if p.is_file()},
        code_sha256=code,
        code_snapshot_sha256=code_snapshot,
        frames=rows,
        scene_object_ids=extra_ids,
        object_name=obj["object_name"],
        mesh_watertight=bool(mesh.is_watertight),
        mano_roundtrip_max_error_m=float(
            max(hand["roundtrip_joint_error_m"].max(), hand["roundtrip_vertex_error_m"].max())
        ),
        amodal_iou_median=float(np.median([r["amodal_iou"] for r in rows])),
        rectification_roundtrip_max_px=max(r["rectification_roundtrip_max_px"] for r in rows),
        comparison_sha256=sha256(output / "comparison.jpg"),
        observations_sha256=sha256(output / "observations.npz"),
        contact_validated=False,
        scope="Coordinate/projection/decoder audit using supplied GT; not RGB reconstruction or grasp validation",
        context_hand=dict(
            model="umetrack",
            side="left",
            role="visual_only",
            frames=int(np.isfinite(context["visual_left_vertices"]).all((1, 2)).sum()),
        )
        if context
        else None,
        limitations=[
            "Amodal masks are rendered annotations, not contact labels.",
            "Unsigned distances do not establish penetration or stable grasp.",
            "Context hand geometry is visual evidence, not a MANO control/contact reference.",
            "No background geometry is imported.",
        ],
    )
    if any(sha256(p) != digest for p, digest in {**sources, **code}.items()):
        raise ValueError("Audit sources changed during execution")
    write_json(output / "audit.json", report)
    return report


def export_scene(audit_folder, output):
    """Adapt checked annotations to the existing scene/full-hand contract, without fitting."""
    import shutil

    from ego_sim.motion.hands import JOINT_NAMES, MANO_NAMES, SIDES, palm_frames, quaternions
    from ego_sim.workflow.bootstrap import inspection_view

    audit_folder = audit_folder.resolve()
    report = read_json(audit_folder / "audit.json")
    source = audit_folder / "observations.npz"
    dependencies = {
        **report["source_sha256"],
        **report.get("code_snapshot_sha256", {}),
        **report.get("review_inputs_sha256", {}),
    }
    if sha256(source) != report["observations_sha256"] or any(sha256(p) != h for p, h in dependencies.items()):
        raise ValueError("Calibrated audit inputs changed; create a fresh audit")
    a = read_npz(source)
    indices = a["frame_index"]
    n = len(indices)
    if n < 2 or np.any(np.diff(indices) != 1):
        raise ValueError("Scene export requires consecutive captured frames")
    if output.exists():
        raise ValueError("Use a fresh scene output directory")
    t = (a["timestamp_ns"] - a["timestamp_ns"][0]) / 1e9

    def right_only(values):
        out = np.full((n, 2, *values.shape[1:]), np.nan, dtype=values.dtype)
        out[:, 1] = values
        return out

    joints = right_only(a["joints"])
    vertices = right_only(a["vertices"])
    rotations = right_only(a["rotations"])
    valid = np.isfinite(joints).all((2, 3))
    palm = quaternions(palm_frames(joints))
    shape = np.full((2, 10), np.nan)
    shape[1] = a["betas"]
    folder = output / "clip/mjlab"
    folder.mkdir(parents=True)
    images = folder.parent / "capture/images"
    images.mkdir(parents=True)
    width, height = map(int, a["image_size"])
    video = output / "source.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 1 / float(np.median(np.diff(t))), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot encode the rectified source preview")
    image_hashes = {}
    try:
        for i, index in enumerate(indices):
            path = audit_folder / "images" / f"{index:06d}.jpg"
            image_hashes[str(path)] = sha256(path)
            if image_hashes[str(path)] != report["frames"][i]["image_sha256"]:
                raise ValueError("Audited source image changed")
            shutil.copy2(path, images / f"{i:06d}.jpg")
            writer.write(cv2.imread(str(path)))
    finally:
        writer.release()
    np.savez_compressed(
        folder / "episode.npz",
        t=t,
        camera=a["camera"],
        head=a["camera"],
        object=a["object"],
        hands=joints,
        hand_vertices=vertices,
        hand_faces=np.stack([a["faces"][:, ::-1], a["faces"]]),
        intrinsics=a["intrinsics"][0],
        intrinsics_per_frame=a["intrinsics"],
        image_size=a["image_size"],
        source_timestamp_ns=a["timestamp_ns"],
        source_frame=indices,
        source_capture_index=np.arange(n),
        source_capture_t=t,
        top_rgb=np.zeros((256, 256, 3), np.uint8),
        static_box_textures=np.empty((0, 256, 256, 3), np.uint8),
        **{k: v for k, v in a.items() if k.startswith(("object_pose_", "visual_left_"))},
    )
    np.savez_compressed(
        folder / "full-hand.npz",
        t=t,
        hand_names=SIDES,
        joint_names=JOINT_NAMES,
        mano_joint_names=MANO_NAMES,
        joints_world=joints,
        wrist_rotmat=rotations[:, :, 0],
        finger_local_rotmat=rotations[:, :, 1:],
        wrist_quat_wxyz=quaternions(rotations[:, :, 0]),
        palm_quat_wxyz=palm,
        finger_local_quat_wxyz=quaternions(rotations[:, :, 1:]),
        valid=valid,
        source_t=t,
        source_frame=indices,
        source_valid=valid,
        source_joints_camera=right_only(a["joints_camera"]),
        source_joints_world=joints,
        shape_betas=shape,
        inherited_scale=1.0,
        evidence_kind="dataset_annotation",
        coordinate_frame="dataset world",
        units="metres",
        quaternion_order="wxyz",
    )
    observations = output / "object-observations"
    observations.mkdir()
    (observations / "images").symlink_to(images.resolve(), target_is_directory=True)
    np.savez_compressed(
        observations / "masks.npz",
        t=t,
        masks=a["amodal_masks"],
        human=np.zeros_like(a["amodal_masks"]),
        evidence_kind="rendered_amodal_annotation",
    )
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
            viewer=inspection_view(a["object"][:, :3, 3], a["camera"][0]),
            replay=dict(
                notice="Calibrated annotation replay; object geometry requires assembly; no room or grasp dynamics."
            ),
            provenance=dict(
                hands="HOT3D native right MANO annotation; left MANO unavailable",
                head="camera proxy",
                context_hand=report.get("context_hand"),
                trajectories="supplied camera/object poses; no inference or smoothing",
                metric_scale=True,
                dynamic_grasp=False,
            ),
        ),
    )
    from ego_sim.motion import hands, reference
    from ego_sim.workflow import bootstrap

    export_code = snapshot_code(
        [__file__, hands.__file__, reference.__file__, bootstrap.__file__], output / "source-snapshot"
    )
    sources = {
        **dependencies,
        **image_hashes,
        **export_code,
        str(source): sha256(source),
        str(audit_folder / "audit.json"): sha256(audit_folder / "audit.json"),
    }
    write_json(
        output / "parameters.json",
        dict(
            schema="ego_sim.calibrated_scene.v1",
            episodes=[dict(id="clip")],
            source_sha256=sources,
            source_sequence=report["frames"][0]["sequence_id"],
            scope="Known-pose hand/object component input; object mesh must be assembled separately",
            training_ready=False,
            reconstruction_accepted=False,
        ),
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--export-scene", action="store_true")
    a = p.parse_args()
    audit(a.request, a.output)
    if a.export_scene:
        export_scene(a.output, a.output / "scene")
