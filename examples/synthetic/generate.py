"""Generate independent calibrated transfers and noisy silhouettes, with truth kept outside the inputs."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ego_sim.geometry.assets import pack_asset, part_mesh
from ego_sim.io import sha256, write_json

SIZE = (480, 320)
K = np.array([[610.0, 0, 240], [0, 610, 160], [0, 0, 1]])
EVENTS = dict(first_contact=[0.25, 0.5], lift_off=[0.75, 1.25], set_down=[2.75, 3.25], release=[3.5, 3.75])


def part(name, position, size, color):
    """Make one convex primitive of a visual and collision assembly in metres."""
    return dict(
        name=name,
        shape="box" if len(size) == 3 else "cylinder",
        position=position,
        size=size,
        rotation=[0, 0, 0],
        color=color,
        collision=True,
    )


def geometry():
    """Return a solid cylinder, a handled vessel with an open grip and a support."""
    amber = [0.94, 0.48, 0.14]
    teal = [0.08, 0.58, 0.58]
    return dict(
        support=[part("slab", [0, 0, -0.025], [0.37, 0.45, 0.05], [0.48, 0.57, 0.7])],
        cylinder=[part("body", [0, 0, 0], [0.048, 0.15], amber)],
        handle=[
            part("body", [0, 0, 0], [0.098, 0.09, 0.15], teal),
            part("grip", [0.092, 0, 0], [0.015, 0.021, 0.104], teal),
            *[
                part(name, [0.067, 0, z], [0.04, 0.021, 0.014], teal)
                for name, z in [("upper", 0.045), ("lower", -0.045)]
            ],
        ],
    )


def transform(xyz, yaw=0):
    """Compose a world transform with a vertical rotation."""
    mat = np.eye(4)
    mat[:3, 3] = xyz
    mat[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    return mat


def project(points, camera):
    """Project the source mesh independently of the fitting and MuJoCo renderers."""
    p = (points - camera[:3, 3]) @ camera[:3, :3] @ K.T
    return p[:, :2] / p[:, 2:]


def silhouette(parts, pose, camera):
    """Rasterize separate convex primitives at double resolution with Pillow."""
    im = Image.new("L", tuple(2 * w for w in SIZE))
    for p in parts:
        vertices = p["vertices"] @ pose[:3, :3].T + pose[:3, 3]
        xy = project(vertices, camera)
        polygon = cv2.convexHull(np.float32(2 * xy)).reshape(-1, 2)
        ImageDraw.Draw(im).polygon(list(map(tuple, polygon.tolist())), fill=255)
    return np.asarray(im.resize(SIZE, Image.Resampling.BOX)) > 127


def frame(t, phase, rng, noise):
    """Produce latent motion, a measured camera and a 21-keypoint right hand."""

    def ramp(a, b):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((t - a) / (b - a), 0, 1))

    u = ramp(1.25, 2.75)
    h = ramp(*EVENTS["lift_off"]) - ramp(*EVENTS["set_down"])
    center = np.array([0.42 * u - 0.21, 0.025 * phase + 0.012 * np.sin(np.pi * u), 0.075 + 0.145 * h])
    pose = transform(center, 0.05 * phase + 0.09 * np.sin(u * np.pi))
    eye = np.array([phase * 0.12 + 0.055 * np.sin(t * 1.6), -1.05, 0.48 + 0.025 * np.cos(t)])
    z = np.array([0, 0, 0.12]) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    camera = transform(eye)
    camera[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    measured = camera.copy()
    measured[:3, 3] += rng.normal(size=3) * noise["translation_std_m"]
    measured[:3, :3] @= Rotation.from_rotvec(rng.normal(size=3) * noise["rotation_std_rad"]).as_matrix()
    away = 1 - ramp(0, 0.5) + ramp(3.5, 4.0)
    wrist = np.array([-0.14, -0.09, 0.055])
    fingers = [
        [-0.051, 0, 0.01],
        [0.051, 0, 0.01],
        [0.049, 0.004, -0.009],
        [0.048, 0.005, -0.024],
        [0.044, 0.006, -0.04],
    ]
    joints = [wrist]
    for j, tip in enumerate(fingers):
        knuckle = np.array([-0.072, -0.064 + j * 0.013, 0.045 - 0.018 * j])
        joints.extend([knuckle, 0.6 * knuckle + 0.4 * np.array(tip), 0.26 * knuckle + 0.74 * np.array(tip), tip])
    joints = np.array(joints) + center + away * np.array([-0.105, -0.12, 0.07])
    return pose, camera, measured, joints


def generate(root, small=False):
    """Write measured streams, image evidence and separate truth for scoring."""
    root.mkdir(parents=True)
    truth = root / "truth"
    truth.mkdir()
    noise = dict(
        seed=831, translation_std_m=0.00065, rotation_std_rad=0.0008, edge_flip_probability=0.12, occluder_radius_px=6
    )
    rng = np.random.default_rng(noise["seed"])
    parts = geometry()
    meshes = {name: [part_mesh(p) for p in items] for name, items in parts.items()}
    assets = []
    for name, items in parts.items():
        path = root / f"{name}.npz"
        np.savez_compressed(path, **pack_asset(items, meshes[name]))
        assets.append(
            dict(
                id=name,
                kind="mesh",
                source=str(path),
                provenance="completion_prior",
                evidence="Procedural metric design with explicit convex components.",
                mass_kg=0.2,
            )
        )
    static = [
        dict(name=f"platform{i}", asset="support", pose=transform([x, 0, 0]).tolist())
        for i, x in enumerate([-0.21, 0.21])
    ]
    videos = []
    events = []
    observations = []
    layouts = {}
    rate = 8 if small else 12
    t = np.arange(4 * rate + 1) / rate
    sheet = Image.new("RGB", (3 * 240, 4 * 160))
    for line, (kind, phase) in enumerate([("cylinder", -1), ("handle", 1), ("cylinder", 0.6), ("handle", -0.6)]):
        split = "fit" if line < 2 else "validation"
        name = kind + "-" + split
        dest = root / "source" / name
        folder = dest / "capture/images"
        folder.mkdir(parents=True)
        video = dest / "source.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), rate, SIZE)
        if not writer.isOpened():
            raise RuntimeError("No MP4 encoder available")
        poses = []
        views = []
        hands = []
        masks = []
        ignores = []
        checks = [rate // 2, 2 * rate, 4 * rate - rate // 2]
        try:
            for i, s in enumerate(t):
                pose, camera, measured, joints = frame(s, phase, rng, noise)
                poses.append(pose)
                views.append(measured)
                hands.append(joints)
                obj = silhouette(meshes[kind], pose, camera)
                rgb = np.full((*obj.shape, 3), [229, 233, 237], np.uint8)
                targets = {}
                for a in static:
                    table = silhouette(meshes["support"], np.array(a["pose"]), camera)
                    rgb[table] = [124, 146, 176]
                    targets[a["name"]] = table & ~obj
                rgb[obj] = [242, 132, 43] if kind == "cylinder" else [27, 149, 149]
                hand = np.zeros_like(obj, np.uint8)
                points = np.rint(project(joints, camera)).astype(np.int32)
                for tip in (4, 8, 12, 16, 20):
                    cv2.polylines(
                        hand, [points[[0, tip - 3, tip - 2, tip - 1, tip]]], False, 1, 2 * noise["occluder_radius_px"]
                    )
                rgb[hand > 0] = [211, 159, 122]
                edge = cv2.morphologyEx(obj.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
                obj[edge] ^= rng.random(edge.sum()) < noise["edge_flip_probability"]
                targets["object"] = obj
                masks.append(obj & ~hand.astype(bool))
                ignores.append(hand > 0)
                Image.fromarray(rgb).save(folder / f"{i:06}.jpg", quality=96)
                writer.write(rgb[:, :, ::-1])
                if i in checks:
                    sheet.paste(Image.fromarray(rgb).resize((240, 160)), (checks.index(i) * 240, line * 160))
                    ignore = dest / f"{i}-ignore.png"
                    Image.fromarray(hand * 255).save(ignore)
                    for key, mask in targets.items():
                        if key != "object" and i != checks[1]:
                            continue
                        path = dest / f"{i}-{key}.png"
                        Image.fromarray(mask & ~hand.astype(bool)).save(path)
                        observations.append(
                            dict(
                                episode=name,
                                instance=key,
                                frame=i,
                                mask=str(path),
                                ignore_mask=str(ignore),
                                min_iou=0.65,
                            )
                        )
        finally:
            writer.release()
        np.savez_compressed(truth / f"{name}.npz", object=poses)
        np.savez_compressed(
            dest / "measurements.npz",
            t=t,
            camera=views,
            intrinsics=K,
            hands=hands,
            masks=masks,
            human=ignores,
            image_size=SIZE,
        )
        videos.append(dict(id=name, path=str(video), split=split, sha256=sha256(video)))
        layouts[name] = dict(static=static, object=dict(name="object", asset=kind))
        events.append(
            dict(
                id=name,
                source_video_sha256=sha256(video),
                acting_hand="right",
                events={key: dict(time_interval_s=pair) for key, pair in EVENTS.items()},
            )
        )
    sheet.save(root / "inputs.jpg")
    write_json(root / "events.json", dict(episodes=events))
    write_json(
        root / "inputs.json",
        dict(assets=assets, episodes=layouts, observations=observations, videos=videos, noise=noise, small=small),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    generate(args.folder.resolve(), args.small)
