"""Render G1 task references with illustrative finger poses."""

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.retarget import DEX3_GRIP_OFFSET, status
from ego_sim.validation.robot import ReferenceGeometry, add_colliders

FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
CLOSED = np.array((0.0, 0.55, 0.9, -1.0, -1.1, -1.0, -1.1))
TASK_COLOR = (0.20, 0.85, 0.90, 1.0)
HEAD_COLOR = (0.35, 0.65, 1.0, 1.0)
SOURCE_COLOR = (1.0, 0.65, 0.27, 1.0)


def hand_spec(path, side, *, visual_rgb=None):
    """Construct the hand geometry for a reference preview."""
    import mujoco

    if visual_rgb is not None:
        rgb = np.asarray(visual_rgb, dtype=float)
        if rgb.shape != (3,) or not np.all((0 <= rgb) & (rgb <= 1)):
            raise ValueError("hand_rgb must contain three color components in [0, 1]")
    tree = ET.parse(path).getroot()
    wrist = copy.deepcopy(next(b for b in tree.iter("body") if b.get("name") == f"{side}_wrist_yaw_link"))
    wrist.set("pos", "0 0 0")
    wrist.set("quat", "1 0 0 0")
    wrist.set("mocap", "true")
    for joint in list(wrist.findall("joint")):
        wrist.remove(joint)
    for body in wrist.iter("body"):
        for index, geom in enumerate(list(body.findall("geom"))):
            visual = geom.get("contype", "1") == "0" and geom.get("conaffinity", "1") == "0"
            if body is wrist and geom.get("mesh") and "_hand_" not in geom.get("mesh", ""):
                body.remove(geom)
            else:
                geom.set("contype", "0" if visual else "1")
                geom.set("conaffinity", "0")
                geom.set("group", "1" if visual else "3")
                if visual and visual_rgb is not None:
                    geom.set("rgba", " ".join(map(str, rgb)) + " 1")
                geom.set("name", f"{body.get('name')}/{'visual' if visual else 'collision'}_{index}")
    names = {g.get("mesh") for g in wrist.iter("geom") if g.get("mesh")}
    xml = ET.Element("mujoco")
    meshdir = Path(path).parent / tree.find("compiler").get("meshdir", "meshes")
    ET.SubElement(xml, "compiler", angle="radian", meshdir=str(meshdir.resolve()))
    assets = ET.SubElement(xml, "asset")
    paths = []
    for mesh in tree.find("asset"):
        if mesh.get("name") in names:
            assets.append(copy.deepcopy(mesh))
            paths.append((meshdir / mesh.get("file")).resolve())
    ET.SubElement(xml, "worldbody").append(wrist)
    return mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode")), paths


def add_asset(spec, body, name, asset, visible=True):
    """Attach an asset to the reference scene."""
    import mujoco

    a = read_npz(asset)
    colliders = add_colliders(spec, body, name, a)
    if not visible:
        return colliders
    kwargs = {}
    if "uv" in a:
        kwargs = dict(usertexcoord=a["uv"].ravel(), userfacetexcoord=a["faces"].ravel())
    spec.add_mesh(
        name=name,
        uservert=a["vertices"].ravel(),
        userface=a["faces"].ravel(),
        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        **kwargs,
    )
    material = spec.add_material(name=name, rgba=[1, 1, 1, 1], specular=0.08, shininess=0.12)
    if "texture" in a and "uv" in a:
        rgb = a["texture"]
        spec.add_texture(
            name=name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=rgb.shape[1],
            height=rgb.shape[0],
            nchannel=3,
            data=rgb[::-1].ravel(),
        )
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    else:
        material.rgba = [0.55, 0.59, 0.64, 1]
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0, conaffinity=0)
    return colliders


def add_background(spec, path):
    """Load the existing photo/video surface mesh in its registered world frame."""
    import mujoco

    a = read_npz(path)
    faces, rgb = a["bg_tri"].ravel(), a["bg_rgb"]
    spec.add_mesh(
        name="background",
        uservert=a["bg_xyz"].ravel(),
        userface=faces,
        usertexcoord=a["bg_uv"].ravel(),
        userfacetexcoord=faces,
        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
    )
    spec.add_texture(
        name="background_rgb",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=rgb.shape[1],
        height=rgb.shape[0],
        nchannel=3,
        data=rgb[::-1].ravel(),
    )
    material = spec.add_material(name="background", specular=0, shininess=0, emission=0.4)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "background_rgb"
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH, meshname="background", material="background", contype=0, conaffinity=0, group=2
    )


def marker(scene, point, radius, color):
    """Add a marker to the visualization."""
    import mujoco

    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, [radius] * 3, point, np.eye(3).ravel(), color)
    scene.ngeom += 1


def line(scene, a, b, radius, color):
    """Draw a line between visualization landmarks."""
    import mujoco

    if not np.isfinite([a, b]).all() or np.linalg.norm(np.asarray(a) - b) < 1e-8:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
    scene.ngeom += 1


def render(request, output, preview=False):
    """Render the retargeted reference video."""
    import imageio_ffmpeg
    import mujoco

    request, output = Path(request).resolve(), Path(output).resolve()
    cfg = read_json(request)
    view_mode = cfg.get("view_mode", "overview")
    if view_mode not in ("overview", "ego"):
        raise ValueError("view_mode must be overview or ego")
    ego = view_mode == "ego"

    def resolve(key):
        return (request.parent / cfg[key]).resolve()

    reference_dir, scene_path, donor = resolve("reference"), resolve("scene"), resolve("dex3_xml")
    status(reference_dir)
    if output.exists() or output.is_relative_to(reference_dir) or output.is_relative_to(scene_path.parent):
        raise ValueError("Use a fresh video output outside the source directories")
    tr = read_npz(reference_dir / "g1-reference.npz")
    target_instance = str(tr.get("target_instance", "object"))
    head_requested = bool(tr.get("head_requested", True))
    scene_cfg = read_json(scene_path)
    from ego_sim.viewer.splats import SceneAppearance

    use_appearance = cfg.get("render_background", False) and cfg.get("use_gaussians", True)
    appearance = SceneAppearance(scene_cfg if use_appearance else {}, scene_path.parent)
    sources = {request, reference_dir / "manifest.json", reference_dir / "g1-reference.npz", scene_path, donor}
    if appearance.gaussians:
        sources.add((scene_path.parent / scene_cfg["gaussian_asset_npz"]).resolve())
    source_camera = source_lens = None
    if ego and cfg.get("camera_mode", "head") == "source":
        from ego_sim.motion.playback import camera_at_times

        camera_path = resolve("camera_reference")
        camera_data = read_npz(camera_path)
        source_camera = camera_at_times(camera_data["t"], camera_data["camera"], tr["source_time_s"])
        if "intrinsics" in camera_data and "image_size" in camera_data:
            from ego_sim.geometry.camera_model import native_intrinsics
            from ego_sim.motion.playback import linear_at

            K = camera_data.get(
                "intrinsics_per_frame", np.repeat(camera_data["intrinsics"][None], len(camera_data["t"]), axis=0)
            )
            source_size = camera_data["image_size"]
            K = linear_at(camera_data["t"], K, tr["source_time_s"])
            source_lens = np.array([native_intrinsics(k, source_size) for k in K])
        sources.add(camera_path)
    width, height, fps = int(cfg.get("width", 1440)), int(cfg.get("height", 900)), float(cfg.get("fps", 24))
    header, footer = (0, 0) if ego else (104, 132)
    panel_h, left_w = height - header - footer, width if ego else int(width * 0.62) // 2 * 2
    right_w = width if ego else width - left_w
    if min(left_w, right_w, panel_h) < 200 or width % 2 or height % 2 or fps <= 0:
        raise ValueError("Use even video dimensions, panels at least 200 px and a positive fps")
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(left_w, right_w), panel_h
    spec.visual.quality.offsamples = 2
    spec.visual.headlight.ambient = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.08, 0.08, 0.08]
    spec.worldbody.add_light(pos=[-1, -1, 3], dir=[0.2, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    if cfg.get("render_floor", True):
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[4, 4, 0.01],
            pos=[0, 0, cfg["floor_height_m"]],
            rgba=[0.16, 0.19, 0.23, 1],
            contype=0,
            conaffinity=0,
        )
    if cfg.get("render_background", False):
        background = (scene_path.parent / scene_cfg["background_asset_npz"]).resolve()
        add_background(spec, background)
        sources.add(background)
    missing_colliders = []
    for i, obj in enumerate(scene_cfg.get("physical_scene", {}).get("static_objects", [])):
        asset = (scene_path.parent / obj["asset_npz"]).resolve()
        sources.add(asset)
        body = spec.worldbody.add_body(pos=obj.get("position", [0, 0, 0]), quat=obj.get("quaternion", [1, 0, 0, 0]))
        if not add_asset(spec, body, f"asset_{i}", asset, visible=not obj.get("collision_only")):
            missing_colliders.append(obj["name"])
    moving = {}
    actors = scene_cfg.get("physical_scene", {}).get("moving_objects", [])
    if actors:
        from ego_sim.motion.playback import actor_poses, moving_poses

        episode_path = scene_path.parent / "episode.npz"
        episode = read_npz(episode_path)
        sources.add(episode_path)
        for i, obj in enumerate(actors):
            asset = (scene_path.parent / obj["asset_npz"]).resolve()
            sources.add(asset)
            name = f"actor_{i}"
            body = spec.worldbody.add_body(name=name, mocap=True)
            if not add_asset(spec, body, name, asset):
                missing_colliders.append(obj["name"])
            moving_poses(episode, obj["trajectory"])
            moving[name] = obj
    primary = scene_cfg.get("object", {}).get("shape", "none") != "none"
    if primary:
        asset = (scene_path.parent / scene_cfg["object"]["asset_npz"]).resolve()
        sources.add(asset)
        add_asset(spec, spec.worldbody.add_body(name="object", mocap=True), "object", asset)
    target_prefix = "object"
    if target_instance != "object":
        matches = [name for name, actor in moving.items() if actor["name"] == target_instance]
        if len(matches) != 1:
            raise ValueError("Robot reference contact target is absent from the scene")
        target_prefix = matches[0]
        poses = actor_poses(episode, moving[target_prefix], tr["source_time_s"])
        if not np.allclose(poses[:, :3, 3], tr["object_pose"][:, :3], atol=1e-6, rtol=0) or not np.allclose(
            poses[:, :3, :3],
            Rotation.from_quat(tr["object_pose"][:, 3:], scalar_first=True).as_matrix(),
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError("Robot target and scene actor motion differ")
    elif not primary:
        raise ValueError("Robot reference requires its primary task object")
    for side in ("left", "right"):
        hand, meshes = hand_spec(donor, side, visual_rgb=cfg.get("hand_rgb"))
        sources.update(meshes)
        spec.attach(hand, prefix=f"{side}/", frame=spec.worldbody.add_frame())
    if ego:
        eye = spec.worldbody.add_body(name="eye", mocap=True)
        lens = (
            dict(fovy=cfg["head_camera"]["fovy_deg"])
            if source_lens is None
            else dict(
                resolution=source_size,
                sensor_size=source_size,
                focal_pixel=source_lens[0, :2],
                principal_pixel=source_lens[0, 2:],
            )
        )
        eye.add_camera(name="ego", **lens)
        if source_camera is None:
            camera_cfg = cfg["head_camera"]
            mount = np.asarray(camera_cfg["position_from_head_m"], float)
            camera_rotation = Rotation.from_quat(camera_cfg["quaternion_wxyz"], scalar_first=True)
    frozen = {str(p): sha256(p) for p in sorted(sources)}
    model = spec.compile()
    if "key_light_scale" in cfg:
        scale = float(cfg["key_light_scale"])
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("key_light_scale must be finite and nonnegative")
        model.light_diffuse[0] *= scale
        model.light_specular[0] *= scale
    data = mujoco.MjData(model)
    object_id = model.body("object").mocapid[0] if primary else None
    moving_ids = {name: model.body(name).mocapid[0] for name in moving}
    eye_id = model.body("eye").mocapid[0] if ego else None
    hand_ids = [model.body(f"{side}/{side}_wrist_yaw_link").mocapid[0] for side in ("left", "right")]
    fingers = [[model.joint(f"{side}/{side}_hand_{j}_joint").qposadr[0] for j in FINGERS] for side in ("left", "right")]
    closed = np.stack((CLOSED, -CLOSED))
    cams = []
    for name in () if ego else ("overview", "closeup"):
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        for key, value in cfg[name].items():
            setattr(camera, key, value)
        cams.append(camera)
    task_t = tr["source_time_s"]
    start, stop = cfg.get("time_window_s", [float(task_t[0]), float(task_t[-1])])
    if not task_t[0] <= start < stop <= task_t[-1]:
        raise ValueError("Video interval must be within the source timeline")
    times = np.linspace(start, stop, int(np.ceil((stop - start) * fps)) + 1)
    if preview:
        times = np.linspace(start, stop, 5)
    hand = int(tr["acting_side"])
    geometry = ReferenceGeometry(model, ("left", "right")[hand], missing_colliders, target_prefix)
    path = tr["task_position"]
    trail_ids = np.linspace(0, len(task_t) - 1, min(180, len(task_t))).astype(int)
    fontpath = cfg.get("font", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    labels = not ego or cfg.get("show_labels", True)
    fonts = [ImageFont.truetype(fontpath, size) for size in (30, 21, 18)] if labels else []
    output.mkdir(parents=True)
    write_json(output / "request.json", cfg)

    def set_pose(i):
        for name, actor in moving.items():
            pose = actor_poses(episode, actor, task_t[i])[0]
            index = moving_ids[name]
            data.mocap_pos[index] = pose[:3, 3]
            data.mocap_quat[index] = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        if object_id is not None:
            obj = tr["object_pose"][i]
            valid = tr["object_valid"][i]
            if target_instance != "object":
                from ego_sim.motion.playback import poses_at

                pose = poses_at(episode["t"], episode["object"], [task_t[i]])[0]
                obj = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)]
                valid = True
            data.mocap_pos[object_id] = obj[:3] if valid else [0, 0, -100]
            data.mocap_quat[object_id] = obj[3:] if valid else [1, 0, 0, 0]
        for side in (0, 1):
            valid = tr["visible"][i, side + 1]
            wrist = tr["poses"][i, side + 1]
            data.mocap_pos[hand_ids[side]] = wrist[:3] if valid else [0, 0, -100]
            data.mocap_quat[hand_ids[side]] = wrist[3:] if valid else [1, 0, 0, 0]
            weight = float(tr.get("contact_weight", np.zeros(len(task_t)))[i]) if side == hand else 0.0
            data.qpos[fingers[side]] = closed[side] * 0.5 * weight
        if ego:
            if source_camera is not None:
                data.mocap_pos[eye_id] = source_camera[i, :3, 3]
                data.mocap_quat[eye_id] = Rotation.from_matrix(
                    source_camera[i, :3, :3] @ np.diag([1.0, -1.0, -1.0])
                ).as_quat(scalar_first=True)
                if source_lens is not None:
                    model.cam_intrinsic[model.camera("ego").id] = source_lens[i]
            else:
                head = tr["poses"][i, 0]
                if not tr["visible"][i, 0]:
                    raise ValueError("Cannot render an ego camera at an unsupported head pose")
                facing = Rotation.from_quat(head[3:], scalar_first=True)
                data.mocap_pos[eye_id] = head[:3] + facing.apply(mount)
                data.mocap_quat[eye_id] = (facing * camera_rotation).as_quat(scalar_first=True)
        mujoco.mj_kinematics(model, data)

    for i in np.flatnonzero((task_t >= start) & (task_t <= stop)):
        set_pose(i)
        geometry.sample(
            data,
            i,
            task_t[i],
            tr["visible"][i, hand + 1],
            tr["object_valid"][i],
            tr.get("contact_certain", np.zeros(len(task_t), bool))[i],
        )
    report = geometry.report()
    report["target_instance"] = target_instance
    write_json(output / "geometry.json", report)
    geometry_rows = {row["index"]: row for row in geometry.rows}
    capture_frames = {len(times) // 4, len(times) // 2, 3 * len(times) // 4}
    for role in ("object", "scene"):
        pair = report[f"deepest_{role}_pair"]
        if pair:
            capture_frames.add(int(np.argmin(abs(times - pair["source_time_s"]))))
    writer, renderers = None, []
    screenshots = []
    try:
        renderers = [mujoco.Renderer(model, width=w, height=panel_h) for w in ((width,) if ego else (left_w, right_w))]
        if not preview:
            writer = imageio_ffmpeg.write_frames(
                str(output / "retarget-3d.mp4"),
                (width, height),
                fps=fps,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                output_params=["-crf", "19", "-movflags", "+faststart"],
            )
            writer.send(None)
        for frame, stamp in enumerate(times):
            i = int(np.argmin(abs(task_t - stamp)))
            set_pose(i)
            mujoco.mj_forward(model, data)
            canvas = Image.new("RGB", (width, height), "#101b2b")
            centre = path[i]
            robot_wrist = tr["poses"][i, hand + 1, :3]
            if not ego and tr["task_valid"][i]:
                cams[1].lookat = (centre + robot_wrist) / 2
            for panel, renderer in enumerate(renderers):
                renderer.update_scene(data, camera="ego" if ego else cams[panel])
                visual = renderer.scene
                if panel == 0 and not ego:
                    for a, b in zip(trail_ids[:-1], trail_ids[1:], strict=False):
                        if tr["task_valid"][a : b + 1].all():
                            line(visual, path[a], path[b], 0.0025, (*TASK_COLOR[:3], 0.6))
                    for xyz, color in ((tr["source_head_pos"][i], SOURCE_COLOR), (tr["poses"][i, 0, :3], HEAD_COLOR)):
                        if np.isfinite(xyz).all():
                            marker(visual, xyz, 0.045, color)
                    line(visual, tr["source_head_pos"][i], tr["poses"][i, 0, :3], 0.0025, [0.8, 0.8, 0.8, 0.8])
                if tr["task_valid"][i] and (not ego or cfg.get("show_trajectory", False)):
                    marker(visual, robot_wrist, 0.009, SOURCE_COLOR)
                    line(visual, robot_wrist, centre, 0.0035, TASK_COLOR)
                    for axis in np.eye(3):
                        line(visual, centre - 0.05 * axis, centre + 0.05 * axis, 0.0015, TASK_COLOR)
                canvas.paste(Image.fromarray(appearance.render(renderer)), (0 if panel == 0 else left_w, header))
            draw = ImageDraw.Draw(canvas)
            if ego and labels:
                draw.rounded_rectangle((16, 16, 420, 65), radius=8, fill="#101b2b")
                camera_label = (
                    "仿真第一视角 · 源视频相机" if source_camera is not None else "G1 头部相机 · 仿真第一视角"
                )
                draw.text((30, 22), camera_label, font=fonts[1], fill="#e9f2ff")
                draw.rounded_rectangle((16, height - 47, 450, height - 12), radius=6, fill="#101b2b")
                draw.text(
                    (28, height - 44),
                    f"轨迹参考回放  |  {stamp - start:05.2f} / {stop - start:.2f} s",
                    font=fonts[2],
                    fill="#b9cede",
                )
            elif not ego:
                draw.text((26, 10), "G1 / Dex3 · 保持任务抓握中心的 3D 参考", font=fonts[0], fill="#edf4ff")
                subtitle = "抓握中心 XYZ 不变   /   腕部按手掌几何换算"
                subtitle += "   /   head 独立适配" if head_requested else "   /   手部参考"
                draw.text((26, 56), subtitle, font=fonts[1], fill="#a9bdcf")
                for x, text in ((18, "场景全局 · 原始任务路径"), (left_w + 18, "手部近景 · Dex3 腕部偏移")):
                    draw.rounded_rectangle((x - 8, header + 10, x + 310, header + 46), radius=6, fill="#152234")
                    draw.text((x, header + 12), text, font=fonts[2], fill="#eef6ff")
                if head_requested and tr["visible"][i, 0]:
                    human_height = tr["source_head_pos"][i, 2] - cfg["floor_height_m"]
                    robot_height = tr["poses"][i, 0, 2] - cfg["floor_height_m"]
                    draw.rounded_rectangle((10, header + 52, 328, header + 86), radius=6, fill="#152234")
                    draw.text(
                        (18, header + 54),
                        f"head 离地：{human_height:.2f} m → {robot_height:.2f} m",
                        font=fonts[2],
                        fill="#aecdf6",
                    )
                draw.line((left_w, header, left_w, height - footer), fill="#253951", width=3)
                y = height - footer + 12
                legend = (
                    (
                        (26, SOURCE_COLOR, "原始 head / 机器人腕点"),
                        (420, HEAD_COLOR, "G1 head"),
                        (640, TASK_COLOR, "任务抓握中心与路径"),
                    )
                    if head_requested
                    else ((26, SOURCE_COLOR, "机器人腕点"), (420, TASK_COLOR, "任务抓握中心与路径"))
                )
                for x, color, label in legend:
                    draw.ellipse((x, y + 7, x + 14, y + 21), fill=tuple(int(255 * c) for c in color[:3]))
                    draw.text((x + 24, y), label, font=fonts[2], fill="#d7e4f0")
                if tr["task_valid"][i]:
                    q = tr["poses"][i, hand + 1, 3:]
                    grip = robot_wrist + Rotation.from_quat(q, scalar_first=True).apply(DEX3_GRIP_OFFSET[hand])
                    error = np.linalg.norm(grip - centre) * 1000
                    metric = (
                        (
                            f"抓握中心误差 < 0.001 mm    世界 XYZ = ({centre[0]:+.3f}, "
                            f"{centre[1]:+.3f}, {centre[2]:+.3f}) m"
                        )
                        if error < 0.001
                        else f"抓握中心误差 {error:.3f} mm"
                    )
                else:
                    metric = "当前任务参考缺失；没有补造抓握目标"
                draw.text((26, y + 30), metric, font=fonts[2], fill="#69dedb")
                measured = geometry_rows.get(i, {}).get("object")
                detail = "物体距离未测量"
                if measured is not None:
                    distance = measured["signed_distance_m"] * 1000
                    detail = f"物体{'穿透' if distance < 0 else '间隙'} {abs(distance):.1f} mm"
                draw.text((26, y + 60), f"示意指姿 · 碰撞几何：{detail}", font=fonts[2], fill="#9aabbe")
                draw.text(
                    (width - 225, y + 60),
                    f"{stamp - start:05.2f} / {stop - start:.2f} s",
                    font=fonts[2],
                    fill="#d7e4f0",
                )
                draw.rectangle((26, height - 17, width - 26, height - 12), fill="#2a3a4e")
                draw.rectangle(
                    (26, height - 17, 26 + (width - 52) * (stamp - start) / (stop - start), height - 12), fill="#50c9d1"
                )
            if writer is not None:
                writer.send(np.asarray(canvas))
            if preview or frame in capture_frames:
                target = output / f"frame-{frame:04d}.jpg"
                canvas.save(target, quality=94)
                screenshots.append(target)
            if frame % int(max(1, fps * 2)) == 0:
                print(f"Render {frame}/{len(times)}", flush=True)
    finally:
        if writer is not None:
            writer.close()
        for renderer in renderers:
            renderer.close()
    if frozen != {str(p): sha256(p) for p in sorted(sources)}:
        raise ValueError("A source changed during rendering")
    write_json(
        output / "render.json",
        dict(
            reference_only=True,
            dynamics_steps=0,
            full_body_ik=False,
            view_mode=view_mode,
            target_instance=target_instance,
            source_intrinsics_applied=source_lens is not None,
            camera_mode=cfg.get("camera_mode", "head") if ego else "orbit",
            sampling="nearest robot source sample, shared by hands, primary object, moving actors and camera",
            background_representation="existing_textured_mesh" if cfg.get("render_background") else "scene_assets",
            gaussian_appearance=appearance.gaussians is not None,
            labels=labels,
            finger_closure="illustrative half-close template weighted by source contact",
            fps=fps,
            frames=len(times),
            source_time_window_s=[start, stop],
            source_sha256=frozen,
            renderer_sha256=sha256(__file__),
            preview=preview,
            camera_model_sha256=sha256(Path(__file__).parents[1] / "geometry/camera_model.py"),
            geometry_validator_sha256=sha256(Path(__file__).parents[1] / "validation/robot.py"),
            output_sha256={
                p.name: sha256(p) for p in output.iterdir() if p.suffix in (".mp4", ".jpg") or p.name == "geometry.json"
            },
        ),
    )
    print(str(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    render(args.request, args.output, args.preview)
