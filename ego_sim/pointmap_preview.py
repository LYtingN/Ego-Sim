"""Inspect RGB pointmaps as textured surfaces in mjlab, without shape completion.

This is a visual diagnostic, not a rigid-object reconstruction. Uniformly sampled
frames are accumulated unchanged; moving objects can therefore leave ghosts.
Confidence and depth-edge filtering only remove unreliable mesh triangles.
"""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

from .scene import marker_spec, pose_vector

# First camera convention: x right, y down, z forward -> x right, y forward, z up.
WORLD_ROTATION = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def surface(frame, stride, confidence, relative_edge):
    points = frame["pts3d_world"][::stride, ::stride] @ WORLD_ROTATION.T
    depth = frame["pts3d_camera"][::stride, ::stride, 2]
    score = frame["confidence"][::stride, ::stride]
    valid = np.isfinite(points).all(-1) & (depth > 0) & (score >= confidence)
    h, w = depth.shape
    cells = np.arange(h * w).reshape(h, w)
    a, b, c, d = (cells[:-1, :-1].ravel(), cells[1:, :-1].ravel(),
                  cells[:-1, 1:].ravel(), cells[1:, 1:].ravel())
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([c, b, d], 1)])
    face_depth = depth.ravel()[faces]
    keep = valid.ravel()[faces].all(1)
    keep &= np.ptp(face_depth, axis=1) < relative_edge * np.maximum(face_depth.mean(1), 1e-6)
    faces = faces[keep]
    height, width = frame["rgb"].shape[:2]
    y, x = np.mgrid[0:height:stride, 0:width:stride]
    uv = np.stack([x / (width - 1), 1 - y / (height - 1)], -1).reshape(-1, 2)
    used, inverse = np.unique(faces, return_inverse=True)
    return points.reshape(-1, 3)[used], inverse.reshape(-1, 3), uv[used]


def add_surfaces(spec, meshes):
    for i, (vertices, faces, uv, rgb) in enumerate(meshes):
        name = f"raw_surface_{i}"
        spec.add_mesh(name=name, uservert=vertices.ravel(), userface=faces.ravel(),
                      usertexcoord=uv.ravel(), userfacetexcoord=faces.ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                      maxhullvert=64)
        spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=rgb.shape[1], height=rgb.shape[0], nchannel=3,
                         data=rgb[::-1].ravel())
        material = spec.add_material(name=name, emission=1., specular=0., shininess=0.)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                                meshname=name, material=name, contype=0, conaffinity=0,
                                group=2)


class PointmapEpisode:
    def __init__(self, run, keyframes=8, pixel_stride=4, confidence=2., relative_edge=.04):
        self.run = run
        self.output = run / "mjlab-preview"
        self.output.mkdir(exist_ok=True)
        self.files = sorted((run / "frames").glob("*.npz"))
        if not self.files:
            raise ValueError("No exported pointmap frames")
        selected = np.unique(np.linspace(0, len(self.files) - 1,
                                        min(keyframes, len(self.files))).round().astype(int))
        meshes = []
        for i in selected:
            with np.load(self.files[i]) as frame:
                vertices, faces, uv = surface(frame, pixel_stride, confidence, relative_edge)
                if len(faces):
                    meshes.append((vertices, faces, uv, frame["rgb"]))
        if not meshes:
            raise ValueError("No valid triangles at the selected confidence threshold")
        with np.load(run / "trajectory.npz") as data:
            trajectory = dict(data)
        transform = np.eye(4)
        transform[:3, :3] = WORLD_ROTATION
        with np.load(self.files[0]) as first:
            height, width = first["rgb"].shape[:2]
            camera = first["intrinsics"]
        self.episode = {"t": trajectory["t"], "image_size": np.array([width, height]),
                        "head": transform @ trajectory["camera_to_world"],
                        "hand_translation": trajectory["mano_translation_world"] @ WORLD_ROTATION.T}
        points = np.concatenate([mesh[0] for mesh in meshes])
        self.center = np.median(points, axis=0)
        bounds = np.percentile(points, [5, 95], axis=0)
        distance = max(float(np.linalg.norm(bounds[1] - bounds[0])), .5)
        head = EntityCfg(spec_fn=partial(marker_spec, "head", (.4, 1., .5, 1.),
                         camera_mount=np.array([0., 0., 0., 0., 1., 0., 0.]),
                         intrinsics=camera, image_size=[width, height]))
        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(entities={"head": head}, extent=distance,
                           spec_fn=partial(add_surfaces, meshes=meshes)),
            decimation=1, episode_length_s=60, actions={}, observations={},
            viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD,
                                width=width, height=height, lookat=tuple(self.center),
                                distance=distance, elevation=-30, azimuth=120,
                                geom_group=(1, 1, 1, 0, 0, 0),
                                site_group=(0, 0, 0, 0, 0, 0),
                                enable_shadows=False, enable_reflections=False))
        self.env = ManagerBasedRlEnv(cfg, device="cpu")
        self.env.reset()
        self.scene, self.sim = self.env.scene, self.env.sim
        self.cfg = {"render_background_mesh": True}
        mujoco.mj_saveModel(self.sim.mj_model, str(self.output / "scene.mjb"), None)
        self.report = {
            "representation": "raw accumulated RGB pointmaps triangulated into textured visual surfaces",
            "keyframes": selected.tolist(), "pixel_stride": pixel_stride,
            "confidence_threshold": confidence, "relative_depth_edge_threshold": relative_edge,
            "vertices": sum(len(m[0]) for m in meshes), "faces": sum(len(m[1]) for m in meshes),
            "manual_corrections": False, "hole_filling": False,
            "dynamic_object_separation": False, "collision_geometry": False,
            "physics_ready": False, "head": "camera proxy",
            "hand_markers": "MANO translation parameters; not decoded wrist joints",
            "world_rotation": WORLD_ROTATION.tolist(),
        }
        (self.output / "preview.json").write_text(json.dumps(self.report, indent=2) + "\n")

    def set_frame(self, index, renderer=None):
        pose = torch.tensor(pose_vector(self.episode["head"][index]), dtype=torch.float32)[None]
        self.scene["head"].write_mocap_pose_to_sim(pose)
        self.sim.forward()
        with np.load(self.files[index]) as frame:
            rgb, camera = frame["rgb"], frame["intrinsics"]
        if renderer is not None:
            cid = mujoco.mj_name2id(renderer._model, mujoco.mjtObj.mjOBJ_CAMERA, "head/ego")
            height, width = rgb.shape[:2]
            renderer._model.cam_intrinsic[cid] = [camera[0, 0], camera[1, 1],
                                                  width / 2 - camera[0, 2], height / 2 - camera[1, 2]]
        return rgb


def render(demo):
    width, height = map(int, demo.episode["image_size"])
    renderer = OffscreenRenderer(demo.sim.mj_model, demo.env.cfg.viewer, demo.scene)
    renderer.initialize()
    times = demo.episode["t"]
    fps = 1 / np.median(np.diff(times)) if len(times) > 1 else 1
    path = demo.output / "comparison.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (width * 3, height + 48), fps=fps,
             codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2,
             output_params=["-crf", "20", "-movflags", "+faststart"])
    writer.send(None)
    samples = set(np.linspace(0, len(times) - 1, min(5, len(times))).round().astype(int))
    sheet = Image.new("RGB", (width * 3, (height + 48) * len(samples)))
    row = 0
    try:
        for i, t in enumerate(times):
            rgb = demo.set_frame(i, renderer)
            renderer.update(demo.sim.data, camera="head/ego")
            ego = renderer.render()
            renderer.update(demo.sim.data)
            overview = renderer.render()
            panel = Image.new("RGB", (width * 3, height + 48), "#171717")
            for j, pixels in enumerate((rgb, ego, overview)):
                panel.paste(Image.fromarray(pixels), (width * j, 0))
            draw = ImageDraw.Draw(panel)
            for j, label in enumerate(("SOURCE RGB", "MJLAB / PREDICTED CAMERA", "MJLAB / FREE VIEW")):
                draw.text((width * j + 8, height + 5), label, fill="white")
            draw.text((8, height + 26), f"{t:.2f}s | Raw accumulated surfaces; moving-object ghosts possible; no collision model", fill="white")
            writer.send(np.asarray(panel))
            if i in samples:
                sheet.paste(panel, (0, row * (height + 48)))
                row += 1
    finally:
        writer.close()
        renderer.close()
    sheet.save(demo.output / "comparison-frames.jpg")
    print(path, flush=True)


def serve(demo, port):
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    from .replay_compare import ComparisonView

    capture = demo.run / "capture/images"
    capture.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(demo.files):
        with np.load(path) as data:
            Image.fromarray(data["rgb"]).save(capture / f"{i:06d}.jpg")
    server = viser.ViserServer(host="127.0.0.1", port=port, label="EgoHSI3R · mjlab")
    server.scene.set_up_direction("+z")
    scene = MjlabViserScene(server, demo.sim.mj_model, num_envs=1)
    scene.camera_tracking_enabled = False
    scene.geom_groups_visible[2] = True
    scene._sync_visibilities()
    server.gui.add_markdown("EgoHSI3R 原始场景表面；未分离移动物体、未建立碰撞体。手部小球表示 MANO 平移参数。")
    playing = server.gui.add_checkbox("播放", True)
    slider = server.gui.add_slider("帧", min=0, max=len(demo.files) - 1, step=1, initial_value=0)
    paths = {"Camera": demo.episode["head"][:, :3, 3],
             "Right MANO translation": demo.episode["hand_translation"][:, 0],
             "Left MANO translation": demo.episode["hand_translation"][:, 1]}
    for (name, points), color in zip(paths.items(), ((100, 235, 140), (255, 165, 65), (65, 160, 255))):
        for i, point in enumerate(points):
            if np.isfinite(point).all():
                server.scene.add_icosphere(f"/tracks/{name}/{i}", radius=.009,
                                          position=point, color=color, subdivisions=1)
    comparison = ComparisonView(demo, demo.output, port)

    @server.on_client_connect
    def connected(client):
        client.camera.look_at = demo.center
        client.camera.position = demo.center + np.array([1., -1., 1.]) * demo.env.cfg.viewer.distance * .6

    status = {"url": comparison.url, "viewer_port": port, "pid": os.getpid(), "running": True}
    status_path = demo.output / "server.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(comparison.url, flush=True)
    last_frame, last_tick = -1, time.monotonic()
    interval = float(np.median(np.diff(demo.episode["t"]))) if len(demo.files) > 1 else 1.
    try:
        while True:
            now = time.monotonic()
            if playing.value and server.get_clients() and now - last_tick >= interval:
                slider.value = (slider.value + 1) % len(demo.files)
                last_tick = now
            i = int(slider.value)
            if i != last_frame:
                demo.set_frame(i, comparison.renderer)
                scene.update(demo.sim.data)
                comparison.update(i, mode="原始表面重建；移动物体未分离")
                last_frame = i
            time.sleep(.02)
    finally:
        status["running"] = False
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        comparison.close()
        server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--keyframes", type=int, default=8)
    parser.add_argument("--pixel-stride", type=int, default=4)
    parser.add_argument("--confidence", type=float, default=2.)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8781)
    args = parser.parse_args()
    if args.keyframes < 1 or args.pixel_stride < 1:
        parser.error("Keyframes and pixel stride must be positive")
    demo = PointmapEpisode(args.run, args.keyframes, args.pixel_stride, args.confidence)
    try:
        if args.serve:
            serve(demo, args.port)
        else:
            render(demo)
    finally:
        demo.env.close()
