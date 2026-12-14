"""Inspect static photo reconstructions in native mjlab."""

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig
from PIL import Image, ImageDraw

from ego_sim.perception.calibrated import world_transform
from ego_sim.viewer.rendering import update_camera
from ego_sim.viewer.scene import background, marker_spec, pose_vector
from ego_sim.workflow.bootstrap import inspection_view


class PhotoScene:
    """Load a reconstructed photo scene into the viewer."""

    def __init__(self, run, evidence=False):
        self.run = run
        metadata_path = run / "preview-inputs.json"
        self.input_kind = (
            json.loads(metadata_path.read_text()).get("input_kind", "photos") if metadata_path.exists() else "photos"
        )
        self.output = run / ("mjlab-evidence" if evidence else "mjlab")
        self.output.mkdir(exist_ok=True)
        pred = dict(np.load(run / "predictions.npz"))
        surface = dict(np.load(run / "mesh/surface.npz"))
        if evidence:
            from ego_sim.geometry.completion import evidence_surface

            surface = evidence_surface(surface)
        self.evidence = evidence
        self.has_inferred_patches = bool(np.any(surface.get("bg_face_kind", np.array([])) == 2))
        world = world_transform(pred)
        calibrated = (run / "calibration.json").exists()
        if calibrated:
            self.input_kind = "calibrated RGB-D"
        surface["bg_xyz"] = surface["bg_xyz"] @ world[:3, :3].T
        height, width = pred["img_no_norm"].shape[1:3]
        self.rgb = np.clip(pred["img_no_norm"] * 255, 0, 255).astype(np.uint8)
        self.episode = dict(
            surface,
            camera=world @ pred["camera_poses"],
            intrinsics_per_frame=pred["intrinsics"],
            image_size=np.array([width, height]),
            t=np.arange(len(self.rgb)),
        )  # UI view index only; never a measured time.
        center = np.median(surface["bg_xyz"], axis=0)
        bounds = np.percentile(surface["bg_xyz"], [5, 95], axis=0)
        distance = max(float(np.linalg.norm(bounds[1] - bounds[0])), 0.5)
        view = inspection_view(surface["bg_xyz"], self.episode["camera"][0])
        # Reuse the calibrated camera entity name required by shared rendering.
        # It represents a selected input camera, not a recovered human head.
        camera = EntityCfg(
            spec_fn=partial(
                marker_spec,
                "head",
                (0, 0, 0, 0),
                camera_mount=np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                intrinsics=pred["intrinsics"][0],
                image_size=[width, height],
            )
        )
        cfg = ManagerBasedRlEnvCfg(
            scene=SceneCfg(
                entities={"head": camera},
                extent=distance,
                spec_fn=partial(
                    background,
                    support={},
                    episode=surface,
                    physical_scene={"static_objects": []},
                    appearance="baked_rgb",
                ),
            ),
            decimation=1,
            episode_length_s=60,
            actions={},
            observations={},
            viewer=ViewerConfig(
                origin_type=ViewerConfig.OriginType.WORLD,
                width=width,
                height=height,
                **view,
                geom_group=(1, 1, 1, 0, 0, 0),
                site_group=(0,) * 6,
                enable_shadows=False,
                enable_reflections=False,
            ),
        )
        self.env = ManagerBasedRlEnv(cfg, device="cpu")
        self.env.reset()
        self.scene, self.sim = self.env.scene, self.env.sim
        self.cfg = {"render_background_mesh": True, "comparison_input_kind": "photos"}
        self.center, self.distance = center, distance
        capture = run / "capture/images"
        capture.mkdir(parents=True, exist_ok=True)
        for i, rgb in enumerate(self.rgb):
            Image.fromarray(rgb).save(capture / f"{i:06d}.jpg", quality=95)
        self.set_view(0)
        mujoco.mj_saveModel(self.sim.mj_model, str(self.output / "scene.mjb"), None)
        (self.output / "scene.json").write_text(
            json.dumps(
                {
                    "kind": f"static surface from {self.input_kind}",
                    "views": len(self.rgb),
                    "human_trajectories": False,
                    "collision_model": False,
                    "scale_measured": calibrated,
                    "evidence_colors": evidence,
                    "has_inferred_local_patches": self.has_inferred_patches,
                    "world_rotation_for_display_only": world[:3, :3].tolist(),
                    "training_ready": False,
                },
                indent=2,
            )
            + "\n"
        )

    def set_view(self, index, renderer=None):
        pose = torch.tensor(pose_vector(self.episode["camera"][index]), dtype=torch.float32)[None]
        self.scene["head"].write_mocap_pose_to_sim(pose)
        self.sim.forward()
        if renderer is not None:
            update_camera(renderer, self.episode, index)


def render(demo, orbit=True):
    """Render the requested photo scene inspection views."""
    width, height = map(int, demo.episode["image_size"])
    renderer = OffscreenRenderer(demo.sim.mj_model, demo.env.cfg.viewer, demo.scene)
    renderer._model.vis.quality.offsamples = 0
    renderer.initialize()
    sheet = Image.new("RGB", (2 * width, (height + 28) * len(demo.rgb)), "#171717")
    rows = []
    try:
        for i, source in enumerate(demo.rgb):
            demo.set_view(i, renderer)
            renderer.update(demo.sim.data, camera="head/ego")
            pixels = renderer.render().copy()
            renderer.renderer.enable_segmentation_rendering()
            labels = renderer.render().copy()
            renderer.renderer.disable_segmentation_rendering()
            covered = labels[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
            Image.fromarray(covered.astype(np.uint8) * 255).save(demo.output / f"coverage-{i:02d}.png")
            error = (source.astype(float) - pixels) ** 2
            rows.append(
                {
                    "view": i,
                    "rendered_surface_pixel_fraction": float(covered.mean()),
                    "full_frame_psnr_db": float(10 * np.log10(255**2 / max(error.mean(), 1e-9))),
                }
            )
            y = i * (height + 28)
            sheet.paste(Image.fromarray(source), (0, y))
            sheet.paste(Image.fromarray(pixels), (width, y))
            ImageDraw.Draw(sheet).text(
                (8, y + height + 6), f"View {i + 1}: input RGB (left) / actual mjlab render (right)", fill="white"
            )
            Image.fromarray(pixels).save(demo.output / f"view-{i:02d}.png")
        sheet.save(demo.output / "comparison.jpg")
        report = {
            "views": rows,
            "held_out_evaluation": False,
            "evidence_colors": demo.evidence,
            "scope": "Input-view reprojection consistency, not independent reconstruction accuracy",
            "manual_corrections": False,
            "training_ready": False,
        }
        (demo.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        if not orbit:
            print(json.dumps(report), flush=True)
            return
        writer = imageio_ffmpeg.write_frames(
            str(demo.output / "orbit.mp4"),
            (width, height),
            fps=15,
            codec="libx264",
            pix_fmt_out="yuv420p",
            macro_block_size=2,
            output_params=["-crf", "20", "-movflags", "+faststart"],
        )
        writer.send(None)
        try:
            for angle in np.linspace(0, 360, 120, endpoint=False):
                renderer._cam.azimuth = float(angle)
                renderer.update(demo.sim.data)
                writer.send(renderer.render())
        finally:
            writer.close()
        print(json.dumps(report), flush=True)
    finally:
        renderer.close()


def serve(demo, port):
    """Start an interactive photo scene viewer."""
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene
    from scipy.spatial.transform import Rotation

    from ego_sim.viewer.rendering import ComparisonView

    server = viser.ViserServer(host="127.0.0.1", port=port, label="Ego Sim · photo reconstruction")
    server.scene.set_up_direction("+z")
    scene = MjlabViserScene(server, demo.sim.mj_model, num_envs=1)
    scene.camera_tracking_enabled = False
    scene.geom_groups_visible[2] = True
    scene.site_groups_visible = [False] * 6
    scene._sync_visibilities()
    server.gui.add_markdown(
        "多照片静态重建 · mjlab\n\n拖动观察表面，切换照片查看同相机渲染。未观测区域保持空缺；没有碰撞模型或人"
        "体轨迹，尚不能训练。"
    )
    if demo.has_inferred_patches:
        server.gui.add_markdown("包含局部推断补孔；证据视图：绿色为多视图支持，橙色为单视图支持，紫色为推断补孔。")
    slider = server.gui.add_slider("输入照片", min=1, max=len(demo.rgb), step=1, initial_value=1)
    for i, pose in enumerate(demo.episode["camera"]):
        K = demo.episode["intrinsics_per_frame"][i]
        width, height = demo.episode["image_size"]
        server.scene.add_camera_frustum(
            f"/input-cameras/{i + 1}",
            fov=float(2 * np.arctan(height / (2 * K[1, 1]))),
            aspect=float(width / height),
            scale=0.08,
            color=(80, 220, 150),
            position=pose[:3, 3],
            wxyz=Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True),
        )
    comparison = ComparisonView(demo, demo.output, port)

    @server.on_client_connect
    def connected(client):
        client.camera.look_at = demo.center
        client.camera.position = demo.center + np.array([1.0, -1.0, 1.0]) * demo.distance * 0.5

    (demo.output / "server.json").write_text(json.dumps({"url": comparison.url, "pid": os.getpid()}) + "\n")
    print(comparison.url, flush=True)
    previous = -1
    try:
        while True:
            index = int(slider.value) - 1
            if index != previous:
                demo.set_view(index, comparison.renderer)
                scene.update(demo.sim.data)
                comparison.update(index, mode="照片视角")
                previous = index
            time.sleep(0.03)
    finally:
        comparison.close()
        server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--evidence", action="store_true", help="Render face provenance instead of photograph textures")
    parser.add_argument("--no-orbit", action="store_true", help="Render only input-view comparisons")
    args = parser.parse_args()
    demo = PhotoScene(args.run, evidence=args.evidence)
    try:
        serve(demo, args.port) if args.serve else render(demo, orbit=not args.no_orbit)
    finally:
        demo.env.close()
