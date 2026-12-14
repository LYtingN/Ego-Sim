"""Interactive mjlab replay with mesh assets and motion trails.

Run `python -m ego_sim.viewer.replay /path/to/episode/mjlab --paused --open`
on a writable episode copy. The viewer stores playback tracks and reports there.
"""

import argparse
import json
import os
import signal
import threading
import time
import webbrowser
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import trimesh
import viser
from mjlab.viewer.viser.scene import MjlabViserScene
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.motion.playback import hand_surface, load_tracks, reference_paths
from ego_sim.motion.reference import ReferenceState
from ego_sim.viewer.scene import PARK, pose_vector
from ego_sim.viewer.simulation import RigidEpisode

COLORS = {"head": (110, 235, 145), "left": (65, 160, 255), "right": (255, 166, 65), "object": (235, 100, 200)}
BONES = np.array([(0 if j % 4 == 1 else j - 1, j) for j in range(1, 21)])


class ReplayViewer:
    """Play the selected reference in the native viewer."""

    def __init__(self, run, port=8765, episode_factory=RigidEpisode):
        self.run = run.resolve()
        self.demo = episode_factory(self.run, device="cpu")
        tracks, self.report = load_tracks(self.run, self.demo.episode)
        self.demo.episode.update(tracks)
        self.episode = self.demo.episode
        self.fitted_hands = {k: self.episode[k] for k in ("hands", "hand_vertices") if k in self.episode}
        np.savez_compressed(self.run / "replay-tracks.npz", **tracks)
        self.times = self.episode["t"]
        self.reference = ReferenceState(self.run, self.episode)
        self.report["reference_selection"] = self.reference.describe()
        self.task_overlay = None
        self.task_sampler = self.reference.task
        self.surface_sampler = self.reference.surface
        if self.surface_sampler:
            self.surface_side = self.reference.side
        if self.task_sampler:
            task = self.reference.task_sample(self.task_sampler.times)
            self.task_at_frames = self.reference.task_sample(self.times)
            self.task_overlay = dict(
                position=task["task_position"], quaternion=task["task_quat_wxyz"], valid=task["task_valid"]
            )
            if "planned_wrist_position" in task:
                self.task_overlay["wrist_position"] = task["planned_wrist_position"]
            self.task_playback_times = self.task_at_frames["playback_time_s"]
        self.action_last = int(np.searchsorted(self.times, self.report["object_interval_end_s"], side="right") - 1)
        self.lock = threading.RLock()
        self.playhead, self.dirty, self.stopped = float(self.times[0]), True, False
        self.current_frame = -1
        self.physics_accumulator = 0.0
        self.physics_time = 0.0
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="Ego Sim · mjlab replay")
        self.server.gui.configure_theme(dark_mode=True, brand_color=(65, 160, 255), show_share_button=False)
        self.server.scene.set_up_direction("+z")
        self._build_scene()
        self._build_controls()
        self.comparison = None
        self.comparison_updated = 0.0
        if self.demo.cfg.get("replay", {}).get("comparison_panels"):
            from ego_sim.viewer.rendering import ComparisonView

            self.comparison = ComparisonView(self.demo, self.run, self.server.get_port())
        self.server.on_client_connect(self._connect)
        self.draw(0)

    def _spheres(self, name, positions, radius, color, opacity=1.0):
        if not len(positions):
            positions = np.zeros((1, 3))  # Hidden GPU placeholder; missing tracks stay missing.
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=radius)
        return self.server.scene.add_batched_meshes_simple(
            name,
            mesh.vertices,
            mesh.faces,
            batched_wxyzs=np.tile([1.0, 0, 0, 0], (len(positions), 1)),
            batched_positions=np.asarray(positions, np.float32),
            batched_colors=color,
            opacity=None if opacity == 1.0 else opacity,
            lod="off",
            cast_shadow=False,
            receive_shadow=False,
        )

    def _build_scene(self):
        model = self.demo.sim.mj_model
        # Keep the mjlab prop and scene geometry; custom dynamic overlays replace
        # the fixed MANO snapshot and physics pads in this playback view.
        for i in range(model.ngeom):
            body = model.body(model.geom_bodyid[i]).name or ""
            if body.startswith(("left_", "right_")):
                model.geom_group[i] = 4
            elif body.startswith("object/"):
                model.geom_group[i] = 1
        self.scene = MjlabViserScene(self.server, model, num_envs=1)
        self.scene.camera_tracking_enabled = False
        self.scene.site_groups_visible = [False] * 6
        self.paths = reference_paths(self.episode, self.demo.cfg)
        if self.task_overlay is not None and "object" in self.paths:
            self.paths["object"] = self.task_at_frames["object_position"]
        if self.surface_sampler is not None and "object" in self.paths:
            covered = (self.times >= self.surface_sampler.times[0]) & (self.times <= self.surface_sampler.times[-1])
            self.paths["object"] = self.paths["object"].copy()
            self.paths["object"][covered] = self.surface_sampler.sample(self.times[covered])["object_position"]
        self.trails, self.trail_indices, self.markers, self.labels = {}, {}, {}, {}
        for name, path in self.paths.items():
            ids = np.flatnonzero(np.isfinite(path).all(-1))
            self.trail_indices[name] = ids
            self.trails[name] = self._spheres(f"/trajectories/{name}/history", path[ids], 0.009, COLORS[name])
            self.markers[name] = self.server.scene.add_icosphere(
                f"/trajectories/{name}/current",
                radius=0.025 if name == "head" else 0.017,
                color=COLORS[name],
                cast_shadow=False,
            )
            label = {
                "head": "HEAD (camera proxy)",
                "left": "LEFT WRIST",
                "right": "RIGHT WRIST",
                "object": "OBJECT (reference)",
            }[name]
            if name in {"left", "right"} and self.demo.cfg.get("hand_marker_kind") == "MANO translation proxy":
                label = f"{name.upper()} MANO translation proxy"
            self.labels[name] = self.server.scene.add_label(f"/trajectories/{name}/label", label)
        self.hand_meshes, self.joints, self.bones = {}, [], []
        for side, name in enumerate(("left", "right")):
            points = np.nan_to_num(self.episode["hands"][0, side])
            self.joints.append(self._spheres(f"/hands/{name}/joints", points, 0.006, COLORS[name]))
            self.bones.append(
                self.server.scene.add_line_segments(
                    f"/hands/{name}/bones", points=points[BONES], colors=COLORS[name], line_width=3.0
                )
            )
            mesh = hand_surface(self.episode, side)
            if mesh is not None:
                track, faces = mesh
                valid = np.flatnonzero(np.isfinite(track).all((1, 2)))
                vertices = track[valid[0]] if len(valid) else np.zeros_like(track[0])
                self.hand_meshes[side] = self.server.scene.add_mesh_simple(
                    f"/hands/{name}/mano",
                    vertices=vertices.astype(np.float32),
                    faces=faces,
                    color=COLORS[name],
                    side="double",
                    cast_shadow=False,
                )
        self.head_axes = self.server.scene.add_frame("/head_pose", axes_length=0.09, axes_radius=0.003)
        if self.task_overlay is not None:
            task = self.task_overlay
            self.task_trail = self._spheres(
                "/task_path/history", task["position"][task["valid"]], 0.007, (255, 225, 70)
            )
            self.task_frame = self.server.scene.add_frame("/task_path/current", axes_length=0.06, axes_radius=0.002)
            self.task_label = self.server.scene.add_label("/task_path/label", "操作点（规划轨迹）")
            if "wrist_position" in task:
                self.task_wrist_trail = self._spheres(
                    "/planned_wrist/history", task["wrist_position"][task["valid"]], 0.006, (90, 245, 245)
                )
                self.task_wrist_marker = self.server.scene.add_icosphere(
                    "/planned_wrist/current", radius=0.009, color=(90, 245, 245), cast_shadow=False
                )
                self.task_wrist_label = self.server.scene.add_label("/planned_wrist/label", "规划腕部")
        K = self.episode["intrinsics"]
        width, height = self.episode["image_size"]
        self.frustum = self.server.scene.add_camera_frustum(
            "/head_camera",
            fov=2 * np.arctan(height / (2 * K[1, 1])),
            aspect=width / height,
            scale=0.08,
            color=COLORS["head"],
        )
        all_points = np.concatenate(list(self.paths.values()))
        self.center = (np.nanmin(all_points, axis=0) + np.nanmax(all_points, axis=0)) / 2

    def _build_controls(self):
        gui = self.server.gui
        self.has_hands = bool(np.isfinite(self.episode["hands"][:, :, 0]).all(-1).any())
        legend = (
            "绿色 **head** · 蓝色 **左手腕** · 橙色 **右手腕**"
            if self.has_hands
            else "绿色 **相机轨迹** · 当前未恢复手部"
        )
        if "object" in self.paths:
            legend += " · 粉色 **物体参考轨迹**"
        if self.has_hands and self.demo.cfg.get("hand_marker_kind") == "MANO translation proxy":
            legend = "绿色 **相机** · 蓝色 **左手位置代理** · 橙色 **右手位置代理**（MANO 平移，非解码手腕）"
        gui.add_markdown("### Ego Sim · mjlab 回放\n" + legend)
        if hasattr(self, "run"):
            if self.demo.cfg["object"]["shape"] == "none":
                scope = "仅头手轨迹；本片段未导出交互物体。"
            else:
                asset = self.demo.cfg["object"]
                name = asset.get("label") or Path(asset.get("asset_npz", "object")).stem
                scope = (
                    f"含物体 **{name}**；仅轨迹回放。"
                    if self.demo.cfg.get("replay", {}).get("trajectory_only")
                    else f"含可交互物体 **{name}**；可切换“自由物理”。"
                )
            gui.add_markdown(f"当前片段：**{self.run.parent.name}** · {scope}")
        if self.demo.cfg.get("replay", {}).get("notice"):
            gui.add_markdown(self.demo.cfg["replay"]["notice"])
        self.status = gui.add_markdown("")
        self.play = gui.add_checkbox("播放", True)
        initialized = self.demo.cfg.get("object_motion") == "scene_initialization"
        self.mode = gui.add_dropdown(
            "状态来源",
            options=("接触约束参考", "原始视觉估计", "自由物理")
            if "object_raw" in self.episode
            else ("轨迹参考", "自由物理"),
            initial_value="接触约束参考" if "object_raw" in self.episode else "轨迹参考",
        )
        if self.demo.cfg["object"]["shape"] == "none":
            self.mode.options = ("轨迹参考",)
        elif initialized:
            self.mode.options = ("场景初始摆放", "自由物理")
            self.mode.value = "场景初始摆放"
        if self.demo.cfg.get("replay", {}).get("trajectory_only"):
            self.mode.options = ("规划轨迹", "原始视觉估计") if getattr(self, "task_sampler", None) else ("轨迹参考",)
            self.mode.value = self.mode.options[0]
        self.loop = gui.add_checkbox("循环", True)
        self.speed = gui.add_dropdown("速度", options=("0.25×", "0.5×", "1×", "2×"), initial_value="1×")
        self.scope = gui.add_dropdown("回放区间", options=("完整头手", "物体动作"), initial_value="完整头手")
        self.scope.visible = self.demo.cfg["object"]["shape"] != "none" and not initialized
        self.frame = gui.add_slider("帧 / 时间轴", min=0, max=len(self.times) - 1, step=1, initial_value=0)
        buttons = gui.add_button_group("逐帧", options=("回到开始", "上一帧", "下一帧"))
        self.view = gui.add_dropdown("视角", options=("自由观察", "头部第一视角"), initial_value="自由观察")
        reset_view = gui.add_button("恢复观察视角")
        with gui.add_folder("轨迹与显示"):
            if getattr(self, "task_overlay", None) is not None:
                self.show_task = gui.add_checkbox("操作点、规划腕部与朝向", True)
            proxy = self.demo.cfg.get("hand_marker_kind") == "MANO translation proxy"
            self.show_trails = {
                name: gui.add_checkbox(label, True)
                for name, label in (
                    ("head", "Head 小球轨迹"),
                    ("left", "左手位置代理轨迹" if proxy else "左手腕小球轨迹"),
                    ("right", "右手位置代理轨迹" if proxy else "右手腕小球轨迹"),
                )
            }
            if "object" in self.paths:
                self.show_trails["object"] = gui.add_checkbox("物体参考轨迹", True)
            self.past_only = gui.add_checkbox("仅显示已经走过的轨迹", False)
            self.radius = gui.add_slider("轨迹球半径 (m)", min=0.003, max=0.03, step=0.001, initial_value=0.013)
            self.show_labels = gui.add_checkbox("位置标签", False)
            self.show_joints = gui.add_checkbox("当前 21 关节与骨架", True)
            self.show_mesh = gui.add_checkbox("手部网格", True)
            self.show_mesh.visible = bool(self.hand_meshes)
            self.show_joints.visible = bool(np.isfinite(self.episode["hands"]).all((2, 3)).any())
            for side in ("left", "right"):
                self.show_trails[side].visible = bool(np.isfinite(self.paths[side]).all(-1).any())
            self.show_head = gui.add_checkbox("Head 朝向与相机", True)
            # Static assets are separate from the reconstructed background.
            # A texture background may already have had its furniture removed.
            self.show_static_objects = gui.add_checkbox(
                "显示场景物体", self.demo.cfg.get("replay", {}).get("show_static_objects", True)
            )
            self.show_static_objects.visible = bool(self.demo.cfg.get("physical_scene"))
            options = ("纹理网格", "隐藏背景")
            if self.demo.cfg.get("physical_scene"):
                options = ("实体场景", *options)
            default = self.demo.cfg.get("replay", {}).get("default_background", options[0])
            self.background = gui.add_dropdown(
                "场景背景", options=options, initial_value=default if default in options else options[0]
            )
        with gui.add_folder("原视频对照", expand_by_default=False):
            self.source_image = gui.add_image(
                np.zeros((180, 320, 3), np.uint8),
                label="采样 RGB（最近观测）" if "source_capture_index" in self.episode else "同步 RGB",
                format="jpeg",
            )
        valid_count = int(np.isfinite(self.episode["object"]).all((1, 2)).sum())
        if self.demo.cfg["object"]["shape"] == "none":
            object_note = "此回放仅含三点估计，没有本视频的物体轨迹或动力学抓握。"
        elif initialized:
            object_note = "物体资产可交互，当前摆放继承已有场景；本视频物体轨迹未恢复。"
        elif "object_state" in self.episode:
            object_note = f"物体参考位姿 {valid_count}/{len(self.times)} 帧；视觉拟合、插值和静置推断会逐帧标注。"
        elif "object_observed" in self.episode:
            object_note = f"物体有效位姿 {valid_count}/{len(self.times)} 帧；插值与缺失会标注。"
        else:
            object_note = f"物体有效位姿 {valid_count}/{len(self.times)} 帧；参考回放不代表动力学复现。"
        gui.add_markdown(
            f"Head 为相机位姿代理。{object_note}\n\n"
            "拖动时间轴会暂停；拖动画面可旋转、平移、缩放。第一视角隐藏 head 自身的小球以避免遮挡。"
        )

        @self.frame.on_update
        def seek(event):
            if event.client is not None:
                with self.lock:
                    self.play.value = False
                    self.playhead = float(self.times[self.frame.value])
                    self.dirty = True

        @buttons.on_click
        def step(event):
            with self.lock:
                self.play.value = False
                i = (
                    0
                    if event.target.value == "回到开始"
                    else self.frame.value + (-1 if event.target.value == "上一帧" else 1)
                )
                self.playhead = float(self.times[np.clip(i, 0, self.last_frame)])
                self.dirty = True

        @reset_view.on_click
        def reset(event):
            self.view.value = "自由观察"
            for client in self.server.get_clients().values():
                self._orbit(client)

        @self.scope.on_update
        def scope(event):
            with self.lock:
                self.frame.max = self.last_frame
                self.playhead = float(self.times[0])
                self.dirty = True

        @self.mode.on_update
        def mode_changed(event):
            with self.lock:
                self.play.value = False
                for key, value in self.fitted_hands.items():
                    self.episode[key] = (
                        self.episode.get(key + "_raw", value) if self.mode.value == "原始视觉估计" else value
                    )
                self.paths["left"] = self.episode["hands"][:, 0, 0]
                self.paths["right"] = self.episode["hands"][:, 1, 0]
                if "object" in self.paths:
                    poses = (
                        self.episode.get("object_raw", self.episode["object"])
                        if self.mode.value == "原始视觉估计"
                        else self.episode["object"]
                    )
                    self.paths["object"] = (
                        self.task_at_frames["object_position"]
                        if getattr(self, "task_sampler", None) and self.mode.value == "规划轨迹"
                        else poses[:, :3, 3]
                    )
                    self.trail_indices["object"] = np.flatnonzero(np.isfinite(self.paths["object"]).all(-1))
                self.physics_accumulator = 0.0
                self.physics_time = 0.0
                self.dirty = True

        with gui.add_folder(
            "刚体交互",
            visible=self.demo.cfg["object"]["shape"] != "none"
            and not self.demo.cfg.get("replay", {}).get("trajectory_only"),
        ):
            impulse_speed = gui.add_slider("施加速度 (m/s)", min=0.05, max=1.0, step=0.05, initial_value=0.25)
            manipulate = gui.add_button_group("操作", options=("重置物体", "+X", "-X", "+Y", "-Y", "+Z"))

        @manipulate.on_click
        def manipulate_object(event):
            with self.lock:
                if self.demo.cfg["object"]["shape"] == "none":
                    return
                pose = self.episode["object"][self.frame.value]
                if event.target.value == "重置物体":
                    if not np.isfinite(pose).all():
                        return
                    self.demo.set_object(pose_vector(pose))
                else:
                    velocity = np.zeros(6)
                    velocity["XYZ".index(event.target.value[1])] = impulse_speed.value * (
                        1 if event.target.value[0] == "+" else -1
                    )
                    self.demo.prop.write_root_link_velocity_to_sim(self.demo.tensor(velocity))
                self.mode.value = "自由物理"
                self.play.value = True
                self.dirty = True

        if self.demo.cfg["object"]["shape"] == "none":
            gui.add_markdown("本段显示三点估计轨迹。短缺口插值后平滑，长遮挡保留缺失。")
        elif self.demo.cfg.get("hand_tracking", True):
            gui.add_markdown(
                "轨迹参考显示恢复位姿；自由物理由 mjlab 的重力、指尖执行器和接触推进。刚体交互按钮施加初速度。"
            )
        else:
            gui.add_markdown(
                "轨迹参考显示恢复位姿；自由物理由 mjlab "
                "的重力和接触推进。刚体交互按钮施加初速度；当前没有物理手或抓取控制。"
            )
        gui.add_markdown(
            "当前为重建与接触诊断候选。尺度、材料参数和完整抓取尚未实测验证，不能据此认定 sim2real 已通过。"
        )

        for handle in [
            self.view,
            self.background,
            self.show_static_objects,
            self.radius,
            self.past_only,
            self.show_joints,
            self.show_mesh,
            self.show_head,
            self.show_labels,
            *self.show_trails.values(),
        ]:
            handle.on_update(self._changed)

    @property
    def last_frame(self):
        return self.action_last if self.scope.value == "物体动作" else len(self.times) - 1

    def _changed(self, event):
        with self.lock:
            self.dirty = True
            if event.target is self.view and self.view.value == "自由观察":
                for client in self.server.get_clients().values():
                    self._orbit(client)

    def _orbit(self, client):
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = self.center + [1.0, -1.15, 0.8]
        client.camera.look_at = self.center
        client.camera.near, client.camera.far = 0.01, 30.0

    def _connect(self, client):
        self._orbit(client)
        with self.lock:
            self.dirty = True

    def _update_scene_visibility(self, object_valid):
        self.scene.geom_groups_visible[1] = object_valid or self.mode.value == "自由物理"
        self.scene.geom_groups_visible[2] = self.background.value == "纹理网格"
        self.scene.geom_groups_visible[3] = False
        self.scene.geom_groups_visible[4] = self.mode.value == "自由物理"
        self.scene.geom_groups_visible[5] = self.show_static_objects.value
        self.scene._sync_visibilities()

    def draw(self, i):
        self.demo.set_tracking(i, reference=self.mode.value != "自由物理", time=self.playhead)
        poses = (
            self.episode.get("object_raw", self.episode["object"])
            if self.mode.value == "原始视觉估计"
            else self.episode["object"]
        )
        pose = poses[i]
        planned = getattr(self, "task_sampler", None) is not None and self.mode.value == "规划轨迹"
        task = self.reference.task_sample([self.playhead]) if planned else None
        surface = None
        sampler = getattr(self, "surface_sampler", None)
        if (
            sampler is not None
            and self.mode.value not in {"自由物理", "原始视觉估计"}
            and sampler.times[0] <= self.playhead <= sampler.times[-1]
        ):
            surface = sampler.sample([self.playhead])
            task = self.reference.task_sample([self.playhead])
            planned = True
        if planned:
            pose = np.eye(4)
            if task["object_valid"][0]:
                pose[:3, 3] = task["object_position"][0]
                pose[:3, :3] = Rotation.from_quat(task["object_quat_wxyz"][0], scalar_first=True).as_matrix()
            else:
                pose[:] = np.nan
        object_valid = bool(np.isfinite(pose).all() and self.demo.cfg["object"]["shape"] != "none")
        if self.mode.value != "自由物理":
            self.demo.set_object(pose_vector(pose) if object_valid else [*PARK, 1.0, 0, 0, 0])
        self.demo.sim.forward()
        with self.server.atomic():
            self._update_scene_visibility(object_valid)
            self.scene.update(self.demo.sim.data)
            if getattr(self, "task_overlay", None) is not None:
                visible = bool(planned and self.show_task.value and task["task_valid"][0])
                self.task_trail.visible = planned and self.show_task.value
                self.task_frame.visible = visible
                self.task_label.visible = visible
                if visible:
                    self.task_frame.position = task["task_position"][0]
                    self.task_frame.wxyz = task["task_quat_wxyz"][0]
                    self.task_label.position = task["task_position"][0]
                if hasattr(self, "task_wrist_marker"):
                    self.task_wrist_trail.visible = planned and self.show_task.value
                    self.task_wrist_marker.visible = self.task_wrist_label.visible = visible
                    if visible:
                        self.task_wrist_marker.position = self.task_wrist_label.position = task[
                            "planned_wrist_position"
                        ][0]
            for name, points in self.paths.items():
                ids = self.trail_indices[name]
                ids = ids[ids <= (min(i, self.last_frame) if self.past_only.value else self.last_frame)]
                visible = self.show_trails[name].value and not (name == "head" and self.view.value == "头部第一视角")
                visible = visible and not (name == "object" and self.mode.value == "自由物理")
                # Zero-opacity instances still write depth in some browser
                # splat renderers. Omit hidden samples and dim future colors.
                if len(ids) and len(ids) != len(self.trails[name].batched_positions):
                    self.trails[name].remove()
                    self.trails[name] = self._spheres(f"/trajectories/{name}/history", points[ids], 0.009, COLORS[name])
                self.trails[name].visible = visible and bool(len(ids))
                if len(ids):
                    self.trails[name].batched_positions = points[ids].astype(np.float32)
                    self.trails[name].batched_scales = np.full(len(ids), self.radius.value / 0.009, np.float32)
                    colors = np.tile(COLORS[name], (len(ids), 1)).astype(np.float32)
                    colors[ids > i] = colors[ids > i] * 0.5 + 35
                    self.trails[name].batched_colors = colors.astype(np.uint8)
                valid = bool(np.isfinite(points[i]).all())
                self.markers[name].visible = valid and visible
                self.labels[name].visible = valid and visible and self.show_labels.value
                if valid:
                    current = pose[:3, 3] if planned and name == "object" else points[i]
                    self.markers[name].position = current
                    self.labels[name].position = current + [0.0, 0.0, 0.045]
            for side in range(2):
                corrected = surface is not None and side == self.surface_side
                joints = surface["joints"][0] if corrected else self.episode["hands"][i, side]
                vertices = (
                    surface["vertices"][0]
                    if corrected
                    else (hand_surface(self.episode, side)[0][i] if side in self.hand_meshes else None)
                )
                valid = bool(np.isfinite(joints).all())
                self.joints[side].visible = self.bones[side].visible = (
                    valid and self.show_joints.value and self.mode.value != "自由物理"
                )
                if valid:
                    self.joints[side].batched_positions = joints.astype(np.float32)
                    self.bones[side].points = joints[BONES].astype(np.float32)
                if side in self.hand_meshes:
                    mesh_valid = bool(np.isfinite(vertices).all())
                    self.hand_meshes[side].visible = (
                        mesh_valid and self.show_mesh.value and self.mode.value != "自由物理"
                    )
                    if mesh_valid:
                        self.hand_meshes[side].vertices = vertices.astype(np.float32)
            head = self.episode["head"][i]
            if "intrinsics_per_frame" in self.episode:
                K = self.episode["intrinsics_per_frame"][i]
                self.frustum.fov = 2 * np.arctan(self.episode["image_size"][1] / (2 * K[1, 1]))
            quat = Rotation.from_matrix(head[:3, :3]).as_quat(scalar_first=True)
            for handle in (self.head_axes, self.frustum):
                handle.visible = self.show_head.value and self.view.value != "头部第一视角"
                handle.position, handle.wxyz = head[:3, 3], quat
            if self.view.value == "头部第一视角":
                for client in self.server.get_clients().values():
                    client.camera.position, client.camera.wxyz = head[:3, 3], quat
                    client.camera.fov = self.frustum.fov
            self.frame.value = i
            self.status.content = f"**{self.times[i]:.2f} / {self.times[self.last_frame]:.2f} s** · 帧 {i}\n\n" + (
                ("物体 + 相机" if object_valid else "相机 · 当前帧无物体姿态")
                + (" + 手部观测" if self.has_hands else " · 无手部观测")
            )
            if planned:
                self.status.content += (
                    "\n\ncan、操作点、腕部、操作手骨架与 mesh 为同一套接触修正输出；RGB 与原始轨迹另存。"
                    if surface is not None
                    else "\n\ncan、黄色操作点与青色腕部为规划输出；人手／RGB 为原始参考。"
                )
            if "object_state" in self.episode and self.mode.value != "自由物理" and not planned:
                labels = {
                    "silhouette_fit": "视觉轮廓拟合",
                    "interpolated": "相邻观测插值",
                    "inferred_stationary_head": "开始段静置推断",
                    "stationary_multiview_fit": "多帧静置拟合",
                    "inferred_stationary_tail": "放下后的静置推断",
                    "inferred_stationary_gap": "静置缺口推断",
                    "missing": "物体姿态缺失",
                }
                state = str(self.episode["object_state"][i])
                self.status.content += " · " + labels.get(state, state)
            if (
                object_valid
                and "object_state" not in self.episode
                and "object_observed" in self.episode
                and not self.episode["object_observed"][i]
            ):
                self.status.content += " · 物体短缺口插值"
            if "wrist_status" in self.episode:
                labels = {"observed": "采样估计／已平滑", "interpolated": "插值／已平滑", "missing": "缺失"}
                self.status.content += "\n\n头部相机代理 · " + " · ".join(
                    f"{side}：{labels.get(str(value), str(value))}"
                    for side, value in zip(["左手腕", "右手腕"], self.episode["wrist_status"][i], strict=False)
                )
            if "hand_status" in self.episode:
                labels = {"video_estimate": "视频姿态估计", "interpolated": "短缺口插值／平滑", "missing": "姿态缺失"}
                self.status.content += "\n\n" + " · ".join(
                    f"{side}手指／朝向：{labels.get(str(value), str(value))}"
                    for side, value in zip(["左", "右"], self.episode["hand_status"][i], strict=False)
                )
            if self.demo.cfg.get("object_motion") == "scene_initialization":
                self.status.content += (
                    "\n\n物体：自由物理响应"
                    if self.mode.value == "自由物理"
                    else "\n\n物体：已有场景初始摆放，非本视频轨迹"
                )
            if "source_capture_t" in self.episode:
                self.status.content += f"\n\n对照 RGB 采样时刻：{self.episode['source_capture_t'][i]:.3f} s"
            self.status.content += f"\n\n{self.mode.value}"
        source_index = int(self.episode["source_capture_index"][i]) if "source_capture_index" in self.episode else i
        image_path = self.run.parent / "capture/images" / f"{source_index:06d}.jpg"
        if image_path.exists():
            with Image.open(image_path) as source:
                self.source_image.image = np.asarray(source.convert("RGB").resize((320, 180)))
        self.current_frame, self.dirty = i, False
        if self.comparison and (not self.play.value or time.monotonic() - self.comparison_updated > 0.1):
            self.comparison.update(i, mode=self.mode.value, physics_time=self.physics_time)
            self.comparison_updated = time.monotonic()

    def serve(self, open_browser=False):
        url = self.comparison.url if self.comparison else f"http://127.0.0.1:{self.server.get_port()}"
        report = dict(self.report, pid=os.getpid(), url=url, state="running", mode="recorded pose replay in mjlab")
        (self.run / "replay-server.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Replay ready: {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        last = time.monotonic()
        try:
            while not self.stopped:
                now = time.monotonic()
                with self.lock:
                    if self.mode.value == "自由物理" and self.play.value and self.server.get_clients():
                        self.physics_accumulator += min(now - last, 0.1)
                        while self.physics_accumulator >= self.demo.dt:
                            self.demo.step()
                            self.physics_time += self.demo.dt
                            self.physics_accumulator -= self.demo.dt
                        self.dirty = True
                    elif self.play.value and self.server.get_clients():
                        scale = 1.0
                        if self.task_overlay is not None and self.mode.value == "规划轨迹":
                            scale = (self.task_playback_times[-1] - self.task_playback_times[0]) / (
                                self.times[-1] - self.times[0]
                            )
                        self.playhead += min(now - last, 0.2) * float(self.speed.value[:-1]) / scale
                        if self.task_overlay is not None and self.mode.value == "规划轨迹":
                            self.dirty = True
                        end = float(self.times[self.last_frame])
                        if self.playhead > end:
                            if self.loop.value:
                                self.playhead = float(self.times[0])
                            else:
                                self.playhead, self.play.value = end, False
                    i = int(np.clip(np.searchsorted(self.times, self.playhead, side="right") - 1, 0, self.last_frame))
                    if self.dirty or i != self.current_frame:
                        self.draw(i)
                last = now
                time.sleep(1 / 60)
        finally:
            if self.comparison:
                self.comparison.close()
            self.server.stop()
            self.demo.env.close()
            report["state"] = "stopped"
            (self.run / "replay-server.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def main():
    """Parse the replay options and start the viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local browser")
    parser.add_argument("--paused", action="store_true", help="Start at the first frame for scene inspection")
    args = parser.parse_args()
    viewer = ReplayViewer(args.run, args.port)
    if args.paused:
        viewer.play.value = False
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: setattr(viewer, "stopped", True))
    viewer.serve(args.open)


if __name__ == "__main__":
    main()
