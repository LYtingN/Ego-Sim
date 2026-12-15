"""Adapt a frozen mesh replay or a passive MJCF recording to a common optical-center/palm timeline."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.geometry.camera_model import native_intrinsics
from ego_sim.io import read_json, read_npz
from ego_sim.motion.landmarks import from_episode, nearest
from ego_sim.motion.playback import SurfaceContactPlayback, actor_poses
from ego_sim.viewer.retarget_video import add_asset, add_background

CV_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def contact(folder, cfg, episode):
    """Use the released correction only where supported, keep unobserved palms missing."""
    poses = episode["object"].copy()
    if "surface_contact" in cfg:
        data = read_npz(folder / cfg["surface_contact"]["file"])
        t = episode["t"]
        active = np.flatnonzero((t >= data["t"][0]) & (t <= data["t"][-1]))
        if len(active):
            state = SurfaceContactPlayback(data).sample(t[active])
            poses[active, :3, :3] = state["object_rotation"]
            poses[active, :3, 3] = state["object_position"]
            side = int(data["side"])
            support = data["source_hand_supported"][nearest(data["t"], t[active])]
            use = support.astype(bool) & np.isfinite(episode["hands"][active, side]).all((1, 2))
            episode["hands"][active[use], side] = state["joints"][use]
            labels = episode.get("hand_status", np.full((len(t), 2), "reference")).astype("U64")
            labels[active[use], side] = np.char.add("fit+", labels[active[use], side])
            episode["hand_status"] = labels
    return poses


class Recording:
    """Load a frozen timeline once, without compiling the previous MuJoCo world."""

    def __init__(self, folder, *, environment=False):
        self.folder = Path(folder)
        self.cfg = read_json(self.folder / "scene.json")
        self.episode = e = read_npz(self.folder / "episode.npz")
        self.w, self.h = map(int, e["image_size"])
        if "intrinsics_per_frame" in e:
            self.lens = np.array([native_intrinsics(k, (self.w, self.h)) for k in e["intrinsics_per_frame"]])
            if len(self.lens) != len(e["t"]):
                raise ValueError("Expected one calibration per timestamp")
        else:
            lens = native_intrinsics(e["intrinsics"], (self.w, self.h))
            self.lens = np.broadcast_to(lens, (len(e["t"]), 4))
        self.assets = {}
        self.tracks = {}
        if not environment:
            self.assets["prop"] = self.cfg.get("object")
            self.tracks["prop"] = contact(self.folder, self.cfg, e)
            for item in self.cfg["physical_scene"].get("moving_objects", []):
                name = item["name"]
                if name in self.assets:
                    raise ValueError(f"Duplicate actor: {name}")
                self.assets[name] = item
                self.tracks[name] = actor_poses(e, item, e["t"])


def mesh_replay(recording):
    folder, cfg, episode = recording.folder, recording.cfg, recording.episode
    spec = mj.MjSpec()
    spec.visual.headlight.ambient = [0.78] * 3
    spec.visual.headlight.diffuse = [0.22] * 3
    spec.visual.headlight.specular = [0] * 3
    width, height = map(int, episode["image_size"])
    spec.worldbody.add_camera(
        name="ego",
        resolution=[width, height],
        sensor_size=[width, height],
        focal_pixel=episode["intrinsics"].diagonal()[:2],
    )
    if cfg.get("background_asset_npz"):
        add_background(spec, folder / cfg["background_asset_npz"])
        spec.material("background").emission = 0.02
    layout = cfg["physical_scene"]
    for item in layout["static_objects"]:
        body = spec.worldbody.add_body(pos=item["position"], quat=item["quaternion"])
        add_asset(spec, body, item["name"], folder / item["asset_npz"], visible=not item.get("collision_only"))
    for key, item in recording.assets.items():
        body = spec.worldbody.add_body(name=key, mocap=True)
        add_asset(spec, body, key, folder / item["asset_npz"])
    return spec.compile()


class PointScene:
    """Visual-only replay copy. Dynamic simulation remains a separate experiment."""

    def __init__(self, folder, environment=None, authored=None):
        source = folder if isinstance(folder, Recording) else Recording(folder, environment=environment is not None)
        self.folder, self.cfg, self.episode = source.folder, source.cfg, source.episode
        self.w, self.h, self.lens = source.w, source.h, source.lens
        e = self.episode
        self.actors = {}
        self.qpos = None
        world = np.eye(4)
        if environment is not None:
            ref = read_npz(environment / "reference.npz")
            world = ref["world_from_source"]
            if not (
                np.array_equal(ref["t"], e["t"])
                and np.allclose(ref["camera_gl"], world @ e["camera"] @ CV_GL, atol=1e-6, rtol=0)
                and np.allclose(ref["intrinsic"], self.lens, atol=1e-4, rtol=0)
            ):
                raise ValueError("Camera binding mismatch between MJCF and episode")
            self.model = mj.MjModel.from_xml_path(str((authored or environment) / "scene.xml"))
            self.qpos = ref["qpos"]
            if self.qpos.shape != (len(e["t"]), self.model.nq):
                raise ValueError("Invalid joint timeline")
        elif authored:
            self.model = mj.MjModel.from_xml_path(str(authored / "scene.xml"))
            binding = read_json(authored / "binding.json")
            world = np.array(binding["world_from_source"])
            self.qpos = np.tile(self.model.qpos0, (len(e["t"]), 1))
            for key, track in source.tracks.items():
                poses = world @ track
                ok = np.isfinite(poses).all((1, 2))
                offset = int(self.model.joint(key + "-joint").qposadr[0])
                self.qpos[~ok, offset + 2] = -100.0
                self.qpos[ok, offset : offset + 3] = poses[ok, :3, 3]
                self.qpos[ok, offset + 3 : offset + 7] = Rotation.from_matrix(poses[ok, :3, :3]).as_quat(
                    scalar_first=True
                )
            for key, pairs in binding["hinges"].items():
                ts, angles = np.array(pairs).T
                self.qpos[:, self.model.joint(key).qposadr[0]] = np.interp(e["t"], ts, angles)
        else:
            self.model = mesh_replay(source)
            self.actors = source.tracks
        self.cameras = world @ e["camera"] @ CV_GL
        if not np.isfinite(self.cameras).all():
            raise ValueError("Cannot render invalid cameras")
        self.points = from_episode(e, world)
        self.model.vis.global_.offwidth = max(768, self.w)
        self.model.vis.global_.offheight = max(640, self.h)
        self.model.vis.quality.offsamples = 2
        self.data = mj.MjData(self.model)
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.options.sitegroup[:] = 0

    def set_frame(self, i):
        m, d = self.model, self.data
        if self.qpos is not None:
            d.qpos[:] = self.qpos[i]
        for name, poses in self.actors.items():
            j = m.body(name).mocapid[0]
            if np.isfinite(poses[i]).all():
                d.mocap_pos[j] = poses[i, :3, 3]
                d.mocap_quat[j] = Rotation.from_matrix(poses[i, :3, :3]).as_quat(scalar_first=True)
            else:
                d.mocap_pos[j] = [0, 0, -100]
        cam = m.camera("ego")
        cam.pos[:] = self.cameras[i, :3, 3]
        cam.quat[:] = Rotation.from_matrix(self.cameras[i, :3, :3]).as_quat(scalar_first=True)
        m.cam_intrinsic[cam.id] = self.lens[i]
        mj.mj_forward(m, d)
