"""Run the reconstructed scene through mjlab, with free dynamics or reference playback."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from ego_sim.io import scene_assets
from ego_sim.motion.playback import actor_poses
from ego_sim.viewer.environment import environment_cfg
from ego_sim.viewer.scene import FINGERTIPS, PARK, pose_vector


class RigidEpisode:
    """Run one native scene in reference or free-object mode."""

    def __init__(self, run, device="cpu"):
        with np.load(run / "episode.npz", allow_pickle=False) as data:
            self.episode = dict(data)
        self.cfg = json.loads((run / "scene.json").read_text())
        if self.cfg.get("background_asset_npz"):
            with np.load((run / self.cfg["background_asset_npz"]).resolve(), allow_pickle=False) as data:
                self.episode.update({k: data[k] for k in ("bg_xyz", "bg_tri", "bg_uv", "bg_rgb")})
        for asset in scene_assets(self.cfg):
            if "asset_npz" in asset:
                asset["asset_npz"] = str((run / asset["asset_npz"]).resolve())
        self.env = ManagerBasedRlEnv(environment_cfg(self.cfg, self.episode), device=device)
        self.env.reset()
        self.scene, self.sim = self.env.scene, self.env.sim
        self.dt = self.env.physics_dt
        self.device = device
        self.prop = self.scene["object"]
        self.tip_targets = np.tile(PARK, (10, 1))
        self.first = int(np.flatnonzero(np.isfinite(self.episode["object"][:, 0, 0]))[0])
        self.moving = {a["name"]: a for a in self.cfg.get("physical_scene", {}).get("moving_objects", [])}
        for actor in self.moving.values():
            actor_poses(self.episode, actor, self.episode["t"][0])
        self.sim.forward()

    def tensor(self, vector):
        return torch.as_tensor(vector, dtype=torch.float32, device=self.device).reshape(1, -1)

    def set_object(self, pose):
        self.prop.write_root_link_pose_to_sim(self.tensor(pose))
        self.prop.write_root_link_velocity_to_sim(self.tensor(np.zeros(6)))

    def move_marker(self, key, position, quat=(1.0, 0.0, 0.0, 0.0)):
        self.scene[key].write_mocap_pose_to_sim(self.tensor(np.r_[position, quat]))

    def step(self):
        targets = self.tip_targets if self.cfg.get("hand_tracking", True) else np.empty(0)
        self.env.step(self.tensor(targets))

    def observation(self):
        return self.prop.data.root_link_pos_w[0].detach().cpu().numpy().copy()

    def set_camera(self, camera):
        head = camera @ np.asarray(self.cfg.get("camera_from_head", np.eye(4)))
        self.move_marker("head", head[:3, 3], pose_vector(head)[3:])

    def set_tracking(self, i, reference=False, time=None):
        if reference:
            stamp = self.episode["t"][i] if time is None else time
            for name, actor in self.moving.items():
                pose = actor_poses(self.episode, actor, stamp)[0]
                if "hinge" in actor:
                    angle = np.interp(stamp, self.episode["t"], self.episode[actor["hinge"]["angle_key"]])
                    self.scene[name].write_joint_state_to_sim(self.tensor([angle]), self.tensor([0.0]))
                else:
                    self.scene[name].write_root_link_pose_to_sim(self.tensor(pose_vector(pose)))
                    self.scene[name].write_root_link_velocity_to_sim(self.tensor(np.zeros(6)))
        head = self.episode["head"][i]
        if np.isfinite(head).all():
            self.move_marker("head", head[:3, 3], pose_vector(head)[3:])
        else:
            self.move_marker("head", PARK)
        if not self.cfg.get("hand_tracking", True):
            if self.cfg.get("three_point_tracking"):
                for side, joints in zip(("left", "right"), self.episode["hands"][i], strict=False):
                    self.move_marker(f"{side}_0", joints[0] if np.isfinite(joints[0]).all() else PARK)
            return
        for side, joints in zip(("left", "right"), self.episode["hands"][i], strict=False):
            for j, xyz in enumerate(joints):
                position = xyz if np.isfinite(xyz).all() else PARK
                name = f"{side}_{j}"
                if j in FINGERTIPS:
                    index = (0 if side == "left" else 5) + FINGERTIPS.index(j)
                    self.tip_targets[index] = position
                    if reference:
                        self.scene[name].write_joint_state_to_sim(self.tensor(position), self.tensor([0.0, 0.0, 0.0]))
                else:
                    self.move_marker(name, position)

    def playback(self, reference=False):
        """Free mode initializes the object once. Reference mode samples its measured pose."""
        t = self.episode["t"]
        steps = 0
        path = []
        for i in range(self.first, len(t)):
            self.set_tracking(i, reference=reference)
            obj = self.episode["object"][i]
            if reference:
                observed = pose_vector(obj) if np.isfinite(obj).all() else [*PARK, 1, 0, 0, 0]
                self.set_object(observed)
            self.sim.forward()
            visible = np.isfinite(obj).all() or not reference
            path.append(self.observation().tolist() if visible else None)
            if not reference and i + 1 < len(t):
                end = round((t[i + 1] - t[self.first]) / self.dt)
                for _ in range(end - steps):
                    self.step()
                steps = end
        return path

    def contact_check(self):
        """Drop the prop on the support, then displace it with one kinematic fingertip."""
        if not self.cfg.get("hand_tracking", True):
            raise ValueError("This contact check requires fingertip actuators")
        dx, _, height = self.cfg["object"]["size_m"]
        rest = height / 2
        self.set_object([0, 0, rest + 0.07, 1, 0, 0, 0])
        for _ in range(120):
            self.step()
        self.sim.forward()
        before = self.observation()
        for x in np.linspace(-dx / 2 - 0.025, -dx / 2 + 0.035, 100):
            targets = np.tile(PARK, (10, 1))
            targets[6] = (x, 0, rest)  # right index fingertip
            self.env.step(self.tensor(targets))
        self.sim.forward()
        after = self.observation()
        passed = bool(abs(before[2] - rest) < 0.005 and after[0] - before[0] > 0.015)
        if not passed:
            raise RuntimeError(f"Contact check failed: {before} -> {after}")
        return {"rest_z_m": float(before[2]), "push_dx_m": float(after[0] - before[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mode", choices=["free", "reference", "check", "viewer"], default="free")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "viewer":
        from ego_sim.viewer.replay import ReplayViewer

        ReplayViewer(args.run).serve(open_browser=True)
        raise SystemExit
    env = RigidEpisode(args.run, args.device)
    if args.mode == "check":
        result = env.contact_check()
    else:
        result = {
            "first_frame": env.first,
            "object_xyz": env.playback(reference=args.mode == "reference"),
        }
    (args.run / f"sim-{args.mode}.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(json.dumps(result))
