"""Manager-based mjlab environment. Actions are ten absolute fingertip positions in metres."""

from dataclasses import dataclass

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer.viewer_config import ViewerConfig

from ego_sim.io import scene_assets
from ego_sim.viewer.scene import FINGERTIPS, PARK, make_scene

TIP_NAMES = tuple(f"{side}_{j}" for side in ("left", "right") for j in FINGERTIPS)


class FingertipTargets(ActionTerm):
    """Drive fingertip joint targets while parking missing observations."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.targets = torch.tensor(PARK, device=env.device).repeat(env.num_envs, len(TIP_NAMES))
        self.park = self.targets.new_tensor(PARK)

    @property
    def action_dim(self):
        return len(TIP_NAMES) * 3

    @property
    def raw_action(self):
        return self.targets

    def process_actions(self, actions):
        # A missing observation parks its pad outside the scene. On acquisition
        # initialize it at the observed position to avoid sweeping through the table.
        for key, old, new in zip(TIP_NAMES, self.targets.split(3, -1), actions.split(3, -1), strict=False):
            changed = (old == self.park).all(-1) != (new == self.park).all(-1)
            if changed.any():
                ids = changed.nonzero().flatten()
                self._env.scene[key].write_joint_state_to_sim(new[ids], torch.zeros_like(new[ids]), env_ids=ids)
        self.targets.copy_(actions)

    def reset(self, env_ids=None):
        self.targets[env_ids if env_ids is not None else slice(None)] = self.park.repeat(len(TIP_NAMES))

    def apply_actions(self):
        for key, xyz in zip(TIP_NAMES, self.targets.split(3, dim=-1), strict=False):
            self._env.scene[key].set_joint_position_target(xyz)


@dataclass(kw_only=True)
class FingertipTargetsCfg(ActionTermCfg):
    """Configure the fingertip target action."""

    def build(self, env):
        return FingertipTargets(self, env)


def prop_pose(env):
    """Read the free object position and quaternion."""
    data = env.scene["object"].data
    return torch.cat([data.root_link_pos_w, data.root_link_quat_w], dim=1)


def environment_cfg(cfg, episode):
    """Configure a native simulation environment for the scene."""
    parts = 10 if cfg.get("hand_tracking", True) else 0
    for asset in scene_assets(cfg):
        if asset.get("asset_npz"):
            with np.load(asset["asset_npz"], allow_pickle=False) as mesh:
                parts += sum(k.startswith("collision_vertices_") for k in mesh.files)
        elif asset.get("shape", "none") != "none":
            parts += 1
    physics = cfg.get("physics", {})
    contacts = physics.get("max_contacts", max(128, 8 * parts))
    return ManagerBasedRlEnvCfg(
        scene=make_scene(cfg, episode),
        sim=SimulationCfg(
            mujoco=MujocoCfg(
                timestep=cfg.get("physics", {}).get("timestep_s", 0.002 if cfg.get("physical_scene") else 0.005),
                cone="elliptic",
                impratio=10,
                gravity=tuple(cfg.get("physics", {}).get("gravity", [0, 0, -9.81])),
            ),
            nconmax=contacts,
            njmax=physics.get("max_constraints", max(384, 4 * contacts)),
        ),
        decimation=1,
        episode_length_s=60,
        actions=(
            {"fingertips": FingertipTargetsCfg(entity_name=TIP_NAMES[0])} if cfg.get("hand_tracking", True) else {}
        ),
        observations={"actor": ObservationGroupCfg(terms={"object_pose": ObservationTermCfg(func=prop_pose)})},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=cfg.get("viewer", {}).get("distance", 1.15),
            elevation=cfg.get("viewer", {}).get("elevation", -38),
            azimuth=cfg.get("viewer", {}).get("azimuth", 100),
            lookat=tuple(cfg.get("viewer", {}).get("lookat", (0, 0, 0.07))),
            height=450,
            width=640,
        ),
    )
