"""Measure cross-assembly penetration of collision shapes at the default pose."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

_LIMIT_M = 0.01


def audit(model: mujoco.MjModel) -> list[dict]:
    """Return geom pairs penetrating by more than 1 cm, deepest first.

    Each top-level body is an assembly. All direct world geoms share the
    world assembly. This tests physical overlap even for fixed bodies whose
    contacts MuJoCo would filter out during simulation. Geoms with both
    collision masks zero are treated as visual-only.
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    roots = model.body_rootid[model.geom_bodyid]
    ids = np.flatnonzero(model.geom_contype | model.geom_conaffinity)

    # Transform local bounding boxes to conservative axis-aligned world bounds.
    rotation = data.geom_xmat.reshape(-1, 3, 3)
    center = data.geom_xpos + np.einsum("ijk,ik->ij", rotation, model.geom_aabb[:, :3])
    half = np.einsum("ijk,ik->ij", np.abs(rotation), model.geom_aabb[:, 3:])
    half[model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE] = np.inf

    findings = []
    for k, first in enumerate(ids):
        rest = ids[k + 1 :]
        rest = rest[roots[rest] != roots[first]]
        overlap = np.all(np.abs(center[rest] - center[first]) <= half[rest] + half[first], axis=1)
        for second in rest[overlap]:
            depth = -mujoco.mj_geomDistance(model, data, first, second, _LIMIT_M, None)
            if depth > _LIMIT_M + 1e-12:  # Ignore roundoff at exactly 1 cm.
                pair = (first, second)
                findings.append(
                    {
                        "assemblies": [model.body(roots[i]).name or f"body#{roots[i]}" for i in pair],
                        "geoms": [model.geom(i).name or f"geom#{i}" for i in pair],
                        "penetration_m": depth,
                    }
                )
    return sorted(findings, key=lambda item: item["penetration_m"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    print(json.dumps(audit(model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
