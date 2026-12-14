"""Read-only native contact diagnostics from reviewed events and acting hands."""

import argparse
import sys
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim import ROOT
from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json

TIPS = [4, 8, 12, 16, 20]


def sample_index(times, query, tolerance):
    """Find the observation associated with a sample."""
    times = np.asarray(times)
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected finite, strictly increasing timestamps")
    if not times[0] <= query <= times[-1]:
        raise ValueError("Contact sample is outside the episode; no endpoint clamping")
    index = int(np.argmin(abs(times - query)))
    if abs(times[index] - query) > tolerance:
        raise ValueError("No sufficiently close episode sample")
    return index


def metrics(joints, object_pose, signed_distances, surface_points, tolerance):
    """Distances distinguish root offset, proximity and penetration; all in metres."""
    d = np.asarray(signed_distances)
    tips = d[TIPS]
    return dict(
        wrist_to_object_origin_m=float(np.linalg.norm(joints[0] - object_pose[:3, 3])),
        wrist_above_object_origin_m=float(joints[0, 2] - object_pose[2, 3]),
        fingertip_signed_distance_m=tips.tolist(),
        closest_fingertip_surface_m=float(np.min(abs(tips))),
        closest_joint_surface_m=float(np.min(abs(d))),
        maximum_joint_penetration_m=float(max(0, -np.min(d))),
        fingertips_within_tolerance=int((abs(tips) <= tolerance).sum()),
        fingertip_to_surface_offset_world_m=(surface_points[TIPS] - joints[TIPS]).tolist(),
    )


def finding_codes(row, tolerance, depth_tolerance):
    """Summarize distinct findings in the interaction report."""
    result = []
    if row.get("upstream_inferred_hand") not in (None, row["acting_hand"]):
        result.append("acting_hand_disagrees_with_source_review")
    if not row["object_pose_available"]:
        return result + ["missing_object_pose"]
    if not row["hand_pose_available"]:
        return result + ["missing_hand_pose"]
    if row["closest_joint_surface_m"] > tolerance:
        result.append("joint_surface_separation")
    if row["maximum_joint_penetration_m"] > depth_tolerance:
        result.append("joint_material_penetration")
    return result


def source_files(cfg):
    """Collect source files used by the interaction audit."""
    paths = {ROOT / "third_party.lock.json"}
    paths.update((Path(cfg["contact_audit"]["dexagent_root"]) / "tool_library/common").glob("*.py"))
    for video in cfg["videos"]:
        for sample in video.get("contact_samples", []):
            paths.add(Path(video["hand_geometry"]) / f"frames/{sample['source_index']:06d}.npz")
    return paths


def audit(request, output):
    """Audit interactions without modifying the scene."""
    import mujoco

    from ego_sim.viewer.scene import pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    cfg = read_json(request)
    settings = cfg["contact_audit"]
    sys.path.insert(0, settings["dexagent_root"])
    from tool_library.common.material_surface import MaterialSurface

    tolerance = float(settings.get("surface_tolerance_m", 0.02))
    depth_tolerance = float(settings.get("penetration_tolerance_m", 0.02))
    if min(tolerance, depth_tolerance) <= 0:
        raise ValueError("Positive diagnostic tolerances required")
    base = Path(cfg["baseline_scene"])
    output.mkdir(parents=True, exist_ok=False)
    rows, sections = [], []
    for video in cfg["videos"]:
        folder = base / video["id"] / "mjlab"
        data = read_npz(folder / "episode.npz")
        demo = RigidEpisode(folder)
        try:
            model = demo.sim.mj_model
            bodies = {i for i in range(model.nbody) if (model.body(i).name or "").startswith("object/")}
            surface = MaterialSurface(model, bodies)
            if not surface.geoms:
                raise ValueError("No compiled object material found")
            for n, sample in enumerate(video.get("contact_samples", [])):
                side = ["left", "right"].index(sample["acting_hand"])
                source_path = Path(video["hand_geometry"]) / f"frames/{sample['source_index']:06d}.npz"
                source = read_npz(source_path)
                query = float(source["t"])
                i = sample_index(data["t"], query, settings.get("max_time_error_s", 0.18))
                joints, pose = data["hands"][i, side], data["object"][i]
                obj_ok = bool(np.isfinite(pose).all())
                hand_ok = bool(np.isfinite(joints).all() and data["hand_valid"][i, side])
                row = dict(
                    episode=video["id"],
                    sample=n,
                    acting_hand=sample["acting_hand"],
                    source_time_s=query,
                    episode_time_s=float(data["t"][i]),
                    frame=i,
                    phase=sample["phase"],
                    phase_authority=sample["phase_authority"],
                    object_pose_available=obj_ok,
                    hand_pose_available=hand_ok,
                    hand_status=str(data["hand_status"][i, side]),
                    object_status=str(data["object_state"][i]),
                    source=str(source_path),
                    source_sha256=sha256(source_path),
                    uncovered_material=surface.uncovered,
                    upstream_inferred_hand=sample.get("upstream_inferred_hand"),
                )
                if obj_ok and hand_ok:
                    demo.set_object(pose_vector(pose))
                    demo.sim.forward()
                    native = mujoco.MjData(model)
                    native.qpos[:] = np.asarray(demo.sim.data.qpos[0].cpu())
                    mujoco.mj_forward(model, native)
                    distances, closest = surface.distances(native, joints)
                    row.update(metrics(joints, pose, distances, closest, tolerance))
                row["issues"] = finding_codes(row, tolerance, depth_tolerance)
                # This can be a useful contact witness but never proves force closure.
                row["dynamic_grasp_verified"] = False
                row["metric_accuracy_verified"] = False
                image_name = f"{video['id']}-{n:02d}-source.jpg"
                Image.fromarray(source["rgb"]).save(output / image_name, quality=94)
                row["source_image"] = image_name
                row["source_image_sha256"] = sha256(output / image_name)
                rows.append(row)

                def cm(key, *, row=row):
                    return f"{100 * row[key]:.1f}" if key in row else "missing"

                sections.append(
                    f"<tr><td>{escape(video['id'])}</td><td>{query:.3f}</td>"
                    f"<td>{sample['acting_hand']}</td><td>{cm('wrist_to_object_origin_m')}</td>"
                    f"<td>{cm('closest_fingertip_surface_m')}</td><td>{cm('maximum_joint_penetration_m')}</td>"
                    f"<td>{', '.join(row['issues']) or 'sample inconclusive for grasp'}</td>"
                    f'<td><img width="384" src="{escape(image_name, quote=True)}"></td></tr>'
                )
        finally:
            demo.env.close()
    if not rows:
        raise ValueError("Provide source-reviewed contact_samples")
    report = dict(
        schema="ego_sim.interaction_audit.v1",
        scene=str(base),
        rows=rows,
        automatic_gates_passed=False,
        visual_review_required=False,
        audit_only=True,
        issues=[dict(episode=r["episode"], sample=r["sample"], code=c) for r in rows for c in r["issues"]],
        metric_accuracy_verified=False,
        dynamic_grasp_verified=False,
        backend="DexAgent MaterialSurface on compiled native mjlab object geoms",
        limitations=[
            "Source-reviewed samples are sparse grasp/hold evidence, not first-contact event ground truth.",
            "Joint centres are not the complete skin surface; small joint gaps do not establish grasp.",
            "Open visual meshes cannot certify interior depth; see uncovered_material.",
            "Distances use estimated scene scale. No scene, trajectory, or robot target is corrected.",
            "No robot TCP, force closure, policy rollout or physical execution is certified.",
        ],
    )
    write_json(output / "review.json", report)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Interaction audit</title>'
        "<style>body{font:15px system-ui}td,th{padding:8px;border-bottom:1px solid #ddd}</style>"
        "<h1>Source-reviewed interaction samples — diagnostic only</h1><p>All distances in cm. "
        "Missing tracks remain missing. Joint distances do not establish a physical grasp.</p>"
        "<table><tr><th>Episode</th><th>Time s</th><th>Hand</th><th>Wrist-origin</th>"
        "<th>Nearest tip-surface</th><th>Max joint penetration</th><th>Findings</th><th>Source</th></tr>"
        + "".join(sections)
        + "</table>"
    )
    print({"samples": len(rows), "issues": len(report["issues"]), "audit_only": True}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    audit(**vars(parser.parse_args()))
