"""G1/Dex3 task references using Ego-Joint's grasp-centre alignment."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.task import resample_supported

DEX3_GRIP_OFFSET = np.array(((0.133, -0.060, 0.0), (0.133, 0.060, 0.0)))
PALM_TO_WRIST = np.array((0.5, 0.5, 0.5, 0.5))
STAND_HEAD_Z = 1.234
SCHEMA = "ego_sim.g1_task_reference.v1"


def _times(values):
    t = np.asarray(values, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("At least two finite, strictly increasing source timestamps are required")
    return t


def _poses(position, quaternion, valid, n, name):
    p, q, valid = np.asarray(position, float), np.asarray(quaternion, float), np.asarray(valid, bool)
    if p.shape != (n, 3) or q.shape != (n, 4) or valid.shape != (n,):
        raise ValueError(f"{name}: expected positions [T,3], wxyz [T,4], validity [T]")
    if (
        not np.isfinite(p[valid]).all()
        or not np.isfinite(q[valid]).all()
        or np.any(np.linalg.norm(q[valid], axis=1) < 1e-8)
    ):
        raise ValueError(f"{name}: a valid pose contains nonfinite values or a zero quaternion")
    return p, q, valid


def wrist_from_grasp(position, wrist_quat_wxyz, side, valid=None):
    """p_wrist = p_grasp - R_wrist * offset; contact weights never scale this alignment."""
    if side not in (0, 1):
        raise ValueError("acting_side must be 0 (left) or 1 (right)")
    n = len(position)
    valid = np.ones(n, bool) if valid is None else valid
    p, q, valid = _poses(position, wrist_quat_wxyz, valid, n, "grasp")
    result = np.full((n, 3), np.nan)
    if valid.any():
        result[valid] = p[valid] - Rotation.from_quat(q[valid], scalar_first=True).apply(DEX3_GRIP_OFFSET[side])
    return result


def robot_targets(
    reference,
    task,
    *,
    head_standing_height_m=STAND_HEAD_Z,
    head_height_offset_m=0.0,
    head_ease_s=1.0,
    begin_time_s=None,
    max_reference_gap_s=0.5,
    floor_height_m=0.0,
    include_head=True,
):
    """Export [T,3,7] head/left-wrist/right-wrist poses; optional head, bounded gaps and fixed task centre."""
    if "target_convention" in reference or "target_convention" in task:
        raise ValueError("Input is already retargeted; use the human/task source files")
    t, source_t = _times(task["source_time_s"]), _times(reference["source_time_s"])
    n = len(t)
    raw_side = np.asarray(reference["acting_side"])
    if raw_side.shape != () or raw_side.item() not in (0, 1):
        raise ValueError("acting_side must be a scalar 0 (left) or 1 (right)")
    side = int(raw_side)
    if type(include_head) is not bool:
        raise ValueError("include_head must be a boolean")
    if not np.isfinite(max_reference_gap_s) or max_reference_gap_s <= 0:
        raise ValueError("A positive finite reference gap is required")
    tp, tq, tv = _poses(task["task_position"], task["task_quat_wxyz"], task["task_valid"], n, "task")
    op, oq, ov = _poses(task["object_position"], task["object_quat_wxyz"], task["object_valid"], n, "object")

    def sample(key, valid_key, *, hand=None, quaternion=False):
        values, valid = np.asarray(reference[key]), np.asarray(reference[valid_key], bool)
        if hand is not None:
            values, valid = values[:, hand], valid[:, hand]
        if len(values) != len(source_t) or valid.shape != source_t.shape:
            raise ValueError(f"{key}: samples and validity must match the reference timeline")
        return resample_supported(source_t, values, valid, t, max_reference_gap_s, quaternion=quaternion)

    poses = np.full((n, 3, 7), np.nan)
    visible = np.zeros((n, 3), bool)
    head = np.full((n, 3), np.nan)
    if include_head:
        begin = t[0] if begin_time_s is None else float(begin_time_s)
        settings = np.array([head_standing_height_m, head_height_offset_m, head_ease_s, begin, floor_height_m])
        if (
            not np.isfinite(settings).all()
            or head_standing_height_m <= 0
            or head_ease_s <= 0
            or not t[0] <= begin <= t[-1]
        ):
            raise ValueError("Finite head settings, positive height/ease and an in-range begin time are required")
        head, hv = sample("head_pos", "head_valid")
        # Unwrap across supported samples so crossing +/-pi does not spin the head.
        heading = np.asarray(reference["head_yaw"], float).copy()
        heading_valid = np.asarray(reference["heading_valid"], bool)
        if heading.shape != source_t.shape or heading_valid.shape != source_t.shape:
            raise ValueError("head_yaw and heading_valid must match the reference timeline")
        heading[heading_valid] = np.unwrap(heading[heading_valid])
        yaw, yv = resample_supported(source_t, heading, heading_valid, t, max_reference_gap_s)
        hv &= yv
        standing = head[hv & (t >= begin), 2] - floor_height_m
        if not len(standing) or np.quantile(standing, 0.9) <= 0:
            raise ValueError("Supported positive head heights are required for head-only adaptation")
        adjusted = (head_standing_height_m - head_height_offset_m) * (head[:, 2] - floor_height_m) / np.quantile(
            standing, 0.9
        ) + head_height_offset_m
        amount = np.clip((t - begin) / head_ease_s, 0, 1)
        amount = amount * amount * (3 - 2 * amount)
        poses[:, 0, :3] = head
        poses[:, 0, 2] = floor_height_m + head_standing_height_m + amount * (adjusted - head_standing_height_m)
        poses[:, 0, 3:] = np.stack((np.cos(yaw / 2), np.zeros(n), np.zeros(n), np.sin(yaw / 2)), axis=1)
        visible[:, 0] = hv
    supported = visible.copy()
    palm_to_wrist = Rotation.from_quat(PALM_TO_WRIST, scalar_first=True)
    for hand in (0, 1):
        wrist, wv = sample("human_wrist_pos", "wrist_valid", hand=hand)
        palm, pv = sample("palm_quat_wxyz", "palm_valid", hand=hand, quaternion=True)
        supported[:, hand + 1] = wv & pv
        valid = tv if hand == side else wv & pv
        palm = tq if hand == side else palm
        rotation = poses[:, hand + 1, 3:]
        if valid.any():
            rotation[valid] = (Rotation.from_quat(palm[valid], scalar_first=True) * palm_to_wrist).as_quat(
                scalar_first=True
            )
        poses[:, hand + 1, :3] = wrist_from_grasp(tp, rotation, side, tv) if hand == side else wrist
        visible[:, hand + 1] = valid
    if "source_hand_supported" in task:
        supported[:, side + 1] &= np.asarray(task["source_hand_supported"], bool)
    poses[~visible] = np.nan
    result = dict(
        source_time_s=t.copy(),
        poses=poses,
        visible=visible,
        source_supported=supported,
        task_position=tp.copy(),
        task_quat_wxyz=tq.copy(),
        task_valid=tv.copy(),
        object_pose=np.column_stack((op, oq)),
        object_valid=ov.copy(),
        acting_side=np.array(side),
        source_head_pos=head.copy(),
        head_requested=np.array(include_head),
        target_convention=np.array(SCHEMA),
        robot_retargeted=np.array(True),
    )
    for key in (
        "reference_kind",
        "playback_time_s",
        "contact_weight",
        "contact_certain",
        "source_hand_supported",
        "source_object_supported",
        "task_inferred_from_object",
        "task_idle_inferred",
    ):
        if key in task:
            value = np.asarray(task[key])
            if value.shape != (n,):
                raise ValueError(f"{key} must match the task source timeline")
            result[key] = value.copy()
    if "target_instance" in task:
        result["target_instance"] = np.array(str(task["target_instance"]))
    return result


def audit(data):
    """Measure the geometric invariant; this is not a dynamics or reachability test."""
    side = int(data["acting_side"])
    valid = np.asarray(data["task_valid"], bool)
    wrist = data["poses"][:, side + 1]
    if not valid.any():
        raise ValueError("No valid task samples to export")
    _poses(wrist[:, :3], wrist[:, 3:], valid, len(valid), "robot wrist")
    centre = wrist[valid, :3] + Rotation.from_quat(wrist[valid, 3:], scalar_first=True).apply(DEX3_GRIP_OFFSET[side])
    error = float(np.linalg.norm(centre - data["task_position"][valid], axis=1).max())
    if not np.isfinite(error) or error > 1e-9:
        raise ValueError(f"Grasp-centre preservation failed: {error} m")
    return dict(
        frames=len(valid),
        valid_task_frames=int(valid.sum()),
        grasp_centre_max_error_m=error,
        reference_only=True,
        validation_scope="grasp_center_alignment",
        head_requested=bool(data.get("head_requested", True)),
        hand_contact_verified=False,
    )


def export(request, output):
    """Export a checked task reference for G1."""
    if Path(output).is_symlink():
        raise ValueError("Use a fresh output directory, not a symlink")
    request, output = Path(request).resolve(), Path(output).resolve()
    cfg = read_json(request)
    if set(cfg) - {"scene", "reference_npz", "task_npz", "settings"}:
        raise ValueError("Use scene or reference_npz/task_npz, with optional settings")
    if "scene" in cfg and ("reference_npz" in cfg or "task_npz" in cfg):
        raise ValueError("Select one scene reference or an explicit reference/task pair")
    scene = (request.parent / cfg["scene"]).resolve() if "scene" in cfg else None
    sources = {} if scene else {key: (request.parent / cfg[key]).absolute() for key in ("reference_npz", "task_npz")}
    if (
        scene is None
        and sources["task_npz"].name == "task-trajectory.npz"
        and (sources["task_npz"].parent / "scene.json").is_file()
    ):
        scene = sources["task_npz"].parent
        if sources["reference_npz"].resolve() != (scene / "source-reference.npz").resolve():
            raise ValueError("Task and source reference must belong to the same episode")
    selection = dict(kind="explicit_files", legacy_unbound=True)
    if scene:
        from ego_sim.motion.reference import ReferenceState

        resolved = ReferenceState(scene)
        reference, task = resolved.robot_inputs()
        selection = resolved.describe()
        names = {"scene.json", "episode.npz"}
        if resolved.source is not None:
            names.add("source-reference.npz")
        for binding in resolved.bindings.values():
            names.update(binding["sources_sha256"])
        sources = {**resolved.paths, **{name: scene / name for name in names}}
    else:
        reference, task = read_npz(sources["reference_npz"]), read_npz(sources["task_npz"])
    parents = {parent for p in sources.values() for parent in (p.parent.resolve(), p.resolve().parent)}
    if output.exists() or any(output == parent or parent in output.parents for parent in parents):
        raise ValueError("Use a fresh output directory outside the source episode directories")
    hashes = {key: sha256(path) for key, path in sources.items()}
    result = robot_targets(reference, task, **cfg.get("settings", {}))
    report = audit(result)
    report["reference_selection"] = selection
    if hashes != {key: sha256(path) for key, path in sources.items()}:
        raise ValueError("Source changed during export")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "g1-reference.npz", **result)
    write_json(output / "request.json", cfg)
    write_json(output / "validation.json", report)
    manifest = dict(
        schema=SCHEMA,
        robot="g1_dex3",
        already_retargeted=True,
        sources={key: dict(path=str(path), sha256=hashes[key]) for key, path in sources.items()},
        code_sha256={
            name: sha256(Path(__file__).with_name(name))
            for name in ("retarget.py", "task.py", "reference.py", "playback.py")
        },
        files_sha256={name: sha256(output / name) for name in ("g1-reference.npz", "request.json", "validation.json")},
        dex3_grip_offset_m=DEX3_GRIP_OFFSET.tolist(),
        palm_to_wrist_wxyz=PALM_TO_WRIST.tolist(),
        reference_selection=selection,
        scope="task-space geometry only; not joint actions or a dynamic grasp result",
    )
    write_json(output / "manifest.json", manifest)
    return report


def status(output):
    """Verify the exported G1 files and their bindings."""
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported robot reference schema")
    if set(manifest["files_sha256"]) != {"g1-reference.npz", "request.json", "validation.json"}:
        raise ValueError("Incomplete robot reference file manifest")
    for name, expected in manifest["files_sha256"].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output.resolve()) or sha256(path) != expected:
            raise ValueError(f"Robot reference file changed or escapes output: {name}")
    return dict(complete=True, **audit(read_npz(output / "g1-reference.npz")))


def main():
    """Dispatch the G1 task reference command."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("export", help="Export to a fresh directory from a JSON request")
    build.add_argument("request", type=Path)
    build.add_argument("output", type=Path)
    check = actions.add_parser("status", help="Verify exported file hashes and grasp-centre alignment")
    check.add_argument("output", type=Path)
    args = parser.parse_args()
    result = export(args.request, args.output) if args.action == "export" else status(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
