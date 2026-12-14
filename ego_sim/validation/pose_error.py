"""Separate camera/mask-only mesh fitting and scoring against calibrated poses."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz, sha256, write_json
from ego_sim.motion.rigid import (
    fit_mesh,
    fitting_vertices,
    image_pose_seed,
    mesh_iou,
    minimum_silhouette_iou,
    silhouette_row,
)

FIELDS = {"frame_index", "camera", "intrinsics", "amodal_masks"}


def translation_errors(estimate, truth, camera, local):
    """Resolve translation error parallel and perpendicular to the viewing ray."""

    def world(pose):
        return pose[:, :3, :3] @ local + pose[:, :3, 3]

    ray = world(truth) - camera[:, :3, 3]
    lengths = np.linalg.norm(ray, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("Undefined viewing direction")
    ray /= lengths[:, None]
    delta = world(estimate) - world(truth)
    along = (delta * ray).sum(1)
    transverse = np.linalg.norm(delta - along[:, None] * ray, axis=1)
    return along, transverse


def split(source, output):
    # np.load is lazy. Never request pose, hands or derived geometry arrays.
    """Write only frame IDs, cameras, intrinsics and masks to the fitting archive."""
    with np.load(source, allow_pickle=False) as data:
        np.savez_compressed(output / "inputs.npz", **{key: data[key] for key in FIELDS})
    write_json(output / "source.json", dict(source_sha256=sha256(source), inputs_sha256=sha256(output / "inputs.npz")))


def rows(inputs):
    """Construct contour observations from allowlisted measurements."""
    if set(inputs) != FIELDS:
        raise ValueError("Only camera, intrinsics, masks and frame IDs may enter fitting")
    for i, mask in enumerate(inputs["amodal_masks"]):
        yield silhouette_row(
            mask.astype(bool), np.zeros_like(mask, dtype=bool), inputs["camera"][i], inputs["intrinsics"][i]
        )


def fit(inputs, mesh, output):
    """Estimate mesh transforms using image evidence only."""
    data = read_npz(inputs)
    previous = None
    poses = []
    vertices, hull = fitting_vertices(mesh)
    for i, row in enumerate(rows(data)):
        seed = image_pose_seed(row, vertices, np.eye(3), hull)
        pose, iou = fit_mesh(row, mesh, seed, previous)
        poses.append(pose)
        if iou >= minimum_silhouette_iou({}):
            previous = pose
        print(i, iou, flush=True)
    np.savez_compressed(
        output / "predicted.npz",
        pose=poses,
        frame_index=data["frame_index"],
        inputs_sha256=sha256(inputs),
        mesh_sha256=mesh["sha256"],
    )


def score(inputs, mesh, output, prediction, reference):
    """Compare frozen predictions with calibrated truth."""
    data, pred = read_npz(inputs), read_npz(prediction)
    if pred["inputs_sha256"] != sha256(inputs) or pred["mesh_sha256"] != mesh["sha256"]:
        raise ValueError("Input hashes differ")
    with np.load(reference, allow_pickle=False) as gt:
        if any(not np.array_equal(data[k], gt[k]) for k in FIELDS):
            raise ValueError("Reference observation differs")
        truth = gt["object"]
    pose = pred["pose"]
    if (
        not np.array_equal(data["frame_index"], pred["frame_index"])
        or pose.shape != truth.shape
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Incomplete pose sequence")
    angles = Rotation.from_matrix(pose[:, :3, :3] @ truth[:, :3, :3].transpose(0, 2, 1)).magnitude()
    metrics = dict(
        rotation_deg=np.degrees(angles),
        iou=np.array([mesh_iou(row, p, mesh) for row, p in zip(rows(data), pose, strict=False)]),
    )
    mid = (mesh["vertices"].min(0) + mesh["vertices"].max(0)) / 2
    summary = dict(
        prediction_sha256=sha256(prediction),
        reference_sha256=sha256(reference),
        count=len(pose),
        bbox_center_m=mid.tolist(),
    )
    for key, local in [("origin", np.zeros(3)), ("center", mid)]:
        along, transverse = translation_errors(pose, truth, data["camera"], local)
        metrics[key + "_along_mm"] = abs(along) * 1000
        metrics[key + "_transverse_mm"] = transverse * 1000
        metrics[key + "_signed_mm"] = along * 1000
        summary[key + "_along_larger"] = int((abs(along) > transverse).sum())
        summary[key + "_axial_energy_fraction"] = float((along**2).sum() / max(1e-15, (along**2 + transverse**2).sum()))
    summary["metrics"] = {
        k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))) for k, v in metrics.items()
    }
    write_json(
        output / "frames.json",
        [
            dict(frame=int(idx), **{k: float(v[i]) for k, v in metrics.items()})
            for i, idx in enumerate(data["frame_index"])
        ],
    )
    write_json(output / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for name in ("split", "fit", "score"):
        q = sub.add_parser(name)
        q.add_argument("inputs", type=Path)
        q.add_argument("output", type=Path)
        if name != "split":
            q.add_argument("mesh", type=Path)
        if name == "score":
            q.add_argument("prediction", type=Path)
            q.add_argument("reference", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.op == "split":
        split(args.inputs, args.output)
    else:
        import trimesh

        model = trimesh.load(args.mesh, force="mesh", process=True)
        geometry = dict(vertices=np.asarray(model.vertices), faces=np.asarray(model.faces), sha256=sha256(args.mesh))
        if args.op == "fit":
            fit(args.inputs, geometry, args.output)
        else:
            score(args.inputs, geometry, args.output, args.prediction, args.reference)
