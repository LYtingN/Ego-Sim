"""Decode native MANO rotations; mirror MANO_RIGHT with conjugated rotations and reversed winding."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_npz, sha256
from ego_sim.io import write_json_atomic as write_json

OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = [744, 320, 443, 554, 671]
MIRROR = np.diag([-1.0, 1.0, 1.0])


def conjugate_left(rotations):
    """Mirror a right-hand rotation for the left side."""
    return MIRROR @ np.asarray(rotations) @ MIRROR


def decode(source, output, mano_path):
    """Decode hand rotations and shape into joints and surfaces."""
    import smplx
    import torch

    source, output, mano_path = Path(source).resolve(), Path(output).resolve(), Path(mano_path).resolve()
    upstream = json.loads((source / "inference.json").read_text())
    if upstream["status"] != "complete":
        raise ValueError("Joint camera/hand inference is incomplete")
    paths = sorted((source / "frames").glob("*.npz"))
    frames = [read_npz(p) for p in paths]
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "processing",
        "source": str(source),
        "source_sha256": sha256(source / "inference.json"),
        "mano_sha256": sha256(mano_path),
        "method": "native predicted rotations + MANO forward kinematics",
        "left_model": "mirrored right MANO; native left asset unavailable",
        "shape": "per-episode median of predicted betas, independently for each hand",
        "hand_order": ["left", "right"],
        "coordinate_frame": "OpenCV camera",
        "scale_measured": False,
        "source_code_sha256": sha256(__file__),
        "manual_joint_annotations": False,
    }
    write_json(output / "hands.json", report)
    try:
        torch.set_num_threads(4)
        layer = smplx.MANOLayer(str(mano_path.parent), is_rhand=True, use_pca=False).cpu().eval()
        n = len(frames)
        vertices = np.full((n, 2, 778, 3), np.nan, np.float32)
        joints = np.full((n, 2, 21, 3), np.nan, np.float32)
        valid = np.array([f["hand_mask"] for f in frames], bool)[:, ::-1].copy()
        betas = np.array([f["mano_shape"] for f in frames])
        diagnostics = []
        with torch.inference_mode():
            for side, original in enumerate((1, 0)):
                present = valid[:, side]
                shape = np.median(betas[present, original], axis=0) if present.any() else np.zeros(10)
                rotation = np.array([f["mano_rotmat"][original] for f in frames])
                if side == 0:
                    rotation = conjugate_left(rotation)
                rotation = torch.from_numpy(rotation.astype(np.float32))
                prediction = layer(
                    global_orient=rotation[:, :1],
                    hand_pose=rotation[:, 1:],
                    betas=torch.from_numpy(np.tile(shape, (n, 1)).astype(np.float32)),
                )
                v = prediction.vertices.numpy()
                j = np.concatenate([prediction.joints.numpy(), v[:, TIPS]], axis=1)[:, OPENPOSE]
                if side == 0:
                    v = v @ MIRROR
                    j = j @ MIRROR
                t = np.array([f["mano_transl"][original] for f in frames])
                v += t[:, None]
                j += t[:, None]
                for i in range(n):
                    if not present[i]:
                        continue
                    good = np.isfinite(v[i]).all() and np.isfinite(j[i]).all() and (j[i, :, 2] > 0.01).all()
                    if not good:
                        valid[i, side] = False
                        continue
                    p = j[i] @ frames[i]["intrinsics"].T
                    uv = p[:, :2] / p[:, 2:]
                    box = frames[i]["bbox"][original]
                    inside = ((uv >= box[:2]) & (uv <= box[2:])).all(1)
                    diagnostics.append(
                        {
                            "frame": i,
                            "side": ("left", "right")[side],
                            "joint_fraction_inside_padded_detector_box": float(inside.mean()),
                        }
                    )
                    vertices[i, side] = v[i]
                    joints[i, side] = j[i]
        faces = np.stack([layer.faces[:, ::-1], layer.faces]).astype(np.int32)
        np.savez_compressed(
            output / "hands.npz",
            t=[f["t"] for f in frames],
            source_frame=[f["source_frame_index"] for f in frames],
            hands_camera=joints,
            vertices_camera=vertices,
            valid=valid,
            faces=faces,
            intrinsics=[f["intrinsics"] for f in frames],
        )
        picks = np.unique(np.linspace(0, n - 1, min(n, 8)).round().astype(int))
        w, h = frames[0]["rgb"].shape[1::-1]
        canvas = Image.new("RGB", (w * 4, (h + 24) * ((len(picks) + 3) // 4)), "#171717")
        for cell, i in enumerate(picks):
            rgb = frames[i]["rgb"].copy()
            for side, color in enumerate(((30, 150, 255), (255, 150, 20))):
                if not valid[i, side]:
                    continue
                p = joints[i, side] @ frames[i]["intrinsics"].T
                uv = p[:, :2] / p[:, 2:]
                for k in range(1, 21):
                    parent = 0 if k % 4 == 1 else k - 1
                    cv2.line(
                        rgb,
                        tuple(np.rint(uv[parent]).astype(int)),
                        tuple(np.rint(uv[k]).astype(int)),
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                for xy in uv:
                    cv2.circle(rgb, tuple(np.rint(xy).astype(int)), 2, color, -1)
            x, y = (cell % 4) * w, (cell // 4) * (h + 24)
            canvas.paste(Image.fromarray(rgb), (x, y))
            ImageDraw.Draw(canvas).text(
                (x + 5, y + h + 4), f"{float(frames[i]['t']):.2f}s | predicted hand projection", fill="white"
            )
        canvas.save(output / "review.jpg")
        report.update(
            status="complete",
            frames=n,
            valid_frames_per_hand=valid.sum(0).tolist(),
            hands_sha256=sha256(output / "hands.npz"),
            projection_diagnostics=diagnostics,
        )
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "hands.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mano", type=Path, default=Path("models/mano/MANO_RIGHT.pkl"))
    a = p.parse_args()
    decode(a.geometry, a.output, a.mano)
