"""Pi4 photo pointmaps with fitted pinhole cameras and mjlab export."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ego_sim.geometry.camera_model import calibrate
from ego_sim.io import sha256
from ego_sim.perception.photos import prepare
from ego_sim.perception.texture import preprocessing_transform


def infer(source, output, checkpoint, profile, repo):
    """Run the configured Pi4 photo inference adapter."""
    import torch

    sys.path.insert(0, str(repo.resolve()))
    from pi4 import Pi4
    from pi4.io import load_images
    from pi4.postprocess import geometry_confidence

    rows = prepare(source, output, profile)
    cfg = json.loads((output / "profile.json").read_text())
    report = {
        "backend": "Pi4",
        "source": "https://github.com/yyfz/Pi4",
        "status": "running",
        "views": len(rows),
        "input": "RGB only",
        "configuration": cfg,
        "training": False,
        "motion_inference": False,
        "manual_corrections": False,
        "per_scene_tuning": False,
        "scale_measured": False,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "upstream_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
    }
    start = time.monotonic()
    try:
        torch.set_num_threads(8)
        if not torch.cuda.is_available():
            raise RuntimeError("Pi4 inference requires CUDA; reuse a completed inference run for CPU meshing")
        torch.manual_seed(cfg["seed"])
        torch.cuda.reset_peak_memory_stats()
        frames, metadata = load_images(output / "images", max_size=cfg["image_size"])
        model = Pi4.from_pretrained(checkpoint).cuda().eval()
        images = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div(255)[None].cuda()
        neural_start = time.monotonic()
        prediction = model(images)
        torch.cuda.synchronize()
        report["prediction_seconds"] = time.monotonic() - neural_start
        raw = {key: value.detach().float().cpu().numpy() for key, value in prediction.items()}
        np.savez_compressed(output / "raw-predictions.npz", **raw)
        report["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
        del model, prediction, images
        torch.cuda.empty_cache()
        scale = float(raw["metric_scale"][0])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid predicted metric scale")
        poses = raw["camera_poses"][0].copy()
        poses[:, :3, 3] *= scale
        n, height, width = frames.shape[:3]
        original = np.array([[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]])
        points, depths, intrinsics, masks, confidences, calibration = [], [], [], [], [], []
        for i, local in enumerate(raw["local_points"][0]):
            confidence = geometry_confidence(torch.from_numpy(local), torch.from_numpy(raw["confidence"][0, i])).numpy()
            valid = (confidence >= cfg["confidence_threshold"]) & np.isfinite(local).all(-1) & (local[..., 2] > 0)
            K, rectified, fit = calibrate(local * scale, valid, original, **cfg["pointmap_camera"])
            if not fit["accepted"]:
                raise ValueError(f"No reliable pinhole approximation for view {i}: {fit}")
            points.append(rectified @ poses[i, :3, :3].T + poses[i, :3, 3])
            depths.append(rectified[..., 2:3])
            intrinsics.append(K)
            masks.append(valid[..., None])
            confidences.append(confidence[..., None])
            calibration.append(dict(view=i, **fit))
        np.savez_compressed(
            output / "predictions.npz",
            pts3d=np.asarray(points),
            depth_z=np.asarray(depths),
            intrinsics=np.asarray(intrinsics),
            camera_poses=poses,
            conf=np.asarray(confidences),
            mask=np.asarray(masks),
            img_no_norm=frames / 255.0,
            image_transforms=np.tile(np.eye(3), (n, 1, 1)),
            source_to_prediction_pixels=np.array(
                [preprocessing_transform(row["size"], (width, height), "Pi4") for row in rows]
            ),
            source_intrinsics=np.median(intrinsics, axis=0),
            view_ids=np.arange(n),
        )
        (output / "camera-calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        (output / "processed-images").mkdir()
        for i, rgb in enumerate(frames):
            Image.fromarray(rgb).save(output / "processed-images" / f"{i:06d}.png")
        report.update(
            status="complete",
            metric_scale_prediction=scale,
            image_size=[width, height],
            valid_depth_pixels=int(np.sum(masks)),
            camera_convention="OpenCV camera-to-world",
            checkpoint_sha256=sha256(checkpoint),
            preprocessing=metadata,
            pinhole_export="Shared fixed robust ray fit; raw pointmaps preserved separately",
        )
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["total_seconds"] = time.monotonic() - start
        (output / "inference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("models/pi4/model.safetensors"))
    p.add_argument("--profile", type=Path, default=Path("configs/photo-pi4.json"))
    p.add_argument("--repo", type=Path, default=Path("third_party/Pi4"))
    args = p.parse_args()
    infer(args.images, args.output, args.checkpoint, args.profile, args.repo)
