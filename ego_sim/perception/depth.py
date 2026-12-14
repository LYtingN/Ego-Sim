"""MoGe-3 depth in each camera frame; CPU mode disables sparse refinement."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ego_sim.io import sha256
from ego_sim.io import write_json_atomic as write_json


def pixel_intrinsics(normalized, size):
    """Express camera intrinsics in pixel units."""
    w, h = size
    # MoGe's normalized UV coordinates locate pixel centers at (x+.5)/w.
    return np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1.0]]) @ normalized


def camera_points(depth, K):
    """Back-project a depth map to camera coordinates."""
    y, x = np.indices(depth.shape)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T
    return rays * depth[..., None]


def infer(folder, output, checkpoint, device="cpu", resolution_level=0, refine_steps=0, threads=4):
    """Predict depth for the requested source views."""
    import torch
    from moge.model.v3 import MoGeModel

    if device == "cpu" and refine_steps:
        raise ValueError("MoGe sparse refinement requires CUDA; CPU requires explicit --refine-steps 0")
    if not 0 <= resolution_level <= 9 or refine_steps < 0 or threads < 1:
        raise ValueError("Invalid inference settings")
    folder, output, checkpoint = Path(folder).resolve(), Path(output).resolve(), Path(checkpoint).resolve()
    sampling_path = folder / "sampling.json"
    sampling_hash = sha256(sampling_path)
    sampling = json.loads(sampling_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "ego_sim.camera_depth.v1",
        "status": "processing",
        "observations": str(folder),
        "sampling_sha256": sampling_hash,
        "backend": "MoGe-3",
        "device": device,
        "checkpoint_sha256": sha256(checkpoint),
        "resolution_level": resolution_level,
        "refine_steps": refine_steps,
        "coordinate_frame": "per-frame OpenCV camera; not shared world",
        "scale_measured": False,
        "intrinsics_calibrated": False,
        "source_sha256": sha256(__file__),
        "rows": [],
        "training_ready": False,
    }
    write_json(output / "depth.json", report)
    start = time.monotonic()
    try:
        torch.set_num_threads(threads)
        torch.manual_seed(0)
        if device == "cpu":
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            config = dict(saved["model_config"])
            config["refiner"] = None
            model = MoGeModel(**config)
            missing, unexpected = model.load_state_dict(saved["model"], strict=False)
            if missing or any(not key.startswith("refiner.") for key in unexpected):
                raise ValueError("Base-network checkpoint mismatch; refusing partially random weights")
            report["excluded_refiner_tensors"] = len(unexpected)
            del saved
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU is available")
            model = MoGeModel.from_pretrained(str(checkpoint))
        model.to(device).eval()
        import inspect

        report["backend_source_sha256"] = sha256(inspect.getfile(MoGeModel))
        for row in sampling["rows"]:
            path = folder / row["image"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Observation image changed: {path}")
            bgr = cv2.imread(str(path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result = model.infer(
                torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().to(device) / 255,
                resolution_level=resolution_level,
                refine_steps=refine_steps,
                use_fp16=device == "cuda",
            )
            depth = result["depth"].detach().float().cpu().numpy()
            mask = result["mask"].detach().cpu().numpy().astype(bool) & np.isfinite(depth) & (depth > 0)
            K = pixel_intrinsics(result["intrinsics"].detach().float().cpu().numpy(), rgb.shape[1::-1])
            dest = output / f"{row['sample_index']:06d}.npz"
            np.savez_compressed(dest, depth=np.where(mask, depth, 0).astype(np.float32), valid=mask, intrinsics=K)
            report["rows"].append(
                {
                    "sample_index": row["sample_index"],
                    "file": dest.name,
                    "sha256": sha256(dest),
                    "valid_fraction": float(mask.mean()),
                    "focal_x_over_width": float(K[0, 0] / rgb.shape[1]),
                }
            )
            write_json(output / "depth.json", report)
            print(f"Depth {folder.name} {len(report['rows'])}/{len(sampling['rows'])}", flush=True)
        if sha256(sampling_path) != sampling_hash:
            raise ValueError("Sampling manifest changed during inference")
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["seconds"] = time.monotonic() - start
        write_json(output / "depth.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/moge-3-vitl/model.pt"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resolution-level", type=int, default=0)
    parser.add_argument("--refine-steps", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    infer(
        args.folder, args.output, args.checkpoint, args.device, args.resolution_level, args.refine_steps, args.threads
    )
