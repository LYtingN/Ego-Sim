"""Run RGB-only EgoHSI3R and export raw MANO parameters with contact feedback enabled."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def write_report(path, report):
    """Write an inference report for the selected frames."""
    path.write_text(json.dumps(report, indent=2) + "\n")


def place_model(model, device, offload_hand_blocks):
    """Move ViT blocks per call when requested; preserve float32 computation."""
    import torch

    if not offload_hand_blocks:
        return model.to(device)
    blocks = list(model.hand_backbone.blocks)
    for i in range(len(blocks)):
        model.hand_backbone.blocks[i] = torch.nn.Identity()
    model.to(device)

    def before(module, inputs):
        module.to(device)

    def after(module, inputs, output):
        module.to("cpu")

    for i, block in enumerate(blocks):
        model.hand_backbone.blocks[i] = block
        block.register_forward_pre_hook(before)
        block.register_forward_hook(after)
    return model


def load_model(upstream, checkpoint_path, device, offload_hand_blocks):
    """Use the checkpoint's own persistent skinning buffer for construction."""
    import torch
    from dust3r.heads import contact_head

    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    matches = [
        value for key, value in checkpoint["model"].items() if key.endswith("mano_contact_head.skinning_weights")
    ]
    if len(matches) != 1 or tuple(matches[0].shape) != (778, 16):
        raise ValueError("Checkpoint must contain the trained contact skinning buffer")
    skinning = matches[0].clone()
    del matches, checkpoint
    original = contact_head._native_mano_skinning_weights
    contact_head._native_mano_skinning_weights = lambda: skinning.clone()
    try:
        # Upstream uses strict=True: no missing or random model weights accepted.
        model, info = upstream.load_demo_model(str(checkpoint_path), "cpu")
    finally:
        contact_head._native_mano_skinning_weights = original
    if not torch.equal(model.mano_contact_head.skinning_weights, skinning):
        raise ValueError("Loaded contact skinning buffer differs from checkpoint")
    return place_model(model, device, offload_hand_blocks), info


def export_frames(outputs, output_dir, source_fps, source_timestamps=None):
    """Export per-frame geometry from the inference results."""
    import torch
    from dust3r.post_process import estimate_focal_knowing_depth
    from dust3r.utils.camera import pose_encoding_to_camera

    frames_dir = output_dir / "frames"
    frames_dir.mkdir()
    base = np.eye(4, dtype=np.float32)
    skip_overlap = False
    trajectory = {
        name: [] for name in ("t", "source_frame_index", "camera_to_world", "mano_translation_world", "hand_mask")
    }
    if len(outputs["pred"]) != len(outputs["views"]):
        raise ValueError("Prediction and input counts differ")
    for prediction, view in zip(outputs["pred"], outputs["views"], strict=False):
        if skip_overlap:
            skip_overlap = False
            continue
        # Preserve the official reset/chunk composition convention.
        c2w = base @ pose_encoding_to_camera(prediction["camera_pose"].cpu())[0].numpy()
        skip_overlap = bool(view["reset"].item())
        if skip_overlap:
            base = c2w.copy()
        points = prediction["pts3d_in_self_view"][0].float().numpy()
        height, width = points.shape[:2]
        pp = torch.tensor([[width // 2, height // 2]], dtype=torch.float32)
        focal = float(estimate_focal_knowing_depth(torch.from_numpy(points)[None], pp, focal_mode="weiszfeld")[0])
        camera = np.array([[focal, 0, pp[0, 0]], [0, focal, pp[0, 1]], [0, 0, 1]], dtype=np.float32)
        mask = view["mano_mask"][0].numpy().astype(bool)
        translation = prediction["mano_transl"][0].float().numpy().reshape(2, 3)
        world_translation = translation @ c2w[:3, :3].T + c2w[:3, 3]
        world_translation[~mask] = np.nan
        index = int(view["source_frame_index"][0])
        frame = {
            "rgb": np.clip((view["img"][0].permute(1, 2, 0).numpy() + 1) * 127.5, 0, 255).round().astype(np.uint8),
            "pts3d_camera": points,
            "pts3d_world": points @ c2w[:3, :3].T + c2w[:3, 3],
            "confidence": prediction["conf_self"][0].float().numpy(),
            "intrinsics": camera,
            "camera_to_world": c2w,
            "hand_mask": mask,
            "mano_rotmat": prediction["mano_rotmat"][0].float().numpy(),
            "mano_shape": prediction["mano_shape"][0].float().numpy(),
            "mano_transl": translation,
            "mano_translation_world": world_translation,
            "bbox": view["bbox"][0].numpy(),
            "source_frame_index": index,
            "t": source_timestamps[index] if source_timestamps is not None else index / source_fps,
        }
        if "contact_logits" in prediction:
            frame["contact_probability"] = prediction["contact_logits"][0].float().sigmoid().numpy()
        if not np.isfinite(c2w).all() or not np.isfinite(focal) or focal <= 0:
            raise ValueError(f"Invalid predicted camera at source frame {index}")
        n = len(trajectory["t"])
        np.savez_compressed(frames_dir / f"{n:06d}.npz", **frame)
        for key in trajectory:
            trajectory[key].append(frame[key])
    np.savez_compressed(output_dir / "trajectory.npz", **trajectory)
    return len(trajectory["t"]), np.asarray(trajectory["hand_mask"]).sum(0).tolist()


def timestamped_frames(video, temporary, subsample, maximum=0, interval=None):
    """Decode display-oriented images and preserve original presentation times."""
    import av
    from PIL import Image

    if interval is not None and (len(interval) != 2 or not 0 <= interval[0] < interval[1] < float("inf")):
        raise ValueError("interval_s must contain finite start < end in source seconds")
    selected, stamps = [], {}
    origin = previous = None
    with av.open(str(video)) as reader:
        stream = reader.streams.video[0]
        if stream.codec_context.color_trc in (16, 18):
            raise ValueError("HDR needs explicit tone mapping before motion inference")
        fps = float(stream.average_rate)
        for index, frame in enumerate(reader.decode(video=0)):
            if frame.time is None:
                raise ValueError("Missing presentation timestamp")
            origin = frame.time if origin is None else origin
            t = float(frame.time - origin)
            if previous is not None and t <= previous:
                raise ValueError("Non-increasing video timestamps")
            previous = t
            if interval is not None:
                if t >= interval[1]:
                    break
                if t < interval[0]:
                    continue
            if index % subsample:
                continue
            turns = round(frame.rotation / 90)
            if abs(frame.rotation / 90 - turns) > 1e-5:
                raise ValueError("Non-right-angle rotation needs explicit resampling")
            path = Path(temporary) / f"source_{index:08d}.png"
            Image.fromarray(np.rot90(frame.to_ndarray(format="rgb24"), turns)).save(path)
            selected.append((index, path))
            stamps[index] = t
            if maximum and len(selected) >= maximum:
                break
    if len(selected) < 2:
        raise ValueError("At least two sampled frames required")
    return selected, fps / subsample, stamps


def run(args):
    """Run the configured EgoHSI3R adapter."""
    import torch

    for path in (
        args.video,
        args.weights / "egohsi3r.pth",
        args.weights / "detector.pt",
        args.weights / "mano/mano_mean_params.npz",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (args.output / "frames").exists():
        raise FileExistsError("Use a new output directory to preserve raw results")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["HAND3R_MANO_DIR"] = str((args.weights / "mano").absolute())
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(args.repo.absolute()))
    import infer as upstream
    from dust3r.inference import inference_recurrent_lighter

    report = {
        "method": "EgoHSI3R",
        "status": "running",
        "source": str(args.video.absolute()),
        "source_sha256": hashlib.sha256(args.video.read_bytes()).hexdigest(),
        "input": "RGB video only; detector boxes; no depth, LiDAR, calibration or GT tracks",
        "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(),
        "upstream_patch": "guard import-time example constructor under __main__",
        "configuration": {
            "size": args.size,
            "subsample": args.subsample,
            "max_frames": args.max_frames,
            "reset_interval": args.reset_interval,
            "interval_s": getattr(args, "interval", None),
            "ttt3r": not args.no_ttt3r,
            "offload_hand_blocks": args.offload_hand_blocks,
        },
        "hand_order": ["right", "left"],
        "hand_export": "raw MANO parameters; translation is not a decoded wrist position",
        "mano_assets": "contact skinning buffer from official checkpoint; no hand mesh decoding",
        "scale": "model prediction; not physically measured",
        "manual_geometry_or_trajectory_corrections": False,
        "physics_ready": False,
        "versions": {
            name: importlib.metadata.version(name) for name in ("torch", "numpy", "transformers", "ultralytics")
        },
    }
    report_path = args.output / "inference.json"
    write_report(report_path, report)
    torch.set_num_threads(getattr(args, "threads", 8))
    torch.manual_seed(0)
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="egohsi3r-") as temporary:
            official_args = upstream.parse_args(
                [
                    "--seq_path",
                    str(args.video),
                    "--device",
                    args.device,
                    "--detector_path",
                    str(args.weights / "detector.pt"),
                    "--size",
                    str(args.size),
                    "--reset_interval",
                    str(args.reset_interval),
                ]
            )
            selected, fps, stamps = timestamped_frames(
                args.video, temporary, args.subsample, args.max_frames, getattr(args, "interval", None)
            )
            if getattr(args, "raw_hand_detections", False):
                import hand_detector

                parser = hand_detector.parse_tracks

                def raw_tracks(*positional, **kwargs):
                    kwargs.update(max_gap=0, smooth_window=1)
                    return parser(*positional, **kwargs)

                hand_detector.parse_tracks = raw_tracks
                try:
                    views = upstream.prepare_input(selected, official_args, temporary)
                finally:
                    hand_detector.parse_tracks = parser
            else:
                views = upstream.prepare_input(selected, official_args, temporary)
            report["detector_gap_fill"] = not getattr(args, "raw_hand_detections", False)
            print("Loading official model", flush=True)
            model, info = load_model(upstream, args.weights / "egohsi3r.pth", args.device, args.offload_hand_blocks)
            report["checkpoint_config"] = info
            report["selected_frames"] = len(selected)
            report["fps"] = fps
            report["time_source"] = "original decoded presentation timestamps relative to first frame"
            if args.device.startswith("cuda"):
                report["gpu"] = torch.cuda.get_device_name()
                torch.cuda.reset_peak_memory_stats()
            write_report(report_path, report)
            completed = 0

            def progress(module, inputs, output):
                nonlocal completed
                completed += 1
                if completed == 1 or completed % 10 == 0:
                    print(f"Predicted {completed}/{len(views)} frames", flush=True)

            model.downstream_head.register_forward_hook(progress)
            inference_start = time.monotonic()
            outputs, _ = inference_recurrent_lighter(views, model, args.device, use_ttt3r=not args.no_ttt3r)
            report["inference_seconds"] = time.monotonic() - inference_start
            if args.device.startswith("cuda"):
                report["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
            del model
            torch.cuda.empty_cache()
            with torch.no_grad():
                frames, hands = export_frames(outputs, args.output, fps * args.subsample, stamps)
            report.update(
                status="complete", frames=frames, hand_detections_per_side=hands, seconds=time.monotonic() - start
            )
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", seconds=time.monotonic() - start)
        raise
    finally:
        write_report(report_path, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("third_party/EgoHSI3R"))
    parser.add_argument("--weights", type=Path, default=Path("models/egohsi3r"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--subsample", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--interval", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--raw-hand-detections",
        action="store_true",
        help="Leave detector gaps missing; interpolate only at the explicit trajectory stage",
    )
    parser.add_argument("--reset-interval", type=int, default=20)
    parser.add_argument("--no-ttt3r", action="store_true")
    parser.add_argument("--offload-hand-blocks", action="store_true")
    args = parser.parse_args()
    if args.subsample < 1 or args.max_frames < 0 or args.reset_interval < 0:
        parser.error("Invalid frame selection or reset interval")
    run(args)
