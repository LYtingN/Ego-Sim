"""Versioned, resumable per-video camera/MANO inference and wrist decoding."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import read_json, sha256
from ego_sim.io import write_json_atomic as write_json


def infer(request, output):
    """Run motion inference for the configured videos."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / "inference.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Motion inference already has an active writer") from exc
        return _infer_locked(request, output, lock.fileno())


def _infer_locked(request, output, lock_fd):
    cfg = read_json(request)
    settings = cfg["motion"]
    if settings["device"].startswith("cuda") and settings.get("workers", 1) != 1:
        raise ValueError("Run one inference worker on the allocated single GPU")
    files = [Path(settings["weights"]) / n for n in ["egohsi3r.pth", "detector.pt", "mano/mano_mean_params.npz"]]
    files += [
        Path(settings["mano"]),
        ROOT / "ego_sim/perception/egohsi3r.py",
        ROOT / "ego_sim/perception/hand_decoder.py",
    ]
    sources = {str(p.resolve()): sha256(p) for p in files}
    identity = dict(
        settings={
            k: settings[k]
            for k in ["weights", "mano", "repo", "size", "subsample", "reset_interval", "device", "threads"]
        },
        video_sha256={v["id"]: sha256(v["path"]) for v in cfg["videos"]},
        source_sha256=sources,
    )
    intervals = {v["id"]: v["interval_s"] for v in cfg["videos"] if v.get("interval_s") is not None}
    if intervals:
        identity["video_intervals_s"] = intervals
    if settings.get("offload_hand_blocks", False):
        identity["settings"]["offload_hand_blocks"] = True
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "inference.json"
    if manifest.exists():
        report = read_json(manifest)
        if report["identity"] != identity:
            raise ValueError("Inference inputs changed; choose a new output")
    else:
        report = dict(schema="ego_sim.motion_batch.v1", status="running", identity=identity, episodes=[])
        snapshot = output / "source-snapshot/ego_sim"
        snapshot.mkdir(parents=True)
        for p in (ROOT / "ego_sim").rglob("*.py"):
            dest = snapshot / p.relative_to(ROOT / "ego_sim")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        report["snapshot_sha256"] = {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob("*.py")}
        write_json(manifest, report)
    snapshot = output / "source-snapshot/ego_sim"
    if {str(p.relative_to(snapshot)): sha256(p) for p in snapshot.rglob("*.py")} != report["snapshot_sha256"]:
        raise ValueError("Frozen inference source changed")
    python = cfg["runtimes"]["motion_python"]
    env = dict(
        os.environ,
        PYTHONPATH=str(snapshot.parent.resolve()),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS=str(settings["threads"]),
        OPENBLAS_NUM_THREADS=str(settings["threads"]),
        MPLCONFIGDIR="/tmp/ego-mpl",
        YOLO_CONFIG_DIR="/tmp/ego-yolo",
        HF_HOME=str(ROOT / "models/hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    def run_episode(video):
        dest = output / video["id"]
        dest.mkdir(exist_ok=True)
        geo, hands = dest / "geometry", dest / "hands"
        cached = next((x for x in report["episodes"] if x["id"] == video["id"] and x["status"] == "complete"), None)
        if cached:
            if all(sha256(dest / p) == h for p, h in cached["artifacts_sha256"].items()):
                return cached
            raise ValueError("Cached prediction changed")
        commands = [
            (
                "geometry",
                [
                    python,
                    "-u",
                    "-m",
                    "ego_sim.perception.egohsi3r",
                    video["path"],
                    str(geo.resolve()),
                    "--repo",
                    settings["repo"],
                    "--weights",
                    settings["weights"],
                    "--device",
                    settings["device"],
                    "--size",
                    str(settings["size"]),
                    "--subsample",
                    str(settings["subsample"]),
                    "--reset-interval",
                    str(settings["reset_interval"]),
                    "--threads",
                    str(settings["threads"]),
                    "--raw-hand-detections",
                ],
            ),
            (
                "hands",
                [
                    python,
                    "-u",
                    "-m",
                    "ego_sim.perception.hand_decoder",
                    str(geo.resolve()),
                    str(hands.resolve()),
                    "--mano",
                    settings["mano"],
                ],
            ),
        ]
        if settings.get("offload_hand_blocks", False):
            commands[0][1].append("--offload-hand-blocks")
        if video.get("interval_s") is not None:
            commands[0][1].extend(["--interval", *map(str, video["interval_s"])])
        for name, cmd in commands:
            complete = dest / name / ("inference.json" if name == "geometry" else "hands.json")
            if complete.exists() and read_json(complete).get("status") == "complete":
                continue
            with (dest / f"{name}.log").open("w") as log:
                result = subprocess.run(
                    cmd, cwd=snapshot.parent, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,)
                )
            if result.returncode:
                return dict(id=video["id"], status="failed", stage=name, log=str(dest / f"{name}.log"))
        artifacts = [
            *geo.glob("*.npz"),
            *geo.glob("*.json"),
            *geo.glob("frames/*.npz"),
            hands / "hands.json",
            hands / "hands.npz",
        ]
        info = read_json(geo / "inference.json")
        return dict(
            id=video["id"],
            status="complete",
            source=video["path"],
            source_sha256=sha256(video["path"]),
            frames=info["frames"],
            seconds=info["seconds"],
            artifacts_sha256={str(p.relative_to(dest)): sha256(p) for p in artifacts},
        )

    with ThreadPoolExecutor(max_workers=settings.get("workers", 1)) as executor:
        futures = [executor.submit(run_episode, video) for video in cfg["videos"]]
        for future in as_completed(futures):
            result = future.result()
            report["episodes"] = [r for r in report["episodes"] if r["id"] != result["id"]] + [result]
            write_json(manifest, report)
            print(json.dumps({k: v for k, v in result.items() if k != "artifacts_sha256"}), flush=True)
    changed = [name for name, digest in sources.items() if not Path(name).is_file() or sha256(name) != digest]
    changed += [v["path"] for v in cfg["videos"] if sha256(v["path"]) != identity["video_sha256"][v["id"]]]
    report["status"] = (
        "complete" if not changed and all(r["status"] == "complete" for r in report["episodes"]) else "failed"
    )
    if changed:
        report["changed_inputs"] = changed
    write_json(manifest, report)
    if report["status"] != "complete":
        raise RuntimeError("Some episodes failed; inspect per-episode logs")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stage", action="store_true")
    a = p.parse_args()
    if a.stage:
        cfg = read_json(a.request)
        a.output.mkdir(parents=True, exist_ok=False)
        cached = cfg["motion"].get("cached_inference")
        if cached:
            source = Path(cached)
            summary = read_json(source / "inference.json")
            if summary["status"] != "complete":
                raise ValueError("Incomplete motion cache")
            expected = {v["id"]: sha256(v["path"]) for v in cfg["videos"]}
            if summary["identity"]["video_sha256"] != expected:
                raise ValueError("Wrong videos in motion cache")
            intervals = {v["id"]: v["interval_s"] for v in cfg["videos"] if v.get("interval_s") is not None}
            if summary["identity"].get("video_intervals_s", {}) != intervals:
                raise ValueError("Wrong time intervals in motion cache")
            for name, digest in summary["identity"]["source_sha256"].items():
                path = Path(name)
                if path.name in {"egohsi3r.py", "hand_decoder.py", "interaction_hands.py"}:
                    name = "hand_decoder.py" if path.name == "interaction_hands.py" else path.name
                    path = ROOT / "ego_sim/perception" / name
                if sha256(path) != digest:
                    raise ValueError(f"Motion cache input changed: {path}")
            for key, value in summary["identity"]["settings"].items():
                if cfg["motion"][key] != value:
                    raise ValueError(f"Motion cache setting changed: {key}")
            for row in summary["episodes"]:
                for name, digest in row["artifacts_sha256"].items():
                    if sha256(source / row["id"] / name) != digest:
                        raise ValueError("Motion cache artifact changed")
            (a.output / "data").symlink_to(source.resolve(), target_is_directory=True)
            write_json(
                a.output / "reuse.json",
                {"source": str(source.resolve()), "inference_sha256": sha256(source / "inference.json")},
            )
        else:
            infer(a.request.resolve(), a.output.resolve() / "data")
    else:
        infer(a.request.resolve(), a.output.resolve())
