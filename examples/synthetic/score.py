"""Check plan, bundle and G1 status, then measure image fits and delivered trajectories against held truth."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.playback import TaskPlayback
from ego_sim.workflow.plan import status


def errors(truth, position, rotation):
    """Return translation in millimetres and full SO(3) angle in degrees."""
    if len(truth) != len(position) or not np.isfinite(position).all():
        raise ValueError("Incomplete predicted trajectory")
    delta = rotation @ truth[:, :3, :3].transpose(0, 2, 1)
    return np.column_stack(
        [1000 * np.linalg.norm(position - truth[:, :3, 3], axis=1), np.rad2deg(Rotation.from_matrix(delta).magnitude())]
    )


def score(root):
    """Refuse incomplete or failing automatic checks and keep candidate status explicit."""
    report = status(root / "plan.json")
    if not report["all_stages_executed"] or not all(row["automatic_gates_passed"] for row in report["stages"]):
        raise ValueError("Inspect both stages before claiming automatic success")
    if report["mode"] == "validated" and not report["ready_for_use"]:
        raise ValueError("Both scoped visual reviews are required")
    if not report["delivery"]["complete"] or not report["delivery"]["g1"]["complete"]:
        raise ValueError("Missing video or G1 exports")
    result = dict(accepted=report["ready_for_use"], mode=report["mode"], episodes={})
    for name in report["episodes"]:
        src = root / "source" / name
        fit = read_json(src / "fit.json")
        if {x["frame"] for x in fit["scores"]}.intersection(fit["held"]):
            raise ValueError("A scoring observation entered fitting")
        episode = read_npz(src / "mjlab/episode.npz")
        prediction = root / "demo/episodes" / name / "mjlab/task-trajectory.npz"
        task = TaskPlayback(read_npz(prediction)).sample(episode["t"])
        truth = read_npz(root / "truth" / f"{name}.npz")["object"]
        image = episode["object"]
        delivered = Rotation.from_quat(task["object_quat_wxyz"], scalar_first=True).as_matrix()
        metrics = {}
        for stage, values in [
            ("fit", errors(truth, image[:, :3, 3], image[:, :3, :3])),
            ("planned", errors(truth, task["object_position"], delivered)),
        ]:
            metrics[stage] = dict(zip(["median", "p90"], np.percentile(values, [50, 90], axis=0).tolist(), strict=True))
        result["episodes"][name] = dict(**metrics, frames=len(truth), sha256=sha256(prediction))
        print(name, "[translation mm, rotation degrees]", metrics)
    write_json(root / "errors.json", dict(result, units=["mm", "degrees"]))
    print("Scoped acceptance:", result["accepted"], "Replay:", root / "demo/index.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    score(p.parse_args().folder.resolve())
