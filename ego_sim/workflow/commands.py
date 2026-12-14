"""Construct an allowlisted operation command using the run's frozen implementation."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ego_sim.io import (
    read_json,
)
from ego_sim.workflow.catalog import catalog_for
from ego_sim.workflow.state import output_path


def command(run, state, operation):
    # Let older runs construct argv with their own frozen module layout.
    """Construct the operation arguments using the run's frozen command builder."""
    frozen = run / "source-snapshot/ego_sim/scene_workflow.py"
    if frozen.is_file() and (frozen.parent / "workflow/commands.py").resolve() != Path(__file__).resolve():
        script = (
            "import json,sys; from pathlib import Path; "
            "from ego_sim.scene_workflow import command; "
            "cmd,out=command(Path(sys.argv[1]),json.load(sys.stdin),sys.argv[2]); "
            "print(json.dumps([cmd,str(out)]))"
        )
        root = frozen.parent.parent.resolve()
        # Artifact hashes can exceed the OS limit for a single argv entry.
        result = subprocess.run(
            [sys.executable, "-c", script, str(run.resolve()), operation],
            input=json.dumps(state),
            cwd=root,
            env=dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        cmd, output = json.loads(result.stdout)
        return cmd, Path(output)
    cfg = read_json(run / "request.json")
    args = ["-u", "-m"]
    request = str((run / "request.json").resolve())
    out = run / "operations" / operation / f"{len(state['steps'].get(operation, [])):03d}"

    def dep(name):
        return str(output_path(run, state, name).resolve())

    if operation == "assets.build":
        args += ["ego_sim.geometry.parametric", "build", request, "--output", str(out)]
    elif operation == "scan.register":
        args += ["ego_sim.geometry.scan", "register", request, str(out)]
    elif operation == "scan.review":
        args += ["ego_sim.geometry.scan", "review", request, dep("scan.register"), str(out)]
    elif operation == "appearance.fit":
        args += ["ego_sim.geometry.appearance", "fit", request, str(out)]
    elif operation == "appearance.review":
        args += ["ego_sim.geometry.appearance", "review", request, dep("appearance.fit"), str(out)]
    elif operation == "scene.assemble":
        args += ["ego_sim.geometry.assembly", "assemble", request, str(out), "--assets", dep("assets.build")]
    elif operation == "assembly.review":
        args += ["ego_sim.geometry.assembly", "review", request, dep("scene.assemble"), str(out)]
    elif operation == "views.prepare":
        args += ["ego_sim.perception.fusion_views", "prepare", request, str(out)]
    elif operation == "masks.segment":
        out.mkdir(parents=True)
        source = output_path(run, state, "views.prepare")
        (out / "images").symlink_to((source / "images").resolve(), target_is_directory=True)
        shutil.copy2(source / "sampling.json", out / "sampling.json")
        args += ["ego_sim.perception.fusion_views", "segment", request, str(out)]
    elif operation == "depth.infer":
        d = cfg["depth"]
        args += [
            "ego_sim.perception.depth",
            dep("views.prepare"),
            str(out),
            "--checkpoint",
            d["checkpoint"],
            "--device",
            d.get("device", "cpu"),
            "--resolution-level",
            str(d.get("resolution_level", 0)),
            "--refine-steps",
            str(d.get("refine_steps", 0)),
            "--threads",
            str(cfg.get("threads", 4)),
        ]
    elif operation == "camera.register":
        args += [
            "ego_sim.geometry.fusion_registration",
            request,
            dep("views.prepare"),
            dep("depth.infer"),
            str(out),
            "--masks",
            dep("masks.segment"),
        ]
    elif operation == "surface.fuse":
        args += [
            "ego_sim.geometry.fusion",
            "fuse",
            request,
            dep("views.prepare"),
            dep("depth.infer"),
            dep("masks.segment"),
            dep("camera.register"),
            str(out),
        ]
    elif operation == "background.compose":
        args += ["ego_sim.geometry.fusion", "compose", request, dep("surface.fuse"), str(out)]
    elif operation == "scene.review":
        args += [
            "ego_sim.validation.fusion",
            request,
            dep("views.prepare"),
            dep("masks.segment"),
            dep("camera.register"),
            dep("background.compose"),
            str(out),
        ]
    elif operation == "motion.infer":
        args += ["ego_sim.perception.motion", request, str(out), "--stage"]
    elif operation == "motion.register":
        args += ["ego_sim.motion.three_point", "register", request, str(Path(dep("motion.infer")) / "data"), str(out)]
    elif operation == "motion.filter":
        args += ["ego_sim.motion.three_point", "smooth", request, dep("motion.register"), str(out)]
    elif operation == "motion.export":
        args += [
            "ego_sim.motion.three_point",
            "export",
            request,
            dep("motion.register"),
            dep("motion.filter"),
            str(out),
        ]
    elif operation == "motion.review":
        args += [
            "ego_sim.motion.three_point",
            "review",
            request,
            dep("motion.register"),
            dep("motion.filter"),
            dep("motion.export"),
            str(out),
        ]
    elif operation == "object.fit":
        args += ["ego_sim.geometry.container", request, str(out)]
    elif operation == "object.review":
        args += ["ego_sim.geometry.container", "review", request, dep("object.fit"), str(out)]
    elif operation == "rigid.observe":
        args += ["ego_sim.motion.rigid", "cached_observations", request, str(out)]
    elif operation == "rigid.fit":
        args += ["ego_sim.motion.rigid", "fit", request, str(Path(dep("rigid.observe")) / "data"), str(out)]
        if cfg["rigid_motion"].get("pose_fitter") == "foundationpose":
            args += ["--initializations", dep("rigid.track")]
    elif operation == "rigid.depth":
        args += [
            "ego_sim.motion.pose_initialization",
            "depth",
            request,
            str(Path(dep("rigid.observe")) / "data"),
            str(out),
        ]
    elif operation == "rigid.track":
        args += ["ego_sim.motion.pose_initialization", "track", request, dep("rigid.depth"), str(out)]
    elif operation == "rigid.export":
        args += ["ego_sim.motion.rigid", "export", request, dep("rigid.fit"), str(out)]
    elif operation == "rigid.review":
        args += [
            "ego_sim.motion.rigid",
            "review",
            request,
            str(Path(dep("rigid.observe")) / "data"),
            dep("rigid.fit"),
            dep("rigid.export"),
            str(out),
        ]
    elif operation == "hand.reconstruct":
        args += ["ego_sim.motion.hands", "reconstruct", request, str(out)]
    elif operation == "hand.export":
        args += ["ego_sim.motion.hands", "export", request, dep("hand.reconstruct"), str(out)]
    elif operation == "hand.review":
        args += ["ego_sim.motion.hands", "review", request, dep("hand.reconstruct"), dep("hand.export"), str(out)]
    elif operation == "interaction.audit":
        args += ["ego_sim.validation.interaction", request, str(out)]
    elif operation == "camera.audit":
        args += ["ego_sim.validation.camera", request, str(out)]
    elif operation == "support.audit":
        args += ["ego_sim.validation.support", request, str(out)]
    elif operation == "events.prepare":
        args += ["ego_sim.contact.events", "prepare", request, str(out)]
    elif operation == "surface_contact.prepare":
        args += ["ego_sim.contact.fit", "prepare", request, str(out)]
    elif operation == "surface_contact.fit":
        args += ["ego_sim.contact.fit", "fit", request, dep("surface_contact.prepare"), str(out)]
    elif operation == "surface_contact.review":
        args += [
            "ego_sim.validation.contact",
            request,
            dep("surface_contact.prepare"),
            dep("surface_contact.fit"),
            str(out),
        ]
    elif operation == "trajectory.fit":
        args += ["ego_sim.motion.task", "fit", request, str(out)]
    elif operation == "trajectory.review":
        args += ["ego_sim.validation.task", request, dep("trajectory.fit"), str(out)]
    elif operation in ("dynamics.controls", "dynamics.audit"):
        args += ["ego_sim.validation.dynamics", request, str(out)]
        if operation == "dynamics.audit":
            args += ["--controls", dep("dynamics.controls")]
    elif operation == "trajectory.audit":
        args += ["ego_sim.validation.trajectory", request, str(out)]
    else:
        raise ValueError("Unregistered operation")
    runtime = catalog_for(state)[operation]["runtime"]
    if operation == "scan.review" and cfg["scan_registration"].get("gaussians"):
        runtime = "appearance_python"
    if operation == "assets.build" and any(
        a["kind"] == "mesh" and Path(a["source"]).suffix.lower() != ".npz" for a in cfg["assembly"]["assets"]
    ):
        runtime = "sim_python"
    if operation == "trajectory.fit" and cfg.get("task_trajectory", {}).get("planning"):
        runtime = "sim_python"
    return [cfg["runtimes"][runtime], *args], out
