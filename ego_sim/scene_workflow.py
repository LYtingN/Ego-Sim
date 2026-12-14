"""Dispatch versioned workflow requests from the CLI or JSONL service."""

import argparse
import json
import sys
from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import (
    read_json,
    sha256,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.workflow.catalog import (
    APPEARANCE_CATALOG,
    ASSEMBLY_CATALOG,
    CAMERA_AUDIT_CATALOG,
    CATALOG,
    COMPONENT_DECISIONS,
    CONTAINER_CATALOG,
    DIAGNOSTIC_PIPELINES,
    EVENT_CATALOG,
    HAND_CATALOG,
    INTERACTION_CATALOG,
    MOTION_CATALOG,
    PIPELINES,
    RIGID_CATALOG,
    RIGID_POSE_CATALOG,
    SCAN_CATALOG,
    SUPPORT_AUDIT_CATALOG,
    SURFACE_CONTACT_CATALOG,
    TRAJECTORY_AUDIT_CATALOG,
    TRAJECTORY_CATALOG,
    catalog_for,
)
from ego_sim.workflow.commands import command
from ego_sim.workflow.diagnostics import diagnose
from ego_sim.workflow.execution import execute
from ego_sim.workflow.inspection import inspect, process_identity
from ego_sim.workflow.requests import normalize_request, scene_photo_reference
from ego_sim.workflow.reviews import submit_component_review, submit_review
from ego_sim.workflow.revisions import resolve_scene, select_revision, verify_revision, write_pointer
from ego_sim.workflow.runs import initialize, verify_sources
from ego_sim.workflow.sources import source_inputs
from ego_sim.workflow.state import current_step, digest, file_hashes, locked, now, output_path, writer_active

__all__ = [
    "APPEARANCE_CATALOG",
    "ASSEMBLY_CATALOG",
    "CAMERA_AUDIT_CATALOG",
    "CATALOG",
    "COMPONENT_DECISIONS",
    "CONTAINER_CATALOG",
    "DIAGNOSTIC_PIPELINES",
    "EVENT_CATALOG",
    "HAND_CATALOG",
    "INTERACTION_CATALOG",
    "MOTION_CATALOG",
    "PIPELINES",
    "RIGID_CATALOG",
    "RIGID_POSE_CATALOG",
    "ROOT",
    "SCAN_CATALOG",
    "SUPPORT_AUDIT_CATALOG",
    "SURFACE_CONTACT_CATALOG",
    "TRAJECTORY_AUDIT_CATALOG",
    "TRAJECTORY_CATALOG",
    "catalog_for",
    "command",
    "current_step",
    "diagnose",
    "digest",
    "execute",
    "file_hashes",
    "handle",
    "initialize",
    "inspect",
    "locked",
    "normalize_request",
    "now",
    "output_path",
    "process_identity",
    "resolve_scene",
    "scene_photo_reference",
    "select_revision",
    "source_inputs",
    "submit_component_review",
    "submit_review",
    "verify_revision",
    "verify_sources",
    "write_pointer",
    "writer_active",
]


def handle(request):
    """Dispatch one JSON action to the workflow implementation."""
    action = request["action"]
    if action == "catalog":
        if request.get("run"):
            return catalog_for(read_json(Path(request["run"]) / "workflow.json"))
        if request.get("request"):
            return catalog_for(read_json(Path(request["request"])))
        return catalog_for(request)
    run = Path(request["run"]).resolve()
    if action == "init":
        return initialize(Path(request["request"]).resolve(), run)
    if action == "fork":
        parent = Path(request["from_run"]).resolve()
        relocated = request.get("relocated_runs")
        if relocated and not request.get("request"):
            raise ValueError("Forking a relocated archive requires a new request with live paths")
        verify_sources(parent, read_json(parent / "workflow.json"), relocated)
        result = initialize(Path(request.get("request") or parent / "request.json").resolve(), run)
        state = read_json(run / "workflow.json")
        state["parent_run"] = str(parent)
        if relocated:
            state["parent_relocated_runs"] = str(Path(relocated).resolve())
        state["parent_state_sha256"] = sha256(parent / "workflow.json")
        write_json(run / "workflow.json", state)
        return result
    if action in {"status", "next"}:
        return inspect(run)
    if action == "diagnose":
        return diagnose(run)
    if action == "step":
        return execute(run, request["operation"])
    if action == "review":
        if read_json(run / "workflow.json").get("pipeline") in DIAGNOSTIC_PIPELINES:
            raise ValueError("A diagnostic audit cannot certify or export a corrected scene")
        return submit_review(run, Path(request["feedback"]))
    if action == "select":
        value = request.get("revision", "baseline")
        return select_revision(run, None if value == "baseline" else int(value))
    if action == "resolve":
        return resolve_scene(run, request.get("episode"))
    if action == "run":
        completed = []
        for _ in range(int(request.get("max_steps", len(CATALOG)))):
            status = inspect(run)
            if not status["next"]:
                break
            result = execute(run, status["next"][0])
            completed.append(result)
            if result["status"] != "complete":
                break
        return dict(executed=completed, status=inspect(run))
    raise ValueError("Unknown workflow action")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "catalog",
            "init",
            "fork",
            "status",
            "next",
            "diagnose",
            "step",
            "run",
            "review",
            "select",
            "resolve",
            "serve",
        ],
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument(
        "--operation", choices=sorted({x for c in [*PIPELINES.values(), RIGID_POSE_CATALOG] for x in c})
    )
    parser.add_argument("--pipeline", choices=list(PIPELINES), default="background")
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument(
        "--relocated-runs", type=Path, help="Fork only: find missing parent runs/ inputs here with original hashes"
    )
    parser.add_argument("--revision", default="baseline")
    parser.add_argument("--episode")
    parser.add_argument("--max-steps", type=int, default=len(CATALOG))
    args = parser.parse_args()
    if args.action == "serve":
        for line in sys.stdin:
            try:
                response = {"ok": True, "result": handle(json.loads(line))}
            except Exception as exc:
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response, ensure_ascii=False), flush=True)
    else:
        payload = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if v is not None}
        result = handle(payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.action == "step" and result["status"] not in {"complete", "cached_complete"}:
            sys.exit(1)
        if args.action == "run" and (result["status"]["failures"] or result["status"]["blocked_operations"]):
            sys.exit(1)
