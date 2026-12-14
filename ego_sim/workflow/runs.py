"""Initialize runs and verify their source and dependency snapshots."""

import shutil
from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import (
    sha256,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.workflow.catalog import catalog_for
from ego_sim.workflow.requests import normalize_request
from ego_sim.workflow.sources import source_inputs
from ego_sim.workflow.state import file_hashes, now


def initialize(request, run):
    """Create a run with frozen inputs and operation code."""
    cfg = normalize_request(request)
    for runtime in cfg["runtimes"].values():
        if not Path(runtime).is_file():
            raise FileNotFoundError(f"Missing runtime: {runtime}")
    inputs = source_inputs(cfg)
    run.mkdir(parents=True, exist_ok=False)
    if cfg.get("dependency_snapshot"):
        from ego_sim.workflow.snapshot import freeze

        cfg = freeze(cfg, run)
        inputs = source_inputs(cfg)
    write_json(run / "request.json", cfg)
    code = run / "source-snapshot/ego_sim"
    code.mkdir(parents=True)
    for p in (ROOT / "ego_sim").rglob("*.py"):
        dest = code / p.relative_to(ROOT / "ego_sim")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    scripts = run / "source-snapshot/scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "scripts/build_parametric_blender.py", scripts / "build_parametric_blender.py")
    state = dict(
        schema="ego_sim.workflow_run.v1",
        scene_id=cfg["scene_id"],
        created_at=now(),
        pipeline=cfg.get("pipeline", "background"),
        catalog=catalog_for(cfg),
        request_sha256=sha256(run / "request.json"),
        source_sha256=inputs,
        code_sha256=file_hashes(run / "source-snapshot"),
        steps={},
        revisions=[],
        current=None,
        delivery_claims={
            "background_fusion": False,
            "metric_scale": False,
            "complete_objects": False,
            "dynamic_grasp": False,
        },
        max_attempts=int(cfg.get("limits", {}).get("max_candidate_attempts", 3)),
    )
    if cfg.get("dependency_snapshot"):
        state["dependency_sha256"] = file_hashes(run / "dependency-snapshot")
    write_json(run / "workflow.json", state)
    return dict(
        run=str(run.resolve()), scene_id=cfg["scene_id"], operations=list(catalog_for(state)), source_files=len(inputs)
    )


def verify_sources(run, state, relocated_runs=None):
    """Verify the request, source files, code and runtime snapshots."""
    if sha256(run / "request.json") != state["request_sha256"]:
        raise ValueError("Request changed; start a new revision instead of editing an active run")

    def source_matches(path, expected):
        source = Path(path)
        if relocated_runs and not source.exists() and source.is_relative_to(ROOT / "runs"):
            relative = source.relative_to(ROOT / "runs")
            if ".." in relative.parts:
                return False
            source = Path(relocated_runs) / relative
        return source.is_file() and sha256(source) == expected

    changed = [p for p, expected in state["source_sha256"].items() if not source_matches(p, expected)]
    if changed:
        raise ValueError(f"Workflow inputs changed: {changed}")
    if file_hashes(run / "source-snapshot") != state["code_sha256"]:
        raise ValueError("Frozen operation code changed")
    if "dependency_sha256" in state and file_hashes(run / "dependency-snapshot") != state["dependency_sha256"]:
        raise ValueError("Frozen runtime dependency changed")
