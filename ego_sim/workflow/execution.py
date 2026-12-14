"""Execute one eligible operation under the run lock and record its outcome."""

import os
import subprocess

from ego_sim import ROOT
from ego_sim.io import (
    read_json,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.workflow.catalog import catalog_for
from ego_sim.workflow.commands import command
from ego_sim.workflow.inspection import inspect, process_identity
from ego_sim.workflow.state import current_step, file_hashes, locked, now


def execute(run, operation):
    """Run one eligible operation while holding its writer lock."""
    catalog = catalog_for(read_json(run / "workflow.json"))
    if operation not in catalog:
        raise ValueError("Unknown operation; use catalog")
    with locked(run) as lock_fd:
        status = inspect(run, owns_lock=True)
        info = next(r for r in status["steps"] if r["operation"] == operation)
        if info["status"] == "complete":
            return dict(
                operation=operation,
                status="cached_complete",
                output=current_step(read_json(run / "workflow.json"), operation)["output"],
            )
        if info["status"] == "running" or any(r["status"] == "running" for r in status["steps"]):
            raise RuntimeError("A recorded worker is still alive; do not launch a duplicate")
        state = read_json(run / "workflow.json")
        statuses = {r["operation"]: r["status"] for r in status["steps"]}
        if any(statuses[d] != "complete" for d in catalog[operation]["depends"]):
            raise ValueError("Dependencies are not current")
        blocked = next((r for r in status["blocked_operations"] if r["operation"] == operation), None)
        if blocked:
            return dict(status="blocked", **blocked)
        if info["attempts"] >= state["max_attempts"]:
            raise ValueError("Attempt budget exhausted; inspect failure evidence and revise the request")
        cmd, output = command(run, state, operation)
        output.parent.mkdir(parents=True, exist_ok=True)
        logfile = output.parent / f"{output.name}.log"
        env = dict(
            os.environ,
            PYTHONPATH=str((run / "source-snapshot").resolve()),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HOME=str(ROOT / "models/hf"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
            MUJOCO_GL="egl",
            EGL_PLATFORM="surfaceless",
            LIBGL_ALWAYS_SOFTWARE="1",
            MPLCONFIGDIR="/tmp/ego-mpl",
            WARP_CACHE_PATH="/tmp/ego-warp",
        )
        row = dict(
            operation=operation,
            status="running",
            started_at=now(),
            command=cmd,
            output=str(output.relative_to(run)),
            log=str(logfile.relative_to(run)),
            dependency_outputs={d: current_step(state, d)["artifacts_sha256"] for d in catalog[operation]["depends"]},
        )
        state["steps"].setdefault(operation, []).append(row)
        write_json(run / "workflow.json", state)
        try:
            with logfile.open("w") as log:
                child = subprocess.Popen(
                    cmd, cwd=run / "source-snapshot", env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,)
                )
                row.update(pid=child.pid, process_start=process_identity(child.pid))
                write_json(run / "workflow.json", state)
                code = child.wait()
        except OSError as exc:
            row.update(finished_at=now(), status="failed", error=str(exc))
            write_json(run / "workflow.json", state)
            return dict(operation=operation, status="failed", error=str(exc), log=str(logfile))
        row.update(finished_at=now(), exit_code=code, status="complete" if code == 0 else "failed")
        if code == 0:
            row["artifacts_sha256"] = file_hashes(output)
            if not row["artifacts_sha256"]:
                row.update(status="failed", error="Worker returned no reviewable artifacts")
        write_json(run / "workflow.json", state)
        return dict(operation=operation, status=row["status"], output=str(output), log=str(logfile))
