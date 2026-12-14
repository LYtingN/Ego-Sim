"""Hash frozen inputs, lock runs and locate recorded operation outputs."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ego_sim.io import (
    sha256,
)


def now():
    """Return the current UTC timestamp for workflow records."""
    return datetime.now(UTC).isoformat()


def digest(value):
    """Hash a canonical JSON representation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hashes(folder):
    """Hash the files reachable from a frozen directory."""
    result = {}
    # followlinks includes referenced immutable observations; directories cannot
    # be recursive because tools only create links to earlier operation outputs.
    seen = set()
    for directory, children, files in os.walk(folder, followlinks=True):
        real = Path(directory).resolve()
        if real in seen:
            children[:] = []
            continue
        seen.add(real)
        children[:] = [x for x in children if x != "__pycache__"]
        for name in sorted(files):
            p = Path(directory) / name
            if p.suffix not in {".log", ".pyc"}:
                result[str(p.relative_to(folder))] = sha256(p)
    return result


@contextmanager
def locked(run):
    """Hold the exclusive run lock while updating workflow state."""
    with (run / "workflow.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This workflow has a live writer; inspect status before resuming") from exc
        yield stream.fileno()


def writer_active(run):
    """Shared-filesystem lock remains observable across process namespaces."""
    with (run / "workflow.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
        return False


def current_step(state, operation):
    """Return the most recent attempt for an operation."""
    records = state["steps"].get(operation, [])
    return records[-1] if records else None


def output_path(run, state, operation):
    """Resolve the output path of a recorded operation."""
    row = current_step(state, operation)
    if not row or row["status"] != "complete":
        raise ValueError(f"Dependency is not complete: {operation}")
    return run / row["output"]
