"""Inspect operation progress, writer liveness and output integrity."""

from pathlib import Path

from ego_sim.io import (
    read_json,
    sha256,
)
from ego_sim.workflow.catalog import DIAGNOSTIC_PIPELINES, catalog_for
from ego_sim.workflow.runs import verify_sources
from ego_sim.workflow.state import current_step, file_hashes, output_path, writer_active


def process_identity(pid):
    """Read process identity information for a recorded worker."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        rest = text[text.rfind(")") + 2 :].split()
        return None if rest[0] == "Z" else rest[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def inspect(run, check_hashes=True, owns_lock=False):
    """Check integrity, active operations and eligible next steps."""
    state = read_json(run / "workflow.json")
    if check_hashes:
        verify_sources(run, state)
    rows = []
    live_writer = False if owns_lock else writer_active(run)
    for operation, definition in catalog_for(state).items():
        row = current_step(state, operation)
        status = "pending" if row is None else row["status"]
        if row and status == "running":
            same_process = bool(
                row.get("process_start") and process_identity(row.get("pid")) == row.get("process_start")
            )
            status = "running" if live_writer or same_process else "interrupted"
        if row and status == "complete" and check_hashes:
            if file_hashes(run / row["output"]) != row["artifacts_sha256"]:
                status = "stale_outputs"
        rows.append(
            dict(
                operation=operation,
                status=status,
                depends=definition["depends"],
                attempts=len(state["steps"].get(operation, [])),
            )
        )
    statuses = {r["operation"]: r["status"] for r in rows}
    # A derived artifact cannot stay current if any prerequisite failed or changed.
    for row in rows:
        record = current_step(state, row["operation"])
        if row["status"] == "complete":
            current_dependencies = {d: (current_step(state, d) or {}).get("artifacts_sha256") for d in row["depends"]}
            if any(statuses[d] != "complete" for d in row["depends"]) or current_dependencies != record.get(
                "dependency_outputs", {}
            ):
                row["status"] = statuses[row["operation"]] = "stale_dependency"
    ready = [
        r["operation"]
        for r in rows
        if r["status"] in {"pending", "interrupted", "stale_outputs", "stale_dependency"}
        and all(statuses[d] == "complete" for d in r["depends"])
        and r["attempts"] < state["max_attempts"]
    ]
    review_name = list(catalog_for(state))[-1]
    review = current_step(state, review_name)
    decision = None
    blocked = []
    if statuses.get("camera.register") == "complete" and statuses.get("surface.fuse") != "complete":
        evidence = output_path(run, state, "camera.register") / "registration.json"
        registered = read_json(evidence)["accepted_fit"]
        if registered < 2:
            blocked.append(
                dict(
                    operation="surface.fuse",
                    code="insufficient_registered_fit_views",
                    available=registered,
                    required=2,
                    evidence=str(evidence),
                    evidence_sha256=sha256(evidence),
                    action="Inspect rejected cameras and static overlap; fork with adequate registered fitting views.",
                )
            )
            ready = [op for op in ready if op != "surface.fuse"]
            decision = "requires_camera_evidence"
    if statuses.get("motion.register") == "complete" and statuses.get("motion.export") != "complete":
        evidence = output_path(run, state, "motion.register") / "registration.json"
        episodes = read_json(evidence)["episodes"]
        if not any(r.get("status", "registered") in {"registered", "camera_only"} for r in episodes):
            blocked.append(
                dict(
                    operation="motion.export",
                    code="no_localized_motion_episodes",
                    available=0,
                    required=1,
                    evidence=str(evidence),
                    evidence_sha256=sha256(evidence),
                    episodes=[dict(id=r["id"], reason=r.get("reason", "registration_failed")) for r in episodes],
                    action=(
                        "Inspect camera and scale diagnostics; retain "
                        "localized observations and fork with sufficient "
                        "motion evidence."
                    ),
                )
            )
            ready = [op for op in ready if op != "motion.export"]
            decision = "requires_motion_evidence"
    if statuses[review_name] == "complete":
        evidence = read_json(run / review["output"] / "review.json")
        decision = (
            "submit_visual_review" if evidence["automatic_gates_passed"] else "revise_candidate_from_failed_checks"
        )
        if (
            evidence.get("validation", {}).get("independent_validation") is False
            and evidence.get("episodes")
            and all(r.get("automatic_checks_passed") for r in evidence["episodes"])
        ):
            decision = "candidate_complete_requires_independent_validation"
        if state.get("pipeline") in DIAGNOSTIC_PIPELINES:
            decision = "audit_complete_requires_interpretation"
        if state["current"] is not None:
            accepted = state["revisions"][state["current"]]
            if accepted.get("review_folder") == str((run / review["output"]).resolve()):
                decision = "revision_accepted"
        if decision != "revision_accepted" and any(
            r.get("review_folder") == str((run / review["output"]).resolve())
            and r.get("feedback", {}).get("decision") == "reject"
            for r in state.get("revisions", [])
        ):
            decision = "revise_candidate_from_visual_feedback"
    request_path = run / "request.json"
    # Fast inspection also supports minimal in-progress state records. Normal
    # hash-checked inspection already rejects a missing frozen request above.
    investigation = read_json(request_path).get("investigation", {}) if request_path.exists() else {}
    candidate = investigation.get("candidate")
    maximum = investigation.get("max_candidates")
    budget = None
    if isinstance(candidate, int) and isinstance(maximum, int) and candidate > 0 and maximum > 0:
        budget = dict(
            id=investigation.get("id"),
            candidate=candidate,
            max_candidates=maximum,
            exhausted=candidate >= maximum,
            scope="Declared scientific configurations; execution retries remain separate.",
        )
        if budget["exhausted"] and decision in {
            "revise_candidate_from_failed_checks",
            "revise_candidate_from_visual_feedback",
        }:
            decision = "investigation_budget_exhausted_requires_evidence"
    return dict(
        scene_id=state["scene_id"],
        steps=rows,
        next=ready[:1],
        decision=decision,
        blocked_operations=blocked,
        failures=[r["operation"] for r in rows if r["status"] == "failed"],
        current=state["current"],
        delivery_claims=state["delivery_claims"],
        investigation_budget=budget,
    )
