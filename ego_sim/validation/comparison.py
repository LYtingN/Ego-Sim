"""Compare frozen native reviews using explicit metric directions; never accept a run."""

import math
from pathlib import Path

from ego_sim.io import read_json, sha256
from ego_sim.scene_workflow import catalog_for, current_step, inspect, locked


def load_review(run):
    """Load a verified review for comparison."""
    run = Path(run).resolve()
    with locked(run):
        status = inspect(run, owns_lock=True)
        state = read_json(run / "workflow.json")
        operation = list(catalog_for(state))[-1]
        if any(row["status"] != "complete" for row in status["steps"]):
            raise ValueError("Comparison requires complete, current evidence: " + str(run))
        record = current_step(state, operation)
        path = run / record["output"] / "review.json"
        command = record["command"]
        module = command[command.index("-m") + 1]
        code = module.replace(".", "/") + ".py"
        return dict(
            run=str(run),
            state=state,
            request=read_json(run / "request.json"),
            review=read_json(path),
            binding=dict(
                run=str(run),
                workflow_sha256=sha256(run / "workflow.json"),
                request_sha256=state["request_sha256"],
                review=str(path),
                review_sha256=sha256(path),
                artifacts_sha256=record["artifacts_sha256"],
                review_module=module,
                review_code_sha256=state["code_sha256"].get(code),
            ),
        )


def scientific_request(request):
    # Gates, sampling and splits remain part of the comparison contract.
    """Extract the experiment settings independent of runtime paths."""
    return {k: v for k, v in request.items() if k not in {"runtimes", "investigation"}}


def episode_index(review):
    """Index review metrics by episode."""
    rows = review.get("episodes", [])
    ids = [r["id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Comparison requires nonempty, unique episode IDs")
    return {r["id"]: r for r in rows}


def metric_change(before, after, direction):
    """Compute the change in a recorded metric."""

    def finite(v):
        return type(v) in (int, float) and math.isfinite(v)

    if not finite(before) or not finite(after):
        return dict(
            baseline=before if finite(before) else None,
            candidate=after if finite(after) else None,
            delta=None,
            change="unavailable",
        )
    delta = after - before
    if not math.isfinite(delta):
        return dict(baseline=before, candidate=after, delta=None, change="unavailable")
    if math.isclose(before, after, rel_tol=1e-9, abs_tol=1e-12):
        change = "unchanged"
    elif direction == "observe":
        change = "unscored"
    elif direction == "equal":
        change = "changed"
    else:
        change = "improved" if (delta < 0) == (direction == "min") else "regressed"
    return dict(baseline=before, candidate=after, delta=delta, change=change)


def compare_reviews(baseline, candidate, directions):
    """Compare review evidence across two runs."""
    if not directions or any(d not in {"min", "max", "equal", "observe"} for d in directions.values()):
        raise ValueError("Declare metric directions: min, max, equal or observe")
    a = episode_index(baseline)
    b = episode_index(candidate)
    rows = []
    regressions = []
    improvements = []
    unavailable = []
    for identity in sorted(a.keys() | b.keys()):
        left = a.get(identity, {})
        right = b.get(identity, {})
        missing = identity not in a or identity not in b
        if missing:
            unavailable.append(identity + ":episode")
        if identity not in b:
            regressions.append(identity + ":episode_missing")
        metrics = {}
        checks = {}
        for name in sorted(left.get("metrics", {}).keys() | right.get("metrics", {}).keys() | directions.keys()):
            direction = directions.get(name, "observe")
            x = left.get("metrics", {}).get(name)
            y = right.get("metrics", {}).get(name)
            if type(x) is bool or type(y) is bool:
                change = "regressed" if x is True and y is not True else ("unchanged" if x == y else "changed")
                item = dict(baseline=x, candidate=y, change=change)
            else:
                item = metric_change(x, y, direction)
            metrics[name] = dict(direction=direction, **item)
            label = identity + ":" + name
            if item["change"] == "regressed" or (direction == "equal" and item["change"] == "changed"):
                regressions.append(label)
            elif item["change"] == "improved":
                improvements.append(label)
            elif item["change"] == "unavailable" and (name in directions or name in left.get("metrics", {})):
                unavailable.append(label)
        for name in sorted(left.get("checks", {}).keys() | right.get("checks", {}).keys()):
            x = left.get("checks", {}).get(name)
            y = right.get("checks", {}).get(name)
            checks[name] = dict(baseline=x, candidate=y)
            if x is True and y is not True:
                regressions.append(identity + ":check:" + name)
            elif x is False and y is True:
                improvements.append(identity + ":check:" + name)
            if type(x) is not bool or type(y) is not bool:
                unavailable.append(identity + ":check:" + name)
        rows.append(
            dict(
                id=identity,
                baseline_split=left.get("split"),
                candidate_split=right.get("split"),
                missing=missing,
                metrics=metrics,
                checks=checks,
            )
        )
    flags = {}
    for name in sorted(baseline.keys() | candidate.keys()):
        x = baseline.get(name)
        y = candidate.get(name)
        if type(x) is bool or type(y) is bool:
            flags[name] = dict(baseline=x, candidate=y)
            if x is True and y is not True:
                regressions.append("review:" + name)
    return dict(
        episodes=rows,
        review_flags=flags,
        missing_episodes=sorted(a.keys() - b.keys()),
        added_episodes=sorted(b.keys() - a.keys()),
        regressions=regressions,
        improvements=improvements,
        unavailable=unavailable,
    )


def compare(request):
    """Write the requested comparison report."""
    request = Path(request).resolve()
    cfg = read_json(request)
    if cfg.get("schema") != "ego_sim.comparison.v1":
        raise ValueError("Invalid comparison request")
    a = load_review(request.parent / cfg["baseline_run"])
    b = load_review(request.parent / cfg["candidate_run"])
    sa = a["state"]
    sb = b["state"]
    ra = a["review"]
    rb = b["review"]
    result = compare_reviews(ra, rb, cfg["metrics"])
    reasons = []
    if sa.get("pipeline", "background") != sb.get("pipeline", "background"):
        reasons.append("pipeline_changed")
    if scientific_request(a["request"]) != scientific_request(b["request"]):
        reasons.append("scientific_request_changed")
    if sa["source_sha256"] != sb["source_sha256"]:
        reasons.append("source_evidence_changed")
    if any(r["baseline_split"] != r["candidate_split"] for r in result["episodes"]):
        reasons.append("split_or_coverage_changed")
    if result["missing_episodes"] or result["added_episodes"]:
        reasons.append("episode_coverage_changed")
    if (
        not a["binding"]["review_code_sha256"]
        or not b["binding"]["review_code_sha256"]
        or any(a["binding"][k] != b["binding"][k] for k in ["review_module", "review_code_sha256"])
    ):
        reasons.append("review_implementation_changed_requires_common_revalidation")
    if sa.get("dependency_sha256") != sb.get("dependency_sha256"):
        reasons.append("runtime_snapshot_changed")
    changed_code = sorted(
        k
        for k in sa["code_sha256"].keys() | sb["code_sha256"].keys()
        if sa["code_sha256"].get(k) != sb["code_sha256"].get(k)
    )
    if reasons:
        outcome = "incomparable"
    elif result["regressions"]:
        outcome = "regressed"
    elif result["unavailable"]:
        outcome = "insufficient_evidence"
    elif result["improvements"]:
        outcome = "improved"
    else:
        outcome = "unchanged"
    return dict(
        schema="ego_sim.comparison_report.v1",
        comparison_request_sha256=sha256(request),
        comparison_code_sha256=sha256(Path(__file__)),
        baseline=a["binding"],
        candidate=b["binding"],
        directions=cfg["metrics"],
        comparable=not reasons,
        incomparable_reasons=reasons,
        changed_code=changed_code,
        outcome=outcome,
        candidate_gates_passed=rb.get("automatic_gates_passed") is True,
        reconstruction_accepted=False,
        scope=(
            "Recorded native metrics only. Code/dependency changes "
            "require evaluator inspection; scoped visual review "
            "and acceptance remain separate."
        ),
        **result,
    )
