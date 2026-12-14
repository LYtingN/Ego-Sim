"""Explain missing evidence and failed operations with paths to the original logs."""

from pathlib import Path

from ego_sim.io import (
    read_json,
    sha256,
)
from ego_sim.workflow.catalog import catalog_for
from ego_sim.workflow.inspection import inspect
from ego_sim.workflow.state import current_step, output_path


def diagnose(run):
    """Evidence-based repair choices for an outer agent; never execute arbitrary code."""
    status = inspect(run)
    state, cfg = read_json(run / "workflow.json"), read_json(run / "request.json")
    issues = list(status.get("blocked_operations", []))
    for row in status["steps"]:
        if row["status"] in {"failed", "interrupted", "stale_outputs", "stale_dependency"}:
            record = current_step(state, row["operation"])
            issues.append(
                dict(
                    code=row["status"],
                    operation=row["operation"],
                    evidence=record.get("log"),
                    action="Inspect log and dependency hashes before retrying or forking a request.",
                )
            )
            check = run / record["output"] / "input-check.json"
            if row["status"] == "failed" and check.is_file():
                issues.extend(
                    dict(item, operation=row["operation"], evidence=str(check), evidence_sha256=sha256(check))
                    for item in read_json(check).get("issues", [])
                )
    if state.get("pipeline", "background") != "background":
        if any(r["operation"] == "scene.assemble" and r["status"] == "complete" for r in status["steps"]):
            assembled = output_path(run, state, "scene.assemble")
            for episode in read_json(assembled / "assembly.json")["episodes"]:
                scene = Path(episode["scene"])
                for actor in read_json(scene).get("physical_scene", {}).get("moving_objects", []):
                    for view in actor.get("hinge", {}).get("angle_fit", {}).get("views", []):
                        if view["at_joint_limit"]:
                            issues.append(
                                dict(
                                    code="hinge_angle_at_limit",
                                    episode=episode["id"],
                                    instance=actor["name"],
                                    frame=view["frame"],
                                    angle_rad=view["angle_rad"],
                                    rms_px=view["rms_px"],
                                    evidence=str(scene),
                                    evidence_sha256=sha256(scene),
                                    action=(
                                        "Inspect source-pixel residuals and native images. "
                                        "Check camera, geometry and hinge constraints; do not "
                                        "relax limits to conceal a mismatch."
                                    ),
                                )
                            )
        last = list(catalog_for(state))[-1]
        record = current_step(state, last)
        evidence = (
            read_json(run / record["output"] / "review.json") if record and record["status"] == "complete" else None
        )
        issues.extend(evidence.get("issues", []) if evidence else [])
        if (evidence or {}).get("validation", {}).get("independent_validation") is False:
            issues.append(
                dict(
                    code="independent_validation_missing",
                    action=(
                        "Continue candidate stages; obtain a separate source "
                        "recording before accepting the reconstruction."
                    ),
                )
            )
        for item in (evidence or {}).get("observation_coverage", {}).get("missing", []):
            issues.append(
                dict(
                    code="instance_unchecked",
                    **item,
                    action=(
                        "Inspect this participant in the source frames, add "
                        "its observation mask, then fit and render the asset "
                        "in a fork."
                    ),
                )
            )
        for item in (evidence or {}).get("instance_comparisons", []):
            if not item["passed"]:
                issues.append(
                    dict(
                        code="instance_silhouette",
                        episode=item["episode"],
                        instance=item["instance"],
                        frame=item["frame"],
                        iou=item["iou"],
                        min_iou=item["min_iou"],
                        evidence=str(run / record["output"] / item["comparison"]),
                        comparison_sha256=item["comparison_sha256"],
                        action=(
                            "Inspect source-camera shape, placement and occlusion; "
                            "revise the responsible asset or reference in a fork."
                        ),
                    )
                )
        return dict(
            **status,
            pipeline=state["pipeline"],
            review=evidence,
            issues=issues,
            unresolved_claims=[k for k, v in state["delivery_claims"].items() if not v],
            limits=[
                "Estimated camera center is a head proxy.",
                "Unseen shape and missing motion are not measurements.",
                "Interpolation and smoothing do not establish metric accuracy or dynamic grasp.",
            ],
        )

    def result(op, name):
        row = next(r for r in status["steps"] if r["operation"] == op)
        if row["status"] == "complete":
            return read_json(output_path(run, state, op) / name)
        return None

    masks = result("masks.segment", "masks.json")
    if masks:
        absent = [label for label, count in masks["label_counts"].items() if count == 0]
        if absent:
            issues.append(
                dict(
                    code="undetected_labels",
                    labels=absent,
                    evidence="masks.segment/masks.json",
                    action=(
                        "Inspect source crops and masks. A missing detection "
                        "is not proof an object is absent; revise labels or "
                        "use a closer observation."
                    ),
                )
            )
        overlap = sum(masks.get("retained_overlap_pixels", []))
        if overlap:
            issues.append(
                dict(
                    code="nested_mask_overlap",
                    pixels=overlap,
                    evidence="masks.segment/masks.json",
                    action=(
                        "Review fusion_keep versus hard_exclude against raw "
                        "images; retained static instances currently override "
                        "furniture masks."
                    ),
                )
            )
    cameras = result("camera.register", "registration.json")
    if cameras:
        rejected = [r["sample_index"] for r in cameras["rows"] if not r["accepted"]]
        if rejected:
            issues.append(
                dict(
                    code="unregistered_views",
                    samples=rejected,
                    evidence="camera.register/registration.json",
                    action=(
                        "Inspect static feature overlap, dynamic masks, camera "
                        "model and timestamps; add overlapping views if "
                        "evidence is insufficient."
                    ),
                )
            )
    review = result("scene.review", "review.json")
    if review and (
        review.get("validation", {}).get("independent_validation") is False
        or review.get("validation", {}).get("fit_sequences", 2) < 2
    ):
        issues.append(
            dict(
                code="independent_validation_missing",
                evidence="scene.review/review.json",
                action=(
                    "Inspect the candidate; acceptance requires two "
                    "fitting recordings and a separate validation "
                    "recording."
                ),
            )
        )
    if review and review.get("validation_views", 0) and not review["automatic_gates_passed"]:
        issues.append(
            dict(
                code="native_regression",
                evidence="scene.review/review.json",
                action=(
                    "Keep the baseline. Inspect failed held-out views and "
                    "revise mask/registration/fusion settings in a fork; "
                    "do not loosen gates to conceal a regression."
                ),
            )
        )
    unresolved = [name for name, achieved in state["delivery_claims"].items() if not achieved]
    return dict(
        scene_id=cfg["scene_id"],
        next=status["next"],
        decision=status["decision"],
        issues=issues,
        investigation_budget=status["investigation_budget"],
        unresolved_claims=unresolved,
        contracts={
            "background": "registered fitting views + held-out native renders + version-bound visual review",
            "complete_objects": "independent assets, hidden-surface evidence or explicit priors, collision review",
            "metric_scale": "measured reference and coordinate/gravity calibration",
            "dynamic_grasp": "free simulation without reference pose forcing; stable grasp, transfer and release",
        },
        stop_conditions=[
            "Exhausted attempt budget",
            "Missing viewpoints or measurements",
            "Persistent native regression",
        ],
        available_actions=["step", "fork", "review", "select"],
        external_agent_required=True,
    )
