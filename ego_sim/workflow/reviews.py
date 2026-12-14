"""Bind scoped review decisions to verified native evidence and publish scene revisions."""

import shutil
from pathlib import Path

from ego_sim.io import (
    clone_episode,
    read_json,
    sha256,
    validate_video_splits,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.workflow.catalog import COMPONENT_DECISIONS, DIAGNOSTIC_PIPELINES, catalog_for
from ego_sim.workflow.inspection import inspect
from ego_sim.workflow.revisions import write_pointer
from ego_sim.workflow.sources import source_inputs
from ego_sim.workflow.state import file_hashes, locked, now, output_path


def submit_review(run, review_path):
    """Verify the decision and evidence before recording a review."""
    if read_json(run / "workflow.json").get("pipeline") in DIAGNOSTIC_PIPELINES:
        raise ValueError("A diagnostic audit cannot certify or export a corrected scene")
    if read_json(run / "workflow.json").get("pipeline", "background") != "background":
        return submit_component_review(run, review_path)
    feedback = read_json(review_path)
    with locked(run):
        status = inspect(run, owns_lock=True)
        if next(r["status"] for r in status["steps"] if r["operation"] == "scene.review") != "complete":
            raise ValueError("Native checks must be complete and current before feedback")
        state = read_json(run / "workflow.json")
        folder = output_path(run, state, "scene.review")
        proof = read_json(folder / "review.json")
        accepting = feedback.get("decision") == "accept_background_patch"
        cfg = read_json(run / "request.json")
        validation = validate_video_splits(cfg["videos"])
        if accepting and (validation["fit_sequences"] < 2 or not validation["independent_validation"]):
            raise ValueError("Background acceptance requires two fitting sequences and independent validation")
        if accepting and not proof["automatic_gates_passed"]:
            raise ValueError("Native checks must pass before accepting a background revision")
        samples = read_json(output_path(run, state, "views.prepare") / "sampling.json")["rows"]
        expected = {i for i, r in enumerate(samples) if r["split"] == "validation"}
        tested = {r["sample"] for r in proof["rows"] if r["split"] == "validation"}
        if accepting and (not expected or tested != expected):
            raise ValueError("Every selected validation view must have a native check before acceptance")
        if feedback.get("comparison_sha256") != sha256(folder / "comparison.jpg") or feedback.get(
            "review_sha256"
        ) != sha256(folder / "review.json"):
            raise ValueError("Feedback must refer to the exact rendered candidate and metrics")
        if (
            feedback.get("decision") not in {"accept_background_patch", "reject"}
            or not feedback.get("reviewer")
            or not feedback.get("observations")
        ):
            raise ValueError("Provide reviewer, observations and an explicit scoped decision")
        release = run / "revisions" / f"{len(state['revisions']):03d}"
        release.mkdir(parents=True, exist_ok=False)
        params = read_json(Path(cfg["baseline_scene"]) / "parameters.json")
        for ep in params["episodes"]:
            # Keep replay output outside the immutable operation tree. Export
            # small configs and trajectory links; shared assets remain shared.
            clone_episode(folder / "scene" / ep["id"] / "mjlab", release / ep["id"] / "mjlab")
        params["workflow_revision"] = len(state["revisions"])
        params["review"] = str((folder / "review.json").resolve())
        write_json(release / "parameters.json", params)
        revision = dict(
            id=len(state["revisions"]),
            created_at=now(),
            feedback=feedback,
            background_sha256=proof["background_sha256"],
            scene=str(release.resolve()),
            review_folder=str(folder.resolve()),
            review_artifacts_sha256=file_hashes(folder),
            release_artifacts_sha256=file_hashes(release),
            asset_sha256=source_inputs(dict(cfg, baseline_scene=str(release))),
        )
        state["revisions"].append(revision)
        if feedback["decision"] == "accept_background_patch":
            state["current"] = revision["id"]
            state["delivery_claims"]["background_fusion"] = True
        write_pointer(run, state)
        return revision


def submit_component_review(run, review_path):
    """Record a component decision with its exact image and metrics digests."""
    feedback = read_json(review_path)
    with locked(run):
        state = read_json(run / "workflow.json")
        status = inspect(run, owns_lock=True)
        operation = list(catalog_for(state))[-1]
        if next(r["status"] for r in status["steps"] if r["operation"] == operation) != "complete":
            raise ValueError("Component evidence is incomplete or stale")
        folder = output_path(run, state, operation)
        proof = read_json(folder / "review.json")
        decision, claim = COMPONENT_DECISIONS[state["pipeline"]]
        if (
            feedback.get("decision") not in {decision, "reject"}
            or not feedback.get("observations")
            or not feedback.get("reviewer")
        ):
            raise ValueError("Provide an explicit scoped component decision and observations")
        if feedback["decision"] == decision and not proof["automatic_gates_passed"]:
            raise ValueError("Component native checks did not pass")
        if feedback["decision"] == decision and state["pipeline"] in {"task_trajectory", "surface_contact"}:
            cfg = read_json(run / "request.json")
            selected = cfg[state["pipeline"]]["episodes"]
            if not validate_video_splits([v for v in cfg["videos"] if v["id"] in selected])["independent_validation"]:
                raise ValueError("Independent validation is missing; this component remains a candidate")
        if feedback["decision"] == decision and state["pipeline"] in {"appearance", "scan_registration"}:
            if not validate_video_splits(read_json(run / "request.json")["videos"])["independent_validation"]:
                raise ValueError("Independent validation is missing; this component remains a candidate")
        if feedback.get("comparison_sha256") != sha256(folder / "comparison.jpg") or feedback.get(
            "review_sha256"
        ) != sha256(folder / "review.json"):
            raise ValueError("Feedback must bind the exact component images and metrics")
        source = Path(proof["scene"])
        params = read_json(source / "parameters.json")
        if feedback["decision"] == "reject":
            # Rejection is evidence, not a release. Do not copy assets merely to
            # record a failed candidate (which may itself have incomplete assets).
            revision = dict(
                id=len(state["revisions"]),
                created_at=now(),
                feedback=feedback,
                scene=str(source.resolve()),
                component=state["pipeline"],
                review_folder=str(folder.resolve()),
                review_artifacts_sha256=file_hashes(folder),
            )
            state["revisions"].append(revision)
            write_pointer(run, state)
            return dict(id=revision["id"], scene=revision["scene"], delivery_claims=state["delivery_claims"])
        release = run / "revisions" / f"{len(state['revisions']):03d}"
        release.mkdir(parents=True)
        for ep in params["episodes"]:
            clone_episode(source / ep["id"] / "mjlab", release / ep["id"] / "mjlab")
        write_json(release / "parameters.json", params)
        if (source / "hand-trajectories.json").exists():
            shutil.copy2(source / "hand-trajectories.json", release / "hand-trajectories.json")
        if (source / "interaction-events.json").exists():
            shutil.copy2(source / "interaction-events.json", release / "interaction-events.json")
        from ego_sim.viewer.bundle import export_asset_index

        export_asset_index(release)
        cfg = read_json(run / "request.json")
        revision = dict(
            id=len(state["revisions"]),
            created_at=now(),
            feedback=feedback,
            scene=str(release.resolve()),
            component=state["pipeline"],
            review_folder=str(folder.resolve()),
            review_artifacts_sha256=file_hashes(folder),
            release_artifacts_sha256=file_hashes(release),
            asset_sha256=source_inputs(dict(cfg, baseline_scene=str(release))),
        )
        state["revisions"].append(revision)
        if feedback["decision"] == decision:
            state["current"] = revision["id"]
            state["delivery_claims"][claim] = True
        write_pointer(run, state)
        return dict(id=revision["id"], scene=revision["scene"], delivery_claims=state["delivery_claims"])
