"""Advance reconstruction stages; track execution, scoped acceptance and delivery separately."""

import argparse
import os
import subprocess
from pathlib import Path

from ego_sim.io import read_json, sha256, write_json
from ego_sim.scene_workflow import (
    PIPELINES,
    current_step,
    digest,
    handle,
    normalize_request,
    scene_photo_reference,
    verify_revision,
)


def bindings_for(stage, request=None):
    """Expand upstream artifact bindings for the selected episodes."""
    if stage.get("input_bindings"):
        result = []
        for binding in stage["input_bindings"]:
            field = binding["request_field"]
            if "*" not in field:
                result.append(binding)
                continue
            if not field.startswith("videos.*.") or field.count("*") != 1 or binding.get("kind") != "operation":
                raise ValueError("Episode bindings require videos.*.<field> and kind: operation")
            videos = (request or {}).get("videos", [])
            ids = [v["id"] for v in videos]
            if (
                not ids
                or any(not isinstance(i, str) or not i or Path(i).name != i or i in {".", ".."} for i in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError("Episode bindings require unique safe video IDs")
            path = binding.get("path", "")
            if not isinstance(path, str) or "{episode}" not in path:
                raise ValueError("Episode operation paths require {episode}")
            for index, identity in enumerate(ids):
                result.append(
                    dict(
                        binding,
                        request_field=field.replace("*", str(index)),
                        path=path.replace("{episode}", identity),
                        episode=identity,
                        video_index=index,
                    )
                )
        return result
    parents = stage.get("depends", [])
    if len(parents) > 1:
        raise ValueError("Multiple upstream stages require an explicit baseline_scene binding")
    return [dict(stage=parents[0], request_field="baseline_scene")] if parents else []


def binding_target(binding, source):
    """Resolve the upstream path for one declared binding."""
    kind = binding.get("kind", "scene")
    if kind == "operation":
        folder = source.get("operations", {}).get(binding["operation"])
        if not folder:
            raise ValueError("Upstream operation is not complete: " + binding["operation"])
        suffix = Path(binding.get("path", "."))
        if suffix.is_absolute() or ".." in suffix.parts:
            raise ValueError("Operation artifact paths must stay inside their output")
        return (Path(folder) / suffix).resolve()
    return Path(source["run" if kind == "run" else "scene"]).resolve()


def bound_request(stage, request, upstream, mode=None):
    """Fill omitted input paths from verified stage outputs; explicit paths are checked, never replaced."""
    import copy

    cfg = copy.deepcopy(request)
    if mode is not None:
        cfg.setdefault("mode", mode)
    for binding in bindings_for(stage, cfg):
        parent = cfg
        keys = binding["request_field"].split(".")
        for key in keys[:-1]:
            parent = parent[int(key)] if isinstance(parent, list) else parent.setdefault(key, {})
        key = int(keys[-1]) if isinstance(parent, list) else keys[-1]
        value = parent[key] if isinstance(parent, list) else parent.get(key)
        if value is None:
            try:
                parent[key] = str(binding_target(binding, upstream[binding["stage"]]))
            except (KeyError, TypeError, ValueError):
                pass
    return cfg


def episode_coverage(required, proof):
    """Check coverage of the required episode IDs."""
    actual = [r["id"] for r in proof.get("episodes", []) if "id" in r]
    return dict(
        required=list(required),
        reported=actual,
        missing=sorted(set(required) - set(actual)),
        duplicate_ids=len(actual) != len(set(actual)),
        complete=set(required) <= set(actual) and len(actual) == len(set(actual)),
    )


def delivery_stage(cfg):
    """Identify the stage that supplies the playback scene."""
    explicit = cfg["delivery"].get("stage")
    if explicit:
        return explicit
    required = [s["id"] for s in cfg["stages"] if s.get("required", True)]
    if not required:
        raise ValueError("Delivery requires a final stage")
    return required[-1]


def delivery_request(plan, cfg, source, materialize=False):
    """Construct a gallery request bound to the selected plan stage."""
    delivery = cfg["delivery"]
    base = plan.resolve().parent
    if delivery.get("request"):
        if "render" in delivery:
            raise ValueError("Set rendering in the explicit gallery request or delivery, not both")
        return base / delivery["request"]
    values = dict(
        schema="ego_sim.reference_gallery.v1",
        scene=str(Path(source["scene"]).resolve()),
        episodes=cfg["episodes"],
        render=delivery.get("render", {}),
    )
    stage = next(s for s in cfg["stages"] if s["id"] == source["id"])
    if stage["pipeline"] in {"full_hand", "surface_contact"}:
        values["review"] = str(Path(source["review"]).resolve())
    request = (base / delivery["preview"]).resolve().parent / ".requests" / ("delivery-" + digest(values) + ".json")
    if request.exists():
        if read_json(request) != values:
            raise ValueError("Generated delivery request changed")
    elif materialize:
        request.parent.mkdir(parents=True, exist_ok=True)
        write_json(request, values)
    return request


def g1_delivery(plan, cfg, delivered, build=False):
    """Verify or build G1 references for the delivered episodes."""
    settings = cfg["delivery"].get("g1")
    if settings is None:
        return delivered
    from ego_sim.motion.retarget import export
    from ego_sim.motion.retarget import status as reference_status

    if (
        not isinstance(settings, dict)
        or set(settings) - {"output", "settings"}
        or not isinstance(settings.get("output"), str)
        or not settings["output"]
        or not isinstance(settings.get("settings", {}), dict)
    ):
        raise ValueError("G1 delivery requires output and optional retarget settings")
    base = plan.resolve().parent
    output = base / settings["output"]
    bundle = (base / cfg["delivery"]["bundle"]).resolve()
    preview = (base / cfg["delivery"]["preview"]).resolve()
    if output.is_symlink():
        raise ValueError("G1 delivery output must not be a symlink")
    output = output.resolve()
    protected = [bundle, preview, *((base / s["run"]).resolve() for s in cfg.get("stages", []))]
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("G1 output must be separate from scene runs, bundle and preview")
    if (output / "manifest.json").exists():
        raise ValueError("Use a fresh G1 collection directory, not a standalone reference")
    rows = []
    available = {e["id"] for e in delivered.get("episodes", [])}
    for identity in cfg["episodes"]:
        if Path(identity).name != identity or identity in {".", ".."}:
            raise ValueError("Invalid episode ID")
        source = (bundle / "episodes" / identity / "mjlab").resolve()
        target = output / identity
        row = dict(id=identity, output=str(target), complete=False)
        rows.append(row)
        if identity not in available:
            row["state"] = "source_missing"
            continue
        if read_json(source / "scene.json").get("episode_id", identity) != identity:
            raise ValueError("G1 source episode identity differs from the delivery")
        if target.is_symlink():
            raise ValueError("G1 episode output must not be a symlink")
        request = dict(scene=str(source), settings={"include_head": False, **settings.get("settings", {})})
        if not target.exists():
            row["state"] = "not_exported"
            if not build:
                continue
            path = output.parent / ".requests" / ("g1-" + digest(request) + ".json")
            if path.exists():
                if read_json(path) != request:
                    raise ValueError("Generated G1 request changed")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json(path, request)
            export(path, target)
        try:
            if read_json(target / "request.json") != request:
                raise ValueError("G1 reference belongs to different source/settings; use a fresh output")
            for item in read_json(target / "manifest.json")["sources"].values():
                path = Path(item["path"]).resolve()
                if not path.is_relative_to(source) or sha256(path) != item["sha256"]:
                    raise ValueError("G1 reference source changed or belongs to a different episode")
            row.update(reference_status(target), state="exported")
        except (OSError, ValueError, KeyError) as error:
            if build:
                raise
            row.update(state="integrity_failed", error=str(error))
    report = dict(
        complete=bool(rows) and all(r["complete"] for r in rows),
        episodes=rows,
        reference_only=True,
        hand_contact_verified=False,
        scope="grasp_center_alignment",
    )
    return dict(delivered, complete=delivered["complete"] and report["complete"], g1=report)


def continuation(stages, episodes, delivery, delivery_required):
    """A rendered candidate is a checkpoint, never the task's completion signal."""
    pending = [
        dict(stage=r["id"], state=r["state"], action=r.get("action"), operations=r.get("next", []))
        for r in stages
        if not r["ready_for_use"]
    ]
    final = stages[-1] if stages else {}
    missing = sorted(set(episodes) - set(final.get("coverage", {}).get("reported", [])))
    delivery_coverage = episode_coverage(episodes, delivery or {}) if delivery_required else None
    delivered = not delivery_required or bool(delivery and delivery.get("complete") and delivery_coverage["complete"])
    return dict(
        task_complete=bool(stages) and not pending and not missing and delivered,
        pending_stages=pending,
        missing_episodes=missing,
        delivery_pending=not delivered,
        delivery_coverage=delivery_coverage,
        instruction=(
            "Continue runnable stages, inspect native evidence, "
            "then fork repairs for failed checks; stop only at the "
            "declared endpoint or a documented evidence limit."
        ),
    )


def preserved_coverage(required, scene):
    """Check retained episode IDs and files; revision verification binds their contents."""
    if not required:
        return dict(required=[], missing=[], missing_files=[], duplicate_ids=False, complete=True)
    if not scene:
        return dict(
            required=list(required),
            missing=list(required),
            missing_files=[],
            duplicate_ids=False,
            complete=False,
            error="Review does not identify the retained scene.",
        )
    scene = Path(scene)
    inventory = read_json(scene / "parameters.json")
    result = episode_coverage(required, inventory)
    missing_files = []
    for identity in required:
        for name in ["scene.json", "episode.npz"]:
            path = scene / identity / "mjlab" / name
            if not path.is_file():
                missing_files.append(str(path))
    result["missing_files"] = missing_files
    result["complete"] &= not missing_files
    return result


def input_lineage(stage, request, request_base, upstream, require_acceptance=True):
    """Check declared scene/run/file bindings; dependency order alone does not bind inputs."""
    checks = []
    for binding in bindings_for(stage, request):
        parent = binding["stage"]
        field = binding["request_field"]
        kind = binding.get("kind", "scene")
        if parent not in stage.get("depends", []):
            raise ValueError("An input binding must reference a declared upstream dependency")
        if kind not in {"scene", "run", "files", "operation"}:
            raise ValueError("Input binding kind must be scene, run, files or operation")
        row = dict(stage=parent, request_field=field, kind=kind, passed=False)
        source = upstream[parent]
        try:
            actual = request
            for key in field.split("."):
                actual = actual[int(key)] if isinstance(actual, list) else actual[key]
            if not isinstance(actual, str):
                raise ValueError("Input path must be a string")
            actual = (request_base / actual).resolve()
            row["actual"] = str(actual)
            if require_acceptance and not source.get("accepted"):
                row["reason"] = "upstream_scope_not_accepted"
            elif not source.get("scene"):
                row["reason"] = "upstream_scene_missing"
            elif kind in {"scene", "run", "operation"}:
                expected = binding_target(binding, source)
                row["expected"] = str(expected)
                row["passed"] = actual == expected
                if not row["passed"]:
                    row["reason"] = "different_upstream_artifact"
                if row["passed"] and field == "baseline_scene":
                    reference = request.get("photo_reference")
                    row["photo_reference"] = scene_photo_reference(
                        actual, request_base / reference if reference else None
                    )
                if row["passed"] and "video_index" in binding:
                    row["episode"] = binding["episode"]
                    if not expected.exists():
                        raise ValueError("Upstream episode artifact is missing")
                    frozen = Path(source["run"]) / "request.json"
                    videos = [v for v in read_json(frozen)["videos"] if v["id"] == binding["episode"]]
                    if len(videos) != 1:
                        raise ValueError("Upstream must contain exactly one matching video ID")
                    target = request["videos"][binding["video_index"]]
                    origin = videos[0]
                    for name in ("split", "source_sequence"):
                        if target.get(name) != origin.get(name) and (
                            name == "split" or name in target and name in origin
                        ):
                            raise ValueError("Upstream video " + name + " differs")
                    interval = target.get("interval_s")
                    available = origin.get("interval_s")
                    if interval and available and not available[0] <= interval[0] < interval[1] <= available[1]:
                        raise ValueError("Requested video interval exceeds the upstream inference interval")
                    a = (request_base / target["path"]).resolve()
                    b = (frozen.parent / origin["path"]).resolve()
                    if a != b and sha256(a) != sha256(b):
                        raise ValueError("Upstream video content differs")
                    row["video_source_verified"] = True
            else:
                expected = Path(source["scene"]).resolve()
                files = binding.get("files", [])
                if not files:
                    raise ValueError("A files binding requires explicit relative file paths")
                rows = []
                for name in files:
                    relative = Path(name)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError("Bound files must be relative to the scene")
                    a, b = actual / relative, expected / relative
                    ah = sha256(a) if a.is_file() else None
                    bh = sha256(b) if b.is_file() else None
                    rows.append(
                        dict(
                            path=name,
                            actual_sha256=ah,
                            expected_sha256=bh,
                            matched=ah is not None and bh is not None and ah == bh,
                        )
                    )
                row.update(expected=str(expected), files=rows, passed=all(r["matched"] for r in rows))
                if not row["passed"]:
                    row["reason"] = "upstream_files_missing_or_changed"
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            row.update(passed=False, reason="input_binding_error", error=str(exc))
        checks.append(row)
    return dict(
        complete=all(row["passed"] for row in checks),
        checks=checks,
        declared=bool(checks),
        scope="Declared input bindings; ordering edges alone do not verify artifact lineage.",
    )


def status(plan):
    """Compute stage execution, scoped acceptance and delivery status."""
    cfg = read_json(plan)
    if cfg["schema"] != "ego_sim.end_to_end.v1":
        raise ValueError("Expected ego_sim.end_to_end.v1")
    if cfg.get("retired"):
        from ego_sim.viewer.bundle import status as bundle_status

        bundle = (plan.resolve().parent / cfg["retired"]["replacement_bundle"]).resolve()
        return dict(
            schema="ego_sim.end_to_end_status.v1",
            scene_id=cfg["scene_id"],
            endpoint=cfg.get("endpoint", "trajectory"),
            episodes=cfg["episodes"],
            stages=[],
            all_stages_executed=False,
            ready_for_use=False,
            retired=True,
            reason=cfg["retired"]["reason"],
            replacement_bundle=str(bundle),
            playback_release=bundle_status(bundle),
            scope="Historical workflow retired; playback completeness does not certify reconstruction.",
            unresolved=["upstream execution artifacts explicitly retired"],
        )
    endpoint = cfg.get("endpoint", "full")
    mode = cfg.get("mode", "validated")
    if mode not in {"candidate", "validated"}:
        raise ValueError("Plan mode must be candidate or validated")
    if endpoint not in {"scene", "full", "kinematic", "trajectory", "contact"}:
        raise ValueError("Unknown pipeline endpoint")
    if cfg.get("delivery", {}).get("g1") is not None:
        g1_delivery(plan, cfg, dict(complete=False, episodes=[]))
    if endpoint == "contact":
        required = [s for s in cfg["stages"] if s.get("required", True)]
        if not required or required[-1]["pipeline"] != "surface_contact":
            raise ValueError("A contact endpoint must finish with surface_contact")
        if cfg.get("delivery") and delivery_stage(cfg) != required[-1]["id"]:
            raise ValueError("Contact delivery must use the final contact stage")
    for stage in cfg["stages"]:
        flags = stage.get("required_review_flags", [])
        if (
            not isinstance(flags, list)
            or any(not isinstance(f, str) or not f for f in flags)
            or len(set(flags)) != len(flags)
        ):
            raise ValueError("Required review flags must be unique nonempty field names")
        execution = stage.get("execution", "run")
        if execution not in {"run", "reuse_only"}:
            raise ValueError("Unknown stage execution policy")
        if endpoint in {"scene", "trajectory", "contact"} and (
            stage["pipeline"].startswith("robot_")
            or stage["pipeline"] == "free_grasp"
            or stage.get("required_claim")
            in {"dynamic_grasp", "robot_retarget_feasibility", "robot_grasp_calibration", "robot_input_contract"}
        ):
            raise ValueError("Scene/reference plans cannot require or execute robot embodiment or dynamics")
        if endpoint in {"kinematic", "trajectory"}:
            if stage["pipeline"] == "free_grasp" or stage.get("required_claim") == "dynamic_grasp":
                raise ValueError("A kinematic endpoint cannot require or execute free grasp dynamics")
            if stage["pipeline"] == "robot_calibration" and execution != "reuse_only":
                raise ValueError("Kinematic plans may reuse an accepted calibration; do not launch its dynamics bench")
    base = plan.resolve().parent
    stages = []
    names = set()
    for stage in cfg["stages"]:
        identity = stage["id"]
        if identity in names or not set(stage.get("depends", [])) <= names:
            raise ValueError("Stages must have unique IDs in dependency order")
        names.add(identity)
        run = (base / stage["run"]).resolve()
        row = dict(
            id=identity,
            run=str(run),
            required_claim=stage.get("required_claim"),
            execution=stage.get("execution", "run"),
            executed=False,
            accepted=False,
            coverage=dict(complete=False, missing=stage.get("episodes", [])),
            next=[],
            depends=stage.get("depends", []),
        )
        flags = stage.get("required_review_flags", [])
        row["review_requirements"] = dict(required=flags, missing=list(flags), complete=not flags)
        if stage["pipeline"] not in PIPELINES:
            row.update(
                state="implementation_missing",
                action="Implement and register this stage; do not claim a completed pipeline.",
            )
        elif not (run / "workflow.json").exists():
            request = (base / stage["request"]).resolve()
            row.update(
                state="not_initialized" if request.exists() else "request_missing",
                request=str(request),
                action="Create a scoped request, then initialize its immutable workflow.",
            )
        else:
            try:
                result = handle(dict(action="status", run=str(run)))
                state = read_json(run / "workflow.json")
            except (ValueError, FileNotFoundError) as exc:
                row.update(
                    state="integrity_failed",
                    error=str(exc),
                    action=(
                        "Inputs or frozen evidence changed; retain existing "
                        "artifacts and prepare a fresh verified snapshot."
                    ),
                )
                stages.append(row)
                continue
            if state.get("pipeline", "background") != stage["pipeline"]:
                raise ValueError("Stage run has a different pipeline")
            row["operations"] = {
                s["operation"]: str((run / current_step(state, s["operation"])["output"]).resolve())
                for s in result["steps"]
                if s["status"] == "complete"
            }
            row["next"] = result["next"]
            row["executed"] = all(s["status"] == "complete" for s in result["steps"])
            row["state"] = "running" if any(s["status"] == "running" for s in result["steps"]) else "incomplete"
            if result["failures"]:
                row["state"] = "execution_failed"
            if result.get("blocked_operations"):
                row.update(
                    state="insufficient_evidence",
                    blocked_operations=result["blocked_operations"],
                    action=result["blocked_operations"][0]["action"],
                )
            if row["executed"]:
                last = list(PIPELINES[stage["pipeline"]])[-1]
                record = current_step(state, last)
                proof = read_json(run / record["output"] / "review.json")
                row["coverage"] = episode_coverage(stage.get("episodes", []), proof)
                missing = [f for f in flags if proof.get(f) is not True]
                row["review_requirements"] = dict(required=flags, missing=missing, complete=not missing)
                row["preservation"] = preserved_coverage(stage.get("preserve_episodes", []), proof.get("scene"))
                row.update(
                    state="executed_unaccepted",
                    review=str(run / record["output"] / "review.json"),
                    automatic_gates_passed=bool(proof["automatic_gates_passed"]),
                    scene=proof.get("scene"),
                    unavailable_episodes=proof.get("unavailable_episodes", []),
                )
                if state["current"] is not None:
                    revision = state["revisions"][state["current"]]
                    try:
                        verify_revision(revision)
                    except (ValueError, FileNotFoundError) as exc:
                        row.update(
                            state="integrity_failed",
                            error=str(exc),
                            action=(
                                "Accepted release or its dependencies changed; retain "
                                "evidence and revalidate a fresh run."
                            ),
                        )
                        stages.append(row)
                        continue
                    claim = bool(state["delivery_claims"].get(stage.get("required_claim"), False))
                    same_review = Path(revision["review_folder"]).resolve() == (run / record["output"]).resolve()
                    row["accepted"] = (
                        claim
                        and same_review
                        and proof["automatic_gates_passed"]
                        and row["coverage"]["complete"]
                        and row["preservation"]["complete"]
                    )
                    if row["accepted"]:
                        row["state"] = "accepted"
                    if mode == "validated":
                        row["scene"] = revision["scene"]
                row["action"] = (
                    "Proceed only within accepted scope."
                    if row["accepted"]
                    else "Inspect native evidence and repair the failed or uncovered scope in a fork."
                )
                if result.get("decision") == "investigation_budget_exhausted_requires_evidence":
                    row["action"] = (
                        "Scientific candidate budget exhausted. Preserve "
                        "failed evidence; obtain measurements or diagnose "
                        "upstream independently before further fitting."
                    )
                    row["investigation_budget"] = result["investigation_budget"]
        stages.append(row)
    # Scoped acceptance does not imply readiness of the dependency chain.
    upstream = {}
    for row, stage in zip(stages, cfg["stages"], strict=False):
        bindings = stage.get("input_bindings") or bindings_for(stage)
        if bindings:
            frozen = Path(row["run"]) / "request.json"
            request = frozen if frozen.is_file() else (base / stage["request"]).resolve()
            try:
                proposed = read_json(request)
                if not frozen.is_file():
                    proposed = bound_request(stage, proposed, upstream, mode)
                row["input_lineage"] = input_lineage(stage, proposed, request.parent, upstream, mode == "validated")
                if not frozen.is_file():
                    row["resolved_request"] = proposed
            except (ValueError, FileNotFoundError) as exc:
                row["input_lineage"] = dict(complete=False, declared=True, error=str(exc), checks=[])
            row["input_lineage"]["request_source"] = "frozen" if frozen.is_file() else "proposed"
        else:
            row["input_lineage"] = dict(complete=True, declared=False, checks=[])
            if row.get("state") == "not_initialized":
                row["resolved_request"] = bound_request(stage, read_json(row["request"]), upstream, mode)
        row["ready_for_use"] = bool(
            row["accepted"]
            and row["review_requirements"]["complete"]
            and row["input_lineage"]["complete"]
            and all(upstream[d]["ready_for_use"] for d in row["depends"])
        )
        row["buildable"] = bool(
            row["executed"]
            and row.get("scene")
            and row["state"] != "integrity_failed"
            and row["input_lineage"]["complete"]
            and row.get("preservation", {}).get("complete", False)
            and all(upstream[d]["buildable"] for d in row["depends"])
        )
        if endpoint == "contact" and stage["pipeline"] == "surface_contact" and row["executed"]:
            from ego_sim.motion.reference import ReferenceState

            try:
                scene = Path(row["scene"])
                for identity in cfg["episodes"]:
                    reference = ReferenceState(scene / identity / "mjlab")
                    if reference.surface is None:
                        raise ValueError("Missing contact reference: " + identity)
                    reference.robot_inputs()
                row["reference_semantics"] = dict(complete=True)
            except (ValueError, KeyError, OSError) as exc:
                row["reference_semantics"] = dict(complete=False, error=str(exc))
                row["buildable"] = row["ready_for_use"] = False
                row.update(state="reference_mismatch", action="Repair the final reference contract: " + str(exc))
        if not row["review_requirements"]["complete"]:
            row["action"] = (
                "Required review evidence is absent; fork and validate the full declared scope before delivery."
            )
        if not row["input_lineage"]["complete"]:
            row["action"] = (
                "Input versions do not match the declared accepted "
                "chain; fork a request and revalidate affected stages."
            )
        if row["execution"] == "reuse_only" and not row["accepted"]:
            row["action"] = (
                "This stage is reuse-only and has no valid accepted artifact; automatic execution is disabled."
            )
        elif (
            mode == "candidate"
            and row["buildable"]
            and not row["accepted"]
            and not row.get("investigation_budget", {}).get("exhausted")
        ):
            row["action"] = "Candidate available for dependent builds and delivery; quality claims remain unaccepted."
        upstream[row["id"]] = row
    required = [r for r, s in zip(stages, cfg["stages"], strict=False) if s.get("required", True)]
    delivery = None
    if cfg.get("delivery"):
        bundle = base / cfg["delivery"]["bundle"]
        if (bundle / "bundle.json").is_file():
            from ego_sim.viewer.bundle import status as bundle_status

            source = next(r for r in stages if r["id"] == delivery_stage(cfg))
            verify_delivery_request(delivery_request(plan, cfg, source), source.get("scene"), bundle)
            delivery = g1_delivery(plan, cfg, bundle_status(bundle))
    return dict(
        schema="ego_sim.end_to_end_status.v1",
        scene_id=cfg["scene_id"],
        endpoint=endpoint,
        mode=mode,
        episodes=cfg["episodes"],
        stages=stages,
        delivery=delivery,
        continuation=continuation(required, cfg["episodes"], delivery, bool(cfg.get("delivery"))),
        all_stages_executed=bool(required) and all(r["executed"] for r in required),
        ready_for_use=bool(required) and all(r["ready_for_use"] for r in required),
        scope=cfg.get("scope", "Scene/reference reconstruction; acceptance is reported separately."),
        unresolved=[r["id"] for r in required if not r["ready_for_use"]],
    )


def verify_delivery_request(request, scene, bundle=None):
    """Check the playback source against the requested stage."""
    from ego_sim.viewer.gallery import resolve_source

    proposed, _ = resolve_source(request)
    if not scene or proposed.resolve() != Path(scene).resolve():
        raise ValueError("Delivery must bind the declared upstream scene")
    if bundle is not None and read_json(bundle / "gallery.json").get("request_sha256") != sha256(request):
        raise ValueError("Bundle belongs to a different delivery request; use a fresh output")


def render_runtime(runtimes, scene, episodes):
    """Choose the simulation runtime for delivery."""
    gaussian = any(
        read_json(Path(scene) / identity / "mjlab/scene.json").get("gaussian_asset_npz") for identity in episodes
    )
    return runtimes.get("appearance_python", runtimes["sim_python"]) if gaussian else runtimes["sim_python"]


def deliver(plan, cfg, report):
    """Reuse the existing native renderer and portable bundle; never accept a scene."""
    delivery = cfg.get("delivery")
    if not delivery:
        return None
    source = next(r for r in report["stages"] if r["id"] == delivery_stage(cfg))
    gate = "buildable" if cfg.get("mode") == "candidate" else "ready_for_use"
    if not source.get(gate):
        return None
    from ego_sim.viewer import bundle, gallery

    base = plan.resolve().parent
    preview = base / delivery["preview"]
    output = base / delivery["bundle"]
    request = delivery_request(plan, cfg, source, materialize=True)
    exists = (output / "bundle.json").is_file()
    verify_delivery_request(request, source["scene"], output if exists else None)
    selection = read_json(request).get("episodes")
    if selection is None:
        selection = [r["id"] for r in read_json(Path(source["scene"]) / "parameters.json")["episodes"]]
    coverage = episode_coverage(cfg["episodes"], dict(episodes=[dict(id=i) for i in selection]))
    if not coverage["complete"] and cfg.get("mode", "validated") == "validated":
        raise ValueError("Delivery request must cover every plan episode without duplicates: " + str(coverage))
    if exists:
        return g1_delivery(plan, cfg, bundle.status(output), build=True)
    if not preview.exists():
        gallery.prepare(request, preview)
    else:
        frozen = read_json(preview / "gallery.json")
        if frozen.get("request_sha256") != sha256(request):
            raise ValueError("Delivery request changed; use a fresh preview")
    if not gallery.status(preview)["complete"]:
        env = dict(
            os.environ,
            MUJOCO_GL="egl",
            EGL_PLATFORM="surfaceless",
            LIBGL_ALWAYS_SOFTWARE="1",
            MPLCONFIGDIR="/tmp/ego-mpl",
            WARP_CACHE_PATH="/tmp/ego-warp",
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
        )
        python = (
            str(base / delivery["python"])
            if delivery.get("python")
            else render_runtime(read_json(Path(source["run"]) / "request.json")["runtimes"], source["scene"], selection)
        )
        env["PATH"] = str(Path(python).absolute().parent) + os.pathsep + env.get("PATH", "")
        log = preview / "render.log"
        try:
            with log.open("a") as stream:
                subprocess.run(
                    [python, "-m", "ego_sim", "preview", "render", str(preview)],
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Delivery rendering failed; inspect " + str(log)) from exc
    return g1_delivery(plan, cfg, bundle.export(preview, output), build=True)


def advance(plan, max_steps=100, until=None):
    """Advance eligible stages until a review, failure or step limit intervenes."""
    cfg = read_json(plan)
    executed = []
    if until is not None and until not in {s["id"] for s in cfg["stages"]}:
        raise ValueError("Unknown stop stage: " + until)
    if cfg.get("retired"):
        raise ValueError(
            "Historical plan retired. Use its replacement demo or "
            "initialize a fresh scene request from original "
            "captures."
        )
    for _ in range(max_steps):
        report = status(plan)
        by_id = {r["id"]: r for r in report["stages"]}
        chosen = None
        if until is not None and by_id[until]["executed"]:
            break
        for _stage, row in zip(cfg["stages"], report["stages"], strict=False):
            if row["accepted"]:
                continue
            if row.get("execution") == "reuse_only":
                continue
            gate = "buildable" if cfg.get("mode") == "candidate" else "ready_for_use"
            if not all(by_id[d][gate] for d in row["depends"]):
                continue
            if not row["input_lineage"]["complete"]:
                continue
            if row["state"] == "not_initialized":
                request = Path(row["request"])
                if "resolved_request" in row:
                    normalized = normalize_request(request, row["resolved_request"])
                    folder = Path(row["run"]).parent / ".requests"
                    folder.mkdir(parents=True, exist_ok=True)
                    request = folder / (row["id"] + "-" + digest(normalized) + ".json")
                    if not request.exists():
                        write_json(request, normalized)
                    elif read_json(request) != normalized:
                        raise ValueError("Materialized stage request changed")
                executed.append(handle(dict(action="init", request=str(request), run=row["run"])))
                chosen = row
                break
            if row["next"]:
                executed.append(handle(dict(action="step", run=row["run"], operation=row["next"][0])))
                chosen = row
                break
        if chosen is None:
            break
    report = status(plan)
    delivery = deliver(plan, cfg, report)
    return dict(executed=executed, delivery=delivery, status=status(plan))


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["status", "run", "compare"])
    p.add_argument("plan", type=Path, help="Plan JSON for status/run; comparison request JSON for compare")
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--output", type=Path)
    p.add_argument("--until", help="Run through this stage, for source-event inspection before contact fitting")
    a = p.parse_args()
    if a.action == "compare":
        from ego_sim.validation.comparison import compare

        result = compare(a.plan)
    else:
        result = status(a.plan) if a.action == "status" else advance(a.plan, a.max_steps, a.until)
    if a.output:
        write_json(a.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if a.action == "run":
        report = result["status"]
        stages = {r["id"]: r for r in report["stages"]}
        if a.until:
            stages = dict(list(stages.items())[: list(stages).index(a.until) + 1])
        gate = "buildable" if report["mode"] == "candidate" else "ready_for_use"
        failed = {
            "implementation_missing",
            "request_missing",
            "integrity_failed",
            "execution_failed",
            "reference_mismatch",
            "insufficient_evidence",
        }
        if any(
            r["state"] in failed or (not r["input_lineage"]["complete"] and all(stages[d][gate] for d in r["depends"]))
            for r in stages.values()
        ):
            raise SystemExit(1)
