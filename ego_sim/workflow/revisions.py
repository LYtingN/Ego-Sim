"""Resolve and select verified scene revisions without modifying frozen evidence."""

from pathlib import Path

from ego_sim.io import (
    read_json,
    sha256,
)
from ego_sim.io import (
    write_json_atomic as write_json,
)
from ego_sim.workflow.catalog import COMPONENT_DECISIONS, DIAGNOSTIC_PIPELINES
from ego_sim.workflow.runs import verify_sources
from ego_sim.workflow.state import file_hashes, locked


def write_pointer(run, state):
    """Write the pointer to the selected scene revision."""
    write_json(run / "workflow.json", state)
    write_json(
        run / "current-scene.json",
        {"revision": state["current"], "revisions": state["revisions"], "delivery_claims": state["delivery_claims"]},
    )


def verify_revision(record):
    """Check the stored review, assets and release hashes."""
    if file_hashes(Path(record["review_folder"])) != record["review_artifacts_sha256"]:
        raise ValueError("Accepted revision evidence changed")
    # Viewers may add screenshots/logs. Only the committed inputs are bound.
    for name, expected in record["release_artifacts_sha256"].items():
        path = Path(record["scene"]) / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Accepted scene export changed")
    for name, expected in record["asset_sha256"].items():
        if not Path(name).is_file() or sha256(name) != expected:
            raise ValueError("Accepted scene dependency changed")


def resolve_scene(run, episode=None):
    """Resolve the active verified scene for playback."""
    state = read_json(run / "workflow.json")
    verify_sources(run, state)
    if state["current"] is None:
        root = Path(read_json(run / "request.json")["baseline_scene"])
    else:
        rev = state["revisions"][state["current"]]
        root = Path(rev["scene"])
        verify_revision(rev)
    params = read_json(root / "parameters.json")
    ids = [x["id"] for x in params["episodes"]]
    cfg = read_json(run / "request.json")
    capabilities = []
    for identity in ids:
        scene = read_json(root / identity / "mjlab/scene.json")
        capabilities.append(
            dict(
                id=identity,
                object_asset=scene.get("object", {}).get("shape", "none") != "none",
                object_initialization_only=scene.get("object_motion") == "scene_initialization",
                three_point_tracking=bool(scene.get("three_point_tracking", False)),
                full_hand_tracking=bool(scene.get("full_hand_tracking", False)),
                hand_tracking=bool(scene.get("hand_tracking", True)),
            )
        )
    # A motion-only addition must not silently replace the richer scene in the
    # default viewer. Explicit episode choices still take precedence.
    default = cfg.get("default_episode") or next((x["id"] for x in capabilities if x["object_asset"]), ids[0])
    selected = episode or default
    if selected not in ids:
        raise ValueError(f"Episode must be one of {ids}")
    return dict(
        scene=str(root / selected / "mjlab"),
        episode=selected,
        revision=state["current"],
        capabilities=next(x for x in capabilities if x["id"] == selected),
        episodes=capabilities,
        delivery_claims=state["delivery_claims"],
    )


def select_revision(run, revision):
    """Switch the active pointer to a verified revision."""
    with locked(run):
        state = read_json(run / "workflow.json")
        if state.get("pipeline") in DIAGNOSTIC_PIPELINES:
            raise ValueError("A diagnostic audit cannot select or accept a scene revision")
        verify_sources(run, state)
        decision, claim = COMPONENT_DECISIONS[state.get("pipeline", "background")]
        if revision is not None:
            if (
                not 0 <= revision < len(state["revisions"])
                or state["revisions"][revision]["feedback"]["decision"] != decision
            ):
                raise ValueError("Select an accepted revision or baseline")
            record = state["revisions"][revision]
            verify_revision(record)
        state["current"] = revision
        state["delivery_claims"][claim] = revision is not None
        write_pointer(run, state)
        return dict(current=revision, delivery_claims=state["delivery_claims"])
