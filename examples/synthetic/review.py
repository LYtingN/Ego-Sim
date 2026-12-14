"""Submit a named review of specific native images and metrics after inspection."""

import argparse
from pathlib import Path

from ego_sim.io import read_json, sha256, write_json
from ego_sim.scene_workflow import COMPONENT_DECISIONS, handle


def review(root, stage, reviewer, observation, reject):
    """Bind the review to the artifacts of the currently executed plan stage."""
    from ego_sim.workflow.plan import status

    row = next(s for s in status(root / "plan.json")["stages"] if s["id"] == stage)
    if not row["executed"] or row["accepted"]:
        raise ValueError("Review an executed, unaccepted stage only")
    run = Path(row["run"])
    proof = Path(row["review"])
    image = proof.with_name("comparison.jpg")
    decision = COMPONENT_DECISIONS[read_json(run / "request.json")["pipeline"]][0]
    if not reviewer.strip() or not observation.strip():
        raise ValueError("Name the reviewer and describe what was visible")
    path = root / f"{stage}-feedback.json"
    if path.exists():
        raise ValueError("Review already recorded")
    if not reject and not row["automatic_gates_passed"]:
        raise ValueError("Native automatic checks failed")
    write_json(
        path,
        dict(
            reviewer=reviewer,
            observations=[observation],
            decision="reject" if reject else decision,
            comparison_sha256=sha256(image),
            review_sha256=sha256(proof),
        ),
    )
    handle(dict(action="review", run=str(run), feedback=str(path)))
    print("Submitted", stage, read_json(path)["decision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["assembly", "task"])
    p.add_argument("--reject", action="store_true")
    args = p.parse_args()
    review(args.folder.resolve(), args.stage, input("Reviewer: "), input("Visual observations: "), args.reject)
