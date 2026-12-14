"""Regression checks on frozen workflow evidence, without simulator dependencies."""

import copy
import tempfile
import unittest
from pathlib import Path

from ego_sim.io import read_json, sha256, write_json
from ego_sim.scene_workflow import file_hashes, locked
from ego_sim.validation.comparison import compare, compare_reviews


class ComparisonTests(unittest.TestCase):
    directions = {"error": "min", "iou": "max", "heldout_images": "equal"}

    def review(self):
        return dict(
            automatic_gates_passed=True,
            source_observations_preserved=True,
            episodes=[
                dict(
                    id="fit",
                    split="fit",
                    metrics=dict(error=2.0, iou=0.8, heldout_images=5),
                    checks=dict(image=True, contact=True),
                ),
                dict(
                    id="validation",
                    split="validation",
                    metrics=dict(error=3.0, iou=0.7, heldout_images=4),
                    checks=dict(image=True, contact=False),
                ),
            ],
        )

    def run_fixture(self, root, name, review, source):
        run = root / name
        run.mkdir()
        snapshot = run / "source-snapshot/ego_sim/validation"
        snapshot.mkdir(parents=True)
        (snapshot / "fixture.py").write_text("# immutable reviewer fixture\n")
        write_json(
            run / "request.json",
            dict(
                scene_id="test",
                pipeline="assembly",
                videos=[dict(id="fit", split="fit"), dict(id="validation", split="validation")],
                gates=dict(iou=0.65),
                investigation=dict(candidate=1),
            ),
        )
        steps = {}
        for op in ["scene.assemble", "assembly.review"]:
            folder = run / op
            folder.mkdir()
            write_json(
                folder / ("review.json" if op.endswith("review") else "scene.json"),
                review if op.endswith("review") else {},
            )
            steps[op] = [
                dict(
                    status="complete",
                    output=op,
                    command=["python", "-m", "ego_sim.validation.fixture"],
                    dependency_outputs={k: v[-1]["artifacts_sha256"] for k, v in steps.items()},
                    artifacts_sha256=file_hashes(folder),
                )
            ]
        write_json(
            run / "workflow.json",
            dict(
                scene_id="test",
                pipeline="assembly",
                steps=steps,
                source_sha256={str(source): sha256(source)},
                code_sha256=file_hashes(run / "source-snapshot"),
                request_sha256=sha256(run / "request.json"),
                max_attempts=3,
                current=None,
                revisions=[],
                delivery_claims={},
            ),
        )
        return run

    def setup_pair(self, root):
        source = root / "evidence"
        source.write_text("same observation")
        a = self.run_fixture(root, "baseline", self.review(), source)
        b = self.run_fixture(root, "candidate", self.review(), source)
        request = root / "comparison.json"
        write_json(
            request,
            dict(schema="ego_sim.comparison.v1", baseline_run=a.name, candidate_run=b.name, metrics=self.directions),
        )
        return a, b, request

    def refreeze_request(self, run, request):
        write_json(run / "request.json", request)
        state = read_json(run / "workflow.json")
        state["request_sha256"] = sha256(run / "request.json")
        write_json(run / "workflow.json", state)

    def test_regressions_survive_improved_metrics_and_reordered_episodes(self):
        a = self.review()
        b = copy.deepcopy(a)
        b["episodes"].reverse()
        b["episodes"][1]["metrics"].update(error=1.0, iou=0.6)
        b["episodes"][1]["checks"]["image"] = False
        b["source_observations_preserved"] = False
        r = compare_reviews(a, b, self.directions)
        self.assertIn("fit:error", r["improvements"])
        self.assertIn("fit:iou", r["regressions"])
        self.assertIn("fit:check:image", r["regressions"])
        self.assertIn("review:source_observations_preserved", r["regressions"])
        self.assertFalse(r["missing_episodes"])

    def test_missing_metrics_counts_and_checks_cannot_improve_a_score(self):
        a = self.review()
        b = copy.deepcopy(a)
        b["episodes"][0]["metrics"].update(error=float("nan"), heldout_images=2)
        del b["episodes"][0]["checks"]["image"]
        b["episodes"].pop()
        r = compare_reviews(a, b, self.directions)
        self.assertEqual(r["missing_episodes"], ["validation"])
        self.assertIn("fit:heldout_images", r["regressions"])
        self.assertIn("fit:check:image", r["regressions"])
        self.assertIn("fit:error", r["unavailable"])
        self.assertIsNone(r["episodes"][0]["metrics"]["error"]["candidate"])

    def test_duplicate_ids_and_unknown_directions_are_rejected(self):
        a = self.review()
        b = self.review()
        b["episodes"].append(b["episodes"][0])
        with self.assertRaisesRegex(ValueError, "unique"):
            compare_reviews(a, b, self.directions)
        with self.assertRaisesRegex(ValueError, "directions"):
            compare_reviews(a, a, {"iou": "higher"})

    def test_comparison_is_read_only_and_binds_review_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b, request = self.setup_pair(root)
            before = {p: sha256(p) for p in [a / "workflow.json", b / "workflow.json"]}
            r = compare(request)
            self.assertEqual(r["outcome"], "unchanged")
            self.assertTrue(r["comparable"])
            self.assertFalse(r["reconstruction_accepted"])
            self.assertEqual(r["candidate"]["review_sha256"], sha256(b / "assembly.review/review.json"))
            self.assertEqual(before, {p: sha256(p) for p in before})
            write_json(b / "assembly.review/review.json", dict(self.review(), automatic_gates_passed=False))
            with self.assertRaisesRegex(ValueError, "current evidence"):
                compare(request)

    def test_filesystem_writer_lock_blocks_comparison_without_a_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, request = self.setup_pair(Path(tmp))
            with locked(b):
                with self.assertRaisesRegex(RuntimeError, "live writer"):
                    compare(request)
            self.assertTrue(compare(request)["comparable"])

    def test_changed_gates_or_splits_are_not_comparable(self):
        for field in ["gates", "videos"]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                a, b, request = self.setup_pair(Path(tmp))
                cfg = read_json(b / "request.json")
                if field == "gates":
                    cfg[field]["iou"] = 0.5
                else:
                    cfg[field][1]["split"] = "fit"
                self.refreeze_request(b, cfg)
                r = compare(request)
                self.assertEqual(r["outcome"], "incomparable")
                self.assertIn("scientific_request_changed", r["incomparable_reasons"])

    def test_changed_sources_or_reviewer_prevent_comparability(self):
        for field in ["source", "reviewer"]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                a, b, request = self.setup_pair(root)
                state = read_json(b / "workflow.json")
                if field == "source":
                    source = root / "different-evidence"
                    source.write_text("another observation")
                    state["source_sha256"] = {str(source): sha256(source)}
                    expected = "source_evidence_changed"
                else:
                    (b / "source-snapshot/ego_sim/validation/fixture.py").write_text("# changed evaluator\n")
                    state["code_sha256"] = file_hashes(b / "source-snapshot")
                    expected = "review_implementation_changed_requires_common_revalidation"
                write_json(b / "workflow.json", state)
                r = compare(request)
                self.assertIn(expected, r["incomparable_reasons"])
                self.assertFalse(r["comparable"])


if __name__ == "__main__":
    unittest.main()
