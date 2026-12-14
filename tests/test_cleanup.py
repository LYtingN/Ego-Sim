import fcntl
import tempfile
import unittest
from pathlib import Path

from ego_sim.io import write_json
from ego_sim.workflow.cleanup import apply, plan, protected_runs


class CleanupTests(unittest.TestCase):
    def test_loose_assets_require_explicit_names_and_unchanged_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "runs/release"
            keep.mkdir(parents=True)
            output = root / "plan.json"
            names = ["used.npz", "unused.npz"]
            for name in names:
                (root / "runs" / name).write_bytes(b"asset")
            write_json(keep / "scene.json", {"asset_npz": "../used.npz"})
            self.assertEqual(plan(root, [keep], output)["targets"], [])
            self.assertEqual(plan(root, [keep], output, include_npz=names)["targets"], ["runs/unused.npz"])
            (root / "runs/unused.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed after planning"):
                apply(output)
            plan(root, [keep], output, include_npz=names)
            self.assertEqual(apply(output)["deleted"], ["runs/unused.npz"])
            self.assertTrue(apply(output)["already_applied"])
            self.assertTrue((root / "runs/used.npz").is_file())

    def test_rejects_unsafe_asset_names_and_symlinked_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "real/release"
            keep.mkdir(parents=True)
            (root / "runs").symlink_to(keep.parent)
            with self.assertRaisesRegex(ValueError, "symlinked runs"):
                plan(root, [keep], root / "plan.json")
            (root / "runs").unlink()
            keep.parent.rename(root / "runs")
            (root / "outside.npz").touch()
            (root / "runs/link.npz").symlink_to(root / "outside.npz")
            (root / "runs/data.mp4").touch()
            for name in ["link.npz", "../outside.npz", "data.mp4"]:
                with self.assertRaisesRegex(ValueError, "generated NPZ"):
                    plan(root, [root / "runs/release"], root / "plan.json", include_npz=[name])

    def test_new_run_pins_intermediate_link_and_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["release", "middle", "source"]:
                (root / "runs" / name).mkdir(parents=True)
            (root / "runs/source/a").touch()
            (root / "runs/middle/a").symlink_to("../source/a")
            output = root / "plan.json"
            plan(root, [Path("runs/release")], output)
            (root / "runs/new").mkdir()
            (root / "runs/new/a").symlink_to("../middle/a")
            with self.assertRaisesRegex(ValueError, "now reachable"):
                apply(output)
            report = plan(root, [Path("runs/new")], output)
            self.assertEqual(report["targets"], ["runs/release"])

    def test_nested_accepted_run_retains_its_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["release", "accepted", "source", "unused"]:
                (root / "runs" / name).mkdir(parents=True)
            nested = root / "runs/accepted/workflow"
            nested.mkdir()
            write_json(nested / "workflow.json", dict(current=0, source=str(root / "runs/source")))
            report = plan(root, [Path("runs/release")], root / "plan.json")
            self.assertEqual(report["targets"], ["runs/unused"])
            apply(root / "plan.json")
            self.assertTrue(nested.exists())
            self.assertTrue((root / "runs/source").exists())

    def test_new_nested_writer_prevents_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = root / "runs/keep"
            keep.mkdir(parents=True)
            work = root / "runs/work/nested"
            work.mkdir(parents=True)
            lock = work / "workflow.lock"
            lock.touch()
            plan(root, [keep], root / "plan.json")
            with lock.open("r+") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertIn("held filesystem writer lock", protected_runs({"work": work.parent})["work"])
                with self.assertRaisesRegex(ValueError, "unsafe or now reachable"):
                    apply(root / "plan.json")
            self.assertTrue(work.exists())


if __name__ == "__main__":
    unittest.main()
