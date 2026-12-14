import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ego_sim.io import sha256
from ego_sim.workflow.intake import bind_scale, check


class IntakeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

        def item(name):
            path = self.base / name
            path.write_text("intentionally undecodable " + name)
            return dict(source=name, sha256=sha256(path))

        self.decl = dict(
            sealed_validation=True,
            fixed_focal_length=True,
            stabilization="off",
            calibration=item("board"),
            auxiliary="depth",
            synchronized=True,
            rgb_aligned=True,
            sensor_depth=True,
            depth_unit_m=0.001,
            full_orbit=True,
            supports=[
                dict(
                    item("table" + str(i)),
                    length_mm=1200,
                    width_mm=650,
                    height_mm=750,
                    tag=dict(item("tag" + str(i)), id=i, flat=True, black_edge_mm=100),
                )
                for i in range(2)
            ],
            object=dict(item("object"), height_mm=110, diameter_mm=74, mass_g=200),
            closeups=[dict(item(f"photo{i}"), object_width_px=300, top=i == 0) for i in range(20)],
        )
        videos = []
        for i in range(16):
            rgb = item(f"v{i}")
            videos.append(
                dict(
                    id=str(i),
                    path=rgb["source"],
                    sha256=rgb["sha256"],
                    split="fit" if i < 12 else "validation",
                    pause_before=True,
                    pause_after_release=True,
                    visible_carry=True,
                    auxiliary=item(f"aux{i}"),
                )
            )
        self.cfg = dict(
            camera_audit=dict(capture_declaration=self.decl), videos=videos, limits=dict(metric_scale_measured=True)
        )

    def test_hash_only_and_sealed(self):
        with patch("PIL.Image.open", side_effect=AssertionError):
            self.assertTrue(check(self.cfg, self.base)["complete"])
        with self.assertRaisesRegex(ValueError, "Sealed"):
            bind_scale(self.cfg, self.base)
        self.cfg["videos"] = self.cfg["videos"][:12]
        self.assertIn(self.base / "tag0", bind_scale(self.cfg, self.base))
        self.assertEqual(bind_scale({}, self.base), set())

    def test_missing_and_changed_measurements(self):
        self.cfg["videos"] = []
        for row in self.decl["supports"]:
            row["tag"]["sha256"] = "incorrect"
        self.assertFalse(check(self.cfg, self.base)["metric_scale_measured"])
        with self.assertRaisesRegex(ValueError, "tag edge"):
            bind_scale(self.cfg, self.base)
        self.decl["supports"] = [dict(tag=dict(source="tag0", sha256=sha256(self.base / "tag0"), black_edge_mm=50))]
        self.decl["object"].update(height_mm=float("nan"), diameter_mm=-1)
        self.assertFalse(check(self.cfg, self.base)["scale_evidence_sufficient"])
        self.decl["object"]["height_mm"] = 100
        self.assertTrue(check(self.cfg, self.base)["scale_evidence_sufficient"])
        (self.base / "object").write_text("changed")
        self.assertFalse(check(self.cfg, self.base)["scale_evidence_sufficient"])

    def test_no_duplicate_or_cross_split_leakage(self):
        vids = self.cfg["videos"]
        vids[-1].update(path=vids[0]["path"], sha256=vids[0]["sha256"])
        self.assertIn("videos[15].rgb", check(self.cfg, self.base)["missing"])
        vids[0]["source_sequence"] = vids[-1]["source_sequence"] = "same"
        self.assertIn("independent_validation", check(self.cfg, self.base)["missing"])

    def test_side_camera_and_missing_items(self):
        self.decl.update(
            auxiliary="side",
            tripod=True,
            transverse=True,
            covers_supports_object_tags=True,
            side_calibration=self.decl["calibration"],
        )
        for v in self.cfg["videos"]:
            v["clap"] = True
        self.assertTrue(check(self.cfg, self.base)["complete"])
        self.decl["closeups"][0]["object_width_px"] = 299
        del self.cfg["videos"][0]["clap"]
        missing = check(self.cfg, self.base)["missing"]
        self.assertTrue({"top_view", "twenty_closeups", "videos[0].clap"} <= set(missing))
        self.assertFalse(check({}, self.base)["complete"])
