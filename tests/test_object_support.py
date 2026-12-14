"""Check the public object support boundary before snapshot or run creation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ego_sim.io import write_json
from ego_sim.scene_workflow import initialize, normalize_request


class ObjectSupportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.request = self.root / "request.json"
        self.folder = self.root / "baseline/clip/mjlab"
        self.folder.mkdir(parents=True)

    def prepare(self, pipeline, settings):
        write_json(
            self.request,
            {
                "schema": "ego_sim.scene_workflow.v1",
                "scene_id": "support-test",
                "pipeline": pipeline,
                "mode": "candidate",
                "baseline_scene": "baseline",
                "runtimes": {},
                "videos": [dict(id="clip", path="recording.mp4", split="fit")],
                pipeline: settings,
            },
        )

    def rejected(self, pattern):
        run = self.root / "run"
        with self.assertRaisesRegex(ValueError, pattern):
            initialize(self.request, run)
        self.assertFalse(run.exists())

    def test_hinge_is_for_scene_motion_only(self):
        moving = dict(asset="lid", name="lid", hinge={})
        self.prepare("assembly", dict(episodes={"clip": dict(object=moving)}))
        self.rejected("task object cannot have a hinge")
        self.prepare("assembly", dict(episodes={"clip": dict(moving=[dict(moving, trajectory="object_pose_lid")])}))
        self.rejected("either a hinge or a trajectory")
        self.prepare("assembly", dict(episodes={"clip": dict(moving=[moving])}))
        self.assertEqual(normalize_request(self.request)["assembly"]["episodes"]["clip"]["moving"], [moving])

    def test_no_silent_deformable_or_jointed_asset(self):
        for feature, reason in [
            (dict(kind="deformable"), "cannot deform"),
            (dict(kind="mesh", joints=["elbow"]), "cannot be articulated"),
            (dict(kind="compound", parts=[dict(shape="torus", collision=True)]), "single convex collider"),
        ]:
            with self.subTest(feature=feature):
                self.prepare("assembly", dict(assets=[dict(id="prop", **feature)]))
                self.rejected(reason)

    def test_fitter_and_backend_are_compatible(self):
        for backend, fitter, reason in [
            ("box", "legacy", "Unsupported shape_backend"),
            ("mesh", "unknown", "Unsupported pose_fitter"),
            ("mesh", "absolute_multistart", "requires shape_backend=cylinder"),
            ("cylinder", "foundationpose", "requires shape_backend=mesh"),
        ]:
            with self.subTest(backend=backend, fitter=fitter):
                self.prepare("rigid_motion", dict(shape_backend=backend, pose_fitter=fitter))
                self.rejected(reason)

    def test_box_is_not_a_cylinder_even_with_a_square_base(self):
        write_json(self.folder / "scene.json", dict(object=dict(shape="box", size_m=[0.1, 0.1, 0.2])))
        self.prepare("rigid_motion", {})
        self.rejected("cylindrical object")
        self.prepare("rigid_motion", dict(shape_backend="mesh"))
        self.rejected("asset_npz")

    def test_ray_chord_cannot_use_a_multipart_collision_mesh(self):
        write_json(self.folder / "scene.json", dict(object=dict(shape="mesh", asset_npz="prop.npz")))
        np.savez(self.folder / "prop.npz", collision_vertices_0=np.eye(3), collision_vertices_1=np.eye(3))
        settings = dict(events="events.json", episodes=["clip"], planning={"grasp_center_source": "ray_chord"})
        self.prepare("task_trajectory", settings)
        self.rejected("ray_chord requires a single convex mesh")
        self.prepare("task_trajectory", dict(settings, planning={"grasp_center_source": "hand"}))
        self.assertEqual(normalize_request(self.request)["pipeline"], "task_trajectory")
