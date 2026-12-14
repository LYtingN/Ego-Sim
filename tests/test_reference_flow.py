"""Cross-stage contracts with new synthetic observations; neural/contact fitting is not benchmarked."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ego_sim.contact.fit import fit as contact_fit
from ego_sim.geometry.assembly import assemble
from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.reference import ReferenceState, bind_reference, palm_frames
from ego_sim.motion.retarget import DEX3_GRIP_OFFSET, export
from ego_sim.motion.task import fit as task_fit
from ego_sim.viewer.gallery import prepare


def observed_scene(root, side=1):
    folder = root / "raw/clip/mjlab"
    folder.mkdir(parents=True)
    (folder.parent / "capture/images").mkdir(parents=True)
    t = np.arange(10.0, 14.01, 0.5)
    n = len(t)
    local = np.zeros((21, 3))
    local[5] = [0.03, 0.05, 0]
    local[17] = [-0.03, 0.05, 0]
    local[9] = [0, 0.08, 0]
    local[4] = [-0.02, 0.08, 0]
    local[8] = [0.02, 0.12, 0]
    hands = np.broadcast_to(local, (n, 2, 21, 3)).copy()
    hands[:, :, :, 2] += 1.0
    hands[:, 0, :, 0] -= 0.3
    hands[:, side, :, 0] += 0.05 * (t - 10)[:, None]
    objects = np.tile(np.eye(4), (n, 1, 1))
    objects[:, :3, 3] = hands[:, side, [4, 8]].mean(1)
    camera = np.tile(np.eye(4), (n, 1, 1))
    camera[:, :3, 3] = [0, 0, 1.7]
    data = dict(
        t=t,
        camera=camera,
        head=camera,
        hands=hands,
        hand_vertices=hands.copy(),
        hand_valid=np.ones((n, 2), bool),
        palm_quat_wxyz=np.tile([1.0, 0, 0, 0], (n, 2, 1)),
        finger_local_quat_wxyz=np.tile([1.0, 0, 0, 0], (n, 2, 15, 1)),
        object=objects,
        object_state=np.full(n, "silhouette_fit"),
    )
    np.savez(folder / "episode.npz", **data)
    np.savez(folder / "full-hand.npz", t=t, joints_world=hands)
    write_json(folder / "scene.json", dict(object={"shape": "none"}, physical_scene={"static_objects": []}, replay={}))
    write_json(root / "raw/parameters.json", dict(episodes=[dict(id="clip")]))
    events = dict(
        id="clip",
        acting_hand=["left", "right"][side],
        events={
            name: dict(time_interval_s=[stamp, stamp], evidence=[])
            for name, stamp in [("first_contact", 10.5), ("lift_off", 11.0), ("set_down", 13.0), ("release", 13.5)]
        },
    )
    write_json(root / "events.json", dict(episodes=[events]))
    settings = dict(
        events=str(root / "events.json"),
        episodes=["clip"],
        rate_hz=2,
        path_sample_hz=4,
        max_gap_s=0.6,
        grasp_center_joints=[4, 8],
        hand_smooth_window=1,
        timing=dict(linear_speed_m_s=2.0, angular_speed_rad_s=3.0),
    )
    request = root / "task.json"
    write_json(request, dict(baseline_scene=str(root / "raw"), task_trajectory=settings))
    task_fit(request, root / "task")
    return data, root / "task/scene/clip/mjlab"


def repaired_scene(root, side=1, source_only=False):
    data, task = observed_scene(root, side)
    if source_only:
        task = root / "raw/clip/mjlab"
        other = 1 - side
        data[f"visual_{('left', 'right')[other]}_vertices"] = data["hands"][:, other].copy()
        data["hands"][:, other] = np.nan
        data["hand_vertices"][:, other] = np.nan
        data["hand_valid"][:, other] = False
        data.pop("head")
        np.savez(task / "episode.npz", **data)
    ids = [2, 4, 6]
    joints = data["hands"][ids, side].copy()
    joints[:, :, 0] += 0.2
    result = dict(
        t=data["t"][ids],
        joints=joints,
        vertices=joints.copy(),
        wrist=joints[:, 0],
        side=side,
        object_position=data["object"][ids, :3, 3] + [0.2, 0, 0],
        object_rotation=np.tile(np.eye(3), (3, 1, 1)),
        contact=np.ones(3, bool),
        source_hand_supported=np.array([True, False, True]),
        grasp_center_joints=[4, 8],
        playback_time_s=[20.0, 22.0, 24.0],
    )
    prepared = root / "prepared/clip"
    prepared.mkdir(parents=True)
    for name in ["input", "geometry"]:
        np.savez(prepared / f"{name}.npz", t=result["t"])
    request = root / "contact.json"
    write_json(
        request,
        dict(
            baseline_scene=str(task.parents[1]),
            surface_contact=dict(episodes=["clip"], grasp_center_joints=[4, 8], events=str(root / "events.json")),
        ),
    )
    with patch("ego_sim.contact.fit.optimize", return_value=(result, {})):
        contact_fit(request, prepared.parent, root / "contact")
    return root / "contact/scene/clip/mjlab"


class ReferenceFlowTests(unittest.TestCase):
    def test_task_refit_owns_outputs_and_never_rewrites_inputs_even_when_identical(self):
        for linked in [False, True]:
            for changed in [False, True]:
                with self.subTest(linked=linked, changed=changed), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    _, source = observed_scene(root)
                    names = ["source-reference.npz", "task-trajectory.npz"]
                    if linked:
                        frozen = root / "frozen"
                        frozen.mkdir()
                        for name in names:
                            (source / name).rename(frozen / name)
                            (source / name).symlink_to(frozen / name)

                    def snapshot(*, root=root):
                        return {
                            str(p): (sha256(p), p.stat().st_mtime_ns, p.stat().st_ino)
                            for p in root.rglob("*")
                            if p.is_file() and "refit" not in p.parts and p.name != "refit-request.json"
                        }

                    cfg = read_json(root / "task.json")
                    cfg["baseline_scene"] = str(source.parents[1])
                    if changed:
                        events = read_json(root / "events.json")
                        events["episodes"][0]["events"]["release"]["time_interval_s"] = [13.0, 13.0]
                        write_json(root / "new-events.json", events)
                        cfg["task_trajectory"]["events"] = str(root / "new-events.json")
                    write_json(root / "refit-request.json", cfg)
                    before = snapshot()
                    task_fit(root / "refit-request.json", root / "refit")
                    self.assertEqual(before, snapshot())
                    dest = root / "refit/scene/clip/mjlab"
                    for name in names:
                        self.assertFalse((dest / name).is_symlink())
                        self.assertNotEqual((dest / name).stat().st_ino, (source / name).stat().st_ino)
                        self.assertEqual(sha256(dest / name) == sha256(source / name), not changed)
                    self.assertTrue(ReferenceState(dest).bindings)

    def test_task_refit_failure_does_not_link_or_modify_generated_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, source = observed_scene(root)
            names = ["source-reference.npz", "task-trajectory.npz"]
            before = {name: (sha256(source / name), (source / name).stat().st_mtime_ns) for name in names}
            cfg = read_json(root / "task.json")
            cfg["baseline_scene"] = str(source.parents[1])
            write_json(root / "refit.json", cfg)
            with patch("ego_sim.motion.task.retime", side_effect=ValueError("test rejection")):
                with self.assertRaisesRegex(ValueError, "test rejection"):
                    task_fit(root / "refit.json", root / "failed")
            for name in names:
                self.assertEqual(before[name], (sha256(source / name), (source / name).stat().st_mtime_ns))
                self.assertFalse((root / "failed/scene/clip/mjlab" / name).exists())
                self.assertFalse((root / "failed/scene/clip/mjlab" / name).is_symlink())

    def test_hinged_contact_target_preserves_primary_motion_and_reaches_g1(self):
        from ego_sim.contact.fit import initial_reference
        from ego_sim.motion.playback import SurfaceContactPlayback, actor_poses, fixed_target

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _ = observed_scene(root, side=0)
            source = root / "raw/clip/mjlab"
            part = dict(
                id="part",
                kind="compound",
                provenance="completion_prior",
                evidence="synthetic target",
                parts=[
                    dict(
                        name="body",
                        shape="box",
                        size=[0.4, 0.05, 0.6],
                        position=[0, 0, 0],
                        rotation=[0, 0, 0],
                        collision=True,
                    )
                ],
            )
            hinge = dict(
                parent="cabinet",
                pivot=[0.2, 0, 0],
                axis=[0, 0, 1],
                rest_pose=np.eye(4).tolist(),
                range_rad=[0, 1.5],
                keyframes=[dict(time_s=10, angle_rad=0), dict(time_s=14, angle_rad=1.4)],
            )
            request = root / "assembly.json"
            write_json(
                request,
                dict(
                    baseline_scene=str(source.parents[1]),
                    videos=[dict(id="clip")],
                    assembly=dict(
                        assets=[part],
                        episodes={
                            "clip": dict(
                                static=[dict(name="cabinet", asset="part", pose=np.eye(4).tolist())],
                                moving=[dict(name="door", asset="part", hinge=hinge)],
                            )
                        },
                    ),
                ),
            )
            assemble(request, root / "assembled")
            source = root / "assembled/scene/clip/mjlab"
            episode = read_npz(source / "episode.npz")
            model = read_json(source / "scene.json")
            actor = model["physical_scene"]["moving_objects"][0]
            hand = dict(
                t=episode["t"],
                joints_world=episode["hands"],
                wrist_rotmat=np.tile(np.eye(3), (len(episode["t"]), 2, 1, 1)),
            )
            video = dict(id="clip", contact_target="door", optimization_interval_s=[11, 13])
            settings = dict(
                initialization="source",
                sample_hz=1,
                grasp_center_joints=[4, 8],
                max_object_shift_m=0,
                episodes=["clip"],
                events=str(root / "events.json"),
            )
            missing_primary = dict(episode, object=np.full_like(episode["object"], np.nan))
            t, initial = initial_reference(source, missing_primary, hand, dict(acting_hand="left"), video, settings)
            poses = actor_poses(episode, actor, t)
            joints = data["hands"][[2, 4, 6], 0].copy()
            joints[:, :, 0] += 0.02
            result = dict(
                t=t,
                joints=joints,
                vertices=joints.copy(),
                wrist=joints[:, 0],
                side=0,
                object_position=initial["object_position"],
                object_rotation=poses[:, :3, :3],
                contact=np.ones(len(t), bool),
                grasp_center_joints=[4, 8],
                **fixed_target(episode, actor),
            )
            prepared = root / "prepared/clip"
            prepared.mkdir(parents=True)
            for name in ["input", "geometry"]:
                np.savez(prepared / f"{name}.npz", t=t)
            write_json(
                root / "contact.json",
                dict(baseline_scene=str(source.parents[1]), videos=[video], surface_contact=settings),
            )
            with patch("ego_sim.contact.fit.optimize", return_value=(result, {})):
                contact_fit(root / "contact.json", prepared.parent, root / "contact")
            folder = root / "contact/scene/clip/mjlab"
            reference = ReferenceState(folder)
            self.assertEqual(reference.target_instance, "door")
            np.testing.assert_array_equal(read_npz(folder / "episode.npz")["object"], episode["object"])
            _, primary, visual = reference.sample(12)
            np.testing.assert_array_equal(primary, episode["object"][4])
            np.testing.assert_array_equal(visual["hands"][0, 0], joints[1])
            query = [11.37, 12.23]
            sample = reference.task_sample(query)
            expected = actor_poses(episode, actor, query)
            np.testing.assert_allclose(sample["object_position"], expected[:, :3, 3], atol=1e-12)
            pivot = np.asarray(actor["hinge"]["pivot"])
            surface = SurfaceContactPlayback(result).sample(query)
            actual = surface["object_position"] + np.einsum("nij,j->ni", surface["object_rotation"], pivot)
            np.testing.assert_allclose(actual, np.broadcast_to(pivot, actual.shape), atol=1e-12)
            write_json(root / "robot.json", dict(scene=str(folder), settings=dict(include_head=False)))
            export(root / "robot.json", root / "robot")
            robot = read_npz(root / "robot/g1-reference.npz")
            self.assertEqual(str(robot["target_instance"]), "door")
            np.testing.assert_allclose(robot["task_position"], joints[:, [4, 8]].mean(1), atol=1e-12)
            np.testing.assert_allclose(robot["object_pose"][:, :3], poses[:, :3, 3], atol=1e-12)
            with self.assertRaisesRegex(ValueError, "fixed object motion"):
                initial_reference(
                    source, episode, hand, dict(acting_hand="left"), video, dict(settings, max_object_shift_m=0.01)
                )
            changed = dict(result, object_position=result["object_position"] + 0.01)
            with self.assertRaisesRegex(ValueError, "motion changed"):
                SurfaceContactPlayback(changed)
            changed = read_json(folder / "scene.json")
            changed["physical_scene"]["moving_objects"][0]["hinge"]["pivot"][0] += 0.01
            write_json(folder / "scene.json", changed)
            with self.assertRaisesRegex(ValueError, "target differs"):
                ReferenceState(folder)

    def test_root_delivery_exports_every_repaired_episode_and_verifies_reuse(self):
        import shutil

        from ego_sim.workflow.plan import continuation, g1_delivery

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "demo"
            identities = ["left-task", "right-task"]
            for side, identity in enumerate(identities):
                folder = repaired_scene(root / identity, side, source_only=True)
                target = bundle / "episodes" / identity / "mjlab"
                shutil.copytree(folder, target)
                model = read_json(target / "scene.json")
                model["episode_id"] = identity
                model["surface_contact"]["binding"] = bind_reference(target, "surface_contact", identity, side, [4, 8])
                write_json(target / "scene.json", model)
            before = {str(p): sha256(p) for p in bundle.rglob("*") if p.is_file()}
            cfg = dict(episodes=identities, delivery=dict(bundle="demo", preview="preview", g1=dict(output="g1")))
            delivered = dict(complete=True, episodes=[dict(id=i) for i in identities], reconstruction_accepted=False)
            plan = root / "plan.json"
            pending = g1_delivery(plan, cfg, delivered)
            self.assertFalse(pending["complete"])
            self.assertFalse((root / "g1").exists())
            built = g1_delivery(plan, cfg, delivered, build=True)
            self.assertTrue(built["complete"])
            self.assertFalse(built["reconstruction_accepted"])
            self.assertEqual([r["id"] for r in built["g1"]["episodes"]], identities)
            for side, identity in enumerate(identities):
                targets = read_npz(root / "g1" / identity / "g1-reference.npz")
                self.assertEqual(int(targets["acting_side"]), side)
                self.assertFalse(targets["visible"][:, 0].any())
                self.assertTrue((targets["reference_kind"] == "surface_contact").all())
                ref = ReferenceState(bundle / "episodes" / identity / "mjlab").robot_inputs()[1]
                np.testing.assert_array_equal(targets["task_position"], ref["task_position"])
            hashes = {str(p): sha256(p) for p in (root / "g1").rglob("*") if p.is_file()}
            self.assertTrue(g1_delivery(plan, cfg, delivered, build=True)["complete"])
            self.assertEqual(hashes, {str(p): sha256(p) for p in (root / "g1").rglob("*") if p.is_file()})
            self.assertEqual(before, {str(p): sha256(p) for p in bundle.rglob("*") if p.is_file()})
            cfg["episodes"].append("missing")
            incomplete = g1_delivery(plan, cfg, delivered)
            self.assertFalse(incomplete["complete"])
            self.assertEqual(incomplete["g1"]["episodes"][-1]["state"], "source_missing")
            row = dict(id="contact", state="accepted", ready_for_use=True, coverage=dict(reported=identities))
            self.assertTrue(continuation([row], identities, incomplete, True)["delivery_pending"])
            cfg["episodes"].pop()
            cfg["delivery"]["g1"]["settings"] = dict(include_head=True)
            self.assertEqual(g1_delivery(plan, cfg, delivered)["g1"]["episodes"][0]["state"], "integrity_failed")
            with self.assertRaisesRegex(ValueError, "different source/settings"):
                g1_delivery(plan, cfg, delivered, build=True)
            cfg["delivery"]["g1"].pop("settings")
            source = bundle / "episodes" / identities[0] / "mjlab/full-hand.npz"
            source.write_bytes(b"changed upstream")
            self.assertFalse(g1_delivery(plan, cfg, delivered)["complete"])
            with self.assertRaisesRegex(ValueError, "source changed"):
                g1_delivery(plan, cfg, delivered, build=True)

    def test_root_g1_delivery_rejects_wrong_episode_and_overlapping_output(self):
        from ego_sim.workflow.plan import g1_delivery

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "demo/episodes/clip/mjlab"
            source.mkdir(parents=True)
            write_json(source / "scene.json", dict(episode_id="different-clip"))
            cfg = dict(episodes=["clip"], delivery=dict(bundle="demo", preview="preview", g1=dict(output="g1")))
            delivered = dict(complete=True, episodes=[dict(id="clip")])
            with self.assertRaisesRegex(ValueError, "episode identity"):
                g1_delivery(root / "plan.json", cfg, delivered, build=True)
            self.assertFalse((root / "g1").exists())
            cfg["delivery"]["g1"]["output"] = "demo/g1"
            with self.assertRaisesRegex(ValueError, "separate from"):
                g1_delivery(root / "plan.json", cfg, dict(complete=False, episodes=[]))
            cfg["stages"] = [dict(run="contact-run")]
            cfg["delivery"]["g1"]["output"] = "contact-run/g1"
            with self.assertRaisesRegex(ValueError, "separate from"):
                g1_delivery(root / "plan.json", cfg, dict(complete=False, episodes=[]))

    def test_source_contact_exports_only_repaired_interval_without_promoting_visual_hand(self):
        for side in (0, 1):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = repaired_scene(root, side, source_only=True)
                before = {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}
                reference = ReferenceState(folder)
                with self.assertRaisesRegex(ValueError, "outside the repaired contact interval"):
                    reference.task_sample([10.0, 12.0])
                write_json(root / "robot.json", dict(scene=str(folder), settings=dict(include_head=False)))
                export(root / "robot.json", root / "robot")
                robot = read_npz(root / "robot/g1-reference.npz")
                np.testing.assert_array_equal(robot["source_time_s"], [11.0, 12.0, 13.0])
                np.testing.assert_array_equal(robot["playback_time_s"], [20.0, 22.0, 24.0])
                self.assertTrue((robot["reference_kind"] == "surface_contact").all())
                self.assertFalse(robot["visible"][:, [0, 2 - side]].any())
                self.assertFalse(robot["source_supported"][1, side + 1])
                for i, t in enumerate(robot["source_time_s"]):
                    _, pose, visual = reference.sample(t)
                    wrist = robot["poses"][i, side + 1]
                    centre = wrist[:3] + Rotation.from_quat(wrist[3:], scalar_first=True).apply(DEX3_GRIP_OFFSET[side])
                    np.testing.assert_allclose(centre, visual["hands"][0, side, [4, 8]].mean(0), atol=1e-12)
                    np.testing.assert_allclose(robot["object_pose"][i, :3], pose[:3, 3], atol=1e-12)
                manifest = read_json(root / "robot/manifest.json")
                self.assertEqual(manifest["reference_selection"]["source_reference"], "episode.npz")
                self.assertIn("full-hand.npz", manifest["sources"])
                self.assertNotIn("source-reference.npz", manifest["sources"])
                self.assertEqual(before, {p.name: sha256(p) for p in folder.iterdir() if p.is_file()})

    def test_robot_requires_repair_and_never_replaces_a_missing_task_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, task = observed_scene(root)
            with self.assertRaisesRegex(ValueError, "task or repaired contact"):
                ReferenceState(root / "raw/clip/mjlab").robot_inputs()
            (task / "source-reference.npz").unlink()
            write_json(root / "robot.json", dict(scene=str(task), settings=dict(include_head=False)))
            with self.assertRaises((ValueError, OSError)):
                export(root / "robot.json", root / "robot")
            self.assertFalse((root / "robot").exists())

    def test_contact_endpoint_checks_actual_reference_even_when_stage_reports_success(self):
        from ego_sim.scene_workflow import SURFACE_CONTACT_CATALOG
        from ego_sim.workflow.plan import status

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root, source_only=True)
            run = root / "workflow"
            review = run / "review"
            review.mkdir(parents=True)
            steps = {
                op: [dict(output="review" if op.endswith(".review") else op, status="complete")]
                for op in SURFACE_CONTACT_CATALOG
            }
            write_json(run / "workflow.json", dict(pipeline="surface_contact", steps=steps, current=None))
            write_json(
                review / "review.json",
                dict(scene=str(folder.parents[1]), automatic_gates_passed=True, episodes=[dict(id="clip")]),
            )
            write_json(
                root / "plan.json",
                dict(
                    schema="ego_sim.end_to_end.v1",
                    scene_id="fixture",
                    endpoint="contact",
                    mode="candidate",
                    episodes=["clip"],
                    stages=[
                        dict(id="contact", pipeline="surface_contact", run="workflow", depends=[], episodes=["clip"])
                    ],
                ),
            )
            proof = dict(next=[], failures=[], steps=[dict(operation=op, status="complete") for op in steps])
            with patch("ego_sim.workflow.plan.handle", return_value=proof):
                self.assertTrue(status(root / "plan.json")["stages"][0]["buildable"])
                (folder / "hand-object-trajectory.npz").unlink()
                report = status(root / "plan.json")
            self.assertFalse(report["stages"][0]["buildable"])
            self.assertEqual(report["stages"][0]["state"], "reference_mismatch")
            self.assertFalse(report["continuation"]["task_complete"])

    def test_hinge_extension_preserves_contact_and_robot_targets_without_claiming_revalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = repaired_scene(root)
            original = read_npz(source / "episode.npz")
            asset = dict(
                id="part",
                kind="compound",
                provenance="completion_prior",
                evidence="synthetic hinge fixture",
                parts=[
                    dict(
                        name="body",
                        shape="box",
                        size=[0.2, 0.1, 0.02],
                        position=[0, 0, 0],
                        rotation=[0, 0, 0],
                        collision=True,
                    )
                ],
            )
            h = dict(
                parent="base",
                pivot=[0, 0.05, 0],
                axis=[1, 0, 0],
                rest_pose=np.eye(4).tolist(),
                range_rad=[0, 1.5],
                keyframes=[dict(time_s=10, angle_rad=0), dict(time_s=14, angle_rad=1)],
            )
            request = root / "assembly.json"
            write_json(
                request,
                dict(
                    baseline_scene=str(source.parents[1]),
                    videos=[dict(id="clip")],
                    assembly=dict(
                        assets=[asset],
                        episodes={
                            "clip": dict(
                                static=[dict(name="base", asset="part", pose=np.eye(4).tolist())],
                                moving=[dict(name="lid", asset="part", hinge=h)],
                            )
                        },
                    ),
                ),
            )
            assemble(request, root / "assembled")
            folder = root / "assembled/scene/clip/mjlab"
            data = read_npz(folder / "episode.npz")
            for key in original:
                np.testing.assert_array_equal(data[key], original[key])
            for name in ["task-trajectory.npz", "hand-object-trajectory.npz", "source-reference.npz"]:
                self.assertEqual(sha256(source / name), sha256(folder / name))
            model = read_json(folder / "scene.json")
            self.assertFalse(model["provenance"]["reference_inheritance"]["contact_geometry_revalidated"])
            self.assertFalse(model["surface_contact"]["accepted"])
            self.assertTrue(ReferenceState(folder).bindings)
            for name, path in [("before", source), ("after", folder)]:
                write_json(root / (name + ".json"), dict(scene=str(path), settings=dict(include_head=False)))
                export(root / (name + ".json"), root / name)
            before = read_npz(root / "before/g1-reference.npz")
            after = read_npz(root / "after/g1-reference.npz")
            for key in before:
                np.testing.assert_array_equal(after[key], before[key])
            data["object_pose_lid"][0, 0, 3] += 0.1
            np.savez(folder / "episode.npz", **data)
            with self.assertRaisesRegex(ValueError, "different episode motion"):
                ReferenceState(folder)

    def test_background_composition_preserves_repaired_references(self):
        from ego_sim.validation.fusion import export_candidate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            candidate = root / "background"
            candidate.mkdir()
            np.savez(candidate / "background.npz", vertices=np.zeros((3, 3)))
            write_json(candidate / "candidate.json", {})
            write_json(root / "background.json", dict(baseline_scene=str(folder.parents[1])))
            export_candidate(root / "background.json", candidate, root / "composed")
            reference = ReferenceState(root / "composed/clip/mjlab")
            self.assertEqual(reference.kind, "surface_contact")
            np.testing.assert_array_equal(
                reference.task_sample([12])["task_position"], ReferenceState(folder).task_sample([12])["task_position"]
            )
            self.assertEqual(read_json(root / "composed/parameters.json")["episodes"][0]["id"], "clip")

    def test_new_observations_task_contact_assembly_playback_and_robot_share_reference(self):
        for side in [0, 1]:
            with self.subTest(side=side), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                contact = repaired_scene(root, side)
                before = {p.name: sha256(p) for p in contact.iterdir() if p.is_file()}
                request = root / "assembly.json"
                asset = dict(
                    id="support",
                    kind="compound",
                    parameters={},
                    provenance="completion_prior",
                    evidence="synthetic fixture",
                    parts=[
                        dict(
                            name="top",
                            shape="box",
                            size=[1.0, 1.0, 0.1],
                            position=[0, 0, 0],
                            rotation=[0, 0, 0],
                            color=[0.5, 0.5, 0.5],
                            collision=True,
                        )
                    ],
                )
                write_json(
                    request,
                    dict(
                        baseline_scene=str(contact.parents[1]),
                        videos=[dict(id="clip")],
                        assembly=dict(
                            assets=[asset],
                            viewer={},
                            episodes={
                                "clip": dict(static=[dict(name="table", asset="support", pose=np.eye(4).tolist())])
                            },
                        ),
                    ),
                )
                assemble(request, root / "assembled")
                scene = root / "assembled/scene"
                write_json(root / "gallery.json", dict(schema="ego_sim.reference_gallery.v1", scene=str(scene)))
                prepare(root / "gallery.json", root / "preview")
                scene = root / "preview/episodes/clip/mjlab"
                reference = ReferenceState(scene)
                write_json(root / "robot.json", dict(scene=str(scene), settings=dict(include_head=False)))
                export(root / "robot.json", root / "robot")
                robot = read_npz(root / "robot/g1-reference.npz")
                active = (robot["source_time_s"] >= 11) & (robot["source_time_s"] <= 13)
                self.assertTrue(np.all(robot["reference_kind"][active] == "surface_contact"))
                self.assertTrue(np.all(robot["reference_kind"][~active] == "task"))
                for i, t in enumerate(robot["source_time_s"][active]):
                    index = np.flatnonzero(active)[i]
                    _, pose, visual = reference.sample(t)
                    centre = visual["hands"][0, side, [4, 8]].mean(0)
                    wrist = robot["poses"][index, side + 1]
                    actual = wrist[:3] + Rotation.from_quat(wrist[3:], scalar_first=True).apply(DEX3_GRIP_OFFSET[side])
                    np.testing.assert_allclose(actual, centre, atol=1e-12)
                    np.testing.assert_allclose(robot["object_pose"][index, :3], pose[:3, 3], atol=1e-12)
                self.assertFalse(robot["source_supported"][robot["source_time_s"] == 12, side + 1].any())
                self.assertFalse(robot["visible"][:, 0].any())
                self.assertEqual(before, {p.name: sha256(p) for p in contact.iterdir() if p.is_file()})
                self.assertEqual(
                    read_json(root / "preview/gallery.json")["episodes"][0]["reference_selection"]["kind"],
                    "surface_contact",
                )

    def test_legacy_npz_request_in_scene_uses_contact_without_modifying_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            write_json(
                root / "request.json",
                dict(
                    reference_npz=str(folder / "source-reference.npz"),
                    task_npz=str(folder / "task-trajectory.npz"),
                    settings=dict(include_head=False),
                ),
            )
            export(root / "request.json", root / "robot")
            result = read_npz(root / "robot/g1-reference.npz")
            self.assertTrue((result["reference_kind"] == "surface_contact").any())

    def test_missing_declared_reference_never_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            (folder / "hand-object-trajectory.npz").unlink()
            with self.assertRaisesRegex(ValueError, "reference is missing"):
                ReferenceState(folder)

    def test_bound_upstream_changes_are_rejected_even_when_shapes_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            path = folder / "episode.npz"
            data = read_npz(path)
            path.unlink()
            data["camera"][:, 0, 3] += 0.1
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "different episode motion"):
                ReferenceState(folder)

    def test_coordinate_convention_and_side_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            model = read_json(folder / "scene.json")
            model["surface_contact"]["binding"]["units"] = "cm"
            write_json(folder / "scene.json", model)
            with self.assertRaisesRegex(ValueError, "convention"):
                ReferenceState(folder)
            model["surface_contact"].pop("binding")
            model["task_trajectory"].pop("binding")
            write_json(folder / "scene.json", model)
            values = read_npz(folder / "hand-object-trajectory.npz")
            values["side"] = 0
            np.savez(folder / "hand-object-trajectory.npz", **values)
            with self.assertRaisesRegex(ValueError, "acting sides"):
                ReferenceState(folder)

    def test_declared_grasp_joint_selection_reaches_both_consumers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = repaired_scene(root)
            values = read_npz(folder / "hand-object-trajectory.npz")
            values["grasp_center_joints"] = [4, 12]
            np.savez(folder / "hand-object-trajectory.npz", **values)
            model = read_json(folder / "scene.json")
            model["surface_contact"]["binding"] = bind_reference(folder, "surface_contact", "clip", 1, [4, 12])
            write_json(folder / "scene.json", model)
            reference = ReferenceState(folder)
            target = reference.task_sample([11.5])
            _, _, visual = reference.sample(11.5)
            np.testing.assert_allclose(target["task_position"][0], visual["hands"][0, 1, [4, 12]].mean(0))
            np.testing.assert_allclose(
                Rotation.from_quat(target["task_quat_wxyz"], scalar_first=True).as_matrix(),
                palm_frames(visual["hands"][:, 1]),
            )


if __name__ == "__main__":
    unittest.main()
