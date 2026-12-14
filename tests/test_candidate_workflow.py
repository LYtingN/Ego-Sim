"""Failure isolation and candidate delivery contracts, using synthetic CPU inputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.three_point import export, register, registered_videos, smooth
from ego_sim.workflow.plan import advance, bound_request, deliver, input_lineage, status, verify_delivery_request


class CandidateWorkflowTests(unittest.TestCase):
    def test_frozen_command_receives_large_state_without_argv_limit(self):
        from ego_sim.scene_workflow import command

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            module = run / "source-snapshot/ego_sim"
            module.mkdir(parents=True)
            (module / "__init__.py").touch()
            (module / "scene_workflow.py").write_text(
                "def command(run,state,operation):\n"
                "    return [operation,str(len(state['manifest'])),state['id']],run/'results'\n"
            )
            state = dict(manifest="x" * 220000, id="测试")
            argv, output = command(run, state, "scene.assemble")
            self.assertEqual(argv, ["scene.assemble", "220000", "测试"])
            self.assertEqual(output, run.resolve() / "results")

    def test_plan_stop_does_not_fail_for_a_later_missing_request(self):
        from ego_sim.scene_workflow import file_hashes

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "audit"
            review = run / "review"
            review.mkdir(parents=True)
            write_json(run / "request.json", dict(pipeline="interaction_audit"))
            write_json(
                review / "review.json",
                dict(automatic_gates_passed=False, scene=str(root / "scene"), episodes=[dict(id="clip")]),
            )
            write_json(
                run / "workflow.json",
                dict(
                    scene_id="test",
                    pipeline="interaction_audit",
                    steps={
                        "interaction.audit": [
                            dict(
                                status="complete",
                                output="review",
                                artifacts_sha256=file_hashes(review),
                                dependency_outputs={},
                            )
                        ]
                    },
                    request_sha256=sha256(run / "request.json"),
                    source_sha256={},
                    code_sha256={},
                    max_attempts=3,
                    current=None,
                    revisions=[],
                    delivery_claims={},
                ),
            )
            plan = root / "plan.json"
            write_json(
                plan,
                dict(
                    schema="ego_sim.end_to_end.v1",
                    scene_id="test",
                    endpoint="trajectory",
                    mode="candidate",
                    episodes=["clip"],
                    stages=[
                        dict(id="audit", pipeline="interaction_audit", run=str(run), request=str(run / "request.json")),
                        dict(
                            id="later",
                            pipeline="full_hand",
                            run=str(root / "later"),
                            request=str(root / "missing.json"),
                        ),
                    ],
                ),
            )
            command = [sys.executable, "-m", "ego_sim", "plan", "run", str(plan)]
            result = subprocess.run(command + ["--until", "audit"], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)["status"]["ready_for_use"])
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout)["status"]["stages"][-1]["state"], "request_missing")
            self.assertFalse((root / "later").exists())

    def test_cli_reports_worker_failure_without_automatic_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "source-snapshot").mkdir()
            write_json(
                run / "request.json",
                dict(scene_id="test", pipeline="background", runtimes=dict(vision_python=str(run / "missing-runtime"))),
            )
            write_json(
                run / "workflow.json",
                dict(
                    scene_id="test",
                    pipeline="background",
                    steps={},
                    request_sha256=sha256(run / "request.json"),
                    source_sha256={},
                    code_sha256={},
                    max_attempts=3,
                    current=None,
                    revisions=[],
                    delivery_claims={},
                ),
            )

            def cli(action, *args):
                result = subprocess.run(
                    [sys.executable, "-m", "ego_sim", "workflow", action, "--run", str(run), *args],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                return result.returncode, json.loads(result.stdout)

            self.assertEqual(cli("run", "--max-steps", "0")[0], 0)
            code, result = cli("run")
            self.assertEqual(code, 1)
            self.assertEqual(result["status"]["failures"], ["views.prepare"])
            self.assertEqual(result["executed"][0]["status"], "failed")
            before = sha256(run / "workflow.json")
            self.assertEqual(cli("run")[0], 1)
            self.assertEqual(cli("status")[0], 0)
            self.assertEqual(sha256(run / "workflow.json"), before)
            self.assertEqual(cli("step", "--operation", "views.prepare")[0], 1)
            self.assertEqual(len(read_json(run / "workflow.json")["steps"]["views.prepare"]), 2)
            plan = run / "plan.json"
            write_json(
                plan,
                dict(
                    schema="ego_sim.end_to_end.v1",
                    scene_id="test",
                    endpoint="scene",
                    mode="candidate",
                    episodes=["clip"],
                    stages=[
                        dict(
                            id="background",
                            pipeline="background",
                            run=str(run),
                            request=str(run / "request.json"),
                            depends=[],
                        )
                    ],
                ),
            )
            before = sha256(run / "workflow.json")
            result = subprocess.run(
                [sys.executable, "-m", "ego_sim", "plan", "run", str(plan)], capture_output=True, text=True, timeout=30
            )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout)["status"]["stages"][0]["state"], "execution_failed")
            self.assertEqual(sha256(run / "workflow.json"), before)

    def test_camera_localization_survives_missing_hand_scale_without_inventing_hands(self):
        from ego_sim.motion.hands import source_files

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            scene = base / "clip/mjlab"
            scene.mkdir(parents=True)
            write_json(base / "parameters.json", dict(world_from_photo=np.eye(4).tolist(), episodes=[dict(id="clip")]))
            write_json(
                scene / "scene.json",
                dict(
                    object=dict(shape="none"),
                    physical_scene=dict(static_objects=[]),
                    background_asset_npz="background.npz",
                    replay={},
                    provenance={},
                ),
            )
            np.savez(scene / "background.npz", bg_xyz=np.zeros((3, 3)))
            np.savez(
                scene / "episode.npz",
                top_rgb=np.zeros((8, 8, 3), np.uint8),
                static_box_textures=np.empty((0, 8, 8, 3), np.uint8),
            )
            infer = root / "inference"
            folder = infer / "clip"
            frames = folder / "geometry/frames"
            frames.mkdir(parents=True)
            decoded = folder / "hands"
            decoded.mkdir()
            video = root / "video.mp4"
            video.write_bytes(b"synthetic observations")
            mano = root / "MANO_RIGHT.pkl"
            mano.write_bytes(b"identity only; decoder must not load it")
            t = np.arange(5.0) / 4
            truth = np.repeat(np.eye(4)[None], 5, 0)
            truth[:, 0, 3] = np.arange(5) * 0.02
            K = np.array([[100.0, 0, 64.0], [0, 100.0, 48.0], [0, 0, 1.0]])
            points = np.random.default_rng(71).uniform([-0.6, -0.4, 1.5], [0.6, 0.4, 2.5], (100, 3))
            pixels = []
            for i, C in enumerate(truth):
                q = (points - C[:3, 3]) @ K.T
                pixels.append(q[:, :2] / q[:, 2:])
                np.savez(
                    frames / f"{i:06d}.npz",
                    source_frame_index=i,
                    rgb=np.zeros((96, 128, 3), np.uint8),
                    intrinsics=K,
                    bbox=np.zeros((2, 4)),
                    hand_mask=[False, False],
                    pts3d_camera=np.ones((96, 128, 3)),
                    confidence=np.ones((96, 128)),
                )
            np.savez(folder / "geometry/trajectory.npz", t=t, source_frame_index=np.arange(5), camera_to_world=truth)
            np.savez(
                decoded / "hands.npz",
                t=t,
                hands_camera=np.ones((5, 2, 21, 3)),
                valid=np.ones((5, 2), bool),
                intrinsics=[K] * 5,
            )
            write_json(folder / "geometry/inference.json", dict(status="complete", source_sha256=sha256(video)))
            write_json(
                decoded / "hands.json",
                dict(
                    status="complete",
                    projection_diagnostics=[],
                    mano_sha256=sha256(mano),
                    source_sha256=sha256(folder / "geometry/inference.json"),
                    hands_sha256=sha256(decoded / "hands.npz"),
                ),
            )
            write_json(
                infer / "inference.json",
                dict(status="complete", episodes=[dict(id="clip", source_sha256=sha256(video), artifacts_sha256={})]),
            )
            cfg = dict(
                baseline_scene=str(base),
                motion=dict(output_fps=8, object_mode="omit"),
                videos=[dict(id="clip", path=str(video), split="fit")],
            )
            request = root / "request.json"
            write_json(request, cfg)

            def matches(rgb, *args):
                i = int(rgb[0, 0, 0])
                ids = slice(0, 0) if i == 2 else slice(None)
                return (
                    points[ids],
                    pixels[i][ids],
                    np.arange(len(points))[ids] % 2,
                    K,
                    dict(evaluation_size=[128, 96], pixel_transform=np.eye(3).tolist()),
                )

            for missing_start, with_scale in [(False, False), (True, False), (False, True)]:
                if with_scale:
                    for i in [0, 1, 4]:
                        frame = read_npz(frames / f"{i:06d}.npz")
                        frame["confidence"][:] = 2
                        np.savez(frames / f"{i:06d}.npz", **frame)
                    drifting = truth.copy()
                    drifting[3, 0, 3] += 0.4
                    np.savez(
                        folder / "geometry/trajectory.npz",
                        t=t,
                        source_frame_index=np.arange(5),
                        camera_to_world=drifting,
                    )

                def match_with_boundary(rgb, *args, missing_start=missing_start):
                    if missing_start and int(rgb[0, 0, 0]) == 0:
                        return (
                            points[:0],
                            pixels[0][:0],
                            np.empty(0, int),
                            K,
                            dict(evaluation_size=[128, 96], pixel_transform=np.eye(3).tolist()),
                        )
                    return matches(rgb, *args)

                reg = root / ("scaled" if with_scale else "boundary" if missing_start else "registered")
                with (
                    patch("ego_sim.motion.three_point.reference_map", return_value=({}, {})),
                    patch(
                        "ego_sim.motion.three_point.video_frames",
                        side_effect=lambda *a: iter((i, np.full((96, 128, 3), i, np.uint8)) for i in range(5)),
                    ),
                    patch("ego_sim.motion.three_point.match_map", side_effect=match_with_boundary),
                ):
                    register(request, infer, reg)
                row = read_json(reg / "registration.json")["episodes"][0]
                self.assertEqual(row["hand_scale_available"], with_scale)
                if with_scale:
                    self.assertEqual((row["depth_scale_anchors"], row["camera_anchors"]), (3, 4))
                    d = read_npz(reg / "clip/registered.npz")
                    np.testing.assert_array_equal(d["anchor_valid"], [True, True, False, True, True])
                    np.testing.assert_array_equal(d["depth_scale_valid"], [True, True, False, False, True])
                    np.testing.assert_allclose(d["camera"][d["anchor_valid"]], truth[d["anchor_valid"]], atol=1e-6)
                    self.assertEqual(d["camera_status"][3], "photo_anchor")
                    self.assertNotEqual(d["camera_status"][2], "photo_anchor")
                    expected = d["hands_camera"][3] * d["hand_scale"] + truth[3, None, None, :3, 3]
                    np.testing.assert_allclose(d["hands_raw"][3], expected, atol=1e-6)
                    self.assertTrue(d["hand_valid"].all())
                    continue
                if missing_start:
                    self.assertEqual(row["reason"], "camera_endpoints_missing_without_depth_scale")
                    self.assertFalse((reg / "clip/registered.npz").exists())
                    self.assertEqual(read_npz(reg / "clip/camera-observations.npz")["camera_valid"].sum(), 3)
                    continue
                self.assertEqual(row["status"], "camera_only")
                self.assertEqual(row["camera_anchors"], 4)
                d = read_npz(reg / "clip/registered.npz")
                np.testing.assert_allclose(d["camera"], truth, atol=1e-6)
                self.assertEqual(d["camera_status"][2], "unverified_interpolation")
                self.assertTrue(np.isnan(d["hand_scale"]))
                self.assertTrue(np.isnan(d["hands_raw"]).all())
                self.assertFalse(d["hand_valid"].any())
                smooth(request, reg, root / "filtered")
                export(request, reg, root / "filtered", root / "scene")
                final = read_npz(root / "scene/clip/mjlab/episode.npz")
                self.assertTrue(np.isfinite(final["camera"]).all())
                self.assertTrue(np.isnan(final["hands"]).all())
                hand_cfg = dict(
                    cfg,
                    hand_motion=dict(mano=str(mano)),
                    videos=[
                        dict(
                            cfg["videos"][0],
                            hand_geometry=str(folder / "geometry"),
                            hand_decoded=str(decoded),
                            hand_registration=str(reg / "clip"),
                        )
                    ],
                )
                with self.assertRaisesRegex(ValueError, "Hand scale unavailable"):
                    source_files(hand_cfg)

    def test_registration_evidence_blocks_fusion_without_spending_an_attempt(self):
        from ego_sim.scene_workflow import CATALOG, file_hashes, handle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for count in [0, 1, 2]:
                run = root / str(count)
                run.mkdir()
                steps = {}
                write_json(run / "request.json", dict(scene_id="test", pipeline="background"))
                for op in ["views.prepare", "masks.segment", "depth.infer", "camera.register"]:
                    folder = run / op
                    folder.mkdir()
                    if op == "camera.register":
                        write_json(
                            folder / "registration.json",
                            dict(
                                accepted_fit=count,
                                accepted_validation=4,
                                rows=[dict(sample_index=i, split="validation", accepted=True) for i in range(4)],
                            ),
                        )
                    elif op == "masks.segment":
                        write_json(folder / "masks.json", dict(label_counts={}, retained_overlap_pixels=[]))
                    else:
                        write_json(folder / "result.json", {})
                    steps[op] = [
                        dict(
                            status="complete",
                            output=op,
                            artifacts_sha256=file_hashes(folder),
                            dependency_outputs={d: steps[d][-1]["artifacts_sha256"] for d in CATALOG[op]["depends"]},
                        )
                    ]
                write_json(
                    run / "workflow.json",
                    dict(
                        scene_id="test",
                        pipeline="background",
                        steps=steps,
                        request_sha256=sha256(run / "request.json"),
                        source_sha256={},
                        code_sha256={},
                        max_attempts=3,
                        current=None,
                        revisions=[],
                        delivery_claims={},
                    ),
                )
                plan = root / f"plan-{count}.json"
                write_json(
                    plan,
                    dict(
                        schema="ego_sim.end_to_end.v1",
                        scene_id="test",
                        endpoint="scene",
                        mode="candidate",
                        episodes=["clip"],
                        stages=[
                            dict(
                                id="background", pipeline="background", run=str(run), request=str(run / "request.json")
                            )
                        ],
                    ),
                )
                report = handle(dict(action="status", run=str(run)))
                if count == 2:
                    self.assertEqual(report["next"], ["surface.fuse"])
                    self.assertFalse(report["blocked_operations"])
                    self.assertEqual(status(plan)["stages"][0]["state"], "incomplete")
                    continue
                original = sha256(run / "workflow.json")
                self.assertEqual(report["next"], [])
                issue = report["blocked_operations"][0]
                self.assertEqual((issue["available"], issue["required"]), (count, 2))
                self.assertEqual(issue["evidence_sha256"], sha256(run / "camera.register/registration.json"))
                self.assertEqual(handle(dict(action="diagnose", run=str(run)))["issues"][0], issue)
                with patch("ego_sim.workflow.execution.subprocess.Popen") as worker:
                    self.assertEqual(
                        handle(dict(action="step", run=str(run), operation="surface.fuse"))["status"], "blocked"
                    )
                    self.assertFalse(handle(dict(action="run", run=str(run)))["executed"])
                    result = advance(plan)
                    worker.assert_not_called()
                self.assertEqual(result["status"]["stages"][0]["state"], "insufficient_evidence")
                self.assertFalse(result["status"]["continuation"]["task_complete"])
                command = subprocess.run(
                    [sys.executable, "-m", "ego_sim", "workflow", "run", "--run", str(run)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(command.returncode, 1)
                self.assertEqual(json.loads(command.stdout)["status"]["blocked_operations"], [issue])
                self.assertEqual(original, sha256(run / "workflow.json"))
                (run / "camera.register/registration.json").write_text("{}")
                stale = handle(dict(action="status", run=str(run)))
                self.assertEqual(stale["next"], ["camera.register"])
                self.assertFalse(stale["blocked_operations"])

    def test_unlocalized_motion_blocks_export_but_partial_and_camera_only_continue(self):
        from ego_sim.scene_workflow import PIPELINES, file_hashes, handle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for available in [None, "registered", "camera_only", "legacy"]:
                run = root / str(available)
                run.mkdir()
                steps = {}
                episodes = [
                    dict(id="missing", status="unregistered", reason="camera_endpoints_missing_without_depth_scale")
                ]
                if available:
                    episodes.append(dict(id="clip", **({} if available == "legacy" else dict(status=available))))
                write_json(run / "request.json", dict(scene_id="test", pipeline="three_point"))
                for op in ["motion.infer", "motion.register", "motion.filter"]:
                    folder = run / op
                    folder.mkdir()
                    write_json(
                        folder / ("registration.json" if op == "motion.register" else "result.json"),
                        dict(episodes=episodes) if op == "motion.register" else {},
                    )
                    steps[op] = [
                        dict(
                            status="complete",
                            output=op,
                            artifacts_sha256=file_hashes(folder),
                            dependency_outputs={
                                d: steps[d][-1]["artifacts_sha256"] for d in PIPELINES["three_point"][op]["depends"]
                            },
                        )
                    ]
                write_json(
                    run / "workflow.json",
                    dict(
                        scene_id="test",
                        pipeline="three_point",
                        steps=steps,
                        request_sha256=sha256(run / "request.json"),
                        source_sha256={},
                        code_sha256={},
                        max_attempts=3,
                        current=None,
                        revisions=[],
                        delivery_claims={},
                    ),
                )
                plan = root / f"plan-{available}.json"
                write_json(
                    plan,
                    dict(
                        schema="ego_sim.end_to_end.v1",
                        scene_id="test",
                        endpoint="scene",
                        mode="candidate",
                        episodes=["missing"],
                        stages=[
                            dict(id="motion", pipeline="three_point", run=str(run), request=str(run / "request.json"))
                        ],
                    ),
                )
                report = handle(dict(action="status", run=str(run)))
                if available:
                    self.assertEqual(report["next"], ["motion.export"])
                    self.assertFalse(report["blocked_operations"])
                    continue
                self.assertEqual(report["next"], [])
                issue = report["blocked_operations"][0]
                self.assertEqual(issue["code"], "no_localized_motion_episodes")
                self.assertEqual(issue["episodes"][0]["reason"], "camera_endpoints_missing_without_depth_scale")
                self.assertEqual(issue["evidence_sha256"], sha256(run / "motion.register/registration.json"))
                self.assertEqual(handle(dict(action="diagnose", run=str(run)))["issues"][0], issue)
                before = sha256(run / "workflow.json")
                with patch("ego_sim.workflow.execution.subprocess.Popen") as worker:
                    self.assertEqual(
                        handle(dict(action="step", run=str(run), operation="motion.export"))["status"], "blocked"
                    )
                    result = advance(plan)
                    worker.assert_not_called()
                self.assertEqual(result["status"]["stages"][0]["state"], "insufficient_evidence")
                self.assertFalse(result["status"]["continuation"]["task_complete"])
                self.assertEqual(before, sha256(run / "workflow.json"))
                self.assertFalse((run / "operations").exists())
                (run / "motion.register/registration.json").write_text("{}")
                stale = handle(dict(action="status", run=str(run)))
                self.assertEqual(stale["next"], ["motion.register"])
                self.assertFalse(stale["blocked_operations"])

    def test_hinge_diagnosis_reports_boundary_fit_before_native_review(self):
        from ego_sim.scene_workflow import diagnose

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "assembled"
            output.mkdir()
            scene = output / "scene.json"
            write_json(
                scene,
                dict(
                    physical_scene=dict(
                        moving_objects=[
                            dict(
                                name="lid",
                                hinge=dict(
                                    angle_fit=dict(
                                        views=[
                                            dict(frame=12, angle_rad=1.5, rms_px=59.0, at_joint_limit=True),
                                            dict(frame=13, angle_rad=0.8, rms_px=0.0, at_joint_limit=False),
                                        ]
                                    )
                                ),
                            )
                        ]
                    )
                ),
            )
            write_json(output / "assembly.json", dict(episodes=[dict(id="clip", scene=str(scene))]))
            write_json(
                root / "workflow.json",
                dict(
                    pipeline="assembly",
                    delivery_claims={},
                    steps={"scene.assemble": [dict(output="assembled", status="complete")]},
                ),
            )
            write_json(root / "request.json", {})
            with patch(
                "ego_sim.workflow.diagnostics.inspect",
                return_value=dict(steps=[dict(operation="scene.assemble", status="complete")]),
            ):
                report = diagnose(root)
            self.assertEqual(len(report["issues"]), 1)
            issue = report["issues"][0]
            self.assertEqual((issue["code"], issue["frame"], issue["rms_px"]), ("hinge_angle_at_limit", 12, 59.0))
            self.assertEqual(issue["evidence_sha256"], sha256(scene))
            with patch(
                "ego_sim.workflow.diagnostics.inspect",
                return_value=dict(steps=[dict(operation="scene.assemble", status="stale_outputs")]),
            ):
                report = diagnose(root)
            self.assertEqual([r["code"] for r in report["issues"]], ["stale_outputs"])

    def test_failed_component_diagnosis_keeps_log_and_input_issues(self):
        from ego_sim.scene_workflow import diagnose

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "prepare"
            output.mkdir()
            write_json(
                output / "input-check.json",
                dict(
                    ready=False,
                    issues=[
                        dict(code="missing_contact_object", episode="clip", action="Recover object geometry and motion")
                    ],
                ),
            )
            write_json(
                root / "workflow.json",
                dict(
                    pipeline="surface_contact",
                    delivery_claims={},
                    steps={"surface_contact.prepare": [dict(output="prepare", status="failed", log="prepare.log")]},
                ),
            )
            write_json(root / "request.json", {})
            with patch(
                "ego_sim.workflow.diagnostics.inspect",
                return_value=dict(steps=[dict(operation="surface_contact.prepare", status="failed")]),
            ):
                report = diagnose(root)
            self.assertEqual([r["code"] for r in report["issues"]], ["failed", "missing_contact_object"])
            self.assertEqual(report["issues"][0]["evidence"], "prepare.log")
            self.assertEqual(report["issues"][1]["evidence_sha256"], sha256(output / "input-check.json"))

    def test_single_recording_background_runs_but_cannot_be_accepted(self):
        from ego_sim.scene_workflow import normalize_request, submit_review
        from ego_sim.validation.fusion import validation_checks

        cfg = dict(
            schema="ego_sim.scene_workflow.v1",
            scene_id="test",
            pipeline="background",
            mode="candidate",
            baseline_scene="/tmp/scene",
            photo_reference="/tmp/photos",
            videos=[dict(id="clip", path="/tmp/video.mp4", split="fit", source_sequence="one-recording")],
            runtimes={},
            segmentation=dict(checkpoint="/tmp/sam.pt"),
            depth=dict(checkpoint="/tmp/depth.pt"),
        )
        self.assertEqual(normalize_request(Path("/tmp/request.json"), cfg)["mode"], "candidate")
        with self.assertRaisesRegex(ValueError, "validation"):
            normalize_request(Path("/tmp/request.json"), dict(cfg, mode="validated"))
        independent = [
            dict(id=str(i), path=f"/tmp/{i}.mp4", source_sequence=str(i), split=split)
            for i, split in enumerate(["fit", "fit", "validation"])
        ]
        self.assertEqual(
            normalize_request(Path("/tmp/request.json"), dict(cfg, mode="validated", videos=independent))["mode"],
            "validated",
        )
        independent[1]["source_sequence"] = independent[0]["source_sequence"]
        with self.assertRaisesRegex(ValueError, "two distinct fitting"):
            normalize_request(Path("/tmp/request.json"), dict(cfg, mode="validated", videos=independent))
        self.assertFalse(validation_checks([], [], {})["automatic_gates_passed"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review"
            review.mkdir()
            write_json(root / "request.json", cfg)
            write_json(
                root / "workflow.json",
                dict(pipeline="background", steps={"scene.review": [dict(output="review", status="complete")]}),
            )
            write_json(review / "review.json", dict(automatic_gates_passed=True))
            write_json(root / "feedback.json", dict(decision="accept_background_patch"))
            with patch(
                "ego_sim.workflow.reviews.inspect",
                return_value=dict(steps=[dict(operation="scene.review", status="complete")]),
            ):
                with self.assertRaisesRegex(ValueError, "two fitting sequences"):
                    submit_review(root, root / "feedback.json")

    def test_background_support_counts_recordings_and_preserves_existing_surface(self):
        from ego_sim.geometry.fusion import compose

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            episode = base / "clip/mjlab"
            episode.mkdir(parents=True)
            old = dict(
                bg_xyz=np.array([[-3.0, -3.0, 2.0], [-2.0, -3.0, 2.0], [-3.0, -2.0, 2.0]]),
                bg_tri=np.array([[0, 1, 2]]),
                bg_uv=np.full((3, 2), 0.5),
                bg_rgb=np.full((2, 2, 3), 80, np.uint8),
            )
            np.savez(episode / "background.npz", **old)
            write_json(episode / "scene.json", dict(background_asset_npz="background.npz"))
            write_json(base / "parameters.json", dict(episodes=[dict(id="clip")], world_from_photo=np.eye(4).tolist()))
            fused = root / "fused"
            fused.mkdir()
            new = dict(
                old,
                bg_xyz=np.array([[-0.1, -0.1, 2.0], [0.1, -0.1, 2.0], [0.0, 0.1, 2.0]]),
                bg_rgb=np.full((2, 2, 3), 160, np.uint8),
            )
            np.savez(fused / "surface-photo.npz", **new)
            cameras = np.repeat(np.eye(4)[None], 2, 0)
            cameras[1, 0, 3] = 0.02
            np.savez(
                fused / "observations.npz",
                camera_poses=cameras,
                intrinsics=np.repeat(np.array([[32.0, 0, 16], [0, 32, 16], [0, 0, 1]])[None], 2, 0),
                depth_z=np.full((2, 32, 32, 1), 2.0),
                mask=np.ones((2, 32, 32, 1), bool),
                episode=["a", "b"],
                sample_indices=[0, 1],
            )
            cfg = dict(
                baseline_scene=str(base),
                mode="candidate",
                videos=[
                    dict(id=name, path=f"/tmp/{name}.mp4", source_sequence="one-recording", split="fit")
                    for name in ["a", "b"]
                ],
            )
            request = root / "request.json"
            write_json(request, cfg)
            report = compose(request, fused, root / "candidate")
            self.assertEqual(report["retained_addition_faces"], 1)
            self.assertEqual(report["source_validation"]["fit_sequences"], 1)
            np.testing.assert_array_equal(read_npz(root / "candidate/addition-evidence.npz")["novel_episodes"], [1])
            merged = read_npz(root / "candidate/background.npz")
            np.testing.assert_array_equal(merged["bg_xyz"][:3], old["bg_xyz"])
            np.testing.assert_array_equal(merged["bg_rgb"][:2], old["bg_rgb"])
            write_json(request, dict(cfg, composition=dict(minimum_novel_episodes=2)))
            with self.assertRaisesRegex(ValueError, "source-sequence"):
                compose(request, fused, root / "duplicate-recordings")
            self.assertFalse((root / "duplicate-recordings").exists())

    def test_relative_occlusion_prompts_survive_request_materialization(self):
        from ego_sim.scene_workflow import normalize_request

        source = Path(__file__).resolve().parents[1] / "examples/public-loco/egohumanoid/object.json"
        cfg = normalize_request(source, dict(read_json(source), baseline_scene="/tmp/baseline"))
        expected = str(source.parent / "occlusion-prompts.json")
        self.assertEqual(cfg["rigid_motion"]["occlusion_refinement"]["prompts"], expected)
        self.assertEqual(
            normalize_request(Path("/tmp/other/request.json"), cfg)["rigid_motion"]["occlusion_refinement"]["prompts"],
            expected,
        )

    def test_single_recording_contact_candidate_keeps_independent_acceptance_gate(self):
        from ego_sim.scene_workflow import SURFACE_CONTACT_CATALOG, normalize_request, submit_component_review

        root = Path(__file__).resolve().parents[1] / "examples/contact-pipeline"
        for name, pipeline in [("task.json", "task_trajectory"), ("contact.json", "surface_contact")]:
            cfg = read_json(root / name)
            cfg["videos"] = cfg["videos"][:1]
            cfg[pipeline]["episodes"] = [cfg["videos"][0]["id"]]
            cfg["baseline_scene"] = "/tmp/scene"
            resolved = bound_request({}, cfg, {}, "candidate")
            self.assertEqual(normalize_request(root / name, resolved)["mode"], "candidate")
            self.assertNotIn("mode", cfg)
            with self.assertRaisesRegex(ValueError, "validation"):
                normalize_request(root / name, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            review = run / "review"
            review.mkdir()
            write_json(run / "request.json", resolved)
            write_json(
                run / "workflow.json",
                dict(
                    pipeline="surface_contact",
                    steps={"surface_contact.review": [dict(output="review", status="complete")]},
                    catalog=SURFACE_CONTACT_CATALOG,
                ),
            )
            write_json(review / "review.json", dict(automatic_gates_passed=True))
            feedback = run / "feedback.json"
            write_json(
                feedback,
                dict(
                    decision="accept_surface_contact_reference",
                    observations=["Synthetic pass must not bypass missing independent data"],
                    reviewer="test",
                ),
            )
            with patch(
                "ego_sim.workflow.reviews.inspect",
                return_value=dict(steps=[dict(operation="surface_contact.review", status="complete")]),
            ):
                with self.assertRaisesRegex(ValueError, "Independent validation"):
                    submit_component_review(run, feedback)

    def test_public_recipe_resolves_all_stage_inputs_without_attempt_numbers(self):
        from ego_sim.scene_workflow import PIPELINES, normalize_request

        root = Path(__file__).resolve().parents[1] / "examples/contact-pipeline"
        plan = read_json(root / "plan.json")
        upstream = {}
        self.assertEqual(plan["endpoint"], "contact")
        self.assertEqual(plan["stages"][-1]["pipeline"], "surface_contact")
        with tempfile.TemporaryDirectory() as tmp:
            for stage in plan["stages"]:
                self.assertTrue(set(stage["depends"]) <= upstream.keys())
                normalized = {}
                if stage["id"] != "background":
                    request = root / stage["request"]
                    original = read_json(request)
                    resolved = bound_request(stage, original, upstream)
                    self.assertTrue(input_lineage(stage, resolved, root, upstream, False)["complete"])
                    normalized = normalize_request(request, resolved)
                    self.assertEqual([v["id"] for v in normalized["videos"]], plan["episodes"])
                    self.assertEqual([v["split"] for v in normalized["videos"]], ["fit", "fit", "validation"])
                    self.assertIsNone(original["baseline_scene"])
                    if stage["id"] == "contact":
                        self.assertEqual(normalized["surface_contact"]["initialization"], "task")
                        self.assertFalse(normalized["surface_contact"].get("preserve_grasp_center", False))
                run = Path(tmp) / stage["id"]
                run.mkdir()
                write_json(run / "request.json", normalized)
                scene = run / "scene"
                scene.mkdir()
                write_json(scene / "parameters.json", dict(background=dict(photo_reference=str(Path(tmp) / "photos"))))
                operations = {op: str(run / op / "002") for op in PIPELINES[stage["pipeline"]]}
                for op, prefix, suffixes in [
                    ("motion.infer", "data", ["geometry", "hands"]),
                    ("motion.register", "", [""]),
                    ("rigid.observe", "data", [""]),
                ]:
                    if op not in operations:
                        continue
                    for identity in plan["episodes"]:
                        for suffix in suffixes:
                            (Path(operations[op]) / prefix / identity / suffix).mkdir(parents=True)
                upstream[stage["id"]] = dict(
                    accepted=False, scene=str(run / "scene"), run=str(run), operations=operations
                )

    def test_scene_reference_is_inherited_and_conflicting_world_fails_before_initialization(self):
        from ego_sim.scene_workflow import handle, normalize_request, scene_photo_reference, source_inputs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            scene.mkdir()
            photos = root / "photos"
            photos.mkdir()
            write_json(scene / "parameters.json", dict(episodes=[], background=dict(photo_reference="../photos")))
            video = root / "video.mp4"
            video.write_bytes(b"source recording")
            stage = dict(depends=["background"])
            upstream = dict(background=dict(accepted=False, scene=str(scene)))
            original = dict(
                schema="ego_sim.scene_workflow.v1",
                scene_id="test",
                pipeline="three_point",
                runtimes={},
                videos=[dict(id="clip", path="video.mp4", split="fit")],
                motion={},
            )
            request = root / "request.json"
            proposal = bound_request(stage, original, upstream, "candidate")
            self.assertTrue(input_lineage(stage, proposal, root, upstream, False)["complete"])
            inherited = normalize_request(request, dict(proposal))
            self.assertEqual(inherited["photo_reference"], str(photos))
            self.assertNotIn("photo_reference", original)
            alias = root / "alias"
            alias.mkdir()
            for name in ["inputs.json", "predictions.npz", "inference.json"]:
                (photos / name).write_text("fixture")
                (alias / name).symlink_to(photos / name)
            self.assertEqual(scene_photo_reference(scene, alias), str(alias))
            other = root / "unrelated"
            other.mkdir()
            for name in ["inputs.json", "predictions.npz", "inference.json"]:
                (other / name).write_text("different observations")
            bad = dict(proposal, photo_reference="unrelated")
            write_json(request, bad)
            lineage = input_lineage(stage, bad, root, upstream, False)
            self.assertFalse(lineage["complete"])
            self.assertIn("coordinate source", lineage["checks"][0]["error"])
            with self.assertRaisesRegex(ValueError, "coordinate source"):
                handle(dict(action="init", request=str(request), run=str(root / "bad-run")))
            self.assertFalse((root / "bad-run").exists())
            self.assertEqual(read_json(request), bad)
            with self.assertRaisesRegex(ValueError, "coordinate source"):
                source_inputs(dict(inherited, photo_reference=str(other)))
            for pipeline in ["full_hand", "rigid_motion", "task_trajectory", "assembly", "surface_contact"]:
                example = (
                    Path(__file__).resolve().parents[1]
                    / "examples/contact-pipeline"
                    / dict(
                        full_hand="hands.json",
                        rigid_motion="object.json",
                        task_trajectory="task.json",
                        assembly="assembly.json",
                        surface_contact="contact.json",
                    )[pipeline]
                )
                cfg = read_json(example)
                cfg["baseline_scene"] = str(scene)
                normalized = normalize_request(example, cfg)
                self.assertNotIn("photo_reference", normalized, pipeline)
            write_json(scene / "parameters.json", dict(episodes=[]))
            legacy = dict(proposal, photo_reference=str(photos))
            self.assertEqual(normalize_request(request, legacy)["photo_reference"], str(photos))
            with self.assertRaisesRegex(ValueError, "photo reference"):
                normalize_request(request, dict(proposal))

    def test_episode_bindings_follow_ids_and_reject_changed_video_semantics(self):
        import copy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "motion"
            run.mkdir()
            videos = []
            for identity, split in [("alpha", "fit"), ("beta", "validation")]:
                video = root / f"{identity}.mp4"
                video.write_bytes(identity.encode())
                videos.append(
                    dict(id=identity, path=str(video), split=split, source_sequence=identity, interval_s=[0, 5])
                )
                folder = run / "infer/002/data" / identity / "geometry"
                folder.mkdir(parents=True)
                write_json(folder / "marker.json", dict(id=identity))
            write_json(run / "request.json", dict(videos=videos))
            upstream = {
                "motion": dict(
                    accepted=False,
                    run=str(run),
                    scene=str(run / "scene"),
                    operations={"motion.infer": str(run / "infer/002")},
                )
            }
            stage = dict(
                depends=["motion"],
                input_bindings=[
                    dict(
                        stage="motion",
                        request_field="videos.*.hand_geometry",
                        kind="operation",
                        operation="motion.infer",
                        path="data/{episode}/geometry",
                    )
                ],
            )
            original = dict(videos=list(reversed(videos)))
            cfg = bound_request(stage, original, upstream)
            self.assertTrue(input_lineage(stage, cfg, root, upstream, False)["complete"])
            self.assertNotIn("hand_geometry", original["videos"][0])
            for video in cfg["videos"]:
                self.assertEqual(read_json(Path(video["hand_geometry"]) / "marker.json")["id"], video["id"])
            for key, value in [
                ("split", "fit"),
                ("source_sequence", "alpha"),
                ("interval_s", [6, 7]),
                ("path", videos[0]["path"]),
                ("hand_geometry", cfg["videos"][1]["hand_geometry"]),
            ]:
                bad = copy.deepcopy(cfg)
                bad["videos"][0][key] = value
                self.assertFalse(input_lineage(stage, bad, root, upstream, False)["complete"], key)
                self.assertEqual(bound_request(stage, bad, upstream)["videos"][0][key], value)
            for identity in ["alpha", "../escape", ""]:
                bad = copy.deepcopy(original)
                bad["videos"][0]["id"] = identity
                with self.assertRaisesRegex(ValueError, "unique safe"):
                    bound_request(stage, bad, upstream)
            folder = Path(cfg["videos"][0]["hand_geometry"])
            (folder / "marker.json").unlink()
            folder.rmdir()
            self.assertFalse(input_lineage(stage, cfg, root, upstream, False)["complete"])

    def test_single_parent_is_checked_without_optional_bindings(self):
        stage = dict(depends=["task"])
        upstream = {"task": dict(accepted=True, scene="/tmp/current-task")}
        cfg = bound_request(stage, dict(baseline_scene=None), upstream)
        self.assertEqual(cfg["baseline_scene"], "/tmp/current-task")
        self.assertTrue(input_lineage(stage, cfg, Path("/"), upstream)["complete"])
        cfg["baseline_scene"] = "/tmp/raw-scene"
        self.assertFalse(input_lineage(stage, cfg, Path("/"), upstream)["complete"])

    def test_operation_binding_tracks_completed_output_and_preserves_explicit_paths(self):
        stage = dict(
            depends=["motion"],
            input_bindings=[
                dict(
                    stage="motion",
                    request_field="videos.0.hand_geometry",
                    kind="operation",
                    operation="motion.infer",
                    path="data/clip/geometry",
                )
            ],
        )
        upstream = {
            "motion": dict(accepted=False, scene="/tmp/motion-scene", operations={"motion.infer": "/tmp/infer/002"})
        }
        cfg = dict(videos=[dict(hand_geometry=None)])
        resolved = bound_request(stage, cfg, upstream)
        self.assertIsNone(cfg["videos"][0]["hand_geometry"])
        self.assertEqual(resolved["videos"][0]["hand_geometry"], "/tmp/infer/002/data/clip/geometry")
        self.assertTrue(input_lineage(stage, resolved, Path("/"), upstream, False)["complete"])
        resolved["videos"][0]["hand_geometry"] = "/tmp/infer/000/data/clip/geometry"
        self.assertFalse(
            input_lineage(stage, bound_request(stage, resolved, upstream), Path("/"), upstream, False)["complete"]
        )
        upstream["motion"]["operations"] = {}
        self.assertFalse(input_lineage(stage, resolved, Path("/"), upstream, False)["complete"])

    def test_contact_endpoint_cannot_end_or_deliver_before_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = root / "plan.json"
            cfg = dict(
                schema="ego_sim.end_to_end.v1", endpoint="contact", stages=[dict(id="task", pipeline="task_trajectory")]
            )
            write_json(plan, cfg)
            with self.assertRaisesRegex(ValueError, "finish with surface_contact"):
                status(plan)
            cfg["stages"].append(dict(id="contact", pipeline="surface_contact"))
            cfg["delivery"] = dict(stage="task")
            write_json(plan, cfg)
            with self.assertRaisesRegex(ValueError, "final contact stage"):
                status(plan)

    def test_delivery_resolves_only_complete_verified_contact_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            (run / "fit").mkdir(parents=True)
            operations = ["surface_contact.prepare", "surface_contact.fit", "surface_contact.review"]
            write_json(run / "workflow.json", dict(steps={op: [dict(output=op.split(".")[-1])] for op in operations}))
            write_json(run / "fit/fit.json", dict(scene=str(root / "candidate")))
            request = root / "gallery.json"
            write_json(request, dict(workflow_run="run"))
            report = dict(steps=[dict(operation=op, status="complete") for op in operations])
            with patch("ego_sim.scene_workflow.inspect", return_value=report):
                verify_delivery_request(request, root / "candidate")
                with self.assertRaisesRegex(ValueError, "upstream scene"):
                    verify_delivery_request(request, root / "other")
                report["steps"][-1]["status"] = "stale"
                with self.assertRaisesRegex(ValueError, "hash-verified"):
                    verify_delivery_request(request, root / "candidate")

    def test_delivery_defaults_bind_final_scene_all_episodes_and_its_sim_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "contact"
            run.mkdir()
            scene = root / "scene"
            scene.mkdir()
            write_json(run / "request.json", dict(runtimes={"sim_python": "/fixture/sim/python"}))
            cfg = dict(
                mode="candidate",
                episodes=["fit", "validation"],
                stages=[
                    dict(id="contact", pipeline="surface_contact"),
                    dict(id="audit", pipeline="interaction_audit", required=False),
                ],
                delivery=dict(preview="preview", bundle="demo", render={"fps": 7}),
            )
            for identity in cfg["episodes"]:
                folder = scene / identity / "mjlab"
                folder.mkdir(parents=True)
                write_json(folder / "scene.json", {})
            report = dict(
                stages=[
                    dict(
                        id="contact",
                        buildable=True,
                        ready_for_use=False,
                        run=str(run),
                        scene=str(scene),
                        review=str(run / "review.json"),
                    )
                ]
            )
            requests = []

            def prepare(request, output):
                requests.append(request)
                output.mkdir()
                write_json(output / "gallery.json", dict(request_sha256=sha256(request)))

            def export(preview, output):
                output.mkdir()
                write_json(output / "bundle.json", {})
                write_json(output / "gallery.json", read_json(preview / "gallery.json"))
                return dict(complete=True, reference_only=True, reconstruction_accepted=False)

            run_worker = subprocess.run

            def noisy_worker(cmd, **kwargs):
                return run_worker(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('native progress'); print('native diagnostic',file=sys.stderr)",
                    ],
                    **kwargs,
                )

            with (
                patch("ego_sim.viewer.gallery.prepare", side_effect=prepare),
                patch("ego_sim.viewer.gallery.status", return_value={"complete": False}),
                patch("ego_sim.viewer.bundle.export", side_effect=export),
                patch("ego_sim.workflow.plan.subprocess.run", side_effect=noisy_worker) as render,
            ):
                result = deliver(root / "plan.json", cfg, report)
            request = read_json(requests[0])
            self.assertEqual(request["scene"], str(scene))
            self.assertEqual(request["review"], str(run / "review.json"))
            self.assertEqual(request["episodes"], cfg["episodes"])
            self.assertEqual(request["render"], {"fps": 7})
            self.assertEqual(render.call_args.args[0][0], "/fixture/sim/python")
            self.assertEqual(
                set((root / "preview/render.log").read_text().splitlines()), {"native progress", "native diagnostic"}
            )
            self.assertFalse(result["reconstruction_accepted"])
            failed = dict(cfg, delivery=dict(cfg["delivery"], preview="failed-preview", bundle="failed-demo"))

            def broken_worker(cmd, **kwargs):
                return run_worker(
                    [sys.executable, "-c", "import sys; print('renderer failed',file=sys.stderr); sys.exit(7)"],
                    **kwargs,
                )

            with (
                patch("ego_sim.viewer.gallery.prepare", side_effect=prepare),
                patch("ego_sim.viewer.gallery.status", return_value={"complete": False}),
                patch("ego_sim.workflow.plan.subprocess.run", side_effect=broken_worker),
            ):
                with self.assertRaisesRegex(RuntimeError, "failed-preview/render.log"):
                    deliver(root / "plan.json", failed, report)
            self.assertEqual((root / "failed-preview/render.log").read_text().strip(), "renderer failed")
            self.assertFalse((root / "failed-demo").exists())
            cfg["delivery"]["render"]["fps"] = 8
            with self.assertRaisesRegex(ValueError, "different delivery"):
                deliver(root / "plan.json", cfg, report)
            cfg["delivery"]["render"]["fps"] = 7
            write_json(requests[0], dict(request, scene=str(root / "wrong-scene")))
            with self.assertRaisesRegex(ValueError, "Generated delivery request changed"):
                deliver(root / "plan.json", cfg, report)

    def test_delivery_rejects_missing_episode_before_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            scene.mkdir()
            request = root / "gallery.json"
            write_json(request, dict(scene="scene", episodes=["fit"]))
            cfg = dict(
                mode="validated",
                episodes=["fit", "validation"],
                delivery=dict(
                    stage="contact", request="gallery.json", preview="preview", bundle="demo", python="python"
                ),
            )
            report = dict(stages=[dict(id="contact", buildable=True, ready_for_use=True, scene=str(scene))])
            with patch("ego_sim.viewer.gallery.prepare") as prepare:
                with self.assertRaisesRegex(ValueError, "every plan episode"):
                    deliver(root / "plan.json", cfg, report)
                prepare.assert_not_called()
            self.assertFalse((root / "preview").exists())
            cfg["mode"] = "candidate"
            with (
                patch("ego_sim.viewer.gallery.prepare") as prepare,
                patch("ego_sim.viewer.gallery.status", return_value=dict(complete=True)),
                patch("ego_sim.viewer.bundle.export", return_value=dict(complete=True, episodes=[dict(id="fit")])),
            ):
                result = deliver(root / "plan.json", cfg, report)
                prepare.assert_called_once()
                self.assertEqual(result["episodes"], [dict(id="fit")])

    def test_asset_identity_is_separate_from_episode_instance_name(self):
        from ego_sim.viewer.bundle import export_asset_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episodes = []
            for name, asset_id in [("a", "light_cup"), ("b", "dark_cup")]:
                folder = root / name / "mjlab"
                folder.mkdir(parents=True)
                np.savez(folder / "asset.npz", color=asset_id)
                write_json(
                    folder / "scene.json",
                    dict(
                        object={"shape": "none"},
                        physical_scene={
                            "static_objects": [dict(name="cup_0", asset_id=asset_id, asset_npz="asset.npz")]
                        },
                    ),
                )
                episodes.append(dict(id=name))
            write_json(root / "parameters.json", dict(episodes=episodes))
            self.assertEqual(set(export_asset_index(root)), {"light_cup", "dark_cup"})

    def test_existing_bundle_cannot_certify_a_changed_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "request.json"
            bundle = root / "demo"
            bundle.mkdir()
            write_json(request, dict(scene="candidate", render={"fps": 6}))
            write_json(bundle / "gallery.json", dict(request_sha256=sha256(request)))
            verify_delivery_request(request, root / "candidate", bundle)
            with self.assertRaisesRegex(ValueError, "upstream scene"):
                verify_delivery_request(request, root / "different", bundle)
            write_json(request, dict(scene="candidate", render={"fps": 12}))
            with self.assertRaisesRegex(ValueError, "different delivery"):
                verify_delivery_request(request, root / "candidate", bundle)

    def test_reject_records_bound_evidence_without_building_a_release(self):
        from ego_sim.scene_workflow import submit_component_review

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review"
            review.mkdir()
            scene = root / "candidate"
            scene.mkdir()
            write_json(scene / "parameters.json", dict(episodes=[]))
            write_json(review / "review.json", dict(scene=str(scene), automatic_gates_passed=False))
            (review / "comparison.jpg").write_bytes(b"inspected native comparison")
            state = dict(
                pipeline="assembly",
                steps={"assembly.review": [dict(output="review", status="complete")]},
                revisions=[],
                current=None,
                delivery_claims={},
            )
            write_json(root / "workflow.json", state)
            feedback = root / "feedback.json"
            write_json(
                feedback,
                dict(
                    decision="reject",
                    reviewer="test",
                    observations=["incomplete candidate"],
                    review_sha256=sha256(review / "review.json"),
                    comparison_sha256=sha256(review / "comparison.jpg"),
                ),
            )
            with patch(
                "ego_sim.workflow.reviews.inspect",
                return_value={"steps": [dict(operation="assembly.review", status="complete")]},
            ):
                submit_component_review(root, feedback)
            result = read_json(root / "workflow.json")
            self.assertIsNone(result["current"])
            self.assertEqual(result["revisions"][0]["feedback"]["decision"], "reject")
            self.assertFalse((root / "revisions").exists())

    def test_assembly_preserves_source_and_hand_camera_arrays(self):
        from ego_sim.geometry.assembly import assemble

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            src = base / "episode/mjlab"
            src.mkdir(parents=True)
            data = dict(
                t=np.array([0.0, 1.0]),
                camera=np.repeat(np.eye(4)[None], 2, axis=0),
                hands=np.arange(252).reshape(2, 2, 21, 3).astype(float),
                object=np.repeat(np.eye(4)[None], 2, axis=0),
            )
            np.savez(src / "episode.npz", **data)
            original = sha256(src / "episode.npz")
            write_json(src / "scene.json", dict(object={"shape": "none"}, physical_scene={"static_objects": []}))
            write_json(
                base / "parameters.json",
                dict(
                    episodes=[{"id": "episode"}], unavailable_episodes=[{"id": "validation", "reason": "unregistered"}]
                ),
            )
            asset = dict(
                id="support",
                kind="compound",
                parameters={},
                provenance="completion_prior",
                evidence="synthetic test",
                parts=[
                    dict(
                        name="top",
                        shape="box",
                        size=[1, 1, 0.1],
                        position=[0, 0, -0.05],
                        rotation=[0, 0, 0],
                        color=[0.5, 0.5, 0.5],
                        collision=True,
                    )
                ],
            )
            cfg = dict(
                baseline_scene=str(base),
                videos=[dict(id="episode")],
                assembly=dict(
                    assets=[asset],
                    viewer={},
                    episodes={"episode": dict(static=[dict(asset="support", name="table", pose=np.eye(4).tolist())])},
                ),
            )
            request = root / "request.json"
            write_json(request, cfg)
            assemble(request, root / "out")
            dest = root / "out/scene/episode/mjlab"
            actual = read_npz(dest / "episode.npz")
            for key in data:
                np.testing.assert_array_equal(actual[key], data[key])
            self.assertEqual(sha256(src / "episode.npz"), original)
            self.assertFalse((dest / "episode.npz").is_symlink())
            self.assertEqual(
                read_json(root / "out/scene/parameters.json")["unavailable_episodes"][0]["id"], "validation"
            )
            mesh = read_npz(root / "out/scene/assets/support.npz")
            self.assertIn("collision_vertices_0", mesh)
            self.assertIn("vertices", mesh)
            cfg["assembly"]["assets"][0].pop("provenance")
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "provenance"):
                assemble(request, root / "invalid")

    def test_unlocalizable_episode_does_not_abort_later_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            infer = root / "inference"
            infer.mkdir()
            write_json(base / "parameters.json", {"world_from_photo": np.eye(4).tolist()})
            videos = []
            entries = []
            for name in ["first", "bad_validation", "last"]:
                video = root / f"{name}.mp4"
                video.write_bytes(name.encode())
                folder = infer / name
                (folder / "geometry").mkdir(parents=True)
                (folder / "hands").mkdir()
                np.savez(folder / "geometry/trajectory.npz", t=[0.0, 1.0, 2.0], source_frame_index=[0, 1, 2])
                np.savez(folder / "hands/hands.npz", t=[0.0, 1.0, 2.0])
                videos.append(dict(id=name, path=str(video), split="validation" if name == "bad_validation" else "fit"))
                entries.append(dict(id=name, source_sha256=sha256(video), artifacts_sha256={}))
            write_json(infer / "inference.json", dict(status="complete", episodes=entries))
            request = root / "request.json"
            write_json(request, dict(motion={}, videos=videos, baseline_scene=str(base)))
            with (
                patch("ego_sim.motion.three_point.reference_map", return_value=({}, {})),
                patch("ego_sim.motion.three_point.video_frames", return_value=iter([])),
            ):
                register(request, infer, root / "registration")
            report = read_json(root / "registration/registration.json")
            self.assertEqual(report["status"], "partial")
            self.assertEqual([r["id"] for r in report["episodes"]], [r["id"] for r in videos])
            self.assertTrue(all(r["coordinate_frame"] is None for r in report["episodes"]))
            self.assertEqual(registered_videos(read_json(request), root / "registration")[0], [])
            with self.assertRaisesRegex(ValueError, "No localized episode"):
                export(request, root / "registration", root / "unused", root / "export")

    def test_partial_batch_filters_successes_without_inventing_failed_poses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "reg"
            reg.mkdir()
            videos = [dict(id=n, split="validation" if n == "missing" else "fit") for n in ["a", "missing", "b"]]
            rows = []
            for v in videos:
                n = v["id"]
                rows.append(dict(id=n, status="unregistered" if n == "missing" else "registered"))
                if n == "missing":
                    continue
                (reg / n).mkdir()
                camera = np.repeat(np.eye(4)[None], 3, axis=0)
                np.savez(
                    reg / n / "registered.npz",
                    t=[0.0, 0.1, 0.2],
                    camera=camera,
                    hands_raw=np.zeros((3, 2, 21, 3)),
                    source_frame=[0, 1, 2],
                    camera_status=["photo_anchor"] * 3,
                )
            write_json(reg / "registration.json", dict(status="partial", episodes=rows))
            request = root / "request.json"
            write_json(request, dict(videos=videos, motion={"output_fps": 10}))
            smooth(request, reg, root / "filter")
            result = read_json(root / "filter/smoothing.json")
            self.assertEqual([r["id"] for r in result["episodes"]], ["a", "b"])
            self.assertEqual(result["unavailable_episodes"][0]["id"], "missing")
            self.assertFalse((root / "filter/missing").exists())
            (reg / "b/registered.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                registered_videos(read_json(request), reg)

    def test_candidate_lineage_does_not_accept_or_substitute_input(self):
        upstream = {"motion": dict(accepted=False, scene="/tmp/candidate-scene")}
        stage = dict(depends=["motion"], input_bindings=[dict(stage="motion", request_field="baseline_scene")])
        request = dict(baseline_scene="/tmp/candidate-scene")
        self.assertFalse(input_lineage(stage, request, Path("/"), upstream)["complete"])
        self.assertTrue(input_lineage(stage, request, Path("/"), upstream, False)["complete"])
        request["baseline_scene"] = "/tmp/wrong-scene"
        self.assertFalse(input_lineage(stage, request, Path("/"), upstream, False)["complete"])

    def test_plan_advances_unaccepted_candidate_but_validated_mode_waits(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            stages = [
                dict(
                    id="motion",
                    accepted=False,
                    buildable=True,
                    ready_for_use=False,
                    next=[],
                    depends=[],
                    state="executed_unaccepted",
                    input_lineage={"complete": True},
                ),
                dict(
                    id="hands",
                    run="/tmp/hands",
                    accepted=False,
                    buildable=False,
                    ready_for_use=False,
                    next=["hand.reconstruct"],
                    depends=["motion"],
                    state="incomplete",
                    input_lineage={"complete": True},
                ),
            ]
            for mode, count in [("candidate", 1), ("validated", 0)]:
                write_json(plan, dict(mode=mode, stages=[{}, {}]))
                with (
                    patch("ego_sim.workflow.plan.status", return_value={"stages": stages}),
                    patch("ego_sim.workflow.plan.handle") as handle,
                ):
                    advance(plan, 1)
                    self.assertEqual(handle.call_count, count)


if __name__ == "__main__":
    unittest.main()
