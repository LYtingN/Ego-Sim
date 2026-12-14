import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.io import read_npz, sha256, write_json
from ego_sim.motion.three_point import export, register, smooth
from ego_sim.perception.calibrated import capture_track, pointmap


class CalibratedMotionTests(unittest.TestCase):
    def test_cached_contact_preserves_original_pixel_observations_after_camera_calibration(self):
        from ego_sim.contact.fit import cached_hand_source

        K = np.array([[40.0, 0, 20], [0, 40.0, 20], [0, 0, 1.0]])
        corrected = K.copy()
        corrected[0, 0] = corrected[1, 1] = 20
        data = dict(t=np.array([0.0, 1.0]), intrinsics=corrected)
        hand = dict(
            source_t=data["t"],
            source_joints_camera=np.tile([0.2, 0.1, 1.0], (2, 2, 21, 1)),
            source_valid=np.ones((2, 2), bool),
            source_intrinsics=np.repeat(K[None], 2, 0),
        )
        source = cached_hand_source(data, hand)
        observed = source["intrinsics"][0] @ source["hands_camera"][0, 0, 0]
        np.testing.assert_allclose(observed[:2] / observed[2], [28, 24])
        del hand["source_intrinsics"]
        legacy = cached_hand_source(data, hand)
        np.testing.assert_array_equal(legacy["intrinsics"], np.repeat(corrected[None], 2, 0))
        hand["source_t"] = np.array([0.0, 0.9])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            cached_hand_source(data, hand)

    def test_calibration_survives_registration_and_export_without_inventing_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.mkdir()
            photo = root / "photo"
            photo.mkdir()
            video = root / "video.mp4"
            video.write_bytes(b"source video identity")
            K = np.array([[22.0, 0, 15.5], [0, 22.0, 15.5], [0, 0, 1.0]])
            source_K = K.copy()
            source_K[0, 0] = source_K[1, 1] = 44
            times = np.array([0.0, 0.1, 0.2])
            cameras = []
            rows = []
            rgb = np.full((32, 32, 3), 100, np.uint8)
            for i, t in enumerate(times):
                C = np.eye(4)
                C[:3, :3] = Rotation.from_euler("y", 15, degrees=True).as_matrix()
                C[:3, 3] = [0.1 * i, 1, 2]
                cameras.append(C)
                frame = capture / f"{i}.npz"
                image = capture / f"{i}.jpg"
                np.savez(frame, t=t, camera=C, intrinsics=K)
                Image.fromarray(rgb).save(image)
                rows.append(
                    dict(
                        t=t, frame=frame.name, frame_sha256=sha256(frame), image=image.name, image_sha256=sha256(image)
                    )
                )
            report = capture / "capture.json"
            write_json(
                report,
                dict(
                    schema="ego_sim.adt_capture_output.v1",
                    units="metres",
                    coordinate_frame="test world",
                    image_size=[32, 32],
                    rows=rows,
                    source_video_sha256=sha256(video),
                    source_sha256={},
                    code_snapshot_sha256={},
                ),
            )
            write_json(
                photo / "calibration.json",
                dict(units="metres", coordinate_frame="test world", source_sha256={str(report): sha256(report)}),
            )
            baseline = root / "baseline"
            scene = baseline / "photos/mjlab"
            scene.mkdir(parents=True)
            W = np.eye(4)
            W[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
            write_json(baseline / "parameters.json", dict(world_from_photo=W.tolist(), episodes=[dict(id="photos")]))
            write_json(
                scene / "scene.json",
                dict(
                    object={"shape": "none"},
                    physical_scene={"static_objects": []},
                    replay={},
                    provenance={},
                    background_asset_npz="background.npz",
                ),
            )
            np.savez(
                scene / "background.npz", bg_xyz=np.array([[0.0, 0, 1], [1.0, 0, 1], [0.0, 1, 1]]), bg_tri=[[0, 1, 2]]
            )
            np.savez(scene / "episode.npz", top_rgb=rgb, static_box_textures=np.empty((0, 32, 32, 3)))
            cfg = dict(
                baseline_scene=str(baseline),
                photo_reference=str(photo),
                videos=[dict(id="clip", path=str(video), calibrated_capture=str(report))],
                motion=dict(object_mode="omit", output_fps=10),
            )
            request = root / "request.json"
            write_json(request, cfg)
            inference = root / "inference"
            folder = inference / "clip"
            frames = folder / "geometry/frames"
            frames.mkdir(parents=True)
            (folder / "hands").mkdir()
            artifacts = []
            for i, t in enumerate(times):
                frame = frames / f"{i:06d}.npz"
                np.savez(
                    frame,
                    t=t,
                    rgb=rgb,
                    source_frame_index=i,
                    intrinsics=source_K,
                    bbox=np.tile([0, 0, 31, 31], (2, 1)),
                    hand_mask=[False, False],
                    pts3d_camera=np.dstack([np.zeros((32, 32)), np.zeros((32, 32)), np.full((32, 32), 2)]),
                    confidence=np.full((32, 32), 2.0),
                )
                artifacts.append(frame)
            trajectory = folder / "geometry/trajectory.npz"
            np.savez(
                trajectory, t=times, source_frame_index=np.arange(3), camera_to_world=np.repeat(np.eye(4)[None], 3, 0)
            )
            joints = np.full((3, 2, 21, 3), np.nan)
            joints[:, 1] = [0.1, 0.2, 2]
            joints[:, 1, :, 0] += np.arange(21) * 0.001
            hand = folder / "hands/hands.npz"
            np.savez(
                hand,
                t=times,
                hands_camera=joints,
                valid=[[False, True], [False, True], [False, True]],
                intrinsics=np.repeat(source_K[None], 3, 0),
            )
            info = folder / "hands/hands.json"
            write_json(
                info,
                dict(projection_diagnostics=[dict(frame=1, side="right", joint_fraction_inside_padded_detector_box=0)]),
            )
            write_json(
                inference / "inference.json",
                dict(
                    status="complete",
                    episodes=[
                        dict(
                            id="clip",
                            source_sha256=sha256(video),
                            artifacts_sha256={
                                str(p.relative_to(folder)): sha256(p) for p in [*artifacts, trajectory, hand, info]
                            },
                        )
                    ],
                ),
            )
            pixels = np.array([[x, y] for y in [5, 10, 15, 20] for x in [5, 10, 15, 20, 25]])
            matches = []
            evaluation = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1.0]])
            query_pixels = (np.c_[pixels, np.ones(len(pixels))] @ evaluation.T)[:, :2]
            for C in cameras:
                xyz = pointmap(np.full((32, 32), 4.0), C, K)[pixels[:, 1], pixels[:, 0]]
                matches.append(
                    (
                        xyz,
                        query_pixels,
                        np.zeros(len(pixels)),
                        evaluation @ K,
                        {"evaluation_size": [16, 16], "pixel_transform": evaluation.tolist()},
                    )
                )
            registered = root / "registered"
            with (
                patch("ego_sim.motion.three_point.reference_map", return_value=({}, {})),
                patch("ego_sim.motion.three_point.match_map", side_effect=matches),
                patch("ego_sim.motion.three_point.video_frames", return_value=enumerate([rgb] * 3)),
                patch(
                    "ego_sim.motion.three_point.solve_camera",
                    side_effect=AssertionError("must not estimate calibrated pose"),
                ),
            ):
                register(request, inference, registered)
            result = read_npz(registered / "clip/registered.npz")
            np.testing.assert_allclose(result["camera"], W @ np.asarray(cameras), atol=1e-12)
            np.testing.assert_allclose(result["intrinsics"], np.repeat(K[None], 3, 0))
            self.assertAlmostEqual(float(result["hand_scale"]), 2.0)
            np.testing.assert_allclose(
                result["hands_camera"][:, :, 1:] - result["hands_camera"][:, :, :1],
                joints[:, :, 1:] - joints[:, :, :1],
                atol=1e-14,
            )
            for i in range(3):
                before = source_K @ joints[i, 1, 0]
                after = K @ result["hands_camera"][i, 1, 0]
                np.testing.assert_allclose(before[:2] / before[2], after[:2] / after[2])
            self.assertTrue(np.isnan(result["hands_raw"][:, 0]).all())
            self.assertTrue(np.isnan(result["hands_raw"][1, 1]).all())
            np.testing.assert_array_equal(result["source_hands_camera"], joints)
            filtered = root / "filtered"
            smooth(request, registered, filtered)
            export(request, registered, filtered, root / "export")
            episode = read_npz(root / "export/clip/mjlab/episode.npz")
            np.testing.assert_allclose(episode["camera"], W @ np.asarray(cameras), atol=1e-12)
            self.assertTrue(np.isnan(episode["hands"][:, 0]).all())
            self.assertTrue(episode["intrinsics_measured"])
            with self.assertRaisesRegex(ValueError, "timestamps differ"):
                capture_track(cfg, cfg["videos"][0], [0, 1, 2], times + 0.01)
            wrong = dict(cfg["videos"][0], path=str(root / "other.mp4"))
            Path(wrong["path"]).write_bytes(b"other recording")
            with self.assertRaisesRegex(ValueError, "different video"):
                capture_track(cfg, wrong, [0, 1, 2], times)
            Image.new("RGB", (32, 32), "red").save(capture / "0.jpg")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                capture_track(cfg, cfg["videos"][0], [0, 1, 2], times)


if __name__ == "__main__":
    unittest.main()
