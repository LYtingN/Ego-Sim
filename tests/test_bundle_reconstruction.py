import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.perception.texture import source_camera_transform
from ego_sim.viewer.bundle import export, status
from ego_sim.workflow.bootstrap import bootstrap


class BundleReconstructionTests(unittest.TestCase):
    def test_export_archives_history_without_retaining_old_runs(self):
        from ego_sim.workflow.cleanup import dependencies

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ego_sim.viewer.bundle.reference_gallery.status", return_value={"complete": True}),
        ):
            root = Path(tmp)
            old = root / "runs/old"
            old.mkdir(parents=True)
            source, folder = self.bundle(old)
            scene = read_json(folder / "scene.json")
            scene["provenance"] = {"baseline": str(old)}
            write_json(folder / "scene.json", scene)
            original = (folder / "scene.json").read_bytes()
            (source / "evidence").mkdir()
            (source / "evidence/source-bindings.tar.gz").write_bytes(b"previous evidence")
            cfg = read_json(source / "gallery.json")
            cfg["episodes"][0].update(label="clip", review={})
            cfg["default_episode"] = "clip"
            write_json(source / "gallery.json", cfg)
            (source / "movies").mkdir()
            for suffix in ["mp4", "jpg"]:
                (source / "movies" / f"clip.{suffix}").write_bytes(b"movie")
            write_json(source / "movies/clip.json", {"sources_sha256": {}})
            output = root / "runs/release"
            export(source, output)
            self.assertEqual(dependencies(root)[1]["release"], set())
            with tarfile.open(output / "evidence/source-bindings.tar.gz") as archive:
                self.assertEqual(archive.extractfile("clip/scene.json").read(), original)
                self.assertEqual(archive.extractfile("previous-source-bindings.tar.gz").read(), b"previous evidence")
            shutil.rmtree(old)
            self.assertTrue(status(output)["complete"])

    def bundle(self, root):
        bundle = root / "bundle"
        folder = bundle / "episodes/clip/mjlab"
        folder.mkdir(parents=True)
        (folder.parent / "capture").mkdir()
        np.savez(folder / "episode.npz", t=[0, 1], object=np.repeat(np.eye(4)[None], 2, axis=0))
        for name in ["task-trajectory.npz", "hand-object-trajectory.npz", "source-reference.npz"]:
            np.savez(folder / name, t=[0, 1])
        write_json(
            folder / "scene.json",
            dict(
                object={"shape": "none"},
                physical_scene={"static_objects": []},
                task_trajectory={"file": "task-trajectory.npz"},
                surface_contact={"file": "hand-object-trajectory.npz"},
            ),
        )
        write_json(
            bundle / "gallery.json",
            dict(episodes=[dict(id="clip", scene="episodes/clip/mjlab", sources_sha256={}, review={"split": "fit"})]),
        )
        write_json(
            bundle / "bundle.json",
            dict(
                schema="ego_sim.demo_bundle.v1",
                files_sha256={str(p.relative_to(bundle)): sha256(p) for p in bundle.rglob("*") if p.is_file()},
            ),
        )
        return bundle, folder

    def test_mutable_cache_is_not_part_of_the_frozen_bundle(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ego_sim.viewer.bundle.reference_gallery.status", return_value={"complete": True}),
        ):
            root = Path(tmp)
            bundle, folder = self.bundle(root)
            (bundle / "logs/cache").mkdir(parents=True)
            (bundle / "logs/cache/view").symlink_to(root, target_is_directory=True)
            self.assertTrue(status(bundle)["self_contained"])
            source = folder / "episode.npz"
            source.rename(root / "original.npz")
            source.symlink_to(root / "original.npz")
            with self.assertRaisesRegex(ValueError, "declared symlinks"):
                status(bundle)

    def test_import_selects_source_without_changing_original_arrays_or_derived_bundle(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ego_sim.viewer.bundle.reference_gallery.status", return_value={"complete": True}),
        ):
            root = Path(tmp)
            bundle, folder = self.bundle(root)
            video = root / "clip.mp4"
            video.write_bytes(b"video")
            original = sha256(folder / "episode.npz")
            cfg = dict(
                schema="ego_sim.scene_bootstrap.v1",
                bundle=str(bundle),
                reference="source",
                source_preprocessing="resize_pad",
                videos=[dict(id="clip", path=str(video), sha256=sha256(video), split="fit")],
            )
            request = root / "request.json"
            write_json(request, cfg)
            bootstrap(request, root / "imported")
            dest = root / "imported/clip/mjlab"
            model = read_json(dest / "scene.json")
            self.assertEqual(sha256(dest / "episode.npz"), original)
            self.assertEqual(sha256(folder / "episode.npz"), original)
            self.assertFalse((dest / "hand-object-trajectory.npz").exists())
            self.assertTrue((folder / "hand-object-trajectory.npz").is_file())
            self.assertTrue((dest / "source-reference.npz").exists())
            self.assertNotIn("surface_contact", model)
            self.assertEqual(model["replay"]["source_preprocessing"], "resize_pad")
            cfg["videos"][0]["split"] = "validation"
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "fitting/validation split"):
                bootstrap(request, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_default_reconstruction_keeps_repaired_contact_through_assembly(self):
        from ego_sim.geometry.assembly import assemble
        from ego_sim.viewer.gallery import ReferenceState

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ego_sim.viewer.bundle.reference_gallery.status", return_value={"complete": True}),
        ):
            root = Path(tmp)
            bundle, folder = self.bundle(root)
            video = root / "clip.mp4"
            video.write_bytes(b"video")
            pose = np.repeat(np.eye(4)[None], 2, axis=0)
            point = np.full((2, 3), 3.0)
            quat = np.array([[1.0, 0, 0, 0]] * 2)
            np.savez(
                folder / "episode.npz",
                t=[0.0, 1.0],
                object=pose,
                hands=np.zeros((2, 2, 21, 3)),
                hand_vertices=np.zeros((2, 2, 778, 3)),
            )
            np.savez(
                folder / "task-trajectory.npz",
                source_time_s=[0.0, 1.0],
                playback_time_s=[0.0, 2.0],
                task_position=point,
                task_quat_wxyz=quat,
                task_valid=[True, True],
                object_position=point,
                object_quat_wxyz=quat,
                object_valid=[True, True],
                contact_certain=[True, True],
                task_rotation_in_object_wxyz=quat[0],
            )
            np.savez(
                folder / "hand-object-trajectory.npz",
                t=[0.0, 1.0],
                playback_time_s=[0.0, 2.0],
                side=1,
                contact=[True, True],
                joints=np.full((2, 21, 3), 3.0),
                vertices=np.full((2, 778, 3), 3.0),
                wrist=point,
                object_position=point,
                object_rotation=pose[:, :3, :3],
            )
            manifest = read_json(bundle / "bundle.json")
            manifest["files_sha256"] = {name: sha256(bundle / name) for name in manifest["files_sha256"]}
            write_json(bundle / "bundle.json", manifest)
            request = root / "request.json"
            write_json(
                request,
                dict(
                    schema="ego_sim.scene_bootstrap.v1",
                    bundle=str(bundle),
                    videos=[dict(id="clip", path=str(video), sha256=sha256(video), split="fit")],
                ),
            )
            bootstrap(request, root / "imported")
            asset = dict(
                id="support",
                kind="compound",
                parameters={},
                provenance="completion_prior",
                evidence="test fixture",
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
            write_json(
                request,
                dict(
                    baseline_scene=str(root / "imported"),
                    videos=[dict(id="clip")],
                    assembly=dict(assets=[asset], viewer={}, episodes={"clip": {}}),
                ),
            )
            assemble(request, root / "assembled")
            dest = root / "assembled/scene/clip/mjlab"
            for name in ["task-trajectory.npz", "hand-object-trajectory.npz"]:
                self.assertEqual(sha256(dest / name), sha256(folder / name))
            _, actual, visual = ReferenceState(dest, read_npz(dest / "episode.npz")).sample(0.5)
            np.testing.assert_equal(actual[:3, 3], point[0])
            np.testing.assert_equal(visual["hands"][0, 1], 3.0)

    def test_frozen_source_changes_reject_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, folder = self.bundle(root)
            (folder / "episode.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Bundle file changed"):
                status(bundle)

    def test_capture_sampling_import_is_explicit_and_preserves_frozen_bundle(self):
        from PIL import Image

        from ego_sim.validation.assembly import source_image
        from ego_sim.workflow.bootstrap import check

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ego_sim.viewer.bundle.reference_gallery.status", return_value={"complete": True}),
        ):
            root = Path(tmp)
            bundle, folder = self.bundle(root)
            np.savez(folder / "full-hand.npz", source_t=[0.25, 0.75], source_frame=[2, 7])
            images = folder.parent / "capture/images"
            images.mkdir()
            for i in range(2):
                Image.new("RGB", (16, 16)).save(images / f"{i:06d}.jpg")
            manifest = read_json(bundle / "bundle.json")
            manifest["files_sha256"] = {
                str(p.relative_to(bundle)): sha256(p)
                for p in bundle.rglob("*")
                if p.is_file() and p.name != "bundle.json"
            }
            write_json(bundle / "bundle.json", manifest)
            original = sha256(folder / "episode.npz")
            video = root / "clip.mp4"
            video.write_bytes(b"video")
            cfg = dict(
                schema="ego_sim.scene_bootstrap.v1",
                bundle=str(bundle),
                reference="source",
                videos=[dict(id="clip", path=str(video), sha256=sha256(video), split="fit")],
                capture_sampling={"clip": {"indices": [0, 1]}},
            )
            request = root / "request.json"
            write_json(request, cfg)
            self.assertTrue(check(request)["ready"])
            bootstrap(request, root / "sampled")
            dest = root / "sampled/clip/mjlab"
            np.testing.assert_array_equal(read_npz(dest / "episode.npz")["t"], [0.25, 0.75])
            self.assertTrue(source_image(dest, 1).is_file())
            self.assertEqual(sha256(folder / "episode.npz"), original)
            self.assertTrue(status(bundle)["complete"])
            cfg["reference"] = "bundle"
            write_json(request, cfg)
            with self.assertRaisesRegex(ValueError, "requires source references"):
                check(request)
            with self.assertRaisesRegex(ValueError, "requires source references"):
                bootstrap(request, root / "bad")
            self.assertFalse((root / "bad").exists())

    def test_padding_preserves_pixel_centers_and_requires_declared_preprocessing(self):
        A = source_camera_transform((768, 432), (384, 224), "resize_pad")
        np.testing.assert_allclose(A @ np.array([383.5, 215.5, 1]), [191.5, 111.5, 1])
        np.testing.assert_allclose(A, [[0.5, 0, -0.25], [0, 0.5, 3.75], [0, 0, 1]])
        with self.assertRaisesRegex(ValueError, "Declare source_preprocessing"):
            source_camera_transform((768, 432), (384, 224))
        np.testing.assert_allclose(
            source_camera_transform((768, 432), (384, 216)), [[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]]
        )


if __name__ == "__main__":
    unittest.main()
