"""Scene-independent checks for physical assembly and reference binding."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ego_sim.io import read_json, write_json


class RecipeTests(unittest.TestCase):
    def test_declared_evidence(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        spec = read_json(root / "interiors.json")
        self.assertEqual(set(spec["scenes"]), {v["id"] for v in read_json(root / spec["replays"])})
        for cfg in spec["scenes"].values():
            self.assertTrue(cfg["observations"] and cfg["priors"])
            self.assertEqual(sorted(set(cfg["fit"])), cfg["fit"])
            self.assertTrue(all(p["capture"] in cfg["fit"] for p in cfg["components"] if p.get("texture") == "patch"))
            if cfg["fit_episode"].startswith("can-transfer"):
                self.assertNotIn(cfg["fit_episode"], {"can-transfer-04", "can-transfer-11"})
            else:
                self.assertFalse(any(k % 5 == 2 for k in cfg["fit"]))
        self.assertFalse(set(spec["scenes"]["fridge"]["fit"]) & {32, 36})


@unittest.skipUnless(all(find_spec(k) for k in ["mujoco", "cv2", "imageio_ffmpeg"]), "requires worlds")
class AssemblyTests(unittest.TestCase):
    def test_world_uses_only_declared_bundle_episodes(self):
        from ego_sim.viewer.replay_source import episodes

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = [dict(id=k, scene=k) for k in ["cup", "box", "cup2"]]
            write_json(base / "gallery.json", dict(episodes=rows))
            paths, _ = episodes(base, dict(bundle=".", episode_ids=["cup2", "cup"]))
            self.assertEqual(list(paths), ["cup2", "cup"])
            self.assertEqual(list(episodes(base, dict(bundle="."))[0]), ["cup", "box", "cup2"])
            for ids in [[], ["cup", "cup"], ["absent"], "cup"]:
                with self.assertRaises(ValueError):
                    episodes(base, dict(bundle=".", episode_ids=ids))

    def test_fixed_camera_intrinsics_share_the_timeline(self):
        from ego_sim.viewer.point_scene import Recording

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "scene.json", {})
            cfg = dict(t=[0, 1], image_size=[32, 24], intrinsics=[[20, 0, 15], [0, 18, 14], [0, 0, 1]])
            np.savez(root / "episode.npz", **cfg)
            recording = Recording(root, environment=True)
            np.testing.assert_equal(recording.lens, [[20, 18, 1, -2]] * 2)
            np.savez(root / "episode.npz", **cfg, intrinsics_per_frame=[np.eye(3)])
            with self.assertRaisesRegex(ValueError, "per timestamp"):
                Recording(root, environment=True)

    def test_episode_ids_cannot_silently_shadow_each_other(self):
        from ego_sim.viewer.replay_source import episodes

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            rows = [dict(id="clip", scene=folder) for folder in ["first", "second"]]
            write_json(base / "gallery.json", dict(episodes=rows))
            with self.assertRaisesRegex(ValueError, "unique episodes"):
                episodes(base, dict(bundle="."))

    def test_palette_uses_only_valid_pixels_and_restores_render_mode(self):
        from collections import defaultdict
        from unittest.mock import Mock

        import mujoco as mj

        from ego_sim.worlds.palette import collect

        model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom name="ball" size="1"/></worldbody></mujoco>')
        target = np.zeros((10, 10, 3), dtype=np.uint8)
        target[:4] = [100, 150, 0]
        valid = np.zeros((10, 10), dtype=bool)
        valid[:4] = True
        renderer = Mock()
        seg = np.zeros((10, 10, 2), dtype=int)
        seg[..., 1] = mj.mjtObj.mjOBJ_GEOM
        renderer.render.side_effect = [np.full_like(target, 10), seg]
        samples = defaultdict(list)
        collect(samples, model, renderer, target, valid)
        np.testing.assert_array_equal(samples["ball"], [[90, 140, -10]])
        renderer.disable_segmentation_rendering.assert_called_once()

    def test_binary_mesh_and_free_dynamics(self):
        import mujoco as mj

        from ego_sim.worlds.builder import World
        from ego_sim.worlds.compose import passive
        from ego_sim.worlds.interior import asset

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = World()
            w.box("floor", [0, 0, -0.05], [1, 1, 0.1], "ffffff")
            vertices = np.array([[-0.05, -0.05, 0], [0.05, -0.05, 0], [0, 0.05, 0], [0, 0, 0.1]])
            faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
            np.savez(
                root / "part.npz",
                vertices=vertices,
                faces=faces,
                collision_vertices_0=vertices,
                collision_faces_0=faces,
            )
            pose = np.eye(4)
            pose[2, 3] = 0.12
            asset(w, root, "toy", root / "part.npz", pose, 0.2)
            (root / "scene.xml").write_text(w.xml())
            m = mj.MjModel.from_xml_path(str(root / "scene.xml"))
            self.assertAlmostEqual(m.body("toy").mass[0], 0.2)
            self.assertEqual(m.nmocap, 0)
            self.assertEqual(m.geom("toy").contype[0], 0)
            self.assertEqual(m.geom("toy-solid-0").group[0], 3)
            self.assertGreater(passive(m)["free_body_drift_m"]["toy"], 0.1)

    def test_derived_pose_changes_reference_only(self):
        from ego_sim.viewer.point_scene import PointScene, Recording
        from ego_sim.worlds.builder import World
        from ego_sim.worlds.interior import hinged_panel

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = World()
            prop = w.body("prop", [0, 0, 0.05])
            prop.free("prop-joint")
            prop.sphere("bead", [0, 0, 0], 0.05, "ff0000", mass=0.2)
            hinged_panel(
                w,
                dict(
                    name="h",
                    pos=[1, 0, 0],
                    size=[0.2, 0.3, 0.1],
                    center=[0, 0.15, 0],
                    limits=[0, 1.5],
                    axis=[1, 0, 0],
                    color="ccffff",
                    mass=0.4,
                ),
            )
            (root / "scene.xml").write_text(w.xml())
            world = np.eye(4)
            world[1, 3] = 1
            write_json(root / "scene.json", dict(physical_scene={}))
            write_json(root / "binding.json", dict(world_from_source=world.tolist(), hinges={"h": [[0, 0], [1, 1]]}))
            cam = np.stack([np.eye(4)] * 3)
            obj = cam.copy()
            obj[1] = np.nan
            np.savez(
                root / "episode.npz",
                object=obj,
                image_size=[32, 32],
                intrinsics_per_frame=cam[:, :3, :3],
                t=[0, 0.5, 1],
                camera=cam,
                hands=np.zeros((3, 2, 21, 3)),
            )
            recording = Recording(root)
            scene = PointScene(recording, authored=root)
            self.assertIs(scene.episode, recording.episode)
            np.testing.assert_equal(scene.qpos[0, :3], [0, 1, 0])
            self.assertEqual(scene.qpos[1, 2], -100)
            self.assertEqual(scene.qpos[1, -1], 0.5)
            self.assertEqual(scene.model.qpos0[2], 0.05)

    def test_source_mismatch_rejected(self):
        from ego_sim.io import sha256
        from ego_sim.viewer.point_review import snapshot

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ["world", "scene", "env"]:
                (base / name).mkdir()
            view = dict(scene="scene", environment="env", world="world")
            write_json(base / "scene/scene.json", {})
            np.savez(base / "scene/episode.npz", t=[0])
            out = base / "world"
            (out / "scene.xml").write_text("<mujoco/>")
            write_json(out / "provenance.json", dict(source={}))
            write_json(out / "artifacts.json", {p.name: sha256(p) for p in out.iterdir()})
            with self.assertRaisesRegex(ValueError, "different sources"):
                snapshot(base, view)
