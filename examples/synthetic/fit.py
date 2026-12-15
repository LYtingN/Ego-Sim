"""Fit measured silhouettes and create ordinary assembly and trajectory requests without accessing truth."""

import argparse
import sys
from pathlib import Path

import numpy as np

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion import rigid
from ego_sim.motion.hands import palm_frames, quaternions

VIEW = dict(lookat=[0, 0, 0.08], distance=1.25, azimuth=100.0, elevation=-28.0)


def estimate(data, mesh, kind, held):
    """Run standard per-frame image initialization and filter accepted observations."""
    t = data["t"]
    raw = np.full((len(t), 4, 4), np.nan)
    scores = []
    last = None
    vertices, hull = rigid.fitting_vertices(mesh)
    for i in range(len(t)):
        if i in held:
            continue
        row = rigid.silhouette_row(data["masks"][i], data["human"][i], data["camera"][i], data["intrinsics"])
        if kind == "cylinder":
            radius, _, height = np.ptp(vertices, axis=0) / 2
            pose, iou = rigid.fit_cylinder(row, radius, 2 * height, last)
        else:
            seed = rigid.image_pose_seed(row, vertices, np.eye(3), hull)
            pose, iou = rigid.fit_mesh(row, mesh, seed, last)
        scores.append(dict(frame=i, iou=float(iou)))
        if iou >= rigid.minimum_silhouette_iou({}):
            raw[i] = pose
            last = pose
    poses, states, _ = rigid.interpolate_objects(t, raw, t)
    return poses, states, scores


def world_requests(root, inputs):
    """Share the exported bundle while keeping each shape and its holdouts separate."""
    views, scenes = [], {}
    support = read_npz(root / "support.npz")
    top = float(support["collision_vertices_0"][:, 2].max())
    for kind in ("cylinder", "handle"):
        fit = f"{kind}-fit"
        ids = [name for name, layout in inputs["episodes"].items() if layout["object"]["asset"] == kind]
        held = {x["frame"] for x in inputs["observations"] if x["episode"] == fit}
        frames = read_json(root / "source" / fit / "fit.json")["scores"]
        # The first platform is the world anchor. Only the free initial state rests on it.
        pose = read_npz(root / "source" / fit / "mjlab/episode.npz")["object"][0]
        mesh = read_npz(root / f"{kind}.npz")
        hull = np.concatenate([v for k, v in mesh.items() if k.startswith("collision_vertices_")])
        bottom = float((hull @ pose[2, :3] + pose[2, 3]).min())
        views.append(dict(id=kind, label=f"Synthetic / {kind}", bundle="demo", episode_ids=ids))
        scenes[kind] = dict(
            fit_episode=fit,
            fit=[row["frame"] for row in frames if row["frame"] not in held],
            anchor="platform0",
            retain=["platform0", "platform1"],
            rest_offset={"prop": top - bottom},
            settle=["prop"],
            components=[],
            colors=dict(platform0="7c92b0", platform1="7c92b0", prop="f2842b" if kind == "cylinder" else "1b9595"),
            orbit=dict(eye=[1.6, -1.3, 0.95], target=[0.21, -0.39, 0.2], fov=50),
            observations="Calibrated synthetic images and silhouette fits from the fit recording.",
            priors="Known metric objects, convex parts, support poses and mass from the synthetic generator.",
        )
    write_json(root / "views.json", views)
    write_json(root / "worlds.json", dict(replays="views.json", scenes=scenes))


def prepare(root):
    """Write a calibrated baseline with fitted object poses and observed keypoints."""
    inputs = read_json(root / "inputs.json")
    src = root / "source"
    episodes = []
    ids = list(inputs["episodes"])
    for name, layout in inputs["episodes"].items():
        kind = layout["object"]["asset"]
        dest = src / name / "mjlab"
        dest.mkdir()
        path = dest.parent / "measurements.npz"
        data = read_npz(path)
        held = {x["frame"] for x in inputs["observations"] if x["episode"] == name}
        poses, states, scores = estimate(data, read_npz(root / f"{kind}.npz"), kind, held)
        write_json(dest.parent / "fit.json", dict(held=sorted(held), scores=scores, source_sha256=sha256(path)))
        n = len(poses)
        hands = np.full((n, 2, 21, 3), np.nan)
        hands[:, 1] = data["hands"]
        joints = np.full((n, 2, 15, 4), np.nan)
        joints[:, 1] = [1, 0, 0, 0]
        np.savez_compressed(
            dest / "episode.npz",
            t=data["t"],
            camera=data["camera"],
            head=data["camera"],
            intrinsics=data["intrinsics"],
            image_size=data["image_size"],
            object=poses,
            object_state=states,
            object_observed=states == "silhouette_fit",
            source_frame=np.arange(n),
            source_capture_index=np.arange(n),
            source_capture_t=data["t"],
            hands=hands,
            hand_valid=np.isfinite(hands).all((2, 3)),
            palm_quat_wxyz=quaternions(palm_frames(hands)),
            finger_local_quat_wxyz=joints,
            top_rgb=np.zeros((256, 256, 3), np.uint8),
            static_box_textures=np.empty((0, 256, 256, 3), np.uint8),
        )
        write_json(
            dest / "scene.json",
            dict(
                object=dict(shape="none", size_m=[0, 0, 0], mass_kg=1.0, friction=0.6),
                physical_scene=dict(static_objects=[]),
                support=dict(size_m=[0, 0]),
                hand_tracking=False,
                calibrated_render_camera=True,
                viewer=VIEW,
                render_background_mesh=False,
                replay=dict(source_preprocessing="resize"),
                provenance=dict(source="synthetic", fingers="identity placeholders"),
            ),
        )
        episodes.append(dict(id=name))
        print(name, "fits", sum(states == "silhouette_fit"), "missing", sum(states == "missing"), flush=True)
    world_requests(root, inputs)
    write_json(src / "parameters.json", dict(episodes=episodes, scope="Synthetic keypoints and image-fitted poses"))
    common = dict(
        schema="ego_sim.scene_workflow.v1",
        scene_id="calibrated-transfer",
        videos=inputs["videos"],
        runtimes=dict(vision_python=sys.executable, sim_python=sys.executable),
        synthetic_noise=inputs["noise"],
    )
    render = dict(width=192 if inputs["small"] else 384, fps=2 if inputs["small"] else 8, orbit=VIEW)
    assembly = dict(
        assets=inputs["assets"],
        episodes=inputs["episodes"],
        observations=inputs["observations"],
        show_observed_background=False,
        render=render,
    )
    write_json(root / "assembly.json", dict(common, baseline_scene=str(src), pipeline="assembly", assembly=assembly))
    task = read_json(Path(__file__).with_name("planning.json"))
    task.update(events=str(root / "events.json"), episodes=ids, view=VIEW)
    write_json(root / "task.json", dict(common, baseline_scene=None, pipeline="task_trajectory", task_trajectory=task))
    write_json(
        root / "plan.json",
        dict(
            schema="ego_sim.end_to_end.v1",
            scene_id=common["scene_id"],
            endpoint="trajectory",
            mode="candidate" if inputs["small"] else "validated",
            episodes=ids,
            stages=[
                dict(
                    id="assembly",
                    pipeline="assembly",
                    required_claim="task_scene_assembly",
                    request="assembly.json",
                    run="assembly",
                    episodes=ids,
                ),
                dict(
                    id="task",
                    pipeline="task_trajectory",
                    required_claim="task_space_trajectory",
                    request="task.json",
                    run="task",
                    episodes=ids,
                    depends=["assembly"],
                ),
            ],
            delivery=dict(preview="preview", bundle="demo", g1=dict(output="g1"), render=render),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder.resolve())
