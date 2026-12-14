"""Independent native mesh and withheld-image review of planned full-hand contact."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ego_sim.contact.geometry import TriangleSurface, mesh_sdf, sample_sdf
from ego_sim.io import read_json, read_npz, sha256, validate_video_splits, write_json
from ego_sim.motion.playback import SurfaceContactPlayback


def convex_penetration(points, planes, bounds=None):
    """Measure penetration of convex collision parts."""
    selected = (
        np.ones(points.shape[:-1], bool)
        if bounds is None
        else ((points >= bounds[0] - 1e-6) & (points <= bounds[1] + 1e-6)).all(-1)
    )
    depth = np.zeros(points.shape[:-1])
    ids = np.flatnonzero(selected)
    flat = points.reshape(-1, 3)
    chunk = max(1, 1048576 // len(planes))
    for start in range(0, len(ids), chunk):
        batch = ids[start : start + chunk]
        depth.flat[batch] = np.maximum(0, -(flat[batch] @ planes[:, :3].T + planes[:, 3]).max(-1))
    return depth


def evaluate(bundle, inp, geometry, gates):
    """Evaluate the fitted hand and object sequence."""
    from ego_sim.motion.playback import linear_at, rotations_at

    t = bundle["t"]
    probes = np.sort(np.r_[t, (t[1:] + t[:-1]) / 2])
    p = SurfaceContactPlayback(bundle).sample(probes)
    obj = TriangleSurface.collision(geometry)
    local = (p["vertices"] - p["object_position"][:, None]) @ p["object_rotation"]
    distances = obj.distance(local)
    patch = bundle["contact_patch_indices"]
    touch = p["contact"]
    visual = TriangleSurface(geometry["visual_triangles"], require_closed=False)
    visual_distances = visual.distance(local) if visual.closed else visual.unsigned_distance(local)
    visual_covered = visual.closed
    gaps = np.abs(distances[:, patch]).min(-1).max(-1)
    scene_depth = np.zeros(p["vertices"].shape[:2])
    object_vertices = np.unique(geometry["object_triangles"].reshape(-1, 3), axis=0)
    object_world = object_vertices[None] @ p["object_rotation"].swapaxes(-1, -2) + p["object_position"][:, None]
    object_scene_depth = 0.0
    from ego_sim.contact.geometry import scene_motion_at

    motion = scene_motion_at(geometry, probes)
    coordinates = {-1: (p["vertices"], object_world)}
    for key, planes in geometry.items():
        if key.startswith("scene_planes_"):
            part = int(key.removeprefix("scene_planes_"))
            index = int(geometry["scene_motion_index"][part]) if "scene_motion_index" in geometry else -1
            if index not in coordinates:
                pose = motion[:, index]
                coordinates[index] = tuple(
                    (v - pose[:, None, :3, 3]) @ pose[:, :3, :3] for v in (p["vertices"], object_world)
                )
            skin, objects = coordinates[index]
            bounds = geometry["scene_bounds"][part] if "scene_bounds" in geometry else None
            # Chunk to bound temporary N x 778 x faces memory.
            for start in range(0, len(probes), 32):
                d = convex_penetration(skin[start : start + 32], planes, bounds)
                scene_depth[start : start + 32] = np.maximum(scene_depth[start : start + 32], d)
                object_scene_depth = max(
                    object_scene_depth, float(convex_penetration(objects[start : start + 32], planes, bounds).max())
                )
    playback = np.interp(probes, t, bundle["playback_time_s"])
    dt = np.diff(playback)
    peak = float((np.linalg.norm(np.diff(p["vertices"], axis=0), axis=-1) / dt[:, None]).max())
    contact_pairs = touch[1:] & touch[:-1]
    local_patch = local[:, patch]
    slip = np.linalg.norm(np.diff(local_patch, axis=0), axis=-1) / dt[:, None, None]
    target = SurfaceContactPlayback(bundle).sample(np.clip(inp["obs_t"], t[0], t[-1]))
    camera = inp["obs_camera"]
    K = inp["obs_intrinsics"]
    xyz = (target["joints"] - camera[:, None, :3, 3]) @ camera[:, :3, :3]
    projected = xyz @ K.swapaxes(-1, -2)
    uv = projected[..., :2] / np.maximum(projected[..., 2:], 1e-8)
    held = inp["obs_valid"] & ~inp["obs_fit"]
    error = np.linalg.norm(uv - inp["obs_uv"], axis=-1)
    metric = dict(
        contact_coverage=float(np.isfinite(p["vertices"][touch]).all((1, 2)).mean()),
        contact_gap_p90_m=float(np.quantile(gaps[touch], 0.9)),
        contact_gap_max_m=float(gaps[touch].max()),
        max_skin_penetration_m=float(max(0, -distances.min())),
        max_scene_penetration_m=float(max(0, scene_depth.max())),
        max_skin_speed_m_s=peak,
        contact_slip_p90_m_s=float(np.quantile(slip[contact_pairs], 0.9)),
        heldout_image_median_px=float(np.median(error[held])) if held.any() else None,
        heldout_images=int(held.sum()),
        object_translation_change_max_m=float(
            np.linalg.norm(bundle["object_position"] - bundle["object_original_position"], axis=-1).max()
        ),
    )
    metric.update(
        max_object_scene_penetration_m=object_scene_depth,
        visual_surface_covered=visual_covered,
        visual_contact_distance_available=True,
        visual_signed_distance_available=visual.closed,
        max_visual_skin_penetration_m=float(max(0, -visual_distances.min())) if visual_covered else None,
        visual_contact_gap_p90_m=float(np.quantile(np.abs(visual_distances[:, patch]).min(-1).max(-1)[touch], 0.9)),
    )
    checks = dict(
        coverage=metric["contact_coverage"] >= 1.0,
        contact_gap=metric["contact_gap_p90_m"] <= gates["contact_gap_p90_m"],
        object_penetration=metric["max_skin_penetration_m"] <= gates["penetration_m"],
        scene_penetration=metric["max_scene_penetration_m"] <= gates["penetration_m"],
        speed=metric["max_skin_speed_m_s"] <= gates["skin_speed_m_s"],
        slip=metric["contact_slip_p90_m_s"] <= gates["slip_p90_m_s"],
        image_evidence=metric["heldout_image_median_px"] is not None
        and metric["heldout_image_median_px"] <= gates["heldout_image_median_px"],
    )
    checks.update(
        object_scene_penetration=object_scene_depth <= gates["penetration_m"],
        visual_contact=metric["visual_contact_gap_p90_m"] <= gates["contact_gap_p90_m"],
        visual_penetration=visual_covered and metric["max_visual_skin_penetration_m"] <= gates["penetration_m"],
    )
    if "grasp_center_reference" in bundle:
        reference = linear_at(t, bundle["grasp_center_reference"], probes)
        error = np.linalg.norm(p["joints"][:, bundle["grasp_center_joints"]].mean(1) - reference, axis=-1)
        metric["grasp_center_error_max_m"] = float(error.max())
        checks["grasp_center_preserved"] = metric["grasp_center_error_max_m"] <= gates["grasp_center_error_m"]
    if "contact_patch_weights" in bundle:
        from ego_sim.contact.objective import mask_iou, object_image_observations

        weights = linear_at(t, bundle["contact_patch_weights"], probes)
        centers = (local[:, patch] * weights[..., None]).sum(2)
        _, normals = obj.closest(centers[touch])
        # Require every opposing region, not just the easiest finger.
        opposition = (-(normals[:, :1] * normals[:, 1:]).sum(-1)).min(-1)
        obs = object_image_observations(inp)
        eligible = obs["valid"] & ~obs["fit"]
        object_target = SurfaceContactPlayback(bundle).sample(np.clip(obs["t"], t[0], t[-1]))
        visual_mesh = visual
        object_iou = []
        before_iou = []
        prior_rot = rotations_at(t, bundle["object_original_rotation"], obs["t"])
        prior_pos = linear_at(t, bundle["object_original_position"], obs["t"])
        for i in np.flatnonzero(eligible):
            for pos, rot, values in [
                (object_target["object_position"][i], object_target["object_rotation"][i], object_iou),
                (prior_pos[i], prior_rot[i], before_iou),
            ]:
                values.append(
                    mask_iou(
                        visual_mesh.vertices @ rot.T + pos,
                        visual_mesh.faces,
                        obs["camera"][i],
                        obs["intrinsics"][i],
                        obs["mask"][i],
                        obs["human"][i],
                    )
                )
        metric.update(
            contact_normal_opposition_p10=float(np.quantile(opposition, 0.1)),
            contact_normal_opposition_pass_fraction=float(
                (opposition >= gates["contact_normal_opposition_p10"]).mean()
            ),
            heldout_object_iou_median=float(np.median(object_iou)) if object_iou else None,
            baseline_heldout_object_iou_median=float(np.median(before_iou)) if before_iou else None,
            heldout_object_images=len(object_iou),
            contact_regions=len(patch),
        )
        checks.update(
            opposed_contact=metric["contact_normal_opposition_p10"] >= gates["contact_normal_opposition_p10"],
            object_image_evidence=bool(object_iou)
            and metric["heldout_object_iou_median"] >= gates["heldout_object_iou_median"],
            object_image_no_regression=bool(object_iou)
            and metric["heldout_object_iou_median"]
            >= metric["baseline_heldout_object_iou_median"] - gates["object_iou_regression"],
        )
    return (
        metric,
        checks,
        dict(t=probes, contact=touch, contact_gap_m=gaps, penetration_m=np.maximum(-distances, 0).max(1)),
    )


def source_rgb(folder, video, inp, obs, index, settings):
    """Read the original color observation."""
    stamp = obs["t"][index]
    matching = np.flatnonzero(np.isclose(inp["obs_t"], stamp, atol=1e-8, rtol=0.0))
    if len(matching) and settings.get("hand_evidence") != "cached_full_hand":
        source = read_npz(Path(video["hand_geometry"]) / "frames" / f"{matching[0]:06d}.npz")
        if abs(float(source["t"]) - stamp) > 1e-8:
            raise ValueError("Native review source timestamp mismatch")
        return source["rgb"]
    import cv2

    from ego_sim.perception.texture import padded_transform, source_camera_transform

    if len(matching):
        data = read_npz(folder / "episode.npz")
        model = read_json(folder / "scene.json")
        with Image.open(folder.parent / "capture/images" / f"{matching[0]:06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        size = tuple(map(int, data["image_size"]))
        transform = source_camera_transform(rgb.shape[1::-1], size, model.get("replay", {}).get("source_preprocessing"))
    else:
        with Image.open(Path(video["object_observations"]) / "images" / f"{index:06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        size = tuple(int(x) for x in obs["mask"].shape[:0:-1])
        transform = padded_transform(rgb.shape[1::-1], size)
    return cv2.warpPerspective(rgb, transform, size)


def render(folder, video, bundle, inp, output, settings):
    """Render native contact evidence."""
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer

    from ego_sim.motion.playback import comparison_states, linear_at
    from ego_sim.viewer.rendering import update_camera, update_hand_meshes
    from ego_sim.viewer.scene import pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    demo = RigidEpisode(folder)
    renderer = None
    side = int(bundle["side"])
    from ego_sim.contact.objective import object_image_observations

    obs = (
        object_image_observations(inp)
        if "obs_object_valid" in inp
        else dict(
            t=inp["obs_t"],
            camera=inp["obs_camera"],
            intrinsics=inp["obs_intrinsics"],
            valid=inp["obs_valid"],
            fit=inp["obs_fit"],
        )
    )
    held = np.flatnonzero(obs["valid"] & ~obs["fit"])
    held = held[
        (obs["t"][held] >= bundle["t"][bundle["contact"]][0]) & (obs["t"][held] <= bundle["t"][bundle["contact"]][-1])
    ]
    picks = held[np.unique(np.linspace(0, len(held) - 1, min(4, len(held))).round().astype(int))]
    sheet = Image.new("RGB", (1152, max(1, len(picks)) * 250), "#18232b")
    try:
        m = demo.sim.mj_model
        for g in range(m.ngeom):
            if (m.body(int(m.geom_bodyid[g])).name or "").startswith(("left_", "right_")):
                m.geom_group[g] = 4
        view = replace(
            demo.env.cfg.viewer,
            width=384,
            height=224,
            geom_group=(1, 1, int(demo.cfg.get("render_background_mesh", True)), 1, 0, 1),
            site_group=(0,) * 6,
        )
        renderer = OffscreenRenderer(m, view, demo.scene)
        renderer.initialize()
        for row, index in enumerate(picks):
            stamp = obs["t"][index]
            before, after = comparison_states(bundle, [stamp])
            frame = int(np.argmin(abs(demo.episode["t"] - stamp)))
            rgb = source_rgb(folder, video, inp, obs, index, settings)
            sheet.paste(Image.fromarray(rgb).resize((384, 224)), (0, row * 250))
            demo.set_tracking(frame, reference=True, time=stamp)
            demo.set_camera(obs["camera"][index])
            for col, state in [(1, before), (2, after)]:
                pose = np.eye(4)
                pose[:3, :3] = state["object_rotation"][0]
                pose[:3, 3] = state["object_position"][0]
                if str(bundle.get("target_instance", "object")) != "object":
                    pose = demo.episode["object"][frame]
                demo.set_object(pose_vector(pose))
                demo.sim.forward()
                visual = dict(demo.episode)
                visual["hand_vertices"] = linear_at(demo.episode["t"], demo.episode["hand_vertices"], np.array([stamp]))
                for name in ("left", "right"):
                    key = f"visual_{name}_vertices"
                    if key in demo.episode:
                        visual[key] = linear_at(demo.episode["t"], demo.episode[key], np.array([stamp]))
                visual["hand_vertices"][0, side] = state["vertices"][0]
                update_hand_meshes(renderer, visual, 0)
                update_camera(
                    renderer, dict(intrinsics_per_frame=[obs["intrinsics"][index]], image_size=rgb.shape[1::-1]), 0
                )
                renderer.update(demo.sim.data, camera="head/ego")
                sheet.paste(Image.fromarray(renderer.render()), (col * 384, row * 250))
            ImageDraw.Draw(sheet).text(
                (5, row * 250 + 228),
                f"{video['id']} t={stamp:.3f} | RGB / initial hand + object / refined hand + object",
                fill="white",
            )
    finally:
        if renderer is not None:
            renderer.close()
        demo.env.close()
    sheet.save(output, quality=93)


def review(request, prepared, fitted, output):
    """Compare fitted contact geometry and source observations."""
    cfg = read_json(request)
    s = cfg["surface_contact"]
    fit = read_json(fitted / "fit.json")
    scene = Path(fit["scene"])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    videos = {v["id"]: v for v in cfg["videos"]}
    for entry in fit["episodes"]:
        identity = entry["id"]
        folder = scene / identity / "mjlab"
        dest = output / identity
        dest.mkdir()
        bundle = read_npz(folder / "hand-object-trajectory.npz")
        inp = read_npz(prepared / identity / "input.npz")
        geometry = read_npz(prepared / identity / "geometry.npz")
        metrics, checks, details = evaluate(bundle, inp, geometry, s["gates"])
        original = dict(
            bundle,
            joints=bundle["original_joints"],
            vertices=bundle["original_vertices"],
            wrist=bundle["original_joints"][:, 0],
            object_position=bundle["object_original_position"],
            object_rotation=bundle.get("object_original_rotation", bundle["object_rotation"]),
        )
        before, _, _ = evaluate(original, inp, geometry, s["gates"])
        audit_objective = audit
        objective_audit = audit_objective(bundle, inp, geometry, s)
        write_json(dest / "objective-audit.json", objective_audit)
        checks["source_preserved"] = sha256(folder / "episode.npz") == entry["source_episode_sha256"]
        render(folder, videos[identity], bundle, inp, dest / "comparison.jpg", s)
        np.savez_compressed(dest / "geometry-checks.npz", **details)
        row = dict(
            id=identity,
            split=videos[identity]["split"],
            metrics=metrics,
            baseline_metrics=before,
            checks=checks,
            automatic_checks_passed=all(checks.values()),
            comparison_sha256=sha256(dest / "comparison.jpg"),
            trajectory_sha256=sha256(folder / "hand-object-trajectory.npz"),
            objective_audit_sha256=sha256(dest / "objective-audit.json"),
        )
        rows.append(row)
        write_json(dest / "metrics.json", row)
        with Image.open(dest / "comparison.jpg") as im:
            tiles.append(im.crop((0, 0, 1152, 250)))
        print(json.dumps(row), flush=True)
    sheet = Image.new("RGB", (1152, 250 * len(rows)))
    for i, im in enumerate(tiles):
        sheet.paste(im, (0, 250 * i))
    sheet.save(output / "comparison.jpg", quality=93)
    validation = validate_video_splits([v for v in cfg["videos"] if v["id"] in s["episodes"]])
    write_json(
        output / "review.json",
        dict(
            scene=str(scene),
            episodes=rows,
            validation=validation,
            automatic_gates_passed=bool(rows)
            and validation["independent_validation"]
            and all(r["automatic_checks_passed"] for r in rows),
            robot_model_loaded=False,
            dynamics_steps=0,
            full_hand_vertices_checked=True,
            between_sample_states_checked=True,
            source_observations_preserved=all(r["checks"]["source_preserved"] for r in rows),
            limitations=[
                "Dense vertex/surface checks are not exact continuous triangle collision proof.",
                "Image agreement alone does not establish metric scale or contact accuracy.",
                "DiffContact adapter is used; the DeepContact prediction network is not loaded.",
                "No force closure, full hand self-collision certification, or robot feasibility claim.",
            ],
            issues=[
                dict(episode=r["id"], failed=[k for k, v in r["checks"].items() if not v])
                for r in rows
                if not r["automatic_checks_passed"]
            ],
        ),
    )


def compare_distances(times, local, surface, resolution):
    """Compare distance measurements between contact implementations."""
    import torch

    exact = surface.distance(local)
    lattice = surface.grid(resolution)
    with torch.no_grad():
        sampled = sample_sdf(
            torch.as_tensor(local, dtype=torch.float32),
            torch.as_tensor(lattice["sdf"])[None, None],
            torch.as_tensor(lattice["low"]),
            torch.as_tensor(lattice["high"]),
        ).numpy()
        refined = mesh_sdf(
            torch.as_tensor(local, dtype=torch.float32),
            surface,
            torch.as_tensor(lattice["sdf"])[None, None],
            torch.as_tensor(lattice["low"]),
            torch.as_tensor(lattice["high"]),
        ).numpy()
    delta = sampled - exact
    i, j = np.unravel_index(np.argmin(exact), exact.shape)
    near = abs(exact) <= 0.02
    return dict(
        grid_spacing_m=((lattice["high"] - lattice["low"]) / (resolution - 1)).tolist(),
        grid_resolution=resolution,
        grid_margin_m=0.20,
        native_max_penetration_m=float(max(0.0, -exact.min())),
        grid_max_penetration_m=float(max(0.0, -sampled.min())),
        mesh_corrected_max_penetration_m=float(max(0.0, -refined.min())),
        mesh_corrected_near_surface_error_max_m=float(abs(refined[near] - exact[near]).max()) if near.any() else None,
        near_surface_error_p95_m=float(np.quantile(abs(delta[near]), 0.95)) if near.any() else None,
        near_surface_error_max_m=float(abs(delta[near]).max()) if near.any() else None,
        native_inside_grid_outside_samples=int(((exact < 0) & (sampled >= 0)).sum()),
        worst_native=dict(
            time_s=float(times[i]),
            vertex_index=int(j),
            point_object=local[i, j].tolist(),
            native_signed_distance_m=float(exact[i, j]),
            grid_signed_distance_m=float(sampled[i, j]),
            grid_underestimation_m=float(delta[i, j]),
        ),
    )


def audit(bundle, inp, geometry, settings):
    """Audit contact measurements without adjusting trajectories."""
    from ego_sim.contact.objective import mask_iou, object_image_observations

    t = bundle["t"]
    mid = (t[1:] + t[:-1]) / 2
    playback = SurfaceContactPlayback(bundle)
    surface = TriangleSurface.collision(geometry)
    distances = {}
    for name, times in [("knots", t), ("midpoints", mid)]:
        p = playback.sample(times)
        local = (p["vertices"] - p["object_position"][:, None]) @ p["object_rotation"]
        distances[name] = compare_distances(times, local, surface, settings["sdf_resolution"])
    observation_t = inp["obs_t"]
    supported = (observation_t >= t[0]) & (observation_t <= t[-1])
    rows = []
    visual = TriangleSurface(geometry["visual_triangles"], require_closed=False)
    object_unsupported = []
    if "obs_object_valid" in inp:
        obs = object_image_observations(inp)
        object_t = obs["t"]
        object_supported = (object_t >= t[0]) & (object_t <= t[-1])
        object_unsupported = np.flatnonzero(~object_supported & obs["valid"]).tolist()
        ids = np.flatnonzero(obs["valid"] & object_supported)
        p = playback.sample(object_t[ids])
        collision_vertices = np.unique(geometry["object_triangles"].reshape(-1, 3), axis=0)
        world = (
            collision_vertices[None] @ bundle["object_rotation"].swapaxes(-1, -2) + bundle["object_position"][:, None]
        )
        for j, i in enumerate(ids):
            right = int(np.clip(np.searchsorted(t, object_t[i]), 1, len(t) - 1))
            left = right - 1
            a = (object_t[i] - t[left]) / (t[right] - t[left])
            old_world = world[left] * (1 - a) + world[right] * a
            rigid_world = collision_vertices @ p["object_rotation"][j].T + p["object_position"][j]
            values = {}
            for name, mesh in [("collision", surface), ("visual", visual)]:
                v = mesh.vertices @ p["object_rotation"][j].T + p["object_position"][j]
                values[name] = mask_iou(
                    v, mesh.faces, obs["camera"][i], obs["intrinsics"][i], obs["mask"][i], obs["human"][i]
                )
            rows.append(
                dict(
                    index=int(i),
                    time_s=float(object_t[i]),
                    fit=bool(obs["fit"][i]),
                    iou=values,
                    linear_vertex_vs_rigid_interpolation_max_m=float(
                        np.linalg.norm(old_world - rigid_world, axis=-1).max()
                    ),
                )
            )
    return dict(
        distances=distances,
        image_geometry=rows,
        unsupported_observation_indices=np.flatnonzero(~supported).tolist(),
        unsupported_valid_hand_observation_indices=np.flatnonzero(~supported & inp["obs_valid"]).tolist(),
        unsupported_valid_object_observation_indices=object_unsupported,
        scopes=[
            (
                "The final saved state is compared; old optimization "
                "logs were sampled before Adam updates and subtract "
                "penetration slack."
            ),
            (
                "Grid-only and mesh-corrected distances are reported "
                "separately; consult the fit manifest for the backend "
                "that produced the trajectory."
            ),
            (
                "Exact knot and midpoint distances are separate; an "
                "interpolation failure is not automatically an SDF "
                "error."
            ),
            "Collision and visual IoUs share the same rigid pose, source timestamp, camera and masks.",
            "A low grid approximation error does not establish correct scene, hand or object reconstruction.",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["request", "prepared", "fitted", "output"]:
        p.add_argument(n, type=Path)
    review(**vars(p.parse_args()))
