"""Assemble declared assets around fixed tracks; separate observed, prior and collision geometry."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego_sim.geometry.parametric import build
from ego_sim.io import clone_episode, read_json, read_npz, replace_episode, sha256, write_json
from ego_sim.motion.filtering import pose_interpolation


def registered_landmarks(cfg):
    """Load the registered views needed for static landmarks."""
    from ego_sim.geometry.fusion_registration import registered_inputs

    run = cfg["assembly"].get("camera_run")
    if not run:
        return {}
    paths = registered_inputs(cfg, run)
    camera = read_npz(paths["camera.register"] / "camera.npz")
    samples = read_json(paths["views.prepare"] / "sampling.json")["rows"]
    W = np.asarray(read_json(Path(cfg["baseline_scene"]) / "parameters.json")["world_from_photo"])
    splits = {v["id"]: v["split"] for v in cfg["videos"]}
    if any(
        row["split"] != splits.get(row["episode"]) or row["split"] != camera["split"][i]
        for i, row in enumerate(samples)
    ):
        raise ValueError("Registered view splits differ from their source videos")
    return {
        i: dict(
            image=paths["views.prepare"] / row["image"],
            C=W @ camera["camera_to_world"][i],
            K=camera["intrinsics"][i],
            accepted=bool(camera["accepted"][i]),
            split=row["split"],
            time_s=row["time_s"],
            episode=row["episode"],
        )
        for i, row in enumerate(samples)
    }


def landmark_views(landmarks, folder, episode, model, registered=None):
    """Bind image landmarks to their projection cameras."""
    from ego_sim.geometry.registration import camera_matrix
    from ego_sim.perception.texture import source_camera_transform
    from ego_sim.validation.assembly import source_image

    if any(("frame" in row) == ("view" in row) for row in landmarks):
        raise ValueError("Choose a captured frame or a registered view for each landmark set")
    identities = [("frame", r["frame"]) if "frame" in r else ("view", r["view"]) for r in landmarks]
    if len(set(identities)) < 2 or len(set(identities)) != len(landmarks):
        raise ValueError("Pose fitting requires at least two captured views")
    observations = []
    for row in landmarks:
        if "view" in row:
            index = row["view"]
            view = (registered or {}).get(index)
            if type(index) is not int or view is None or not view["accepted"] or view["split"] != "fit":
                raise ValueError("Pose fitting requires an accepted fitting view from assembly.camera_run")
            image = view["image"]
            K = camera_matrix(view["K"])
            C = view["C"]
            identity = dict(view=index, time_s=view["time_s"])
        else:
            frame = row["frame"]
            image = source_image(folder, frame)
            identity = dict(frame=frame)
        with Image.open(image) as source:
            size = source.size
        points = np.asarray(row["points_local"], float)
        pixels = np.asarray(row["pixels"], float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 4
            or pixels.shape != (len(points), 2)
            or not np.isfinite(np.r_[points.ravel(), pixels.ravel()]).all()
            or np.linalg.matrix_rank(points - points.mean(0)) < 2
            or np.any(pixels < 0)
            or np.any(pixels >= size)
        ):
            raise ValueError("Pose landmarks require four noncollinear local points and source-image pixels")
        if "frame" in row:
            A = source_camera_transform(
                size, tuple(episode["image_size"]), model.get("replay", {}).get("source_preprocessing")
            )
            K = camera_matrix(
                np.linalg.solve(
                    A,
                    episode["intrinsics_per_frame"][frame]
                    if "intrinsics_per_frame" in episode
                    else episode["intrinsics"],
                )
            )
            C = episode["camera"][frame]
        if (
            C.shape != (4, 4)
            or not np.isfinite(C).all()
            or not np.allclose(C[3], [0, 0, 0, 1])
            or not np.allclose(C[:3, :3].T @ C[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(C[:3, :3]) < 0
        ):
            raise ValueError("Pose fitting requires rigid fixed cameras")
        observations.append(
            dict(points=points, pixels=pixels, K=K, C=C, **identity, image=str(image.resolve()), sha256=sha256(image))
        )
    return observations


def fit_pose(landmarks, folder, episode, model, registered=None):
    """Estimate a rigid asset transform from multi-view landmarks."""
    import cv2
    from scipy.optimize import least_squares

    observations = landmark_views(landmarks, folder, episode, model, registered)
    seeds = []
    for o in observations:
        ok, r, t = cv2.solvePnP(o["points"], o["pixels"], o["K"], None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            T = np.eye(4)
            T[:3, :3] = cv2.Rodrigues(r)[0]
            T[:3, 3] = t.ravel()
            T = o["C"] @ T
            seeds.append(np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])

    def project(p, o):
        xyz = o["points"] @ Rotation.from_rotvec(p[:3]).as_matrix().T + p[3:]
        q = (xyz - o["C"][:3, 3]) @ o["C"][:3, :3] @ o["K"].T
        return q[:, :2] / np.maximum(q[:, 2:], 1e-6), q[:, 2]

    def residual(p):
        return np.concatenate([(project(p, o)[0] - o["pixels"]).ravel() for o in observations])

    seeds = [p for p in seeds if all(np.all(project(p, o)[1] > 1e-6) for o in observations)]
    if not seeds:
        raise ValueError("No pose initialization lies in front of every fitting camera")
    seed = min(seeds, key=lambda p: np.median(np.abs(residual(p))))
    extent = np.linalg.norm(np.ptp(np.concatenate([o["points"] for o in observations]), axis=0))
    bounds = np.r_[[np.pi / 2] * 3, [extent] * 3]
    result = least_squares(
        residual, seed, bounds=(seed - bounds, seed + bounds), loss="soft_l1", f_scale=2, max_nfev=100
    )
    if not result.success or any(np.any(project(result.x, o)[1] <= 1e-6) for o in observations):
        raise ValueError("Pose fitting failed to converge to a visible pose")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(result.x[:3]).as_matrix()
    pose[:3, 3] = result.x[3:]
    rows = []
    for o in observations:
        errors = np.linalg.norm(project(result.x, o)[0] - o["pixels"], axis=1)
        rows.append(
            dict(
                **{k: o[k] for k in ["frame", "view", "time_s"] if k in o},
                image=o["image"],
                image_sha256=o["sha256"],
                rms_px=float(np.sqrt(np.mean(errors**2))),
                maximum_px=float(errors.max()),
            )
        )
    return pose, dict(
        pose=pose.tolist(),
        views=rows,
        dimensions_optimized=False,
        cameras_changed=False,
        scope=(
            "Fit residuals in source pixels; declared dimensions "
            "and unseen surfaces remain priors; no independent "
            "acceptance"
        ),
    )


def fit_hinge(landmarks, hinge, folder, episode, model):
    """Estimate hinge angles from visible landmarks."""
    from scipy.optimize import least_squares

    from ego_sim.motion.playback import hinge_poses

    rows = []
    keys = []
    limits = np.asarray(hinge["range_rad"])
    for o in landmark_views(landmarks, folder, episode, model):
        if np.max(np.linalg.norm(np.cross(o["points"] - hinge["pivot"], hinge["axis"]), axis=1)) < 1e-6:
            raise ValueError("Hinge landmarks must include points away from the axis")

        def project(angle, *, o=o):
            T = hinge_poses(hinge, angle)[0]
            xyz = o["points"] @ T[:3, :3].T + T[:3, 3]
            q = (xyz - o["C"][:3, 3]) @ o["C"][:3, :3] @ o["K"].T
            return q[:, :2] / np.maximum(q[:, 2:], 1e-6), q[:, 2]

        def residual(angle, *, o=o):
            return (project(angle)[0] - o["pixels"]).ravel()

        seeds = [a for a in np.linspace(*limits, 33) if np.all(project(a)[1] > 1e-6)]
        if not seeds:
            raise ValueError("No hinge angle lies in front of the fitting camera")
        seed = min(seeds, key=lambda a: np.sum(residual(a) ** 2))
        result = least_squares(residual, [seed], bounds=limits, max_nfev=100)
        if not result.success or np.any(project(result.x)[1] <= 1e-6):
            raise ValueError("Hinge fitting failed to converge to a visible pose")
        angle = float(result.x[0])
        errors = np.linalg.norm(project(angle)[0] - o["pixels"], axis=1)
        keys.append(dict(time_s=float(episode["t"][o["frame"]]), angle_rad=angle))
        rows.append(
            dict(
                frame=o["frame"],
                image=o["image"],
                image_sha256=o["sha256"],
                angle_rad=angle,
                at_joint_limit=bool(np.min(np.abs(limits - angle)) < 1e-5),
                rms_px=float(np.sqrt(np.mean(errors**2))),
                maximum_px=float(errors.max()),
            )
        )
    return keys, dict(
        views=rows,
        geometry_changed=False,
        cameras_changed=False,
        scope="Source-pixel angle fit with fixed hinge and geometry; residuals and joint limits require review",
    )


def resolve_pose(item, episode):
    """Lift an episode pixel onto a declared plane; dimensions remain explicit priors."""
    pose = np.asarray(item["pose"], float).copy()
    label = item.get("image_placement")
    if label is None:
        return pose
    frame = label["frame"]
    pixel = np.asarray(label["pixel"], float)
    normal = np.asarray(label["plane_normal_world"], float)
    point = np.asarray(label["plane_point_world"], float)
    local = np.asarray(label["asset_point_local"], float)
    if (
        not isinstance(frame, int)
        or not 0 <= frame < len(episode["t"])
        or pixel.shape != (2,)
        or any(v.shape != (3,) for v in [normal, point, local])
        or not np.isfinite(np.r_[pixel, normal, point, local]).all()
        or np.linalg.norm(normal) < 1e-8
        or np.any(pixel < 0)
        or np.any(pixel >= episode["image_size"])
    ):
        raise ValueError("Image placement requires a valid frame, pixel, plane and asset point")
    camera = episode["camera"][frame]
    K = episode["intrinsics_per_frame"][frame] if "intrinsics_per_frame" in episode else episode["intrinsics"]
    ray = camera[:3, :3] @ np.linalg.solve(K, np.r_[pixel, 1.0])
    denom = normal @ ray
    if abs(denom) < 1e-8:
        raise ValueError("Placement ray is parallel to its support plane")
    depth = normal @ (point - camera[:3, 3]) / denom
    if depth <= 0:
        raise ValueError("Placement plane lies behind the camera")
    pose[:3, 3] = camera[:3, 3] + depth * ray - pose[:3, :3] @ local
    return pose


def hinge_motion(item, static, episode, folder=None, model=None):
    """Resolve the requested hinge motion on the episode timeline."""
    from ego_sim.motion.playback import hinge_poses

    h = item["hinge"]
    parents = [p for p in static if p["name"] == h["parent"]]
    if len(parents) != 1:
        raise ValueError("Hinge parent must be one static scene instance")
    parent = parents[0]
    P = np.eye(4)
    P[:3, 3] = parent["position"]
    P[:3, :3] = Rotation.from_quat(parent.get("quaternion", [1, 0, 0, 0]), scalar_first=True).as_matrix()
    rest = np.asarray(h["rest_pose"], float)
    axis = np.asarray(h["axis"], float)
    pivot = np.asarray(h["pivot"], float)
    limits = np.asarray(h["range_rad"], float)
    if (
        rest.shape != (4, 4)
        or not np.isfinite(rest).all()
        or not np.allclose(rest[3], [0, 0, 0, 1])
        or not np.allclose(rest[:3, :3].T @ rest[:3, :3], np.eye(3), atol=1e-6)
        or np.linalg.det(rest[:3, :3]) < 0
        or axis.shape != (3,)
        or pivot.shape != (3,)
        or not np.isfinite([axis, pivot]).all()
        or np.linalg.norm(axis) < 1e-8
        or limits.shape != (2,)
        or not np.isfinite(limits).all()
        or limits[0] >= limits[1]
    ):
        raise ValueError("Hinge requires a rigid rest pose, finite pivot/axis and ordered limits")
    trajectory = "object_pose_" + item["name"]
    key = "object_angle_" + item["name"]
    if trajectory in episode or key in episode:
        raise ValueError("Cannot overwrite existing scene motion")
    result = dict(
        rest_pose=(P @ rest).tolist(),
        pivot=(rest[:3, :3].T @ (pivot - rest[:3, 3])).tolist(),
        axis=(rest[:3, :3].T @ (axis / np.linalg.norm(axis))).tolist(),
        range_rad=limits.tolist(),
        angle_key=key,
    )
    keys = list(h.get("keyframes", []))
    if h.get("landmarks"):
        fitted, result["angle_fit"] = fit_hinge(h["landmarks"], result, folder, episode, model)
        keys = sorted(keys + fitted, key=lambda k: k["time_s"])
    t = np.asarray([k["time_s"] for k in keys], float)
    angles = np.asarray([k["angle_rad"] for k in keys], float)
    if (
        len(t) < 2
        or not np.isfinite([t, angles]).all()
        or np.any(np.diff(t) <= 0)
        or t[0] > episode["t"][0]
        or t[-1] < episode["t"][-1]
        or np.any(angles < limits[0])
        or np.any(angles > limits[1])
    ):
        raise ValueError("Hinge keyframes must cover the episode within joint limits, without duplicate times")
    episode[key] = np.interp(episode["t"], t, angles)
    episode[trajectory] = hinge_poses(result, episode[key])
    return trajectory, result


def assemble(request, output, asset_build=None):
    """Place built assets in a new scene while preserving source captures."""
    cfg = read_json(request)
    settings = cfg["assembly"]
    base = Path(cfg["baseline_scene"])
    params = read_json(base / "parameters.json")
    known = {r["id"] for r in params["episodes"]}
    selected = [v["id"] for v in cfg["videos"]]
    if not set(selected) <= known:
        raise ValueError("Assembly requires localized source episodes")
    assets = settings["assets"]
    ids = [a["id"] for a in assets]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select unique nonempty episodes")
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    scene.mkdir()
    if asset_build is None:
        asset_build = output / "asset-build"
        build(cfg, asset_build)
    manifest = read_json(asset_build / "build.json")
    built = manifest["assets"]
    if sha256(asset_build / "parameters.json") != manifest["parameters_sha256"]:
        raise ValueError("Asset recipe changed after building")
    if {a["id"] for a in built} != set(ids):
        raise ValueError("Asset build does not match the request")
    if read_json(asset_build / "parameters.json")["assets"] != assets:
        raise ValueError("Asset definitions changed after building")
    (scene / "assets").mkdir()
    for asset in built:
        src = asset_build / asset["path"]
        if sha256(src) != asset["sha256"]:
            raise ValueError("Built asset changed: " + asset["id"])
        shutil.copy2(src, scene / "assets" / f"{asset['id']}.npz")
    definitions = {a["id"]: a for a in assets}
    episodes = []
    pose_fits = []
    registered = registered_landmarks(cfg)
    bounds = {a["id"]: a["size_m"] for a in built}
    for identity in selected:
        src = base / identity / "mjlab"
        dest = scene / identity / "mjlab"
        model = clone_episode(src, dest)
        data = read_npz(src / "episode.npz")
        layout = settings["episodes"][identity]

        def placed(item, *, data=data, identity=identity, layout=layout, model=model, src=src):
            asset = definitions[item["asset"]]
            if item.get("pose_landmarks"):
                if any(k in item for k in ["pose", "image_placement", "keyframes"]):
                    raise ValueError("Choose pose landmarks or an explicit pose, not both")
                if item is layout.get("object") and any("view" in r for r in item["pose_landmarks"]):
                    raise ValueError("External registered views constrain static assets, not task object motion")
                T, report = fit_pose(item["pose_landmarks"], src, data, model, registered)
                pose_fits.append(dict(episode=identity, instance=item["name"], **report))
            else:
                T = resolve_pose(dict(item, pose=item.get("pose", np.eye(4))), data)
            if (
                T.shape != (4, 4)
                or not np.isfinite(T).all()
                or not np.allclose(T[3], [0, 0, 0, 1])
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(T[:3, :3]) < 0
            ):
                raise ValueError("Asset poses must be rigid transforms")
            return dict(
                name=item["name"],
                asset_id=asset["id"],
                shape="mesh",
                asset_npz=f"../../assets/{asset['id']}.npz",
                size_m=bounds[asset["id"]],
                position=T[:3, 3].tolist(),
                quaternion=Rotation.from_matrix(T[:3, :3]).as_quat(scalar_first=True).tolist(),
                mass_kg=asset.get("mass_kg", 1),
                friction=asset.get("friction", 0.6),
                geometry_provenance=asset["provenance"],
            )

        additions = layout.get("static", [])
        names = [x["name"] for x in additions]
        if (
            len(names) != len(set(names))
            or set(names) & {"object", "head"}
            or any(not n or n.startswith(("left_", "right_")) for n in names)
        ):
            raise ValueError("Static instances require unique non-reserved names")
        previous = model.get("physical_scene", {}).get("static_objects", [])
        removed = set(layout.get("remove_static", []))
        if not removed <= {x["name"] for x in previous}:
            raise ValueError("Cannot remove an unknown static instance")
        if any(not any(k in item for k in ["pose", "pose_landmarks"]) for item in additions):
            raise ValueError("Static instances require a pose or source landmarks")
        retained = [i for i, x in enumerate(previous) if x["name"] not in set(names) | removed]
        static = [previous[i] for i in retained] + [placed(item) for item in additions]
        moving = list(model.get("physical_scene", {}).get("moving_objects", []))
        from ego_sim.motion.playback import moving_poses

        for item in layout.get("moving", []):
            if any(k in item for k in ["pose", "keyframes", "pose_landmarks", "image_placement"]):
                raise ValueError("Moving assets use source trajectories, not static placement")
            actor = placed(item)
            actor.pop("position")
            actor.pop("quaternion")
            if "hinge" in item:
                if "trajectory" in item:
                    raise ValueError("Choose a hinge or a supplied trajectory")
                actor["trajectory"], actor["hinge"] = hinge_motion(item, static, data, src, model)
            else:
                actor["trajectory"] = item.get("trajectory")
            moving_poses(data, actor["trajectory"])
            moving = [old for old in moving if old["name"] != actor["name"]] + [actor]
        names = [item["name"] for item in [*static, *moving]]
        if len(names) != len(set(names)) or any(
            not n or n in {"object", "head"} or n.startswith(("left_", "right_")) for n in names
        ):
            raise ValueError("Scene instances require unique non-reserved names")
        if len({a["trajectory"] for a in moving}) != len(moving):
            raise ValueError("Each moving instance needs its own trajectory")
        model["physical_scene"] = dict(model.get("physical_scene", {}), static_objects=static, moving_objects=moving)
        if layout.get("object"):
            item = layout["object"]
            model["object"] = placed(item)
            fitted_pose = pose_fits[-1]["pose"] if item.get("pose_landmarks") else None
            model["object"].pop("position")
            model["object"].pop("quaternion")
            keys = item.get("keyframes", [])
            if keys:
                t = np.asarray([r["t"] for r in keys])
                poses = np.asarray([r["pose"] for r in keys])
                for row in keys:
                    placed(dict(item, pose=row["pose"]))
                if not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or t[0] > data["t"][0] or t[-1] < data["t"][-1]:
                    raise ValueError("Explicit object keyframes must cover the episode without extrapolation")
                data["object"] = pose_interpolation(t, poses, data["t"])
            elif fitted_pose is not None:
                data["object"] = np.repeat(np.asarray(fitted_pose)[None], len(data["t"]), axis=0)
            elif "pose" in item:
                data["object"] = np.repeat(resolve_pose(item, data)[None], len(data["t"]), axis=0)
            if keys or "pose" in item or fitted_pose is not None:
                if any((src / name).exists() for name in ["task-trajectory.npz", "hand-object-trajectory.npz"]):
                    raise ValueError("Cannot replace object motion beneath a derived contact/task trajectory")
                data["object_observed"] = np.zeros(len(data["t"]), bool)
                data["object_state"] = np.full(len(data["t"]), "declared_reference_prior")
                model["object_motion"] = "declared_reference_prior"
        model["render_background_mesh"] = settings.get("show_observed_background", True)
        if "viewer" in settings:
            model["viewer"] = settings["viewer"]
        model.setdefault("physics", {}).update(settings.get("physics", {}))
        model.setdefault("provenance", {})["assembly"] = dict(
            geometry="explicit request assets; unobserved geometry is a completion prior",
            observed_background_retained=True,
            reference_trajectories_preserved=True,
            object_trajectory=model.get("object_motion", "source_reference_preserved"),
            source_baseline=str(base),
            request_sha256=sha256(request),
            dynamic_grasp=False,
        )
        textures = data.get("static_box_textures", np.full((len(previous), 8, 8, 3), 200, np.uint8))
        if len(textures) != len(previous):
            raise ValueError("Static textures do not match baseline instances")
        data["static_box_textures"] = np.concatenate(
            [textures[retained], np.full((len(additions), *textures.shape[1:]), 200, np.uint8)]
        )
        replace_episode(dest, data)
        if any("hinge" in item for item in layout.get("moving", [])):
            from ego_sim.motion.reference import inherit_extended_motion

            inherit_extended_motion(src, dest, model, identity)
        write_json(dest / "scene.json", model)
        episodes.append(
            dict(
                id=identity,
                scene=str((dest / "scene.json").resolve()),
                frames=len(data["t"]),
                trajectory_sha256=sha256(dest / "episode.npz"),
            )
        )
    write_json(scene / "parameters.json", dict(params, episodes=episodes, assembly_assets=built))
    write_json(
        output / "assembly.json",
        dict(
            scene=str(scene.resolve()),
            assets=built,
            episodes=episodes,
            pose_fits=pose_fits,
            declared_assets_built=True,
            placement_validated=False,
            dynamic_grasp=False,
        ),
    )


def review(request, assembled, output):
    """Render native scene comparisons and score each declared instance."""
    from ego_sim.viewer import gallery

    cfg = read_json(request)
    scene = assembled / "scene"
    output.mkdir(parents=True, exist_ok=False)
    preview = output / "preview"
    req = output / "preview-request.json"
    write_json(
        req,
        dict(
            schema="ego_sim.reference_gallery.v1",
            scene=str(scene.resolve()),
            episodes=[v["id"] for v in cfg["videos"]],
            render=cfg["assembly"].get("render", {}),
        ),
    )
    gallery.prepare(req, preview)
    index = read_json(preview / "gallery.json")
    rows = []
    images = []
    for row in index["episodes"]:
        gallery.render_episode(row, index["render"], preview)
        images.append(Image.open(preview / "movies" / f"{row['id']}.jpg").copy())
        rows.append(
            dict(
                id=row["id"],
                automatic_checks_passed=True,
                trajectory_sha256=sha256(scene / row["id"] / "mjlab/episode.npz"),
            )
        )
    gallery.write_page(preview)
    from ego_sim.validation.assembly import compare_instances, observation_coverage

    comparisons = compare_instances(cfg, preview, output)
    coverage = observation_coverage(cfg, comparisons)
    for row in rows:
        row["automatic_checks_passed"] = (
            coverage["expected_instances"] > 0
            and not any(c["episode"] == row["id"] for c in coverage["missing"])
            and all(c["passed"] for c in comparisons if c["episode"] == row["id"])
        )
    for item in comparisons:
        with Image.open(output / item["comparison"]) as im:
            images.append(im.copy())
    canvas = Image.new("RGB", (max(im.width for im in images), sum(im.height for im in images)))
    y = 0
    for im in images:
        canvas.paste(im, (0, y))
        y += im.height
    canvas.save(output / "comparison.jpg", quality=94)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.assembly_review.v1",
            scene=str(scene.resolve()),
            episodes=rows,
            automatic_gates_passed=gallery.status(preview)["complete"]
            and coverage["complete"]
            and all(r["automatic_checks_passed"] for r in rows),
            observation_coverage=coverage,
            instance_comparisons=comparisons,
            visual_review_required=True,
            unavailable_episodes=read_json(scene / "parameters.json").get("unavailable_episodes", []),
            scope=(
                "Native reference rendering and declared instance-mask "
                "checks; unobserved geometry and grasp dynamics are "
                "not validated."
            ),
            delivery_claims=dict(task_scene_assembly=True, metric_scale=False, dynamic_grasp=False),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in [("assemble", ["request", "output"]), ("review", ["request", "assembled", "output"])]:
        q = sub.add_parser(action)
        for field in fields:
            q.add_argument(field, type=Path)
        if action == "assemble":
            q.add_argument("--assets", dest="asset_build", type=Path)
    args = p.parse_args()
    values = vars(args)
    action = values.pop("action")
    globals()[action](**values)
