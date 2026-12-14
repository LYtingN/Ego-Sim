"""Audit exported cameras against static photo correspondences without fitting."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.geometry.fusion_registration import reference_map
from ego_sim.geometry.registration import RegistrationConfig, match_map
from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.motion.playback import camera_at_times
from ego_sim.perception.texture import padded_transform, resize_transform


def reprojection(points, pixels, camera, K, limit):
    """Measure image reprojection errors."""
    if not np.isfinite(camera).all():
        return dict(available=False, matches=len(points)), np.full_like(pixels, np.nan)
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    uvz = local @ K.T
    uv = uvz[:, :2] / np.where(abs(uvz[:, 2:]) > 1e-9, uvz[:, 2:], np.nan)
    error = np.linalg.norm(uv - pixels, axis=1)
    held = np.arange(len(points)) % 5 == 0
    positive = local[:, 2] > 0
    checked = held & positive & np.isfinite(error)
    report = dict(
        available=True,
        matches=len(points),
        held_matches=int(held.sum()),
        held_positive_depth_fraction=float(positive[held].mean()) if held.any() else None,
        held_median_px=float(np.median(error[checked])) if checked.any() else None,
        held_fraction=float((positive[held] & (error[held] <= limit)).mean()) if held.any() else None,
    )
    return report, uv


def consistent(report, settings):
    """Check agreement between camera observations."""
    return bool(
        report.get("available")
        and report["matches"] >= settings.min_matches
        and report.get("held_fraction") is not None
        and report["held_fraction"] >= settings.min_validation_fraction
    )


def sample_indices(video, raw, settings):
    """Select source observations for the camera audit."""
    ids = video.get("camera_samples")
    if ids is None:
        # Uniform sampling also includes both clip endpoints. Requests may name
        # exact source indices when investigating a particular event.
        ids = np.unique(
            np.linspace(0, len(raw["t"]) - 1, settings.get("samples_per_video", 8)).round().astype(int)
        ).tolist()
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, int) or not 0 <= i < len(raw["t"]) for i in ids):
        raise ValueError("Camera audit requires unique in-range source frame indices")
    return ids


def source_files(cfg):
    """Collect source evidence for camera validation."""
    if cfg["camera_audit"].get("metadata_only"):
        return set()
    s = cfg["camera_audit"]
    root = Path(s["registration"])
    inference = Path(s["inference"])
    paths = {root / "registration.json", inference / "inference.json"}
    for video in cfg["videos"]:
        identity = video["id"]
        p = root / identity / "registered.npz"
        paths.add(p)
        raw = read_npz(p)
        for i in sample_indices(video, raw, s):
            paths.add(root / identity / f"capture/images/{i:06d}.jpg")
            paths.add(inference / identity / f"geometry/frames/{i:06d}.npz")
        if s.get("object_observations"):
            paths.add(Path(s["object_observations"]) / identity / "masks.npz")
    return paths


def audit(request, output):
    """Audit the reconstructed camera sequence."""
    cfg = read_json(request)
    s = cfg["camera_audit"]
    reg = RegistrationConfig(**cfg.get("registration", {}))
    if s.get("metadata_only"):
        from ego_sim.perception.video import audit as metadata_audit

        return metadata_audit(request, output)
    if s.get("temporal"):
        temporal_audit = audit_temporal
        return temporal_audit(request, output)
    cv2.setNumThreads(int(s.get("threads", 2)))
    fmap, reference = reference_map(cfg, reg)
    base = Path(cfg["baseline_scene"])
    W = np.asarray(read_json(base / "parameters.json")["world_from_photo"])
    invW = np.linalg.inv(W)
    rows = []
    episodes = []
    overview = []
    output.mkdir(parents=True, exist_ok=False)
    for video in cfg["videos"]:
        identity = video["id"]
        root = Path(s["registration"]) / identity
        raw = read_npz(root / "registered.npz")
        episode = read_npz(base / identity / "mjlab/episode.npz")
        ids = sample_indices(video, raw, s)
        if raw["t"][ids].min() < episode["t"][0] or raw["t"][ids].max() > episode["t"][-1] + 1e-6:
            raise ValueError("Audit timestamps extend outside exported camera support")
        exported = camera_at_times(episode["t"], episode["camera"], raw["t"][ids])
        masks = (
            read_npz(Path(s["object_observations"]) / identity / "masks.npz") if s.get("object_observations") else None
        )
        if masks is not None and not np.allclose(masks["t"], raw["t"], rtol=0, atol=1e-8):
            raise ValueError("Object mask and registered source timestamps differ")
        dest = output / identity
        dest.mkdir()
        tiles = []
        local_rows = []
        for j, i in enumerate(ids):
            image_path = root / f"capture/images/{i:06d}.jpg"
            frame_path = Path(s["inference"]) / identity / f"geometry/frames/{i:06d}.npz"
            frame = read_npz(frame_path)
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            if abs(float(frame["t"]) - float(raw["t"][i])) > 1e-8:
                raise ValueError("Source timestamps disagree")
            A = padded_transform(rgb.shape[1::-1], frame["rgb"].shape[1::-1])
            inverse = np.linalg.inv(A)
            K = inverse @ frame["intrinsics"]
            exclude = np.zeros(rgb.shape[:2], np.uint8)
            for box, visible in zip(frame["bbox"], frame["hand_mask"], strict=False):
                if visible:
                    xy = (np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ inverse.T)[:, :2].round().astype(int)
                    cv2.rectangle(exclude, tuple(xy[0]), tuple(xy[1]), 1, -1)
            boundary = None
            if masks is not None:
                mask = masks["masks"][i]
                if mask.shape != exclude.shape:
                    raise ValueError("Object mask and source RGB dimensions differ")
                exclude |= (mask | masks["human"][i]).astype(np.uint8)
                y, x = np.nonzero(mask)
                boundary = dict(
                    pixels=len(x),
                    touches_image_boundary=bool(
                        mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
                    ),
                    bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None,
                )
            points, pixels, views, eK, meta = match_map(rgb, K, fmap, reg, exclude.astype(bool))
            cameras = dict(
                photo_anchor=invW @ raw["photo_anchors"][i],
                registered=invW @ raw["camera"][i],
                exported=invW @ exported[j],
            )
            metrics = {}
            projections = {}
            for name, C in cameras.items():
                metrics[name], projections[name] = reprojection(points, pixels, C, eK, reg.validation_px)
            anchor_ok = bool(raw["anchor_valid"][i]) and consistent(metrics["photo_anchor"], reg)
            codes = []
            if len(points) < reg.min_matches:
                codes.append("insufficient_static_correspondences")
            elif not consistent(metrics["exported"], reg):
                codes.append("exported_camera_photo_reprojection_failed")
            if anchor_ok and not consistent(metrics["exported"], reg):
                codes.append("validated_photo_anchor_lost_after_correction")
            if boundary and boundary["touches_image_boundary"]:
                codes.append("object_silhouette_truncated")
            row = dict(
                episode=identity,
                split=video["split"],
                source_index=i,
                time_s=float(raw["t"][i]),
                source_image=str(image_path),
                source_image_sha256=sha256(image_path),
                source_npz_sha256=sha256(frame_path),
                original_photo_anchor_valid=bool(raw["anchor_valid"][i]),
                camera_status=str(raw["camera_status"][i]),
                metrics=metrics,
                object_image_evidence=boundary,
                issues=codes,
            )
            np.savez_compressed(
                dest / f"{i:06d}-correspondences.npz",
                points_photo=points,
                pixels=pixels,
                reference_views=views,
                K=eK,
                **cameras,
            )
            row["correspondences_sha256"] = sha256(dest / f"{i:06d}-correspondences.npz")
            # Green = stored photo anchor; red = exported camera on the same
            # reserved matches. Do not fit a new camera in a diagnostic stage.
            tile = cv2.resize(rgb, tuple(meta["evaluation_size"]))
            held = np.arange(len(points)) % 5 == 0
            for name, color in [("photo_anchor", (30, 220, 60)), ("exported", (250, 40, 40))]:
                uv = projections[name]
                for a, b in zip(pixels[held], uv[held], strict=False):
                    if np.isfinite(b).all() and abs(b).max() < 10000:
                        cv2.line(tile, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 1)
                        cv2.circle(tile, tuple(np.rint(b).astype(int)), 2, color, -1)
            picture = Image.fromarray(tile)
            picture.thumbnail((512, 288))
            canvas = Image.new("RGB", (512, 330), "#18222b")
            canvas.paste(picture, (0, 0))

            def display(name, *, metrics=metrics):
                v = metrics[name].get("held_median_px")
                return "n/a" if v is None else f"{v:.1f}px"

            ImageDraw.Draw(canvas).text(
                (5, 291),
                f"{identity} t={raw['t'][i]:.2f}s  photo={display('photo_anchor')} export={display('exported')}",
                fill="white",
            )
            ImageDraw.Draw(canvas).text(
                (5, 309), "green: photo anchor | red: exported camera | diagnostic", fill="white"
            )
            canvas.save(dest / f"{i:06d}.jpg", quality=94)
            row["image_sha256"] = sha256(dest / f"{i:06d}.jpg")
            tiles.append(canvas)
            rows.append(row)
            local_rows.append(row)
        sheet = Image.new("RGB", (1024, 330 * ((len(tiles) + 1) // 2)), "#18222b")
        for j, tile in enumerate(tiles):
            sheet.paste(tile, (j % 2 * 512, j // 2 * 330))
        sheet.save(dest / "comparison.jpg", quality=94)
        overview.extend(tiles[:2])
        episodes.append(
            dict(
                id=identity,
                samples=len(local_rows),
                lost_photo_anchors=sum(
                    "validated_photo_anchor_lost_after_correction" in r["issues"] for r in local_rows
                ),
            )
        )
        write_json(output / "progress.json", dict(episodes=episodes))
        print(episodes[-1], flush=True)
    sheet = Image.new("RGB", (1024, 330 * ((len(overview) + 1) // 2)), "#18222b")
    for j, tile in enumerate(overview):
        sheet.paste(tile, (j % 2 * 512, j // 2 * 330))
    sheet.save(output / "comparison.jpg", quality=94)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.camera_audit.v1",
            scene=str(base),
            reference=reference,
            episodes=episodes,
            rows=rows,
            automatic_gates_passed=False,
            audit_only=True,
            visual_review_required=False,
            issues=[
                dict(episode=r["episode"], source_index=r["source_index"], code=c) for r in rows for c in r["issues"]
            ],
            limitations=[
                "No camera or object pose was changed or fitted.",
                "Static correspondence consistency does not establish measured scale or complete scene geometry.",
                "Reserved matches use the deterministic every-fifth partition; this is not an unseen-video benchmark.",
                "Missing photo matches are insufficient evidence, not proof that a camera is wrong.",
            ],
        ),
    )


def fundamental(camera_a, camera_b, K_a, K_b):
    """Compute the fundamental matrix for a view pair."""
    relative = np.linalg.inv(camera_b) @ camera_a
    x, y, z = relative[:3, 3]
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    F = np.linalg.inv(K_b).T @ skew @ relative[:3, :3] @ np.linalg.inv(K_a)
    norm = np.linalg.norm(F)
    return F / norm if norm > 1e-12 else None


def epipolar_errors(points_a, points_b, F):
    """Measure image correspondence errors against epipolar lines."""
    if F is None:
        return np.full(len(points_a), np.nan)
    a = np.c_[points_a, np.ones(len(points_a))]
    b = np.c_[points_b, np.ones(len(points_b))]
    line_b = a @ F.T
    line_a = b @ F
    denominator = np.sqrt((line_b[:, :2] ** 2).sum(-1) + (line_a[:, :2] ** 2).sum(-1))
    return abs((b * line_b).sum(-1)) / np.maximum(denominator, 1e-12)


def static_matches(rgb_a, rgb_b, exclude_a, exclude_b, settings):
    """Mutual SIFT ratios, then independent forward/backward optical-flow support."""
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=int(settings["features"]))
    ka, da = sift.detectAndCompute(gray_a, (~exclude_a).astype("uint8") * 255)
    kb, db = sift.detectAndCompute(gray_b, (~exclude_b).astype("uint8") * 255)
    empty = np.empty((0, 2), np.float32)
    if da is None or db is None or min(len(da), len(db)) < 2:
        return empty, empty, dict(sift_mutual=0, flow_confirmed=0)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio(a, b):
        return {
            m.queryIdx: m.trainIdx
            for pair in matcher.knnMatch(a, b, k=2)
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < settings["ratio"] * n.distance
        }

    ab = ratio(da, db)
    ba = ratio(db, da)
    pairs = [(a, b) for a, b in ab.items() if ba.get(b) == a]
    if not pairs:
        return empty, empty, dict(sift_mutual=0, flow_confirmed=0)
    a = np.array([ka[i].pt for i, j in pairs], np.float32)
    b = np.array([kb[j].pt for i, j in pairs], np.float32)
    forward, ok_a, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, a[:, None], None, winSize=(21, 21), maxLevel=3)
    back, ok_b, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, forward, None, winSize=(21, 21), maxLevel=3)
    good = ok_a[:, 0].astype(bool) & ok_b[:, 0].astype(bool)
    good &= np.linalg.norm(back[:, 0] - a, axis=1) <= settings["flow_roundtrip_px"]
    good &= np.linalg.norm(forward[:, 0] - b, axis=1) <= settings["flow_match_px"]
    # SIFT can place multiple orientations at the same location; count tracks once.
    ids = np.flatnonzero(good)
    if len(ids):
        _, unique = np.unique(np.rint(a[ids]).astype(int), axis=0, return_index=True)
        ids = ids[np.sort(unique)]
    return a[ids], b[ids], dict(sift_mutual=len(pairs), flow_confirmed=len(ids))


def source_video_tracks(images, exclude_a, exclude_b, settings):
    """Track static corners through every decoded source frame, without pose fitting."""
    old_size = exclude_a.shape[::-1]
    size = images[0].shape[1::-1]
    excluded = cv2.resize((exclude_a | exclude_b).astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    points = cv2.goodFeaturesToTrack(
        gray[0],
        maxCorners=settings["features"],
        qualityLevel=0.01,
        minDistance=6,
        blockSize=7,
        mask=(~excluded).astype("uint8") * 255,
    )
    empty = np.empty((0, 2), np.float32)
    if points is None:
        return empty, empty, dict(initial_corners=0, flow_confirmed=0, source_frames=len(images))
    initial = points[:, 0].copy()
    current = initial.copy()
    ids = np.arange(len(initial))
    count = len(ids)
    for a, b in zip(gray, gray[1:], strict=False):
        if not len(ids):
            break
        forward, ok_a, _ = cv2.calcOpticalFlowPyrLK(a, b, current[:, None], None, winSize=(21, 21), maxLevel=3)
        back, ok_b, _ = cv2.calcOpticalFlowPyrLK(b, a, forward, None, winSize=(21, 21), maxLevel=3)
        value = forward[:, 0]
        rounded = np.rint(value).astype(int)
        valid = ok_a[:, 0].astype(bool) & ok_b[:, 0].astype(bool) & np.isfinite(value).all(1)
        valid &= np.linalg.norm(back[:, 0] - current, axis=1) <= settings["flow_roundtrip_px"]
        valid &= (rounded[:, 0] >= 0) & (rounded[:, 0] < size[0]) & (rounded[:, 1] >= 0) & (rounded[:, 1] < size[1])
        safe = np.clip(rounded, [0, 0], np.array(size) - 1)
        valid &= ~excluded[safe[:, 1], safe[:, 0]]
        current = value[valid]
        ids = ids[valid]
    # Report pixels in the original capture grid so gates remain identical when
    # decode resolution changes. Keep pixel centers, including the half offset.
    inverse = np.linalg.inv(resize_transform(old_size, size))

    def convert(p):
        return (np.c_[p, np.ones(len(p))] @ inverse.T)[:, :2]

    return (
        convert(initial[ids]),
        convert(current),
        dict(initial_corners=count, flow_confirmed=len(ids), source_frames=len(images)),
    )


def pairs_for(video, ids):
    """Select frame pairs for temporal checks."""
    pairs = video["camera_pairs"]
    if not pairs or len({tuple(p) for p in pairs}) != len(pairs):
        raise ValueError("Unique nonempty temporal pairs required")
    if any(len(p) != 2 or any(not isinstance(i, int) or i not in ids for i in p) or p[0] >= p[1] for p in pairs):
        raise ValueError("Each ordered pair must use two declared camera_samples")
    return pairs


def audit_temporal(request, output):
    """Evaluate temporal camera consistency."""
    cfg = read_json(request)
    s = cfg["camera_audit"]
    settings = s["temporal"]
    cv2.setNumThreads(int(s.get("threads", 2)))
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tiles = []
    base = Path(cfg["baseline_scene"])
    pair_count = sum(len(v["camera_pairs"]) for v in cfg["videos"])
    overview_indices = set(np.linspace(0, pair_count - 1, min(18, pair_count)).round().astype(int).tolist())
    for video in cfg["videos"]:
        identity = video["id"]
        root = Path(s["registration"]) / identity
        raw = read_npz(root / "registered.npz")
        ids = sample_indices(video, raw, s)
        pairs = pairs_for(video, ids)
        if ids != sorted(ids):
            raise ValueError("Temporal audit samples must be sorted")
        episode = read_npz(base / identity / "mjlab/episode.npz")
        cameras = camera_at_times(episode["t"], episode["camera"], raw["t"][ids])
        masks = read_npz(Path(s["object_observations"]) / identity / "masks.npz")
        if not np.allclose(masks["t"], raw["t"], rtol=0, atol=1e-8):
            raise ValueError("Source timestamps disagree")
        dest = output / identity
        dest.mkdir()
        frames = {}
        dense = None
        if settings.get("backend") == "source_video_flow":
            from ego_sim.motion.three_point import video_frames

            wanted = sorted(
                {j for ia, ib in pairs for j in range(int(raw["source_frame"][ia]), int(raw["source_frame"][ib]) + 1)}
            )
            dense = dict(video_frames(video["path"], wanted, maximum=settings["decode_max_size"]))
            if set(dense) != set(wanted):
                raise ValueError("Source video does not cover requested temporal tracks")
        for j, i in enumerate(ids):
            image_path = root / f"capture/images/{i:06d}.jpg"
            path = Path(s["inference"]) / identity / f"geometry/frames/{i:06d}.npz"
            frame = read_npz(path)
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            if abs(float(frame["t"]) - raw["t"][i]) > 1e-8:
                raise ValueError("Cached frame timestamp mismatch")
            inverse = np.linalg.inv(padded_transform(rgb.shape[1::-1], frame["rgb"].shape[1::-1]))
            exclude = (masks["masks"][i] | masks["human"][i]).astype("uint8")
            if exclude.shape != rgb.shape[:2]:
                raise ValueError("Source masks and source RGB grid differ")
            for box, valid in zip(frame["bbox"], frame["hand_mask"], strict=False):
                if valid:
                    xy = (np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ inverse.T)[:, :2].round().astype(int)
                    cv2.rectangle(exclude, tuple(xy[0]), tuple(xy[1]), 1, -1)
            radius = int(settings["mask_dilate_px"])
            exclude = cv2.dilate(exclude, np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
            frames[i] = dict(
                rgb=rgb,
                exclude=exclude,
                K=inverse @ frame["intrinsics"],
                exported=cameras[j],
                inferred=frame["camera_to_world"],
                source_image_sha256=sha256(image_path),
                source_geometry_sha256=sha256(path),
            )
        for ia, ib in pairs:
            a, b = frames[ia], frames[ib]
            if dense is None:
                pa, pb, match_report = static_matches(a["rgb"], b["rgb"], a["exclude"], b["exclude"], settings)
            else:
                ids = range(int(raw["source_frame"][ia]), int(raw["source_frame"][ib]) + 1)
                pa, pb, match_report = source_video_tracks(
                    [dense[i] for i in ids], a["exclude"], b["exclude"], settings
                )
                match_report.update(
                    source_frame_start=int(raw["source_frame"][ia]),
                    source_frame_end=int(raw["source_frame"][ib]),
                    source_video_sha256=sha256(video["path"]),
                    decode_max_size=settings["decode_max_size"],
                )
            reports = {}
            errors = {}
            matrices = {}
            for kind in ["inferred", "exported"]:
                F = fundamental(a[kind], b[kind], a["K"], b["K"])
                error = epipolar_errors(pa, pb, F)
                valid = np.isfinite(error)
                sufficient = bool(valid.sum() >= settings["min_matches"])
                fraction = float((error[valid] <= settings["epipolar_px"]).mean()) if valid.any() else None
                reports[kind] = dict(
                    matches=len(pa),
                    sufficient=sufficient,
                    degenerate=F is None,
                    median_px=float(np.median(error[valid])) if valid.any() else None,
                    p90_px=float(np.quantile(error[valid], 0.9)) if valid.any() else None,
                    fraction=fraction,
                    consistent=bool(sufficient and fraction >= settings["min_fraction"]),
                )
                errors[kind] = error
                matrices[kind] = np.zeros((3, 3)) if F is None else F
            name = f"{ia:06d}-{ib:06d}"
            np.savez_compressed(
                dest / (name + ".npz"),
                pixels_a=pa,
                pixels_b=pb,
                **{f"error_{k}": v for k, v in errors.items()},
                **{f"F_{k}": v for k, v in matrices.items()},
                K_a=a["K"],
                K_b=b["K"],
                camera_a=a["exported"],
                camera_b=b["exported"],
            )
            left = a["rgb"].copy()
            right = b["rgb"].copy()
            # Gray masks make it inspectable that hands and moving can were excluded.
            left[a["exclude"]] = (left[a["exclude"]] * 0.25).astype("uint8")
            right[b["exclude"]] = (right[b["exclude"]] * 0.25).astype("uint8")
            canvas = np.concatenate([left, right], axis=1)
            for k, (x, y) in enumerate(zip(pa, pb, strict=False)):
                color = (40, 230, 70) if errors["exported"][k] <= settings["epipolar_px"] else (255, 60, 40)
                cv2.line(
                    canvas, tuple(np.rint(x).astype(int)), tuple(np.rint(y + [left.shape[1], 0]).astype(int)), color, 1
                )
            picture = Image.fromarray(canvas)
            picture.thumbnail((1024, 288))
            tile = Image.new("RGB", (1024, 322), "#18232b")
            tile.paste(picture)
            ImageDraw.Draw(tile).text(
                (4, 291),
                (
                    f"{identity} {ia}->{ib} static tracks={len(pa)} "
                    f"| green: epipolar residual within {settings['epipolar_px']}px "
                    "| no fitting"
                ),
                fill="white",
            )
            tile.save(dest / (name + ".jpg"), quality=94)
            if len(rows) in overview_indices:
                tiles.append(tile)
            row = dict(
                episode=identity,
                split=video["split"],
                source_indices=[ia, ib],
                source_times_s=raw["t"][[ia, ib]].tolist(),
                source_sha256=[
                    {k: a[k] for k in ["source_image_sha256", "source_geometry_sha256"]},
                    {k: b[k] for k in ["source_image_sha256", "source_geometry_sha256"]},
                ],
                matches=match_report,
                metrics=reports,
                correspondences=str((dest / (name + ".npz")).resolve()),
                image=str((dest / (name + ".jpg")).resolve()),
                correspondences_sha256=sha256(dest / (name + ".npz")),
                image_sha256=sha256(dest / (name + ".jpg")),
            )
            rows.append(row)
            print(identity, ia, ib, reports, flush=True)
    sheet = Image.new("RGB", (1024, 322 * len(tiles)))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (0, i * 322))
    sheet.save(output / "comparison.jpg", quality=93)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.temporal_camera_audit.v1",
            scene=str(base),
            rows=rows,
            automatic_gates_passed=False,
            audit_only=True,
            visual_review_required=False,
            cameras_modified=False,
            poses_fitted=False,
            overview_indices=sorted(overview_indices),
            episodes=[dict(id=v["id"], pairs=sum(r["episode"] == v["id"] for r in rows)) for v in cfg["videos"]],
            issues=[
                dict(
                    episode=r["episode"],
                    indices=r["source_indices"],
                    code="camera_pair_inconsistent"
                    if r["metrics"]["exported"]["sufficient"]
                    else "insufficient_static_tracks",
                )
                for r in rows
                if not r["metrics"]["exported"]["consistent"]
            ],
            limitations=[
                (
                    "Epipolar consistency cannot certify metric scale, "
                    "depth, translation magnitude or absolute camera "
                    "accuracy."
                ),
                "Matching can fail on repeated textures, changing lighting or unmasked motion; inspect source matches.",
                "Neither camera estimation nor a new contact-fitting candidate was executed.",
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    audit(**vars(p.parse_args()))
