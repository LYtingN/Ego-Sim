"""Refine static camera tracks at fixed scale with grouped holdouts and independent review."""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256, write_json
from ego_sim.validation.camera import epipolar_errors, fundamental


def source_files(cfg):
    """Collect the calibrated image pairs and support observations."""
    s = cfg["motion"]["temporal_camera_refinement"]
    source = Path(s["registration"])
    audit = Path(s["evidence"])
    report = read_json(audit / "review.json")
    paths = {source / "registration.json", audit / "review.json"}
    selected = set(s["episodes"])
    if s.get("shared_focal"):
        paths.add(Path(s["shared_focal"]["metadata_evidence"]))
    if s.get("mode") == "joint_pose":
        from ego_sim.geometry.camera_fit import photo_sources

        paths.update(photo_sources(s))
    for video in cfg["videos"]:
        root = source / video["id"]
        paths.add(root / "registered.npz")
        paths.update((root / "capture/images").glob("*.jpg"))
    for row in report["rows"]:
        if row["episode"] not in selected:
            continue
        path = Path(row["correspondences"])
        if sha256(path) != row["correspondences_sha256"]:
            raise ValueError("Static track evidence changed")
        paths.add(path)
    return paths


def track_partition(pairs, every=5, link_px=2.0, seed=61):
    """Group matched corner tracks before assigning holdouts; matching may miss correspondences."""
    offsets = np.r_[0, np.cumsum([len(p["a"]) for p in pairs])]
    parent = np.arange(offsets[-1])

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for j, p in enumerate(pairs):
        for k, q in enumerate(pairs):
            if p["ib"] != q["ia"] or not len(p["b"]) or not len(q["a"]):
                continue
            dist, nearest = cKDTree(q["a"]).query(p["b"])
            reverse = cKDTree(p["b"]).query(q["a"])[1]
            for i in np.flatnonzero((dist <= link_px) & (reverse[nearest] == np.arange(len(dist)))):
                a, b = root(int(offsets[j] + i)), root(int(offsets[k] + nearest[i]))
                parent[max(a, b)] = min(a, b)
    groups = np.array([root(i) for i in range(len(parent))])
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    held_ids = unique[rng.permutation(len(unique))[: max(1, len(unique) // every)]]
    held = np.isin(groups, held_ids)
    return [(held[a:b], groups[a:b]) for a, b in zip(offsets[:-1], offsets[1:], strict=False)]


def corrected_cameras(seed, free, x):
    """Apply the estimated camera corrections."""
    result = seed.copy()
    result[free, :3, :3] = Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix() @ seed[free, :3, :3]
    return result


def signed_errors(a, b, F):
    """Compute signed projection discrepancies."""
    ah = np.c_[a, np.ones(len(a))]
    bh = np.c_[b, np.ones(len(b))]
    lb = ah @ F.T
    la = bh @ F
    return (bh * lb).sum(-1) / np.maximum(np.sqrt((lb[:, :2] ** 2).sum(-1) + (la[:, :2] ** 2).sum(-1)), 1e-12)


def support_visibility(C, K, evidence, dense):
    """Determine where the support is visible."""
    h, w = evidence["mask"].shape
    xyz = (dense - C[:3, 3]) @ C[:3, :3]
    uvz = xyz @ K.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 0.001)
    valid = (xyz[:, 2] > 0.02) & (uv[:, 0] > 3) & (uv[:, 0] < w - 4) & (uv[:, 1] > 8) & (uv[:, 1] < h - 9)
    xy = np.clip(np.rint(uv).astype(int), [0, 0], [w - 1, h - 1])
    return valid & ~evidence["occlusion"][xy[:, 1], xy[:, 0]]


def fit_orientations(seed, protected, pairs, settings, table_terms=()):
    """Sparse robust least squares; no translation or intrinsic degrees of freedom."""
    from ego_sim.geometry.support_registration import static_residual

    used = sorted({p[k] for p in pairs for k in ["ia", "ib"]})
    free = np.array([i for i in used if not protected[i]], int)
    if not len(free):
        raise ValueError("No unprotected cameras to refine")
    index = {int(frame): i for i, frame in enumerate(free)}
    # Constant-length residual blocks enable sparse finite differences.
    blocks = []
    dependencies = []
    for p in pairs:
        train = ~p["held"]
        a, b = p["a"][train], p["b"][train]
        if not len(a) or np.linalg.norm(seed[p["ia"], :3, 3] - seed[p["ib"], :3, 3]) < 1e-8:
            continue
        weight = np.sqrt(settings["pair_weight"] / len(a)) / settings["epipolar_px"]
        blocks.append(("pair", p, a, b, weight))
        dependencies.append(([p["ia"], p["ib"]], len(a)))
    for frame, polygons, K, evidence, dense in table_terms:
        n = len(dense) + len(evidence["points"])
        visibility = support_visibility(seed[frame], K, evidence, dense)
        blocks.append(
            (
                "table",
                frame,
                polygons,
                K,
                evidence,
                dense,
                visibility,
                np.sqrt(settings["table_weight"] / n) / settings["table_px"],
            )
        )
        dependencies.append(([frame], n))
    n_obs = sum(n for _, n in dependencies)
    dependencies.extend([([int(i)], 3) for i in free])
    temporal = [(i - 1, i, i + 1) for i in range(1, len(seed) - 1) if any(j in index for j in [i - 1, i, i + 1])]
    dependencies.extend([(ids, 3) for ids in temporal])
    pattern = lil_matrix((sum(n for _, n in dependencies), 3 * len(free)), dtype=int)
    offset = 0
    for ids, n in dependencies:
        for i in ids:
            if i in index:
                pattern[offset : offset + n, index[i] * 3 : index[i] * 3 + 3] = 1
        offset += n
    start = time.monotonic()
    best = [np.inf, np.zeros(3 * len(free))]
    calls = 0

    class TimeBudget(Exception):
        pass

    def residual(x):
        nonlocal calls
        calls += 1
        if time.monotonic() - start > settings["max_seconds"]:
            raise TimeBudget()
        C = corrected_cameras(seed, free, x)
        values = []
        for block in blocks:
            if block[0] == "pair":
                _, p, a, b, weight = block
                F = fundamental(C[p["ia"]], C[p["ib"]], p["Ka"], p["Kb"])
                values.append(signed_errors(a, b, F) * weight)
            else:
                _, i, polygons, K, e, dense, visibility, weight = block
                values.append(static_residual(polygons, C[i], K, e, dense, fixed_visibility=visibility) * weight)
        delta = np.zeros((len(seed), 3))
        delta[free] = x.reshape(-1, 3)
        values.append(x / settings["rotation_prior_rad"])
        values.extend([(delta[a] - 2 * delta[b] + delta[c]) / settings["temporal_prior_rad"] for a, b, c in temporal])
        result = np.concatenate(values)
        # Same robust cost as least_squares; timeout returns an evaluated iterate.
        cost = float(np.sum(2 * (np.sqrt(1 + result**2) - 1)))
        if cost < best[0]:
            best[:] = [cost, x.copy()]
        return result

    bound = settings["max_rotation_rad"] / np.sqrt(3)
    try:
        opt = least_squares(
            residual,
            np.zeros(3 * len(free)),
            jac_sparsity=pattern.tocsr(),
            bounds=(-bound, bound),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=settings["max_evaluations"],
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
        )
        x = opt.x
        status = opt.message
        evaluations = opt.nfev
        timed_out = False
    except TimeBudget:
        x = best[1]
        status = "Declared time budget reached; best evaluated iterate retained, not accepted"
        evaluations = None
        timed_out = True
    result = corrected_cameras(seed, free, x)
    assert np.array_equal(result[:, :3, 3], seed[:, :3, 3])
    assert np.array_equal(result[protected], seed[protected])
    return result, dict(
        status=str(status),
        evaluations=evaluations,
        residual_calls=calls,
        elapsed_s=time.monotonic() - start,
        timed_out=timed_out,
        observation_residuals=n_obs,
        max_rotation_rad=float(np.max(np.linalg.norm(x.reshape(-1, 3), axis=1))),
        centers_unchanged=True,
        photo_anchors_unchanged=True,
        intrinsics_unchanged=True,
    )


def pair_metrics(pairs, before, after, settings):
    """Summarize errors for one matched pair."""
    rows = []
    for p in pairs:
        row = dict(indices=[p["ia"], p["ib"]], held_count=int(p["held"].sum()), fit_count=int((~p["held"]).sum()))
        for name, C in [("before", before), ("after", after)]:
            Ka = p.get("Ka_after", p["Ka"]) if name == "after" else p["Ka"]
            Kb = p.get("Kb_after", p["Kb"]) if name == "after" else p["Kb"]
            error = epipolar_errors(p["a"], p["b"], fundamental(C[p["ia"]], C[p["ib"]], Ka, Kb))
            for partition, mask in [("fit", ~p["held"]), ("held", p["held"])]:
                e = error[mask]
                valid = np.isfinite(e)
                fraction = float(np.mean(valid & (e <= settings["epipolar_px"]))) if len(e) else 0.0
                row[name + "_" + partition] = dict(
                    median_px=float(np.median(e[valid])) if valid.any() else None,
                    fraction=fraction,
                    sufficient=bool(valid.sum() >= settings["min_matches"]),
                    consistent=bool(valid.sum() >= settings["min_matches"] and fraction >= settings["min_fraction"]),
                )
        rows.append(row)
    sufficient = [r for r in rows if r["after_held"]["sufficient"]]
    count = sum(r["after_held"]["consistent"] for r in sufficient)
    return rows, dict(
        pairs=len(rows),
        sufficient=len(sufficient),
        consistent=count,
        coverage=len(sufficient) / max(len(rows), 1),
        consistent_fraction=count / max(len(sufficient), 1),
        before_consistent=sum(r["before_held"]["consistent"] for r in sufficient),
    )


def load_pairs(report, identity):
    """Read the requested pairs of observations."""
    pairs = []
    for row in report["rows"]:
        if row["episode"] != identity:
            continue
        path = Path(row["correspondences"])
        if sha256(path) != row["correspondences_sha256"]:
            raise ValueError("Track data changed")
        d = read_npz(path)
        a, b = row["source_indices"]
        pairs.append(dict(ia=a, ib=b, a=d["pixels_a"], b=d["pixels_b"], Ka=d["K_a"], Kb=d["K_b"]))
    if not pairs:
        raise ValueError("No static track evidence for selected episode")
    return pairs


def register(cfg, inference, output):
    """Estimate camera corrections from paired evidence."""
    from ego_sim.geometry.support_registration import outline_samples, overlap, support_outline, table_evidence

    s = cfg["motion"]["temporal_camera_refinement"]
    cache = Path(s["registration"])
    report = read_json(cache / "registration.json")
    audit = read_json(Path(s["evidence"]) / "review.json")
    output.mkdir(parents=True, exist_ok=False)
    summary = []
    original_rows = {r["id"]: r for r in report["episodes"]}
    params = read_json(Path(cfg["baseline_scene"]) / "parameters.json")
    profile = cfg["motion"].get("static_surface_registration", {})
    support_enabled = bool(profile.get("enabled"))
    polygons = support_outline(params.get("assets", [])) if support_enabled else []
    dense = outline_samples(polygons) if support_enabled else []
    rows = []
    for video in cfg["videos"]:
        identity = video["id"]
        src = cache / identity
        dest = output / identity
        dest.mkdir()
        (dest / "capture").symlink_to((src / "capture").resolve(), target_is_directory=True)
        raw = read_npz(src / "registered.npz")
        row = dict(original_rows[identity])
        if identity not in s["episodes"]:
            (dest / "registered.npz").symlink_to((src / "registered.npz").resolve())
            rows.append(row)
            continue
        pairs = load_pairs(audit, identity)
        video_hash = sha256(video["path"])
        if s.get("shared_focal"):
            meta = read_json(s["shared_focal"]["metadata_evidence"])
            matched = [r for r in meta["rows"] if r["episode"] == identity]
            if len(matched) != 1 or matched[0]["source_sha256"] != video_hash:
                raise ValueError("Camera metadata does not match source video")
            if not any(r["key"].endswith("camera.lens_model") for r in matched[0]["metadata"]):
                raise ValueError("Shared-focal request requires source lens provenance")
        for proof in [r for r in audit["rows"] if r["episode"] == identity]:
            if not np.allclose(raw["t"][proof["source_indices"]], proof["source_times_s"], atol=1e-8, rtol=0):
                raise ValueError("Static track timestamps do not match registration")
            if proof["matches"]["source_video_sha256"] != video_hash:
                raise ValueError("Static tracks belong to a different video")
        partitions = track_partition(pairs, s["heldout_every"], s["track_link_px"], s["split_seed"])
        for p, (held, groups) in zip(pairs, partitions, strict=False):
            p.update(held=held, groups=groups)
        used = sorted({p[k] for p in pairs for k in ["ia", "ib"]})
        terms = []
        evidence = {}
        for i in used:
            frame = read_npz(inference / identity / f"geometry/frames/{i:06d}.npz")
            if abs(float(frame["t"]) - raw["t"][i]) > 1e-8:
                raise ValueError("Camera and image timestamp mismatch")
            if not support_enabled:
                continue
            try:
                e = table_evidence(frame["rgb"], frame.get("pts3d_camera"), profile)
            except ValueError:
                continue
            evidence[i] = (frame["intrinsics"], e)
            if i % s["support_heldout_every"] != s["support_heldout_offset"] and not raw["anchor_valid"][i]:
                terms.append((i, polygons, frame["intrinsics"], e, dense))
        photos = []
        protected = raw["anchor_valid"]
        if s.get("mode") == "joint_pose":
            from ego_sim.geometry.camera_fit import fit, load_photos, separate_modalities

            photos = load_photos(s, identity, raw, np.asarray(params["world_from_photo"]))
            separate_modalities(pairs, photos, s["track_link_px"])
            camera, protected, optimization = fit(
                raw["camera"], raw["anchor_valid"], pairs, photos, s, terms, raw["intrinsics"]
            )
        else:
            camera, optimization = fit_orientations(raw["camera"], protected, pairs, s, terms)
        refined_K = raw["intrinsics"]
        if s.get("shared_focal"):
            from ego_sim.geometry.camera_model import observation_intrinsics, shared_intrinsics

            refined_K = shared_intrinsics(raw["intrinsics"], optimization["shared_focal"]["focal_model_px"])
            for p in pairs:
                for key, index in [("Ka", p["ia"]), ("Kb", p["ib"])]:
                    p[key + "_after"] = observation_intrinsics(p[key], raw["intrinsics"][index], refined_K[index])
            for p in photos:
                p["K_after"] = observation_intrinsics(p["K"], raw["intrinsics"][p["index"]], refined_K[p["index"]])
        checks = []
        for i, (K, e) in evidence.items():
            checks.append(
                dict(
                    index=i,
                    held_out=i % s["support_heldout_every"] == s["support_heldout_offset"],
                    before_iou=overlap(polygons, raw["camera"][i], K, e),
                    iou=overlap(polygons, camera[i], refined_K[i], e),
                )
            )
        metrics, pair_summary = pair_metrics(pairs, raw["camera"], camera, s)
        bundle = dict(
            camera_before=raw["camera"],
            camera_after=camera,
            t=raw["t"],
            protected=protected,
            source_anchor_valid=raw["anchor_valid"],
            intrinsics_before=raw["intrinsics"],
            intrinsics_after=refined_K,
        )
        if photos:
            bundle["photo_indices"] = np.array([p["index"] for p in photos])
            for j, p in enumerate(photos):
                for key in ["points", "pixels", "K", "held", "fit"]:
                    bundle[f"photo_{j}_{key}"] = p[key]
                if "K_after" in p:
                    bundle[f"photo_{j}_K_after"] = p["K_after"]
        for j, p in enumerate(pairs):
            for key in ["a", "b", "Ka", "Kb", "held", "groups"]:
                bundle[f"pair_{j}_{key}"] = p[key]
            for key in ["Ka_after", "Kb_after"]:
                if key in p:
                    bundle[f"pair_{j}_{key}"] = p[key]
        bundle["pair_indices"] = np.array([[p["ia"], p["ib"]] for p in pairs])
        np.savez_compressed(dest / "temporal-camera.npz", **bundle)
        # Preserve original MANO observations. With a changed K, only translate
        # the derived hand seed to retain the observed wrist pixel and depth.
        corrected = dict(raw)
        corrected["camera"] = camera
        if s.get("shared_focal"):
            from ego_sim.geometry.camera_model import preserve_wrist_projection

            corrected.update(
                source_intrinsics=raw["intrinsics"],
                intrinsics=refined_K,
                source_hands_camera=raw["hands_camera"],
                intrinsics_refined=True,
                hands_camera=preserve_wrist_projection(raw["hands_camera"], raw["intrinsics"], refined_K),
            )
        if photos:
            corrected["source_camera_status"] = raw["camera_status"]
            corrected["camera_status"] = raw["camera_status"].astype("U40")
            corrected["camera_status"][[i for i in used if not protected[i]]] = "unverified_temporal_candidate"
            row["unverified_camera_frames"] = int(np.sum(corrected["camera_status"] == "unverified_temporal_candidate"))
        corrected["hands_raw"] = (
            np.einsum("tij,thkj->thki", camera[:, :3, :3], corrected["hands_camera"] * raw["hand_scale"])
            + camera[:, None, None, :3, 3]
        )
        corrected["hands_raw"][~raw["hand_valid"]] = np.nan
        np.savez_compressed(dest / "registered.npz", **corrected)
        (dest / "source-registered.npz").symlink_to((src / "registered.npz").resolve())
        row.update(static_checks=checks, temporal_camera_refined=True)
        rows.append(row)
        summary.append(
            dict(
                id=identity,
                split=video["split"],
                optimization=optimization,
                summary=pair_summary,
                pairs=metrics,
                support=checks,
                support_enabled=support_enabled,
                unsupported_source_indices=sorted(set(range(len(camera))) - set(used)),
                source_registration_sha256=sha256(src / "registered.npz"),
            )
        )
        print(identity, pair_summary, optimization, flush=True)
    report.update(episodes=rows, status="complete", temporal_camera_refinement=True)
    write_json(output / "registration.json", report)
    write_json(
        output / "temporal-camera-report.json",
        dict(
            episodes=summary,
            settings=s,
            scope=(
                "Bounded camera proposal with optional shared focal "
                "estimate; world scale fixed; independent review "
                "required."
            ),
            source_evidence_sha256=sha256(Path(s["evidence"]) / "review.json"),
        ),
    )


def review_episode(registration, identity, settings, cfg=None):
    """Recompute from saved corrected poses, not optimizer-reported residuals."""
    d = read_npz(registration / identity / "temporal-camera.npz")
    pairs = []
    for j, (a, b) in enumerate(d["pair_indices"]):
        pairs.append(
            dict(
                ia=int(a), ib=int(b), **{key: d[f"pair_{j}_{key}"] for key in ["a", "b", "Ka", "Kb", "held", "groups"]}
            )
        )
        for key in ["Ka_after", "Kb_after"]:
            if f"pair_{j}_{key}" in d:
                pairs[-1][key] = d[f"pair_{j}_{key}"]
    rows, summary = pair_metrics(pairs, d["camera_before"], d["camera_after"], settings)
    checks = next(r for r in read_json(registration / "temporal-camera-report.json")["episodes"] if r["id"] == identity)
    support_enabled = checks.get("support_enabled", True)
    support = [r for r in checks["support"] if r["held_out"]]
    if cfg is not None and support_enabled:
        # Recompute held support from frozen images/geometry rather than trusting
        # a fit-stage score. No held support frame is used by the optimizer.
        from ego_sim.geometry.support_registration import overlap, support_outline, table_evidence

        polygons = support_outline(read_json(Path(cfg["baseline_scene"]) / "parameters.json")["assets"])
        support = []
        for i in np.unique(d["pair_indices"]):
            if i % settings["support_heldout_every"] != settings["support_heldout_offset"]:
                continue
            frame = read_npz(Path(cfg["motion"]["cached_inference"]) / identity / f"geometry/frames/{i:06d}.npz")
            try:
                e = table_evidence(
                    frame["rgb"], frame.get("pts3d_camera"), cfg["motion"]["static_surface_registration"]
                )
            except ValueError:
                continue
            support.append(
                dict(
                    index=int(i),
                    before_iou=overlap(polygons, d["camera_before"][i], frame["intrinsics"], e),
                    iou=overlap(
                        polygons,
                        d["camera_after"][i],
                        d.get("intrinsics_after", np.tile(frame["intrinsics"], (len(d["t"]), 1, 1)))[i],
                        e,
                    ),
                )
            )
    regression = max([r["before_iou"] - r["iou"] for r in support], default=1.0) if support_enabled else None
    support_passed = not support_enabled or bool(support) and regression <= settings["max_support_regression"]
    preserved = bool(
        np.array_equal(d["camera_before"][d["protected"]], d["camera_after"][d["protected"]])
        and np.array_equal(d["camera_before"][:, :3, 3], d["camera_after"][:, :3, 3])
    )
    joint = None
    geometry_passed = preserved
    if settings.get("mode") == "joint_pose":
        from ego_sim.geometry.camera_fit import validate

        photos = [
            dict(index=int(i), **{key: d[f"photo_{j}_{key}"] for key in ["points", "pixels", "K", "held", "fit"]})
            for j, i in enumerate(d["photo_indices"])
        ]
        for j, p in enumerate(photos):
            if f"photo_{j}_K_after" in d:
                p["K_after"] = d[f"photo_{j}_K_after"]
        joint = validate(
            d["camera_before"], d["camera_after"], d["protected"], pairs, photos, d["source_anchor_valid"], settings
        )
        geometry_passed = joint["automatic_checks_passed"]
    fit_groups = {int(g) for p in pairs for g in p["groups"][~p["held"]]}
    held_groups = {int(g) for p in pairs for g in p["groups"][p["held"]]}
    split_valid = not bool(fit_groups & held_groups)
    exported = read_npz(registration / identity / "registered.npz")
    export_matches = bool(np.array_equal(exported["camera"], d["camera_after"]))
    calibration_check = None
    if settings.get("shared_focal"):
        beforeK, afterK = d["intrinsics_before"], d["intrinsics_after"]
        f = float(np.median(afterK[:, 0, 0]))
        ratio = f / np.median(beforeK[:, 0, 0])
        lo, hi = settings["shared_focal"]["relative_bounds"]
        original = read_npz(registration / identity / "source-registered.npz")
        source_preserved = bool(
            np.array_equal(exported["source_intrinsics"], original["intrinsics"])
            and np.array_equal(exported["source_hands_camera"], original["hands_camera"], equal_nan=True)
        )
        calibration_passed = bool(
            source_preserved
            and np.array_equal(exported["intrinsics"], afterK)
            and np.ptp(afterK[:, 0, 0]) < 1e-9
            and lo - 1e-8 <= ratio <= hi + 1e-8
        )
        calibration_check = dict(
            passed=calibration_passed,
            focal_model_px=f,
            relative_factor=float(ratio),
            source_observations_preserved=source_preserved,
            measured=False,
        )
        geometry_passed = geometry_passed and calibration_passed
    passed = bool(
        summary["coverage"] >= settings["min_pair_coverage"]
        and summary["consistent_fraction"] >= settings["min_consistent_pairs"]
        and support_passed
        and geometry_passed
        and split_valid
        and export_matches
    )
    return dict(
        summary,
        automatic_checks_passed=passed,
        pairs=rows,
        max_held_support_regression=regression,
        fixed_camera_centers_and_photo_anchors=preserved,
        joint_pose_check=joint,
        calibration_check=calibration_check,
        held_support=support,
        support_enabled=support_enabled,
        track_groups_disjoint=split_valid,
        export_matches_candidate=export_matches,
        unsupported_source_indices=checks["unsupported_source_indices"],
        limitations=[
            "Intrinsics and approximate photo-map geometry remain estimates; lens/crop model may be incomplete.",
            "Repeated texture, imperfect motion masks and unmatched track identities can contaminate both partitions.",
            "Epipolar residual does not measure depth, world scale or absolute pose accuracy.",
        ],
    )


def render_comparison(demo, registration, identity, output):
    """Native scene viewed from before/after cameras, excluding moving entities."""
    from dataclasses import replace

    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from PIL import Image, ImageDraw

    from ego_sim.perception.texture import padded_transform
    from ego_sim.viewer.rendering import update_camera

    bundle = read_npz(registration / identity / "temporal-camera.npz")
    raw = read_npz(registration / identity / "registered.npz")
    available = np.unique(bundle["pair_indices"])
    picks = available[np.unique(np.linspace(0, len(available) - 1, 6).round().astype(int))]
    sheet = Image.new("RGB", (1152, 250 * len(picks)), "#18232b")
    model = demo.sim.mj_model
    groups = model.geom_group.copy()
    renderer = None
    try:
        for g in range(model.ngeom):
            name = model.body(int(model.geom_bodyid[g])).name or ""
            if name.startswith(("object/", "left", "right", "head")):
                model.geom_group[g] = 4
        view = replace(demo.env.cfg.viewer, width=384, height=216, geom_group=(1, 1, 1, 1, 0, 1), site_group=(0,) * 6)
        renderer = OffscreenRenderer(model, view, demo.scene)
        renderer.initialize()
        for row, i in enumerate(picks):
            rgb = Image.open(registration / identity / f"capture/images/{i:06d}.jpg").convert("RGB")
            sheet.paste(rgb.resize((384, 216)), (0, row * 250))
            for col, key in [(1, "camera_before"), (2, "camera_after")]:
                field = "intrinsics_before" if col == 1 else "intrinsics_after"
                K = (
                    np.linalg.inv(padded_transform(rgb.size, raw["image_size"]))
                    @ bundle.get(field, raw["intrinsics"])[i]
                )
                update_camera(renderer, dict(intrinsics_per_frame=[K], image_size=rgb.size), 0)
                demo.set_camera(bundle[key][i])
                demo.sim.forward()
                renderer.update(demo.sim.data, camera="head/ego")
                sheet.paste(Image.fromarray(renderer.render()), (col * 384, row * 250))
            ImageDraw.Draw(sheet).text(
                (5, row * 250 + 219),
                f"{identity} {raw['t'][i]:.3f}s | RGB / baseline camera / camera proposal | static scene only",
                fill="white",
            )
        sheet.save(output, quality=94)
    finally:
        if renderer is not None:
            renderer.close()
        model.geom_group[:] = groups
    return sheet
