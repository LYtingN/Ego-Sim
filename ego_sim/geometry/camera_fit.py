"""Fit camera SE(3) and optional shared focal length with fixed geometry and independent holdouts."""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, read_npz, sha256


def photo_sources(settings):
    """Resolve source photographs for calibration."""
    root = Path(settings["photo_evidence"])
    report = read_json(root / "review.json")
    paths = {root / "review.json", Path(report["scene"]) / "parameters.json"}
    for row in report["rows"]:
        if row["episode"] not in settings["episodes"]:
            continue
        path = root / row["episode"] / f"{row['source_index']:06d}-correspondences.npz"
        if sha256(path) != row["correspondences_sha256"]:
            raise ValueError("Photo correspondence evidence changed")
        paths.add(path)
    return paths


def load_photos(settings, identity, raw, world_from_photo):
    """Read photographs and their camera priors."""
    root = Path(settings["photo_evidence"])
    report = read_json(root / "review.json")
    result = []
    original_W = np.asarray(read_json(Path(report["scene"]) / "parameters.json")["world_from_photo"])
    if not np.allclose(original_W, world_from_photo, rtol=0, atol=1e-10):
        raise ValueError("Photo map world frame changed")
    for row in report["rows"]:
        if row["episode"] != identity:
            continue
        i = row["source_index"]
        path = root / identity / f"{i:06d}-correspondences.npz"
        if sha256(path) != row["correspondences_sha256"]:
            raise ValueError("Photo correspondence evidence changed")
        if abs(raw["t"][i] - row["time_s"]) > 1e-8:
            raise ValueError("Photo and camera timestamps differ")
        d = read_npz(path)
        points = d["points_photo"] @ world_from_photo[:3, :3].T + world_from_photo[:3, 3]
        if not np.allclose(world_from_photo @ d["registered"], raw["camera"][i], atol=1e-8, rtol=0):
            raise ValueError("Photo evidence belongs to different camera seeds")
        held = np.arange(len(points)) % 5 == 0  # Preserve the upstream reserved set.
        result.append(dict(index=i, points=points, pixels=d["pixels"], K=d["K"], held=held))
    if not result:
        raise ValueError("Joint pose refinement requires frozen photo evidence")
    return result


def separate_modalities(pairs, photos, link_px):
    """Reserve linked pixels across both evidence types, not just within video."""

    def convert(p, Kfrom, Kto):
        q = np.c_[p, np.ones(len(p))] @ (Kto @ np.linalg.inv(Kfrom)).T
        return q[:, :2] / q[:, 2:]

    held_groups = {int(g) for p in pairs for g in p["groups"][p["held"]]}
    for photo in photos:
        for p in pairs:
            for index, pixels, K in [(p["ia"], p["a"], p["Ka"]), (p["ib"], p["b"], p["Kb"])]:
                if index != photo["index"] or not len(pixels) or not photo["held"].any():
                    continue
                reserved = convert(photo["pixels"][photo["held"]], photo["K"], K)
                near = cKDTree(reserved).query(pixels)[0] <= link_px
                held_groups.update(map(int, p["groups"][near]))
    for p in pairs:
        p["held"] = np.isin(p["groups"], list(held_groups))
    for photo in photos:
        photo["fit"] = ~photo["held"].copy()
        for p in pairs:
            for index, pixels, K in [(p["ia"], p["a"], p["Ka"]), (p["ib"], p["b"], p["Kb"])]:
                if index != photo["index"] or not p["held"].any():
                    continue
                reserved = convert(pixels[p["held"]], K, photo["K"])
                photo["fit"] &= cKDTree(reserved).query(photo["pixels"])[0] > link_px


def projection_residual(C, points, pixels, K):
    """Evaluate projected landmark residuals."""
    local = (points - C[:3, 3]) @ C[:3, :3]
    q = local @ K.T
    # Positive depth is separately checked in independent validation.
    return q[:, :2] / np.maximum(q[:, 2:], 0.01) - pixels


def poses(seed, free, x):
    """Convert camera parameters to pose matrices."""
    delta = x.reshape(-1, 6)
    result = seed.copy()
    result[free, :3, :3] = Rotation.from_rotvec(delta[:, :3]).as_matrix() @ seed[free, :3, :3]
    result[free, :3, 3] += delta[:, 3:]
    return result


def fit(seed, anchor_valid, pairs, photos, settings, table_terms, intrinsics=None):
    """Estimate camera poses from declared observations."""
    from ego_sim.geometry.camera_consistency import signed_errors, support_visibility
    from ego_sim.geometry.camera_model import feasible_pose_scale, observation_intrinsics, shared_intrinsics
    from ego_sim.geometry.support_registration import static_residual
    from ego_sim.validation.camera import fundamental

    shared = settings.get("shared_focal")
    calibrating = bool(shared)
    if calibrating and intrinsics is None:
        raise ValueError("Shared focal fitting requires original model intrinsics")
    source_K = np.asarray(intrinsics, float) if calibrating else None
    focal_seed = float(np.median(source_K[:, 0, 0])) if calibrating else None
    used = sorted({p[k] for p in pairs for k in ["ia", "ib"]})
    # Fix the earliest already registered anchor to retain the world gauge.
    # Gauge selection does not consult the new held-out residuals.
    anchors = [p["index"] for p in photos if anchor_valid[p["index"]] and p["fit"].sum() >= settings["min_photo_fit"]]
    if not anchors:
        raise ValueError("No supported world gauge")
    gauge = min(anchors)
    protected = np.zeros(len(seed), bool)
    protected[gauge] = True
    free = np.array([i for i in used if i != gauge])
    index = {int(i): j for j, i in enumerate(free)}
    blocks = []
    dependencies = []
    for p in pairs:
        a, b = p["a"][~p["held"]], p["b"][~p["held"]]
        baseline = np.linalg.norm(seed[p["ia"], :3, 3] - seed[p["ib"], :3, 3])
        if not len(a) or baseline < 1e-8:
            continue
        blocks.append(("pair", p, a, b, np.sqrt(settings["pair_weight"] / len(a)) / settings["epipolar_px"], baseline))
        dependencies.append(([p["ia"], p["ib"]], len(a) + 1))
    for p in photos:
        mask = p["fit"]
        # Robust loss handles mismatches; the held set is never trimmed by error.
        blocks.append(
            (
                "photo",
                p,
                p["points"][mask],
                p["pixels"][mask],
                np.sqrt(settings["photo_weight"] / max(2 * mask.sum(), 1)) / settings["photo_px"],
            )
        )
        dependencies.append(([p["index"]], 2 * int(mask.sum())))
    for i, polys, K, e, dense in table_terms:
        n = len(dense) + len(e["points"])
        visible = support_visibility(seed[i], K, e, dense)
        blocks.append(
            ("table", i, polys, K, e, dense, visible, np.sqrt(settings["table_weight"] / n) / settings["table_px"])
        )
        dependencies.append(([i], n))
    observations = sum(n for _, n in dependencies)
    dependencies.extend([([int(i)], 6) for i in free])
    triples = [(i - 1, i, i + 1) for i in range(1, len(seed) - 1) if any(j in index for j in [i - 1, i, i + 1])]
    dependencies.extend([(ids, 6) for ids in triples])
    pose_size = 6 * len(free)
    variable_count = pose_size + int(calibrating)
    pattern = lil_matrix((sum(n for _, n in dependencies) + int(calibrating), variable_count), dtype=int)
    offset = 0
    for ids, n in dependencies:
        for i in ids:
            if i in index:
                pattern[offset : offset + n, index[i] * 6 : index[i] * 6 + 6] = 1
        offset += n
    if calibrating:
        pattern[:observations, -1] = 1
        pattern[-1, -1] = 1
    prior = np.r_[np.full(3, settings["rotation_prior_rad"]), np.full(3, settings["translation_prior_m"])]
    temporal = np.r_[np.full(3, settings["temporal_prior_rad"]), np.full(3, settings["temporal_translation_prior_m"])]
    bound = np.tile(
        np.r_[np.full(3, settings["max_rotation_rad"]), np.full(3, settings["max_translation_m"])], (len(free), 1)
    ) / np.sqrt(3)
    bound[anchor_valid[free], :3] = settings["anchor_max_rotation_rad"] / np.sqrt(3)
    bound[anchor_valid[free], 3:] = settings["anchor_max_translation_m"] / np.sqrt(3)
    lower = -bound.ravel()
    upper = bound.ravel()
    if calibrating:
        lower = np.r_[lower, np.log(shared["relative_bounds"][0])]
        upper = np.r_[upper, np.log(shared["relative_bounds"][1])]
    start = time.monotonic()
    best = [np.inf, np.zeros(variable_count)]
    calls = 0

    class TimeBudget(Exception):
        pass

    def residual(x):
        nonlocal calls
        calls += 1
        if time.monotonic() - start > settings["max_seconds"]:
            raise TimeBudget()
        C = poses(seed, free, x[:pose_size])
        values = []
        calibrated = shared_intrinsics(source_K, focal_seed * np.exp(x[-1])) if calibrating else None

        def Kfor(K, i):
            return observation_intrinsics(K, source_K[i], calibrated[i]) if calibrating else K

        for block in blocks:
            if block[0] == "pair":
                _, p, a, b, weight, baseline = block
                F = fundamental(C[p["ia"]], C[p["ib"]], Kfor(p["Ka"], p["ia"]), Kfor(p["Kb"], p["ib"]))
                values.append((signed_errors(a, b, F) if F is not None else np.full(len(a), 100.0)) * weight)
                length = np.linalg.norm(C[p["ia"], :3, 3] - C[p["ib"], :3, 3])
                values.append(
                    np.array(
                        [max(0.0, settings["min_baseline_ratio"] - length / baseline) * settings["baseline_weight"]]
                    )
                )
            elif block[0] == "photo":
                _, p, points, pixels, weight = block
                values.append(
                    (projection_residual(C[p["index"]], points, pixels, Kfor(p["K"], p["index"])) * weight).ravel()
                )
            else:
                _, i, polys, K, e, dense, visible, weight = block
                values.append(static_residual(polys, C[i], Kfor(K, i), e, dense, fixed_visibility=visible) * weight)
        delta = np.zeros((len(seed), 6))
        delta[free] = x[:pose_size].reshape(-1, 6)
        values.append((delta[free] / prior).ravel())
        values.extend([(delta[a] - 2 * delta[b] + delta[c]) / temporal for a, b, c in triples])
        if calibrating:
            values.append(np.array([x[-1] / shared["log_prior_sigma"]]))
        result = np.concatenate(values)
        cost = float(np.sum(2 * (np.sqrt(1 + result**2) - 1)))
        if cost < best[0]:
            best[:] = [cost, x.copy()]
        return result

    try:
        opt = least_squares(
            residual,
            np.zeros(variable_count),
            jac_sparsity=pattern.tocsr(),
            bounds=(lower, upper),
            loss="soft_l1",
            max_nfev=settings["max_evaluations"],
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
        )
        x = opt.x
        status = opt.message
        timed_out = False
        evaluations = opt.nfev
    except TimeBudget:
        x = best[1]
        status = "Declared time budget reached; best evaluated iterate retained, not accepted"
        timed_out = True
        evaluations = None
    C = poses(seed, free, x[:pose_size])
    feasible_scale = 1.0
    if settings.get("enforce_baseline_feasibility"):
        feasible_scale = feasible_pose_scale(seed, C, pairs, settings["min_baseline_ratio"])
        x[:pose_size] *= feasible_scale
        C = poses(seed, free, x[:pose_size])
    delta = x[:pose_size].reshape(-1, 6)
    return (
        C,
        protected,
        dict(
            status=str(status),
            timed_out=timed_out,
            evaluations=evaluations,
            residual_calls=calls,
            elapsed_s=time.monotonic() - start,
            observation_residuals=observations,
            world_gauge_index=gauge,
            world_gauge_preserved=bool(np.array_equal(C[gauge], seed[gauge])),
            intrinsics_unchanged=not calibrating,
            feasible_pose_scale=feasible_scale,
            shared_focal=dict(
                focal_model_px=float(focal_seed * np.exp(x[-1])),
                source_median_model_px=focal_seed,
                relative_factor=float(np.exp(x[-1])),
                measured=False,
            )
            if calibrating
            else None,
            max_rotation_rad=float(np.linalg.norm(delta[:, :3], axis=1).max()),
            max_translation_m=float(np.linalg.norm(delta[:, 3:], axis=1).max()),
        ),
    )


def validate(before, after, protected, pairs, photos, anchor_valid, s):
    """Measure alignment on the validation observations."""
    rows = []
    for p in photos:
        row = dict(index=p["index"], held_count=int(p["held"].sum()))
        for name, C in [("before", before), ("after", after)]:
            mask = p["held"]
            local = (p["points"][mask] - C[p["index"], :3, 3]) @ C[p["index"], :3, :3]
            K = p.get("K_after", p["K"]) if name == "after" else p["K"]
            e = np.linalg.norm(projection_residual(C[p["index"]], p["points"][mask], p["pixels"][mask], K), axis=1)
            row[name] = dict(
                median_px=float(np.median(e)) if len(e) else None,
                fraction=float(np.mean((e <= s["photo_validation_px"]) & (local[:, 2] > 0.01))) if len(e) else 0.0,
            )
        a, b = row["after"], row["before"]
        row["passed"] = bool(
            row["held_count"] >= s["min_photo_held"]
            and a["fraction"] >= s["photo_min_fraction"]
            and a["fraction"] >= b["fraction"] - s["photo_fraction_regression"]
            and a["median_px"] <= b["median_px"] + s["photo_median_regression_px"]
        )
        rows.append(row)
    shift = np.linalg.norm(after[:, :3, 3] - before[:, :3, 3], axis=1)
    angle = Rotation.from_matrix(after[:, :3, :3] @ before[:, :3, :3].transpose(0, 2, 1)).magnitude()
    ratios = []
    for p in pairs:
        a, b = p["ia"], p["ib"]
        distance = np.linalg.norm(before[a, :3, 3] - before[b, :3, 3])
        if distance > 1e-8:
            ratios.append(float(np.linalg.norm(after[a, :3, 3] - after[b, :3, 3]) / distance))
    bounds = bool(
        np.all(shift <= s["max_translation_m"] + 1e-8)
        and np.all(angle <= s["max_rotation_rad"] + 1e-8)
        and np.all(shift[anchor_valid] <= s["anchor_max_translation_m"] + 1e-8)
        and np.all(angle[anchor_valid] <= s["anchor_max_rotation_rad"] + 1e-8)
    )
    gauge = bool(protected.any() and np.array_equal(after[protected], before[protected]))
    baseline = bool(ratios and min(ratios) >= s["min_baseline_ratio"] - 1e-4)
    return dict(
        photos=rows,
        photo_checks_passed=bool(rows and all(r["passed"] for r in rows)),
        world_gauge_preserved=gauge,
        bounded_corrections=bounds,
        min_baseline_ratio=min(ratios) if ratios else None,
        baseline_preserved=baseline,
        max_translation_m=float(shift.max()),
        max_rotation_rad=float(angle.max()),
        automatic_checks_passed=bool(rows and all(r["passed"] for r in rows) and gauge and bounds and baseline),
    )
