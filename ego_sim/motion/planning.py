"""Plan scene-constrained task paths; keep source observations separate from motion priors."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp


def smooth_step(value):
    """Evaluate a clamped smooth transition."""
    x = np.clip(value, 0.0, 1.0)
    return np.clip(x**3 * (10.0 - 15.0 * x + 6.0 * x * x), 0.0, 1.0)


def ramp(times, interval):
    """Evaluate a transition over a time interval."""
    lo, hi = interval
    if hi < lo:
        raise ValueError("Ordered event brackets required")
    return (np.asarray(times) >= lo).astype(float) if hi == lo else smooth_step((np.asarray(times) - lo) / (hi - lo))


def align_up(quaternion, axis, up):
    """Align the specified local axis with world up."""
    rotation = Rotation.from_quat(quaternion, scalar_first=True)
    direction = rotation.apply(axis)
    cross = np.cross(direction, up)
    sine = float(np.linalg.norm(cross))
    cosine = float(direction @ up)
    if sine > 1e-10:
        rotation = Rotation.from_rotvec(cross / sine * np.arctan2(sine, cosine)) * rotation
    elif cosine < 0:
        perpendicular = np.eye(3)[np.argmin(abs(up))]
        perpendicular -= up * (perpendicular @ up)
        rotation = Rotation.from_rotvec(perpendicular / np.linalg.norm(perpendicular) * np.pi) * rotation
    return rotation


def upper_envelope(required, times, width_s, weight=None):
    """Dilate before Gaussian smoothing so the planned lift dominates every required sample."""
    required = np.asarray(required, float)
    times = np.asarray(times, float)
    if (
        required.shape != times.shape
        or len(times) < 2
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(required).all()
        or np.any(required < 0)
        or width_s <= 0
    ):
        raise ValueError("Nonnegative lift and increasing sample times required")
    weight = np.ones_like(required) if weight is None else np.asarray(weight, float)
    if weight.shape != required.shape or np.any((weight < 0) | (weight > 1)) or not np.isfinite(weight).all():
        raise ValueError("Finite phase weight in [0,1] required")
    supported = weight > 1e-10
    if np.any((required > 1e-8) & ~supported):
        raise ValueError("A fixed phase has an unresolved collision")
    scaled = np.zeros_like(required)
    scaled[supported] = required[supported] / weight[supported]
    radius = max(1, int(np.ceil(width_s / float(np.median(np.diff(times))))))
    dilated = maximum_filter1d(scaled, 2 * radius + 1, mode="nearest")
    result = gaussian_filter1d(dilated, radius / 3.0, radius=radius, mode="nearest") * weight
    return np.maximum(result, required)


def geom_vertices(model, data, geom):
    """World convex mesh vertices or a conservative primitive box."""
    import mujoco

    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        count = int(model.mesh_vertnum[mesh])
        vertices = model.mesh_vert[start : start + count].astype(float)
    elif kind in {
        mujoco.mjtGeom.mjGEOM_BOX,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
    }:
        half = size.copy()
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            half[:] = size[0]
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            half = np.array([size[0], size[0], size[1]])
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = np.array([size[0], size[0], size[1] + size[0]])
        vertices = np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1] for c in [-1, 1]]) * half
    else:
        raise ValueError("A finite convex collision mesh or supported primitive is required")
    return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def separated_on_axes(a, b, axes):
    """A strict separating projection proves disjointness; overlap proves nothing."""
    pa = np.asarray(a) @ axes
    pb = np.asarray(b) @ axes
    return bool(np.any(np.maximum(pa.min(0) - pb.max(0), pb.min(0) - pa.max(0)) > 1e-7))


def geom_penetration(model, data, a, b):
    """Measure penetration between native geoms."""
    import mujoco

    depth = max(0.0, -float(mujoco.mj_geomDistance(model, data, a, b, 0.05, None)))
    if depth:
        # Some CCD versions report a negative distance for separated thin
        # convex meshes. Reject it only with a geometric separation proof.
        # Bounding vertices for primitives are conservative, never an inset.
        axes = np.c_[np.eye(3), data.geom_xmat[a].reshape(3, 3), data.geom_xmat[b].reshape(3, 3)]
        if separated_on_axes(geom_vertices(model, data, a), geom_vertices(model, data, b), axes):
            return 0.0
    return depth


class SupportPatch:
    """Represent the horizontal extent of a supporting surface."""

    def __init__(self, vertices, up=None, horizontal=None):
        up = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, float)
        horizontal = np.eye(3)[:, :2] if horizontal is None else horizontal
        vertices = np.asarray(vertices, float)
        heights = vertices @ up
        self.height = float(heights.max())
        top = vertices[heights > self.height - 1e-5] @ horizontal
        if len(top) < 3:
            raise ValueError("Declared support needs a horizontal top face")
        hull = ConvexHull(top)
        self.vertices = top[hull.vertices]
        self.equations = hull.equations

    def overlaps(self, xy, radius):
        return bool(np.all(self.equations[:, :2] @ xy + self.equations[:, 2] <= radius))

    def inside(self, xy, radius):
        normals = self.equations[:, :2]
        upper = -self.equations[:, 2] - radius
        if np.all(normals @ xy <= upper):
            return np.asarray(xy).copy()
        result = minimize(
            lambda p: float(np.sum((p - xy) ** 2)),
            self.vertices.mean(0),
            jac=lambda p: 2 * (p - xy),
            constraints=[LinearConstraint(normals, -np.inf, upper)],
            method="SLSQP",
            options=dict(ftol=1e-12, maxiter=100),
        )
        if not result.success or np.any(normals @ result.x > upper + 1e-7):
            raise ValueError("Object footprint does not fit on the declared support")
        return result.x


class NativeClearance:
    """Query scene clearance using the native collision model."""

    def __init__(self, model, data, side, settings):
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = data.qpos
        gravity = np.asarray(model.opt.gravity, float)
        if np.linalg.norm(gravity) < 1e-8:
            raise ValueError("Support planning requires a declared gravity direction")
        self.up = -gravity / np.linalg.norm(gravity)
        x = np.eye(3)[np.argmin(abs(self.up))]
        x = x - self.up * (x @ self.up)
        x /= np.linalg.norm(x)
        self.horizontal = np.stack([x, np.cross(self.up, x)], axis=1)
        self.data.mocap_pos[:] = data.mocap_pos
        self.data.mocap_quat[:] = data.mocap_quat
        self.object_geoms = [
            g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("object/") and model.geom_contype[g]
        ]
        self.static = [
            g
            for g in range(model.ngeom)
            if any((model.geom(g).name or "").startswith(p) for p in settings["collision_geom_prefixes"])
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        if not self.object_geoms or not self.static:
            raise ValueError("Native object and scene collision geometry required")
        body = int(model.geom_bodyid[self.object_geoms[0]])
        joint = int(model.body_jntadr[body])
        self.object_q = int(model.jnt_qposadr[joint])
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("A free reference object pose is required")
        marker = model.body(f"{side}_0/tracker")
        self.mocap = int(marker.mocapid[0])
        self.marker_geom = int(marker.geomadr[0])
        self.point_radius = float(model.geom_size[self.marker_geom, 0])
        self.data.qpos[self.object_q : self.object_q + 7] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_kinematics(model, self.data)
        self.object_vertices = np.concatenate([geom_vertices(model, self.data, g) for g in self.object_geoms])
        self.single_convex_mesh = (
            len(self.object_geoms) == 1 and model.geom_type[self.object_geoms[0]] == mujoco.mjtGeom.mjGEOM_MESH
        )
        self.supports = {
            name: SupportPatch(geom_vertices(model, self.data, model.geom(name).id), self.up, self.horizontal)
            for name in settings["planning"]["support_geom_names"]
        }

    def rest(self, position, quaternion, support, axis, clearance):
        rotation = align_up(quaternion, axis, self.up)
        points = rotation.apply(self.object_vertices)
        bottom = points @ self.up
        # A handle may overhang a coaster; only the supporting bottom footprint
        # must fit, while every collider still participates in penetration checks.
        footprint = points[bottom <= bottom.min() + 1e-5] @ self.horizontal
        radius = float(np.linalg.norm(footprint, axis=1).max())
        patch = self.supports[support]
        p = np.asarray(position, float).copy()
        xy = p @ self.horizontal
        xy = patch.inside(xy, radius + clearance)
        height = patch.height - float((points @ self.up).min()) + clearance
        p = self.horizontal @ xy + self.up * height
        return p, rotation.as_quat(scalar_first=True)

    def penetration(self, position, quaternion, kind):
        import mujoco

        if kind == "object":
            self.data.qpos[self.object_q : self.object_q + 7] = np.r_[position, quaternion]
            geoms = self.object_geoms
        elif kind == "task":
            self.data.mocap_pos[self.mocap] = position
            geoms = [self.marker_geom]
        else:
            raise ValueError("Unknown task-space geometry")
        mujoco.mj_kinematics(self.model, self.data)
        return max([0.0] + [geom_penetration(self.model, self.data, a, b) for a in geoms for b in self.static])

    def required_lift(self, positions, quaternions, kind, clearance, max_lift, minimum_lift=None):
        positions = np.asarray(positions, float)
        out = np.zeros(len(positions))
        failed = []
        minimum_lift = np.zeros(len(positions)) if minimum_lift is None else np.asarray(minimum_lift, float)
        for i, (p, q) in enumerate(zip(positions, quaternions, strict=False)):
            points = (
                Rotation.from_quat(q, scalar_first=True).apply(self.object_vertices)
                if kind == "object"
                else np.array([-self.up * self.point_radius])
            )
            radius = (
                float(np.linalg.norm(points @ self.horizontal, axis=1).max()) if kind == "object" else self.point_radius
            )
            minimum = float((points @ self.up).min())
            height = float(p @ self.up + minimum_lift[i])
            for patch in self.supports.values():
                if patch.overlaps(p @ self.horizontal, radius):
                    height = max(height, patch.height - minimum + clearance)
            candidate = p + self.up * (height - p @ self.up)
            for _ in range(16):
                penetration = self.penetration(candidate, q, kind)
                if penetration <= clearance * 0.1:
                    break
                candidate += self.up * max(clearance, penetration + clearance)
            lift = max(0.0, float((candidate - p) @ self.up))
            out[i] = min(lift, max_lift) if lift > 1e-8 else 0.0
            if lift > max_lift + 1e-9 or self.penetration(p + self.up * out[i], q, kind) > clearance:
                failed.append(i)
        return out, failed


def filled_hand(reference, settings):
    """Plan finite idle motion, with a separate mask for every missing source."""
    from ego_sim.motion.task import PoseCurve

    t = reference["source_time_s"]
    side = int(reference["acting_side"])
    hand = reference["human_joints"][:, side]
    xyz = np.mean(hand[:, settings["grasp_center_joints"]], axis=1)
    quat = reference["palm_quat_wxyz"][:, side]
    valid = (
        reference["wrist_valid"][:, side]
        & reference["palm_valid"][:, side]
        & np.isfinite(xyz).all(1)
        & np.isfinite(quat).all(1)
    )
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        raise ValueError("At least two source-supported hand poses required for idle planning")
    p = np.column_stack([np.interp(t, t[ids], xyz[ids, k]) for k in range(3)])
    q = Slerp(t[ids], Rotation.from_quat(quat[ids], scalar_first=True))(np.clip(t, t[ids[0]], t[ids[-1]])).as_quat(
        scalar_first=True
    )
    return PoseCurve(t, p, q, np.ones(len(t), bool), settings["max_gap_s"], settings["hand_smooth_window"])


def anchor_samples(curve, reference, event, phase, contact_span, mode):
    """Choose observed-support knots; keep the legacy contact boundary sampling intact."""
    times = reference["source_time_s"]
    span = contact_span
    fallback = None
    if mode == "untouched":
        intervals = {k: v["time_interval_s"] for k, v in event["events"].items()}
        extent = event.get("source_interval_s", [times[0], times[-1]])
        if phase == "place" and intervals.get("release") is None:
            fallback = "release_unobserved"
        else:
            span = (
                [extent[0], intervals["first_contact"][0]] if phase == "pick" else [intervals["release"][1], extent[1]]
            )
            use = reference["object_valid"] & (times >= span[0]) & (times <= span[1])
            query = times[use]
            p, q, valid = curve.object.sample(query)
            if valid.any():
                return query[valid], p[valid], q[valid], span, int(valid.sum()), 0, None
            fallback = "no_valid_untouched_samples"
        span = contact_span
    use = reference["object_valid"] & (times >= span[0]) & (times <= span[1])
    query = np.unique(np.r_[span, times[use]])
    p, q, valid = curve.object.sample(query)
    if not valid.all():
        raise ValueError("A source-supported stationary contact interval is required for " + phase)
    return query, p, q, span, int(use.sum()), int(len(query) - use.sum()), fallback


def anchor_provenance(reference, times):
    """Count inherited support only when both source brackets have constrained rest states."""
    source = reference.get("source_t")
    states = reference.get("source_object_state")
    counts = dict(support_constrained_samples=0, interpolated_samples=0, other_samples=0)
    if source is None or states is None:
        counts["other_samples"] = len(times)
        return counts
    constrained = {"stationary_multiview_fit", "inferred_stationary_gap"}
    for t in times:
        right = min(int(np.searchsorted(source, t)), len(source) - 1)
        left = max(0, right - 1)
        if abs(source[right] - t) < 1e-10:
            left = right
        labels = {str(states[left]), str(states[right])}
        if labels <= constrained:
            counts["support_constrained_samples"] += 1
        elif left != right or "interpolated" in labels:
            counts["interpolated_samples"] += 1
        else:
            counts["other_samples"] += 1
    return counts


def project_anchor_samples(geometry, positions, quaternions, cameras, camera_valid, support, axis, clearance):
    """Project each origin along its camera ray; apply footprint limits later to the median."""
    projected = []
    fallbacks = []
    for p, q, c, valid in zip(positions, quaternions, cameras, camera_valid, strict=False):
        points = align_up(q, axis, geometry.up).apply(geometry.object_vertices)
        height = geometry.supports[support].height - float((points @ geometry.up).min()) + clearance
        reason = None
        direction = p - c
        denominator = float(direction @ geometry.up)
        if not valid or not np.isfinite(c).all():
            reason = "camera_invalid"
        elif abs(denominator) <= 1e-10 * max(1.0, float(np.linalg.norm(direction))):
            reason = "ray_parallel_to_support"
        else:
            scale = (height - float(c @ geometry.up)) / denominator
            if not np.isfinite(scale) or scale <= 0:
                reason = "intersection_behind_camera"
        projected.append(p + geometry.up * (height - p @ geometry.up) if reason else c + scale * direction)
        fallbacks.append(reason)
    return np.asarray(projected), fallbacks


def bearing_anchor(geometry, positions, cameras, reasons, rest):
    """Fit one supported centre to the source sightlines, in metres.

    Minimise the sum of transverse distances, so a near-horizontal ray
    constrains its cross-track direction without dominating the range.
    """
    good = np.array([reason is None for reason in reasons])
    origins = cameras[good]
    if len(origins) < 2:
        raise ValueError("Support fit needs multiple valid camera rays")
    rays = positions[good] - origins
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    plane = geometry.horizontal
    project = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    a = project @ plane
    b = np.einsum("nij,nj->ni", project, origins - rest)
    xy = np.zeros(2)
    for _ in range(100):
        residual = np.linalg.norm(a @ xy - b, axis=1)
        w = 1 / np.sqrt(np.maximum(residual, 1e-9))
        update, _, rank, _ = np.linalg.lstsq(
            (a * w[:, None, None]).reshape(-1, 2), (b * w[:, None]).ravel(), rcond=None
        )
        if rank < 2:
            raise ValueError("Camera rays do not constrain the support plane")
        delta = np.linalg.norm(update - xy)
        xy = update
        if delta < 1e-9:
            break
    centre = rest + plane @ xy
    if np.any(np.sum((centre - origins) * rays, axis=1) <= 0):
        raise ValueError("Support fit is behind a source camera")
    return centre


def ray_chord_grasp(curve, reference, settings, geometry):
    """Infer a task point from visible directions, never update measured hand positions.

    A pinch midpoint can lie inside a convex body. Its depth along a camera
    ray is unknown, so use the centre of the intersected chord as a prior.
    A convex hull across distinct colliders could invent material in a gap.
    """
    if not geometry.single_convex_mesh:
        raise ValueError("Ray chord grasp requires a single convex mesh collider")
    side = int(reference["acting_side"])
    centres = reference["human_joints"][:, side][:, settings["grasp_center_joints"]].mean(axis=1)
    cameras = reference["camera_pos"]
    use = (
        reference["contact_certain"]
        & reference["object_valid"]
        & reference["camera_valid"]
        & reference["wrist_valid"][:, side]
        & reference["palm_valid"][:, side]
        & np.isfinite(centres).all(1)
        & np.isfinite(cameras).all(1)
    )
    times = reference["source_time_s"][use]
    if not len(times):
        raise ValueError("No valid camera and hand support for ray chord grasp")
    p, q, valid = curve.object.sample(times)
    if not valid.all():
        raise ValueError("Missing planned pose for ray chord grasp")
    inverse = Rotation.from_quat(q, scalar_first=True).inv()
    origins = inverse.apply(cameras[use] - p)
    directions = inverse.apply(centres[use] - cameras[use])
    planes = ConvexHull(geometry.object_vertices).equations
    normals = planes[:, :3]
    points = []
    hits = []
    shifts = []
    misses = []
    for t, o, d in zip(times, origins, directions, strict=False):
        depth = float(np.linalg.norm(d))
        bounds = -(normals @ o + planes[:, 3])
        if depth <= 1e-10 or np.all(bounds >= 0):
            misses.append(float(t))
            continue
        d = d / depth
        rates = normals @ d
        enter = rates < -1e-10
        leave = rates > 1e-10
        near = np.max(bounds[enter] / rates[enter], initial=0.0)
        far = np.min(bounds[leave] / rates[leave], initial=np.inf)
        if not np.isfinite(far) or far <= near or np.any(bounds[~(enter | leave)] < 0):
            misses.append(float(t))
            continue
        mid = (near + far) / 2
        points.append(o + mid * d)
        hits.append(float(t))
        shifts.append(float(mid - depth))
    if len(points) < 2:
        raise ValueError("Insufficient intersecting camera rays for ray chord grasp")
    # Weiszfeld updates are convex combinations, keeping the estimate inside
    # the collider without clamping a rejected observation to its boundary.
    points = np.asarray(points)
    centre = points.mean(0)
    for _ in range(100):
        weights = 1 / np.maximum(np.linalg.norm(points - centre, axis=1), 1e-10)
        updated = np.average(points, axis=0, weights=weights)
        delta = np.linalg.norm(updated - centre)
        centre = updated
        if delta < 1e-9:
            break
    residual = np.linalg.norm(points - centre, axis=1)
    return centre, dict(
        method="ray_chord",
        scope="planned task prior only, resampled contact knots",
        raw_offset_m=curve.object_to_task.tolist(),
        offset_m=centre.tolist(),
        eligible_samples=len(times),
        intersecting_samples=len(points),
        hit_times_s=hits,
        miss_times_s=misses,
        chord_midpoints_local_m=points.tolist(),
        signed_depth_shifts_m=shifts,
        residual_median_m=float(np.median(residual)),
        residual_p90_m=float(np.quantile(residual, 0.9)),
    )


def plan(curve, times, reference, event, settings, geometry, evidence=None):
    """Plan a task trajectory subject to support, contact and clearance constraints."""
    from ego_sim.motion.task import PoseCurve

    cfg = settings["planning"]
    t = np.asarray(times, float)
    source = curve.sample(t)
    intervals = {k: v["time_interval_s"] for k, v in event["events"].items()}
    if any(intervals.get(k) is None for k in ["first_contact", "lift_off", "set_down"]):
        raise ValueError("Support-path planning requires observed pickup and set-down events")
    if ("visual_guidance" in cfg) != (evidence is not None):
        raise ValueError("Visual planning evidence and request must agree")
    anchors = []
    end_contact = intervals["release"][0] if intervals["release"] else event["source_interval_s"][1]
    for key, span, support in [
        ("pick", [intervals["first_contact"][1], intervals["lift_off"][0]], cfg["pick_support_geom"]),
        ("place", [intervals["set_down"][1], end_contact], cfg["place_support_geom"]),
    ]:
        mode = cfg.get("anchor_source", "contact")
        projection = cfg.get("support_projection", "vertical")
        anchor_t, anchor_p, anchor_q, span, count, boundaries, fallback = anchor_samples(
            curve, reference, event, key, span, mode
        )
        p = np.median(anchor_p, axis=0)
        q = Rotation.from_quat(anchor_q, scalar_first=True).mean().as_quat(scalar_first=True)
        projected = p
        projection_fallbacks = []
        if projection in ("camera_ray", "bearing_fit"):
            from ego_sim.motion.task import resample_supported

            cameras, valid = resample_supported(
                reference["source_time_s"],
                reference["camera_pos"],
                reference["camera_valid"],
                anchor_t,
                settings["max_gap_s"],
            )
            samples, projection_fallbacks = project_anchor_samples(
                geometry, anchor_p, anchor_q, cameras, valid, support, cfg["rest_object_axis"], cfg["clearance_m"]
            )
            projected = np.median(samples, axis=0)
            if projection == "bearing_fit":
                rest, _ = geometry.rest(projected, q, support, cfg["rest_object_axis"], cfg["clearance_m"])
                projected = bearing_anchor(geometry, anchor_p, cameras, projection_fallbacks, rest)
        xyz, quat = geometry.rest(projected, q, support, cfg["rest_object_axis"], cfg["clearance_m"])
        if evidence is not None:
            from ego_sim.motion.visual_guidance import support_prior

            if mode != "untouched" or fallback:
                raise ValueError("Visual support planning requires an untouched interval")
            if cfg["visual_guidance"].get("support_fit") == "static_interval":
                from ego_sim.motion.visual_guidance import static_interval_fit

                static_span = [t[0], intervals["lift_off"][0]] if key == "pick" else [intervals["set_down"][1], t[-1]]
                refined, quat, visual = static_interval_fit(
                    evidence, static_span, xyz, quat, geometry, support, cfg["rest_object_axis"], cfg["clearance_m"]
                )
            else:
                refined, visual = support_prior(evidence, span, xyz, quat, geometry)
            xyz, quat = geometry.rest(refined, quat, support, cfg["rest_object_axis"], cfg["clearance_m"])
            visual["support_edge_adjustment_m"] = float(np.linalg.norm(xyz - refined))
        anchors.append(
            dict(
                phase=key,
                source_position=p.tolist(),
                source_quaternion=q.tolist(),
                position=xyz.tolist(),
                quaternion=quat.tolist(),
                support_geom=support,
                source_samples=count,
                interpolated_boundary_samples=boundaries,
                translation_correction_m=float(np.linalg.norm(xyz - p)),
            )
        )
        if mode != "contact" or projection != "vertical":
            bottom = float(
                (Rotation.from_quat(quat, scalar_first=True).apply(geometry.object_vertices) @ geometry.up).min()
            )
            anchors[-1].update(
                anchor_source=mode,
                anchor_fallback=fallback,
                source_interval_s=list(span),
                sample_times_s=anchor_t.tolist(),
                sample_count=len(anchor_t),
                sample_provenance=anchor_provenance(reference, anchor_t),
                provenance_rule="both bracketing source states constrained, otherwise interpolated or other",
                max_sample_deviation_m=float(np.linalg.norm(anchor_p - p, axis=1).max()),
                support_projection=projection,
                projection_fallbacks=[
                    dict(time_s=float(t), reason=reason)
                    for t, reason in zip(anchor_t, projection_fallbacks, strict=False)
                    if reason
                ],
                projected_median_position=projected.tolist(),
                post_projection_adjustment_m=float(np.linalg.norm(xyz - projected)),
                support_gap_m=float(xyz @ geometry.up + bottom - geometry.supports[support].height),
                penetration_m=geometry.penetration(xyz, quat, "object"),
            )
            if projection == "bearing_fit":
                anchors[-1]["fitted_position"] = anchors[-1].pop("projected_median_position")
                anchors[-1]["excluded_ray_samples"] = anchors[-1].pop("projection_fallbacks")
            if evidence is not None:
                anchors[-1]["visual_guidance"] = visual
    start, end = anchors
    lift = ramp(t, intervals["lift_off"])
    down = ramp(t, intervals["set_down"])
    moving = lift * (1 - down)
    p = source["object_position"].copy()
    q = source["object_quat_wxyz"].copy()
    missing = ~source["object_valid"]
    if np.any(missing & (moving > 1e-10)):
        raise ValueError("Missing moving-object observations cannot become a stationary planning prior")
    if cfg.get("upright_carry", False):
        for i in np.flatnonzero(~missing):
            q[i] = align_up(q[i], cfg["rest_object_axis"], geometry.up).as_quat(scalar_first=True)
    p[lift <= 1e-10] = start["position"]
    q[lift <= 1e-10] = start["quaternion"]
    p[down >= 1.0 - 1e-10] = end["position"]
    q[down >= 1.0 - 1e-10] = end["quaternion"]
    for weight, anchor in [(1 - lift, start), (down, end)]:
        use = (weight > 0) & (weight < 1)
        p[use] = (1 - weight[use, None]) * p[use] + weight[use, None] * np.asarray(anchor["position"])
        if use.any():
            rotation = Rotation.from_quat(q[use], scalar_first=True)
            delta = (Rotation.from_quat(anchor["quaternion"], scalar_first=True) * rotation.inv()).as_rotvec()
            q[use] = (Rotation.from_rotvec(delta * weight[use, None]) * rotation).as_quat(scalar_first=True)
    if evidence is not None:
        from ego_sim.motion.visual_guidance import carry_prior

        poses = PoseCurve(t, p, q, np.ones(len(t), bool), settings["max_gap_s"])
        shifts, carry = carry_prior(evidence, poses, t, moving, settings["max_gap_s"])
        p += shifts
    underside = (
        np.einsum("nij,vj->nvi", Rotation.from_quat(q, scalar_first=True).as_matrix(), geometry.object_vertices)
        @ geometry.up
    ).min(1)
    heights = [geometry.supports[a["support_geom"]].height for a in anchors]
    support_height = (1 - lift) * heights[0] + moving * max(heights) + down * heights[1]
    minimum_lift = np.maximum(
        0.0, support_height - underside + cfg["clearance_m"] + moving * cfg["airborne_clearance_m"] - p @ geometry.up
    )
    object_lift, object_failed = geometry.required_lift(
        p, q, "object", cfg["clearance_m"], cfg["max_object_lift_m"], minimum_lift
    )
    object_lift = upper_envelope(object_lift, t, cfg["smoothing_window_s"], moving)
    object_budget = bool(np.max(object_lift) <= cfg["max_object_lift_m"] + 1e-9)
    p += np.minimum(object_lift, cfg["max_object_lift_m"])[:, None] * geometry.up
    curve.object = PoseCurve(t, p, q, np.ones(len(t), bool), settings["max_gap_s"])
    curve.hand = filled_hand(reference, settings)
    grasp = None
    if cfg.get("grasp_center_source", "hand") == "ray_chord":
        curve.object_to_task, grasp = ray_chord_grasp(curve, reference, settings, geometry)
    result = curve.sample(t)
    task_lift, task_failed = geometry.required_lift(
        result["task_position"], result["task_quat_wxyz"], "task", cfg["clearance_m"], cfg["max_task_lift_m"]
    )
    task_lift = upper_envelope(task_lift, t, cfg["smoothing_window_s"], 1 - result["contact_weight"])
    task_budget = bool(np.max(task_lift) <= cfg["max_task_lift_m"] + 1e-9)
    result["task_position"] += np.minimum(task_lift, cfg["max_task_lift_m"])[:, None] * geometry.up
    result["planned_wrist_position"] = result["task_position"] - Rotation.from_quat(
        result["task_quat_wxyz"], scalar_first=True
    ).apply(curve.wrist_to_task)
    result.update(
        source_hand_supported=source["source_hand_supported"],
        source_object_supported=source["object_valid"],
        task_inferred_from_object=(~source["source_hand_supported"]) & (result["contact_weight"] > 0),
        source_task_position=source["task_position"],
        source_object_position=source["object_position"],
        source_object_quat_wxyz=source["object_quat_wxyz"],
        object_static_prior=moving < 1e-10,
        object_inferred_from_static_phase=missing,
        task_idle_inferred=~source["source_hand_supported"],
        object_vertical_correction_m=object_lift,
        task_vertical_correction_m=task_lift,
    )
    report = dict(
        anchors=anchors,
        object_projection_budget_passed=object_budget and not object_failed,
        task_projection_budget_passed=task_budget and not task_failed,
        max_object_lift_m=float(object_lift.max()),
        max_task_lift_m=float(task_lift.max()),
        object_projection_failed_frames=object_failed,
        task_projection_failed_frames=task_failed,
        source_observations_modified=False,
        upright_carry_prior=bool(cfg.get("upright_carry", False)),
        planning_priors=[
            "object stationary before lift and after set-down",
            "upright object on declared horizontal support",
            "positive object clearance during labelled airborne interval",
            "idle task poses held or connected through unobserved hand intervals",
            "smoothed upward geometric clearance correction",
        ],
        dynamics_steps=0,
    )
    if grasp is not None:
        report["grasp_center"] = grasp
        report["planning_priors"].append("geometric median of camera ray chord midpoints in the planned collider")
    if evidence is not None:
        report["visual_guidance"] = dict(
            eligible=evidence["eligible"],
            excluded=evidence["excluded"],
            visible=len(evidence["views"]),
            minimum_iou=evidence["minimum"],
            carry=carry,
        )
        report["planning_priors"].append("training silhouette alignment on support or transverse to the source camera")
    return result, report
