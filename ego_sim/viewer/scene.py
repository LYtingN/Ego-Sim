"""The mjlab scene used for both capture replay and interactive rigid-body dynamics."""

from functools import partial

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import SceneCfg
from scipy.spatial.transform import Rotation

FINGERTIPS = (4, 8, 12, 16, 20)


PARK = (0.0, 0.0, 10.0)


def pose_vector(matrix):
    """Convert a transform to a position and scalar-first quaternion."""
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True)
    return np.r_[matrix[:3, 3], quat]


def hinged_spec(obj):
    """Build a prop with a constrained hinge joint."""
    spec = prop_spec(obj, fixed=True, top_rgb=np.zeros((256, 256, 3), np.uint8))
    spec.compiler.degree = False
    h = obj["hinge"]
    spec.body("rigid").add_joint(
        name="hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        pos=h["pivot"],
        axis=h["axis"],
        limited=True,
        range=h["range_rad"],
        damping=0.05,
    )
    return spec


def prop_spec(obj, top_rgb, fixed=False):
    """Build native visual and collision geometry for a prop."""
    if obj["shape"] == "none":
        # Background-only scenes use a geometry-free compatibility body. It
        # represents no reconstructed object and cannot make contact.
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="empty", mass=1.0, inertia=[1.0, 1.0, 1.0], gravcomp=1.0)
        body.add_freejoint(name="free")
        return spec
    if obj["shape"] == "mesh":
        from ego_sim.geometry.collision import mesh_spec

        return mesh_spec(obj, fixed)
    if obj["shape"] not in ("box", "cylinder"):
        raise ValueError(f"Unsupported rigid asset type: {obj['shape']}")
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="rigid")
    if not fixed:
        body.add_freejoint(name="free")
    hx, hy, hz = np.array(obj["size_m"]) / 2
    if obj["shape"] == "cylinder":
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        rim = np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        rim = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    # Closed convex prism gives Warp multiple contacts on a flat support.
    n = len(rim)
    vertices = [[x * hx, y * hy, z] for z in (hz, -hz) for x, y in rim]
    faces = [(0, i, i + 1) for i in range(1, n - 1)]
    uv_faces = list(faces)
    faces.extend((n, n + i + 1, n + i) for i in range(1, n - 1))
    for i in range(n):
        j = (i + 1) % n
        faces.extend([(i, i + n, j), (j, i + n, j + n)])
    uv_faces.extend([(n, n, n)] * (len(faces) - len(uv_faces)))
    uv = np.vstack([((rim / 2 + 0.5) * 239 + 8) / 255, [0, 0]])
    triangles = np.asarray(vertices)[np.asarray(faces)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    spec.add_mesh(
        name="shape",
        uservert=triangles.ravel(),
        userface=np.arange(len(faces) * 3),
        usertexcoord=uv[np.asarray(uv_faces)].ravel(),
        userfacetexcoord=np.arange(len(faces) * 3),
        usernormal=np.repeat(normals, 3, axis=0).ravel(),
        userfacenormal=np.arange(len(faces) * 3),
    )
    spec.add_texture(
        name="appearance",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=top_rgb.shape[1],
        height=top_rgb.shape[0],
        nchannel=3,
        data=top_rgb[::-1].ravel(),
    )
    material = spec.add_material(name="surface", specular=0.05, shininess=0.05)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "appearance"
    body.add_geom(
        name="collider",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="shape",
        material="surface",
        mass=obj["mass_kg"],
        friction=[obj["friction"], 0.005, 0.0001],
        contype=6 if fixed else 1,
        conaffinity=1 if fixed else (3 if obj.get("trajectory") else 2),
        group=5 if fixed or obj.get("trajectory") else 1,
        solref=obj.get("solref", (0.004, 1)),
        solimp=(0.95, 0.99, 0.001, 0.5, 2),
    )
    return spec


def marker_spec(kind, rgba, camera_mount=None, fovy=45.0, intrinsics=None, image_size=None):
    """Build a marker with an optional mounted camera."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="tracker", mocap=True)
    if kind == "head":
        if intrinsics is None:
            calibration = {"fovy": fovy}
        else:
            width, height = map(int, image_size)
            K = np.asarray(intrinsics)
            if abs(K[0, 1]) > 1e-6:
                raise ValueError("Rectify camera skew before rendering in MuJoCo")
            calibration = {
                "resolution": [width, height],
                "sensor_size": [width, height],
                "focal_pixel": [K[0, 0], K[1, 1]],
                "principal_pixel": [width / 2 - K[0, 2], height / 2 - K[1, 2]],
            }
        body.add_camera(name="ego", pos=camera_mount[:3], quat=camera_mount[3:], **calibration)
        body.add_site(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=(0.03, 0.02, 0.018), rgba=rgba)
    else:
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.009, 0, 0),
            rgba=rgba,
            contype=0,
            conaffinity=0,
        )
    return spec


def fingertip_spec(rgba):
    """Construct a fingertip collision proxy."""
    spec = mujoco.MjSpec()
    pad = spec.worldbody.add_body(name="pad", gravcomp=1)
    for name, axis in zip(("x", "y", "z"), np.eye(3), strict=False):
        pad.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
    pad.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(0.009, 0, 0),
        mass=0.08,
        friction=(1, 0.005, 0.0001),
        rgba=rgba,
        contype=2,
        conaffinity=4,
    )
    return spec


def background(spec, support, episode, physical_scene=None, appearance=None):
    """Create the static scene background."""
    from ego_sim.motion.playback import hand_surface

    for side, name in enumerate(("left", "right")):
        surface = hand_surface(episode, side)
        if surface is None:
            continue
        vertices, faces = surface
        valid = np.flatnonzero(np.isfinite(vertices).all((1, 2)))
        if not len(valid):
            continue
        spec.add_mesh(
            name=f"mano_{name}",
            uservert=vertices[valid[0]].ravel(),
            userface=faces.ravel(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.worldbody.add_geom(
            name=f"mano_{name}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"mano_{name}",
            rgba=(0.62, 0.72, 0.82, 1),
            contype=0,
            conaffinity=0,
            group=3,
        )
    if physical_scene:
        add_pallet_and_floor(spec, physical_scene, episode.get("floor_rgb"))
    else:
        sx, sy = support["size_m"]
        spec.worldbody.add_geom(
            name="support",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(0, 0, -0.014),
            size=(sx / 2, sy / 2, 0.014),
            rgba=support.get("rgba", (0.26, 0.23, 0.2, 1)),
            contype=6,
            conaffinity=0,
        )
    if "bg_tri" in episode:
        tex = episode["bg_rgb"]
        spec.add_texture(
            name="scan",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=tex.shape[1],
            height=tex.shape[0],
            nchannel=3,
            data=tex[::-1].ravel(),
        )
        material = spec.add_material(name="scan_surface")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "scan"
        faces = episode["bg_tri"].ravel()
        spec.add_mesh(
            name="scan_patch",
            uservert=episode["bg_xyz"].ravel(),
            userface=faces,
            usertexcoord=episode["bg_uv"].ravel(),
            userfacetexcoord=faces,
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="scan_patch",
            material="scan_surface",
            contype=0,
            conaffinity=0,
            group=2,
        )
    elif "xyz" in episode:
        xyz, rgb = episode["xyz"], episode["rgb"]
        for i in np.linspace(0, len(xyz) - 1, min(1200, len(xyz)), dtype=int):
            spec.worldbody.add_site(pos=xyz[i], size=(0.003, 0, 0), rgba=(*rgb[i] / 255, 1))
    if appearance == "baked_rgb":
        # Projected photographs already contain illumination. Uniform ambient
        # light preserves those colors instead of shading them a second time.
        spec.visual.headlight.active = 1
        spec.visual.headlight.ambient = [1.0, 1.0, 1.0]
        spec.visual.headlight.diffuse = [0.0, 0.0, 0.0]
        spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    else:
        spec.worldbody.add_light(pos=(0.2, -0.6, 1.8), dir=(0, 0.25, -1))


def make_scene(cfg, episode):
    """Assemble the native scene and its tracking entities."""
    poses = episode["object"]
    first = pose_vector(poses[np.flatnonzero(np.isfinite(poses[:, 0, 0]))[0]])
    # Measured poses can start slightly embedded in the support. Lift only the
    # simulation reset pose when its center projects inside the support patch.
    normal = Rotation.from_quat(first[3:], scalar_first=True).as_matrix()[2]
    half = np.array(cfg["object"]["size_m"]) / 2
    if cfg["object"]["shape"] == "cylinder":
        under_center = np.linalg.norm(normal[:2]) * half[0] + abs(normal[2]) * half[2]
    else:
        under_center = np.abs(normal) @ half
    if not cfg.get("physical_scene") and np.all(np.abs(first[:2]) < np.array(cfg["support"]["size_m"]) / 2):
        first[2] = max(first[2], under_center)
    entities = {
        "object": EntityCfg(
            spec_fn=partial(prop_spec, cfg["object"], episode["top_rgb"]),
            init_state=EntityCfg.InitialStateCfg(pos=first[:3], rot=first[3:]),
        )
    }
    physical = cfg.get("physical_scene", {})
    for i, obj in enumerate(physical.get("static_objects", physical.get("static_boxes", []))):
        attributes = {"shape": "box", "mass_kg": 1.0, "friction": 0.7, **obj}
        entities[obj["name"]] = EntityCfg(
            spec_fn=partial(prop_spec, attributes, episode["static_box_textures"][i], fixed=True),
            init_state=EntityCfg.InitialStateCfg(pos=obj["position"], rot=obj["quaternion"]),
        )
    from ego_sim.motion.playback import moving_poses

    for obj in physical.get("moving_objects", []):
        if "hinge" in obj:
            h = obj["hinge"]
            initial = pose_vector(np.asarray(h["rest_pose"]))
            entities[obj["name"]] = EntityCfg(
                spec_fn=partial(hinged_spec, obj),
                init_state=EntityCfg.InitialStateCfg(
                    pos=initial[:3], rot=initial[3:], joint_pos={"hinge": float(episode[h["angle_key"]][0])}
                ),
                articulation=EntityArticulationInfoCfg(),
            )
            continue
        initial = pose_vector(moving_poses(episode, obj["trajectory"])[0])
        entities[obj["name"]] = EntityCfg(
            spec_fn=partial(prop_spec, obj, episode["top_rgb"]),
            init_state=EntityCfg.InitialStateCfg(pos=initial[:3], rot=initial[3:]),
        )
    parked = EntityCfg.InitialStateCfg(pos=PARK)
    head_from_camera = np.linalg.inv(cfg.get("camera_from_head", np.eye(4)))
    mount = pose_vector(head_from_camera @ np.diag([1, -1, -1, 1]))
    fovy = np.degrees(2 * np.arctan(episode["image_size"][1] / (2 * episode["intrinsics"][1, 1])))
    entities["head"] = EntityCfg(
        spec_fn=partial(
            marker_spec,
            "head",
            (0.8, 0.8, 0.8, 1),
            mount,
            fovy,
            episode["intrinsics"] if cfg.get("calibrated_render_camera") else None,
            episode["image_size"],
        ),
        init_state=parked,
    )
    if cfg.get("three_point_tracking") and not cfg.get("hand_tracking", True):
        for side, color in [("left", (0.15, 0.62, 1, 1)), ("right", (1, 0.65, 0.2, 1))]:
            entities[f"{side}_0"] = EntityCfg(spec_fn=partial(marker_spec, "joint", color), init_state=parked)
    for side, color in (("left", (0.15, 0.62, 1, 1)), ("right", (1, 0.65, 0.2, 1))):
        if not cfg.get("hand_tracking", True):
            continue
        for j in range(21):
            if j in FINGERTIPS:
                entities[f"{side}_{j}"] = EntityCfg(
                    spec_fn=partial(fingertip_spec, color),
                    init_state=EntityCfg.InitialStateCfg(joint_pos={"x": 0.0, "y": 0.0, "z": PARK[2]}),
                    articulation=EntityArticulationInfoCfg(
                        actuators=(
                            BuiltinPositionActuatorCfg(
                                target_names_expr=("x", "y", "z"),
                                stiffness=800.0,
                                damping=12.0,
                                effort_limit=18.0,
                            ),
                        )
                    ),
                )
                continue
            entities[f"{side}_{j}"] = EntityCfg(spec_fn=partial(marker_spec, "joint", color), init_state=parked)
    return SceneCfg(
        entities=entities,
        extent=1.5,
        spec_fn=partial(
            background,
            support=cfg["support"],
            episode=episode,
            physical_scene=cfg.get("physical_scene"),
            appearance=cfg.get("appearance"),
        ),
    )


def add_pallet_and_floor(spec, cfg, floor_rgb=None):
    """Add the configured pallet and floor geometries."""
    if "floor_z_m" not in cfg:
        return
    floor = cfg["floor_z_m"]
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=(0, 0, floor),
        size=(3, 3, 0.05),
        rgba=(0.34, 0.36, 0.38, 0 if floor_rgb is not None else 1),
        contype=6,
        conaffinity=1,
        group=5,
        friction=(0.7, 0.005, 0.0001),
        solref=(0.004, 1),
        solimp=(0.95, 0.99, 0.001, 0.5, 2),
    )
    if floor_rgb is not None:
        spec.add_texture(
            name="concrete",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=floor_rgb.shape[1],
            height=floor_rgb.shape[0],
            nchannel=3,
            data=floor_rgb[::-1].ravel(),
        )
        material = spec.add_material(name="floor_surface", specular=0, shininess=0, reflectance=0)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "concrete"
        spec.add_mesh(
            name="floor_visual",
            uservert=np.ravel([[-2.5, -2.5, 0], [2.5, -2.5, 0], [2.5, 2.5, 0], [-2.5, 2.5, 0]]),
            userface=[0, 1, 2, 0, 2, 3],
            usertexcoord=[0, 0, 1, 0, 1, 1, 0, 1],
            userfacetexcoord=[0, 1, 2, 0, 2, 3],
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.worldbody.add_geom(
            name="floor_visual",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="floor_visual",
            pos=(0, 0, floor),
            material="floor_surface",
            contype=0,
            conaffinity=0,
            group=5,
        )

    if "pallet_center" not in cfg:
        return
    center = np.asarray(cfg["pallet_center"])
    width, length = cfg["pallet_size"]
    rotation = Rotation.from_euler("z", cfg["pallet_yaw"])
    quat = rotation.as_quat(scalar_first=True)
    thickness = cfg["pallet_deck_thickness_m"]

    def board(name, position, size, color):
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=center + rotation.apply(position),
            quat=quat,
            size=np.asarray(size) / 2,
            rgba=(*color, 1.0),
            contype=6,
            conaffinity=1,
            group=5,
            friction=(0.7, 0.005, 0.0001),
            solref=(0.004, 1),
            solimp=(0.95, 0.99, 0.001, 0.5, 2),
        )

    # Seven deck boards preserve the real pallet openings instead of replacing
    # them by a filled bounding box. The unseen lower support is a proxy.
    count = cfg.get("pallet_deck_boards", 7)
    for i in range(count):
        board(
            f"pallet_deck_{i}",
            [(i - (count - 1) / 2) * width / count, 0, -thickness / 2],
            [width / count * cfg.get("pallet_board_fill", 0.76), length, thickness],
            (0.39, 0.20, 0.16) if i % 2 else (0.48, 0.34, 0.21),
        )
    for y in [-length * 0.38, 0, length * 0.38]:
        board(f"pallet_cross_{y:.3f}", [0, y, -thickness * 1.5], [width, 0.08, thickness], (0.40, 0.29, 0.17))
    leg_height = center[2] - 2 * thickness - floor
    for x in [-width * 0.40, width * 0.40]:
        for y in [-length * 0.38, length * 0.38]:
            board(
                f"pallet_support_{x:.3f}_{y:.3f}",
                [x, y, -2 * thickness - leg_height / 2],
                [0.07, 0.08, leg_height],
                (0.33, 0.25, 0.18),
            )
