"""The mjlab scene used for both capture replay and interactive rigid-body dynamics."""

from functools import partial

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import SceneCfg
from scipy.spatial.transform import Rotation

FINGERTIPS = (4, 8, 12, 16, 20)
# A MuJoCo plane is a half-space. Parking below it creates a deep collision.
# Missing, gravity-compensated trackers live above the working volume instead.
PARK = (0.0, 0.0, 10.0)


def pose_vector(matrix):
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True)
    return np.r_[matrix[:3, 3], quat]


def prop_spec(obj, top_rgb, fixed=False):
    if obj['shape'] == 'none':
        # Background-only scenes use a geometry-free compatibility body. It
        # represents no reconstructed object and cannot make contact.
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name='empty', mass=1., inertia=[1., 1., 1.], gravcomp=1.)
        body.add_freejoint(name='free')
        return spec
    if obj['shape']=='mesh':
        from .mesh_assets import mesh_spec
        return mesh_spec(obj,fixed)
    if obj['shape'] not in ('box','cylinder'):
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
    normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True), 1e-12)
    spec.add_mesh(
        name="shape",
        uservert=triangles.ravel(),
        userface=np.arange(len(faces)*3),
        usertexcoord=uv[np.asarray(uv_faces)].ravel(),
        userfacetexcoord=np.arange(len(faces)*3),
        usernormal=np.repeat(normals,3,axis=0).ravel(),
        userfacenormal=np.arange(len(faces)*3),
    )
    spec.add_texture(
        name="appearance",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=256,
        height=256,
        nchannel=3,
        data=top_rgb[::-1].ravel(),
    )
    material = spec.add_material(name="surface", specular=.05, shininess=.05)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "appearance"
    body.add_geom(
        name="collider",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="shape",
        material="surface",
        mass=obj["mass_kg"],
        friction=[obj["friction"], 0.005, 0.0001],
        contype=6 if fixed else 1,
        conaffinity=1 if fixed else 2,
        group=5 if fixed else 1,
        solref=obj.get('solref',(.004,1)),
        solimp=(.95,.99,.001,.5,2),
    )
    return spec


def marker_spec(kind, rgba, camera_mount=None, fovy=45.0, intrinsics=None, image_size=None):
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="tracker", mocap=True)
    if kind == "head":
        if intrinsics is None:
            calibration={'fovy':fovy}
        else:
            width,height=map(int,image_size)
            K=np.asarray(intrinsics)
            if abs(K[0,1])>1e-6:
                raise ValueError('Rectify camera skew before rendering in MuJoCo')
            calibration={'resolution':[width,height],'sensor_size':[width,height],
                         'focal_pixel':[K[0,0],K[1,1]],
                         'principal_pixel':[width/2-K[0,2],height/2-K[1,2]]}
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
    spec = mujoco.MjSpec()
    pad = spec.worldbody.add_body(name="pad", gravcomp=1)
    for name, axis in zip(("x", "y", "z"), np.eye(3)):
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
    if "hand_vertices" in episode:
        for side, name in enumerate(("left", "right")):
            valid = np.flatnonzero(np.isfinite(episode["hand_vertices"][:, side]).all((1, 2)))
            if not len(valid):
                continue
            spec.add_mesh(name=f"mano_{name}", uservert=episode["hand_vertices"][valid[0], side].ravel(),
                          userface=episode["hand_faces"][side].ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            spec.worldbody.add_geom(name=f"mano_{name}", type=mujoco.mjtGeom.mjGEOM_MESH,
                                   meshname=f"mano_{name}", rgba=(.62, .72, .82, 1),
                                   contype=0, conaffinity=0, group=3)
    if physical_scene:
        from .scene_assets import add_pallet_and_floor
        add_pallet_and_floor(spec, physical_scene, episode.get('floor_rgb'))
    else:
        sx, sy = support["size_m"]
        spec.worldbody.add_geom(
            name="support", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, -0.014),
            size=(sx / 2, sy / 2, 0.014), rgba=support.get("rgba", (0.26, 0.23, 0.2, 1)),
            contype=6, conaffinity=0)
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
    elif 'xyz' in episode:
        xyz, rgb = episode["xyz"], episode["rgb"]
        for i in np.linspace(0, len(xyz) - 1, min(1200, len(xyz)), dtype=int):
            spec.worldbody.add_site(pos=xyz[i], size=(0.003, 0, 0), rgba=(*rgb[i] / 255, 1))
    if appearance == 'baked_rgb':
        # Projected photographs already contain illumination. Uniform ambient
        # light preserves those colors instead of shading them a second time.
        spec.visual.headlight.active = 1
        spec.visual.headlight.ambient = [1., 1., 1.]
        spec.visual.headlight.diffuse = [0., 0., 0.]
        spec.visual.headlight.specular = [0., 0., 0.]
    else:
        spec.worldbody.add_light(pos=(0.2, -0.6, 1.8), dir=(0, 0.25, -1))


def make_scene(cfg, episode):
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
        attributes = {"shape":"box", "mass_kg":1., "friction":.7, **obj}
        entities[obj["name"]] = EntityCfg(
            spec_fn=partial(prop_spec, attributes, episode["static_box_textures"][i], fixed=True),
            init_state=EntityCfg.InitialStateCfg(pos=obj["position"], rot=obj["quaternion"]))
    parked = EntityCfg.InitialStateCfg(pos=PARK)
    head_from_camera = np.linalg.inv(cfg.get("camera_from_head", np.eye(4)))
    mount = pose_vector(head_from_camera @ np.diag([1, -1, -1, 1]))
    fovy = np.degrees(2 * np.arctan(episode["image_size"][1] / (2 * episode["intrinsics"][1, 1])))
    entities["head"] = EntityCfg(
        spec_fn=partial(marker_spec, "head", (0.8, 0.8, 0.8, 1), mount, fovy,
                        episode['intrinsics'] if cfg.get('calibrated_render_camera') else None,
                        episode['image_size']), init_state=parked
    )
    if cfg.get('three_point_tracking') and not cfg.get('hand_tracking', True):
        for side,color in [('left',(.15,.62,1,1)),('right',(1,.65,.2,1))]:
            entities[f'{side}_0']=EntityCfg(spec_fn=partial(marker_spec,'joint',color),init_state=parked)
    for side, color in (("left", (0.15, 0.62, 1, 1)), ("right", (1, 0.65, 0.2, 1))):
        if not cfg.get('hand_tracking', True):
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
            entities[f"{side}_{j}"] = EntityCfg(
                spec_fn=partial(marker_spec, "joint", color), init_state=parked
            )
    return SceneCfg(
        entities=entities,
        extent=1.5,
        spec_fn=partial(background, support=cfg["support"], episode=episode,
                        physical_scene=cfg.get("physical_scene"), appearance=cfg.get('appearance')),
    )
