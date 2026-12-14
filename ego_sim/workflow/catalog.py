"""Declare allowed operations, dependencies, runtime roles and the scope of each review."""

CATALOG = {
    "views.prepare": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["inventory", "videos", "max_views_per_video"],
        "purpose": "Select timestamped fitting and validation observations.",
    },
    "masks.segment": {
        "depends": ["views.prepare"],
        "runtime": "vision_python",
        "settings": ["segmentation", "threads"],
        "purpose": "Detect instances, segment them and resolve semantic mask overlaps.",
    },
    "depth.infer": {
        "depends": ["views.prepare"],
        "runtime": "depth_python",
        "settings": ["depth", "threads"],
        "purpose": "Predict camera-frame depth and intrinsics with explicit model provenance.",
    },
    "camera.register": {
        "depends": ["views.prepare", "masks.segment", "depth.infer"],
        "runtime": "vision_python",
        "settings": ["photo_reference", "reference_masks", "baseline_scene", "registration"],
        "purpose": "Localize each view with held-out reprojection and depth-scale checks.",
    },
    "surface.fuse": {
        "depends": ["views.prepare", "masks.segment", "depth.infer", "camera.register"],
        "runtime": "vision_python",
        "settings": ["fusion", "fusion_image_size"],
        "purpose": "Fuse fitting views only; keep validation videos out of geometry and textures.",
    },
    "background.compose": {
        "depends": ["surface.fuse"],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "composition"],
        "purpose": "Propose observed additions while retaining the current scene.",
    },
    "scene.review": {
        "depends": ["views.prepare", "masks.segment", "camera.register", "background.compose"],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "acceptance"],
        "purpose": "Render native before/after views, check coverage and appearance regressions.",
    },
}
MOTION_CATALOG = {
    "motion.infer": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["motion", "videos"],
        "purpose": "Infer cameras and decode genuine wrist joints at original video timestamps.",
    },
    "motion.register": {
        "depends": ["motion.infer"],
        "runtime": "vision_python",
        "settings": ["motion", "registration", "baseline_scene"],
        "purpose": "Align cameras and wrists to the shared scene, retaining weak-registration flags.",
    },
    "motion.filter": {
        "depends": ["motion.register"],
        "runtime": "vision_python",
        "settings": ["motion"],
        "purpose": "Bounded hand-gap interpolation and segment-wise smoothing with raw evidence.",
    },
    "motion.export": {
        "depends": ["motion.register", "motion.filter"],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "motion"],
        "purpose": "Export per-video three-point trajectories and native mjlab episodes.",
    },
    "motion.review": {
        "depends": ["motion.register", "motion.filter", "motion.export"],
        "runtime": "sim_python",
        "settings": ["motion"],
        "purpose": "Render native motion previews and check coverage, gaps and source bounds.",
    },
}
CONTAINER_CATALOG = {
    "object.fit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["object_refinement", "baseline_scene"],
        "purpose": "Fit an independent tapered container using fitting masks and fixed scene cameras.",
    },
    "object.review": {
        "depends": ["object.fit"],
        "runtime": "sim_python",
        "settings": ["object_refinement"],
        "purpose": "Check held-out native object silhouettes, RGB and outside-object regressions.",
    },
}
RIGID_CATALOG = {
    "rigid.observe": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["rigid_motion", "videos", "segmentation"],
        "purpose": "Track one hand-supported object instance per video, retaining masks and timestamps.",
    },
    "rigid.fit": {
        "depends": ["rigid.observe"],
        "runtime": "vision_python",
        "settings": ["rigid_motion", "baseline_scene"],
        "purpose": "Fit known-shape motion with fixed cameras, held-out frames and bounded interpolation.",
    },
    "rigid.export": {
        "depends": ["rigid.fit"],
        "runtime": "vision_python",
        "settings": ["baseline_scene"],
        "purpose": "Replace initialization poses while preserving accepted hands, cameras and scene assets.",
    },
    "rigid.review": {
        "depends": ["rigid.observe", "rigid.fit", "rigid.export"],
        "runtime": "sim_python",
        "settings": ["rigid_motion"],
        "purpose": "Render native object motion against source images and verify preserved trajectories.",
    },
}
RIGID_POSE_CATALOG = {
    "rigid.observe": RIGID_CATALOG["rigid.observe"],
    "rigid.depth": {
        "depends": ["rigid.observe"],
        "runtime": "depth_python",
        "settings": ["rigid_motion", "baseline_scene", "videos"],
        "purpose": "Align original-pixel MoGe depth to an explicitly observed world support plane.",
    },
    "rigid.track": {
        "depends": ["rigid.depth"],
        "runtime": "pose_python",
        "settings": ["rigid_motion", "baseline_scene", "videos"],
        "purpose": "Register a mesh independently in each fitting sample; save camera-frame pose initializations.",
    },
    "rigid.fit": dict(RIGID_CATALOG["rigid.fit"], depends=["rigid.observe", "rigid.track"]),
    "rigid.export": RIGID_CATALOG["rigid.export"],
    "rigid.review": RIGID_CATALOG["rigid.review"],
}
HAND_CATALOG = {
    "hand.reconstruct": {
        "depends": [],
        "runtime": "hand_python",
        "settings": ["hand_motion", "videos", "baseline_scene"],
        "purpose": "Decode cached video MANO articulation and orientation; preserve wrists and bounded gaps.",
    },
    "hand.export": {
        "depends": ["hand.reconstruct"],
        "runtime": "vision_python",
        "settings": ["baseline_scene"],
        "purpose": (
            "Export named full-hand joints, local rotations and "
            "world quaternions without replacing scene or object "
            "motion."
        ),
    },
    "hand.review": {
        "depends": ["hand.reconstruct", "hand.export"],
        "runtime": "sim_python",
        "settings": ["hand_motion"],
        "purpose": (
            "Inspect native hand rendering and video projection; verify rotations, wrist and scene preservation."
        ),
    },
}
INTERACTION_CATALOG = {
    "interaction.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "videos", "contact_audit"],
        "purpose": (
            "Measure source-reviewed hand/object contact on compiled geometry; no trajectory edits or grasp acceptance."
        ),
    },
}
EVENT_CATALOG = {
    "events.prepare": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["videos", "events"],
        "purpose": "Prepare source-timestamped contact sheets for event and acting-hand review.",
    },
}
SURFACE_CONTACT_CATALOG = {
    "surface_contact.prepare": {
        "depends": [],
        "runtime": "hand_python",
        "settings": ["surface_contact", "baseline_scene", "videos"],
        "purpose": "Freeze video-camera evidence and native mesh geometry for full-hand reference refinement.",
    },
    "surface_contact.fit": {
        "depends": ["surface_contact.prepare"],
        "runtime": "hand_python",
        "settings": ["surface_contact", "baseline_scene"],
        "purpose": (
            "Optimize complete hand meshes and bounded object motion on a dense temporal grid; retain raw observations."
        ),
    },
    "surface_contact.review": {
        "depends": ["surface_contact.prepare", "surface_contact.fit"],
        "runtime": "hand_python",
        "settings": ["surface_contact"],
        "purpose": (
            "Independently inspect dense mesh contact, penetration,"
            " slip and held-out image evidence with native renders."
        ),
    },
}
CAMERA_AUDIT_CATALOG = {
    "camera.audit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["baseline_scene", "videos", "registration", "camera_audit"],
        "purpose": "Recheck exported cameras on static photo matches; no fitting or scene acceptance.",
    },
}
SUPPORT_AUDIT_CATALOG = {
    "support.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["baseline_scene", "videos", "support_audit"],
        "purpose": (
            "Audit exact initial reference poses under free gravity and declared static supports; no pose edits."
        ),
    },
}
DIAGNOSTIC_PIPELINES = {
    "dynamics_audit",
    "interaction_audit",
    "event_observations",
    "camera_audit",
    "support_audit",
    "trajectory_audit",
}
TRAJECTORY_CATALOG = {
    "trajectory.fit": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["task_trajectory", "baseline_scene"],
        "purpose": (
            "Build smooth task-space grasp trajectories, preserving source hands/can and missing support; no robot."
        ),
    },
    "trajectory.review": {
        "depends": ["trajectory.fit"],
        "runtime": "sim_python",
        "settings": ["task_trajectory"],
        "purpose": "Check native scene/point/object geometry and timing without robot IK or dynamics.",
    },
}
TRAJECTORY_AUDIT_CATALOG = {
    "trajectory.audit": {
        "depends": [],
        "runtime": "sim_python",
        "settings": ["trajectory_audit", "baseline_scene"],
        "purpose": (
            "Audit derived wrist motion against native scene "
            "geometry and speed limits without modifying or "
            "accepting a scene."
        ),
    },
}
ASSEMBLY_CATALOG = {
    "assets.build": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["assembly", "baseline_scene", "videos"],
        "purpose": (
            "Build local assets from parts, meshes or multiview "
            "silhouettes and texture, with separate convex "
            "colliders."
        ),
    },
    "scene.assemble": {
        "depends": ["assets.build"],
        "runtime": "vision_python",
        "settings": ["assembly", "baseline_scene", "videos"],
        "purpose": (
            "Assemble explicit task assets; retain observed "
            "geometry and trajectories separately from completion "
            "priors."
        ),
    },
    "assembly.review": {
        "depends": ["scene.assemble"],
        "runtime": "sim_python",
        "settings": ["assembly"],
        "purpose": "Render source-camera comparisons and evaluate declared instance masks; no grasp claim.",
    },
}
APPEARANCE_CATALOG = {
    "appearance.fit": {
        "depends": [],
        "runtime": "appearance_python",
        "settings": ["appearance", "baseline_scene", "photo_reference", "videos"],
        "purpose": "Fit background Gaussians with fixed surfaces or depth-constrained geometry and adaptive density.",
    },
    "appearance.review": {
        "depends": ["appearance.fit"],
        "runtime": "appearance_python",
        "settings": ["appearance", "videos"],
        "purpose": "Render source-camera Gaussian comparisons with separate fitting and validation evidence.",
    },
}
SCAN_CATALOG = {
    "scan.register": {
        "depends": [],
        "runtime": "vision_python",
        "settings": ["scan_registration", "baseline_scene"],
        "purpose": (
            "Fit a rigid scan-to-recording transform from observed points; keep references and collisions unchanged."
        ),
    },
    "scan.review": {
        "depends": ["scan.register"],
        "runtime": "sim_python",
        "settings": ["scan_registration", "videos"],
        "purpose": "Inspect registered scan appearance in native source cameras and report spatial holdout checks.",
    },
}
PIPELINES = {
    "dynamics_audit": {
        "dynamics.controls": dict(
            depends=[],
            runtime="sim_python",
            settings=["baseline_scene", "dynamics_audit"],
            purpose="Verify drop, push and symmetric two-pad lift before interpreting free motion.",
        ),
        "dynamics.audit": dict(
            depends=["dynamics.controls"],
            runtime="sim_python",
            settings=["baseline_scene", "dynamics_audit"],
            purpose="Prescribe fingertip motion and step the free object from its initial pose only.",
        ),
    },
    "scan_registration": SCAN_CATALOG,
    "appearance": APPEARANCE_CATALOG,
    "assembly": ASSEMBLY_CATALOG,
    "background": CATALOG,
    "three_point": MOTION_CATALOG,
    "container": CONTAINER_CATALOG,
    "rigid_motion": RIGID_CATALOG,
    "full_hand": HAND_CATALOG,
    "interaction_audit": INTERACTION_CATALOG,
    "event_observations": EVENT_CATALOG,
    "camera_audit": CAMERA_AUDIT_CATALOG,
    "support_audit": SUPPORT_AUDIT_CATALOG,
    "task_trajectory": TRAJECTORY_CATALOG,
    "trajectory_audit": TRAJECTORY_AUDIT_CATALOG,
    "surface_contact": SURFACE_CONTACT_CATALOG,
}
COMPONENT_DECISIONS = {
    "scan_registration": ("accept_scan_registration", "scan_registration"),
    "appearance": ("accept_background_appearance", "background_appearance"),
    "assembly": ("accept_task_scene_assembly", "task_scene_assembly"),
    "background": ("accept_background_patch", "background_fusion"),
    "three_point": ("accept_three_point_estimates", "three_point_trajectories"),
    "container": ("accept_container_visible_shape", "container_visible_shape"),
    "rigid_motion": ("accept_rigid_motion_estimates", "rigid_motion_trajectories"),
    "full_hand": ("accept_full_hand_estimates", "full_hand_trajectories"),
    "surface_contact": ("accept_surface_contact_reference", "full_hand_surface_contact"),
    "task_trajectory": ("accept_task_trajectory", "task_space_trajectory"),
}


def catalog_for(state):
    """Select the frozen catalog or the appropriate pipeline operations."""
    if "catalog" in state:
        return state["catalog"]
    if state.get("pipeline") == "rigid_motion" and state.get("rigid_motion", {}).get("pose_fitter") == "foundationpose":
        return RIGID_POSE_CATALOG
    if state.get("pipeline") == "assembly" and "code_sha256" in state:
        return {
            k: dict(v, depends=[] if k == "scene.assemble" else v["depends"])
            for k, v in ASSEMBLY_CATALOG.items()
            if k != "assets.build"
        }
    return PIPELINES[state.get("pipeline", "background")]
