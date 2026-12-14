# Optional object model adapters

SAM 3, SAM 3D Objects and FoundationPose are optional adapters. CPU tests use
fake model interfaces and synthetic geometry. Official real-checkpoint GPU smoke
tests pass on the allocated PRO 6000 environment. The completed desk-can
evaluation did not improve the frozen source baseline. See
[current evidence](../maintenance/model-convergence-20261209/WEIGHTS-ENV-STATUS.md).
GroundingDINO/SAM2 remain the default until equivalent scene evidence exists.
The original cameras and hands remain frozen; no new workflow pipeline is added.

The complete second desk-can candidate regressed on the frozen common evaluation:
26/50 frames passed, compared with 34/50 for the source baseline. See the
[per-episode comparison](../maintenance/model-convergence-20261209/candidate-dense-evaluation-results/REPORT.md).
The final candidate preserves mesh colors for FoundationPose and passed 28/50
common frames, still below the source baseline's 34/50 (median IoU 0.6748 versus
0.8069). All twelve episodes were refined and inspected. The three-candidate
investigation is complete; retain the baseline and skip the conditional contact
refit. See the [final comparison](../maintenance/model-convergence-20261209/candidate-appearance-evaluation-results/REPORT.md).
Neither GPU execution nor successful export constitutes acceptance.

## Segmentation

Set `segmentation.backend: "sam3"`, a local `segmentation.checkpoint`, and
`segmentation.device: "cuda"` in a scene request. The switch applies to image
segmentation, rigid observations and point/box occlusion prompts. Photo-specific
overrides still belong in `photo.segmentation`. Image detection retains the text
outputs, masks, source hashes and checkpoint hash; unchanged text detections reuse
their masks, while edited boxes or points use visual prompts. Video propagation
passes the selected binary seed to SAM 3's `add_mask` instance interface and
retains its ID. It does not require a second text detection on the seed frame.
An absent identity remains missing; no other object's mask replaces it.

For frozen bundles without inference caches, set
`rigid_motion.source_mode: "frozen_baseline"`. The existing `rigid.observe` stage
reads `full-hand.npz.source_t/source_frame`, interpolates only the existing camera
estimates, and decodes those exact original video ordinals. Declare a common
`observation_image_size` with the source aspect ratio. Depth still uses original
pixels. Existing world hand joints supply segmentation boxes only; no hand model
is rerun. The source timestamp and decoded presentation timestamp are both saved.

Out-of-support samples are rejected. `source_sample_indices` can explicitly
select ordered indices per episode. Seed and support-mask indices refer to the
selected sample list. Stride holdouts are resolved against the complete frozen
source sampling table, then kept by original `source_frame` identity across every
subset. Explicit `evaluation_source_frames` are also frame IDs. Legacy
`evaluation_indices` are resolved from the declared subset to frame IDs once.
Scale and rigid fitting share this resolver; do not take frame ordinals modulo
the stride (10-frame sampling, for example, would then have no holdouts). This mode does not use
the legacy `occlusion_refinement` stage, which requires raw inference caches.
Changing any of these settings requires a new request/run. Source bundles are
never rewritten or automatically resampled for evaluation.

If held-out gaps exceed the existing interpolation limit, a fresh request may
use `source_frame_ordinals: {"episode-id": [0, 5, 10, ...]}` to decode additional
real video frames. This replaces index selection for that episode; legacy
`evaluation_indices` cannot be combined with it. Times are interpolated between
the frozen source frame/time anchors, with actual decoded PTS recorded separately.
Cameras and intrinsics use the existing frozen trajectory; hand points are
interpolated only to prompt occlusion masks, and missing hand support stays missing.
Original anchors and frame-based holdouts are preserved. Added samples record their
two source anchors and `source_sample_index: -1`. Extrapolation beyond either the
source anchors or camera support is rejected. Do not increase the gap threshold
or fit an evaluation frame to compensate for sparse sampling. If an evaluation
copy clipped camera support, fit from the original frozen baseline and apply the
same explicit capture-sampling request to both outputs for common evaluation.

## Mesh generation

Use [asset-generation.example.json](../configs/asset-generation.example.json)
with verified source hashes and a reviewed non-evaluation fitting frame:

```sh
scripts/run_sam3d.sh .venv-sam3d/bin/python /path/to/cuda-toolkit -m ego_sim assets generate request.json --output runs/object-generation
```

Paths resolve relative to the request. Install the upstream checkout and weights
separately. The adapter verifies the Git revision, records local patch and
checkpoint hashes, and calls the upstream notebook `Inference` API. Its `glb`
output is a mesh in upstream GLB coordinates; predicted camera layout is recorded
but not applied. `<id>.generation.json` records source evidence, seed, original
bounds, coordinate rotation, output hash and failures. Generated surfaces always
remain `completion_prior`; collision geometry is built separately by CoACD.

Without scale evidence the GLB is in `model_units` and cannot enter metric asset
import. Optional `generation.scale_fit: {"path": "...", "sha256": "..."}` binds
an `ego_sim.object_scale_fit.v1` report containing:

- `raw_geometry_sha256`, the normalized vertex/face digest from generation;
- one positive `metres_per_unit` scale;
- `observations` with `episode`, `residual_m`, `stationary_on_support: true` and
  `held_out: false`, drawn from at least two independent fitting recordings.

Create this receipt and a metric copy without rerunning SAM 3D:

```sh
python -m ego_sim assets scale scale-request.json --output runs/object-scale
```

See [object-scale.example.json](../configs/object-scale.example.json). It binds the
raw GLB and generation receipt, original videos, frozen episode cameras and source
frame identities, reviewed target masks, and optional ignore masks. At least two
independent `fit` recordings are required. Explicit evaluation source frames and
stride holdouts are rejected. Copy the target rigid request's `rigid_motion` split
settings and `min_silhouette_iou` into the scale request; conflicting legacy
`scale_fit` split settings are rejected. Declare each stationary interval as a
`stationary_group`; frames of that group share a pose within their recording.

Inspect the raw mesh and declare `upright_rotation` (raw coordinates to local z-up).
The optimizer searches one uniform log-scale. At each scale, nuisance optimization
allows yaw and in-plane translation, with the lowest mesh vertex fixed to the
support plane. Named support assets also constrain the bottom centre to the fitted
surface footprint. The objective is the existing occlusion-aware mesh silhouette
IoU. A scalar grid brackets a bounded one-dimensional refinement; per-pose Powell
search and yaw starts handle pixel plateaus. These are optimization budgets, not
acceptance thresholds. A result at a search bound, or any observation below the
shared `rigid_motion.min_silhouette_iou` (existing default 0.72), writes a failed
receipt and exports no metric mesh.

Scale initialization uses the median of the frozen baseline's x/y/z bounding-box
ratios (or explicit `initial_size_m`). For the desktop can, the reference dimensions
are 0.0754 × 0.0754 × 0.1131 m; these are model estimates. Output includes all scalar
trials, per-view IoU, support gap, contour residual in pixels and an approximate
metre conversion. `<id>.scale.json` binds the original geometry digest plus the
serialized GLB hash; `<id>.generation.json` keeps `completion_prior` and binds the
metric GLB. Export bakes in `upright_rotation` and centers the bounding box at
the origin, matching the baseline z-up object frame. Receipts include the full
raw-to-asset similarity (scale, rotation, translation and 4×4 matrix); all fitted
`object_to_world` poses are converted to these metric asset coordinates. The
original raw geometry digest stays unchanged. Import that GLB and its companion
receipt using existing `kind: "mesh"`.
The raw mesh is never overwritten. Real desk-can scale fitting passed the existing
per-view silhouette gate in two independent fit recordings. This estimates scale
from the frozen scene; it does not provide measured metric calibration or establish
physical stability. The generated asset's collision approximation exceeded its
requested concavity target, so physical contact geometry remains unaccepted.

## Depth and pose initialization

[rigid-foundationpose.example.json](../configs/rigid-foundationpose.example.json)
shows the optional stages and runtime roles. Its support plane, mask hashes and
paths are illustrative and must be supplied from the scene's evidence.

```text
rigid.observe → rigid.depth → rigid.track → rigid.fit → rigid.export → rigid.review
```

Inspect the selected catalog with
`python -m ego_sim.scene_workflow catalog --request request.json`. Initialize or
fork through the normal JSON workflow; run `status`, `diagnose` and `next` before
each operation. `rigid_motion.pose_fitter: "foundationpose"` requires an existing
mesh in the frozen scene, `depth_python`, and `pose_python`. Install the generated
mesh through an assembly fork before this rigid run so both the initializer and
silhouette solver use precisely the same local coordinates.

`rigid.depth` invokes the existing MoGe-3 adapter. It recovers original-pixel
intrinsics through the scene's declared preprocessing and uses frozen cameras.
The support region is projected automatically from coplanar triangles of the
frozen static meshes named by `support_plane.asset_names`. This retains actual
mesh boundaries rather than filling the whole image or mesh bounding box. An
explicit convex `polygon_world` is an alternative region. These are one-time scene
request settings, not per-frame annotations. Optional `support_masks` are binary
original-resolution PNGs with hashes and override the automatic region for their
listed frames, including an empty override. The output records which source each
frame used. A world plane
uses `normal_world` (unit normal) and `offset_m` in `n.X + offset = 0`.
Per-frame median analytic-plane-depth / MoGe-depth ratios exclude hands and the
object. Insufficient visible support yields unavailable depth, with no borrowed
scale or extrapolation. The stage records scale and residuals for every frame.

`rigid.track` performs independent `register` calls, skipping explicit evaluation
indices and the existing stride holdouts. Returned poses use the original,
uncentered mesh in OpenCV camera coordinates. Unscored upstream fallback poses
are not used. Dense `track_one` is not implemented. Before external model loading,
`foundationpose.noncommercial_research_confirmed` must be explicitly `true` for
the user's authorized non-commercial research/evaluation use.

Mesh import retains RGB/RGBA `uint8` vertex colors as `vertex_colors`, alongside
any existing UV texture. The FoundationPose adapter restores supplied vertex
colors or UV texture when constructing its mesh; it must not turn a colored model
into a plain mesh. This data-loss fix is covered by GLB/NPZ conversion and estimator
boundary tests. The final GPU experiment improved the common frame pass count
from 26/50 to 28/50, but still regressed against the 34/50 source baseline. The
native renderer consumes UV textures; retained vertex colors are not automatically
baked into a native texture.

`rigid.fit` adds `camera_to_world @ object_to_camera` to its existing mesh seeds.
It still selects using the existing silhouette refinement and IoU; no acceptance
threshold changes. For dense generated meshes, the existing convex-contour
residual caches the mesh's convex hull to avoid repeatedly projecting interior
vertices; poses activating the near-depth clamp retain the full vertex path.
Triangle-mask IoU always uses the complete visual mesh. Pose receipts bind
request, masks, mesh, episode and timeline hashes. Native visual review and
independent validation recordings remain required.

## Environment and evidence limits

Prepare separate SAM 3, SAM 3D Objects and FoundationPose environments before GPU
jobs. Consult their pinned upstream instructions; no tested common CUDA lock is
provided. Use `scripts/run_sam3d.sh PYTHON CUDA_TOOLKIT_PREFIX --check` before the GPU job.
It requires an installed toolkit (`bin/nvcc`, `include/cuda.h`), explicitly sets
both `CUDA_HOME` and `CONDA_PREFIX` to that toolkit in the child process, and uses
the requested Python executable. This handles the upstream notebook's import-time
`CUDA_HOME = CONDA_PREFIX` assignment even when Python is in a virtualenv. The
script prints the choice and does not change the parent environment. The adapter
rejects missing/conflicting values with a launcher instruction and records them
in generation receipts. No upstream patch is silently applied.

`--check` imports torch, gradio, kaolin, pytorch3d, utils3d, seaborn and
sam3d_objects, lists individual failures and exits nonzero on failure. It installs
nothing and does not claim GPU inference compatibility. Invoke generation through
the same script after this preflight; exceptions and exit codes propagate.
FoundationPose also requires compiled dependencies and local `weights/`.
`third_party.lock.json` records pinned sources, checkpoint hashes and successful
official GPU smoke evidence. Real desk-can segmentation, metric mesh export and
all 12 episodes of generated-mesh depth/pose initialization have also run.
The current candidate has 845 depth samples and 582 registered poses; 196 held-out
samples remain excluded and 67 other samples lack usable target depth. Successful
execution does not establish pose accuracy: complete trajectory refinement and
common evaluation finished, and the candidate was rejected. Sideways stationary
poses, carrying displacement and missing poses remain. The repeatedly inspected
50-frame set is a development comparison, not an unseen final benchmark. These results apply to
the recorded isolated environments and do not certify other installations.

`python -m ego_sim models` lists optional components separately; `ready` concerns
default model files, and `optional_ready` concerns optional inventory. Empty
inventories mean pending, not installed. Runtime probes can select
`--segmentation-backend sam3`; they check imports, not inference compatibility.
Read [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) before obtaining models.
