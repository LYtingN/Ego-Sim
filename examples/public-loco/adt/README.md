# ADT calibrated scene and left-hand contact

The current end-to-end recipe is the narrow-view sequence below. Earlier wide-view
runs are retained as diagnostics; they are not prerequisites for that recipe.

The official tutorial exposes a public 669 MB sample archive, independently of
the registration required for full sequence and object-model downloads. Use
`source.json` with the [manifest downloader](../README.md), then extract the ZIP
under its destination. The archive hash and tutorial revision are pinned.

Attribution: Aria Digital Twin Dataset, Meta Reality Labs Research.
The [dataset terms](https://www.projectaria.com/datasets/adt/license/) restrict
use to non-commercial research and restrict redistribution. The source release
contains the adapter and request only, not recordings or derived images.

Use a separate Python 3.11 environment; the decoder does not need Torch:

```bash
python3.11 -m venv .venv-adt
.venv-adt/bin/python -m pip install projectaria-tools==2.4.1 \
  opencv-python-headless==4.11.0.86 -e '.[captures]'
.venv-adt/bin/python -m ego_sim.validation.adt \
  examples/public-loco/adt/capture.json runs/public-adt/capture-portable
```

Use a fresh output directory. The decoder rectifies RGB, depth and instance IDs
with the publisher's calibration, rotates the optical frame with the upright
image, and exports camera, object and skeleton annotations in the ADT world.
Depth is optical-axis Z in millimetres, converted to metres. The derived video
retains actual sampled presentation times; it does not fabricate observations
between captures. Missing or unsynchronized annotations are reported as skipped.

The inspected ten-second sample shows utensil placement, moving a bowl, lifting
a mug/vase and pouring at a table. It is useful for manipulation and coordinate
checks; it is not a long-distance walking example or independent validation set.
The executed request exports 99 frames spanning 9.7984 seconds. The first RGB
sample precedes the ground-truth support and is excluded. Video timing differs
from source-relative timestamps by at most 0.5 microseconds.

The sample has a 51-joint body skeleton, including finger joints, but no MANO
mesh or fingertip labels. These annotations must not be silently reshaped into
the canonical 21-joint hand convention. Provided depth/instance images also
omit body occlusion: visible gloves and sleeves must be excluded before using
real RGB as surface texture. Synthetic RGB is a separate publisher rendering.

`capture.json` records source/code hashes, timestamps, calibration, instance
names and these evidence limits. `frames/*.npz` supplies decoded observations;
it is not yet a scene, repaired contact reference or G1 result. The source-world
coordinates, object models and full-hand reference must be checked before
passing a completed scene into the existing reconstruction/contact plan.

Create the calibrated photo selection from the verified capture, then reuse
the photo mesher, SAM masks and native viewer. No Pi4 inference is needed for
this diagnostic. `background.json` selects six views and excludes the five
props that visibly move; `background-prompts.json` binds reviewed sleeve/glove
prompts to the prepared RGB pixels. One recording remains one evidence source.

```bash
.venv-map/bin/python -m ego_sim.validation.adt \
  examples/public-loco/adt/background.json runs/public-adt/background-inputs.json
.venv-map/bin/python -m ego_sim photos runs/public-adt/background-inputs.json \
  runs/public-adt/background --backend calibrated \
  --segmentation examples/public-loco/adt/background-segmentation.json \
  --mesh-python .venv-map/bin/python --sim-python .venv-interaction-cpu/bin/python \
  --software-render
.venv-map/bin/python -m ego_sim photos export \
  runs/public-adt/background/scene runs/public-adt/baseline
```

Use the installed geometry/SAM and native simulation interpreters for the last
command's runtime arguments. The local `.venv-interaction-cpu` is an existing
inference runtime, not an additional portable environment supplied by this recipe.
The first background run produced 29,369 triangles. Native inspection shows the
kitchen layout, with missing table observations and holes around thin structures.
This uses publisher ground-truth depth and is not evidence of RGB reconstruction
accuracy. Meshes remain visual surfaces; complete objects, contact and 3DGS are
not supplied by this stage. `motion.json` sends the new RGB video through the
existing three-point workflow against this metric background.

The first RGB motion run sampled 20 frames. Only two right-hand frames were
decoded, with visibly displaced projections; the left hand was missing. Nine
camera anchors passed the internal PnP check, but none supplied a valid depth
scale anchor and the sequence endpoints were not covered. Against publisher
cameras, those nine poses have median translation error 1.40 m and rotation
error 4.43 degrees; the predicted focal length is 1.55 times the calibrated
value at the median. Internal reprojection checks therefore do not establish
metric camera accuracy. This candidate remains unavailable for contact/G1
export. Known calibration must be connected to motion registration and glove
detection addressed before that endpoint can be evaluated.

`motion-calibrated.json` forks the same inference with the publisher camera
track. Its single `videos[].calibrated_capture` binding checks the video,
timestamps and the photo world's capture provenance. All 20 camera poses and
resized intrinsics are retained exactly. The depth-confidence gate still fails,
so the output is a camera-only candidate with no hand/contact reference. This
is a calibration import check, not an improvement in RGB camera estimation.

Run the original motion request first to produce its verified inference cache:

```bash
.venv-map/bin/python -m ego_sim workflow init \
  --request examples/public-loco/adt/motion.json --run runs/public-adt/motion
.venv-map/bin/python -m ego_sim workflow run --run runs/public-adt/motion
.venv-map/bin/python -m ego_sim workflow fork \
  --from-run runs/public-adt/motion \
  --request examples/public-loco/adt/motion-calibrated.json \
  --run runs/public-adt/motion-calibrated
.venv-map/bin/python -m ego_sim workflow run --run runs/public-adt/motion-calibrated
```

The example uses the baseline and photo output created above. The first local
calibrated run used their verified source-archive reproductions instead; its
frozen request remains unchanged. Inspect native comparisons and submit a
hash-bound rejection for missing hands; execution completion is not acceptance.

The third configuration uses `capture-narrow.json` (`focal_px: 512`, unchanged
resolution and timestamps) and corresponding `background-narrow`/`motion-narrow`
requests. It tests a narrower rectified field of view without changing model
weights or confidence thresholds. The investigation remains limited to three
scientific configurations; changing output directories does not reset it.

The narrow-view run passed the unchanged depth-scale check at all 20 samples
(global scale 1.1299). Four left-hand observations passed projection screening,
covering approximately 7–8.5 s; both right-hand detections failed screening.
The full-hand stage exported 45 valid left-hand frames at 30 Hz, preserving
the wrist trajectory and calibrated cameras. These are unrepaired source
references, not contact success. The full-sequence hand review remains rejected
because the right hand and most source times are unavailable. The short left-hand
holding interval can continue into task-object and contact evaluation without
inventing the missing hand.

Run the current sequence in fresh directories after downloading the source and
installing the documented model/native runtimes:

```bash
.venv-adt/bin/python -m ego_sim.validation.adt \
  examples/public-loco/adt/capture-narrow.json runs/public-adt/capture-narrow
.venv-map/bin/python -m ego_sim.validation.adt \
  examples/public-loco/adt/background-narrow.json runs/public-adt/background-narrow-inputs.json
.venv-map/bin/python -m ego_sim photos runs/public-adt/background-narrow-inputs.json \
  runs/public-adt/background-narrow --backend calibrated \
  --segmentation examples/public-loco/adt/background-narrow-segmentation.json \
  --mesh-python .venv-map/bin/python --sim-python .venv-interaction-cpu/bin/python \
  --software-render
.venv-map/bin/python -m ego_sim photos export \
  runs/public-adt/background-narrow/scene runs/public-adt/baseline-narrow
.venv-map/bin/python -m ego_sim workflow init \
  --request examples/public-loco/adt/motion-narrow.json --run runs/public-adt/motion-narrow
.venv-map/bin/python -m ego_sim workflow run --run runs/public-adt/motion-narrow
.venv-map/bin/python -m ego_sim workflow init \
  --request examples/public-loco/adt/hands.json --run runs/public-adt/hands-current
.venv-map/bin/python -m ego_sim workflow run --run runs/public-adt/hands-current
.venv-map/bin/python -m ego_sim.validation.adt \
  examples/public-loco/adt/objects.json runs/public-adt/objects
.venv-map/bin/python -m ego_sim plan run examples/public-loco/adt/plan.json
```

`objects.json` selects five publisher instance IDs, fitting frames and reviewed
human texture exclusions. The adapter fuses metric depth in each moving object's
local frame, exports textured observed GLBs and interpolates annotated object
poses into the existing episode. Camera, head, hand and time arrays remain
unchanged; 25 original episode arrays and the complete hand sidecar were checked.
Background surfaces, object visuals and CoACD collision completion remain separate.
The original photos/videos, model weights and derived imagery are not packaged.

The root plan runs asset construction, scene assembly, contact repair, native
video, a self-contained playback bundle and G1 center export. It consumes verified
candidate outputs without accepting their reconstruction. The current local run
is `runs/public-adt/contact-current`; it contains the same third scientific
configuration after a distance-interface fix. No camera, model or gate search
was restarted.

At the first captured view, mug/vase/bowl/fork silhouette IoUs are
0.919/0.882/0.869/0.789; spoon IoU is 0.589 and fails the fixed 0.65 gate.
These are fitting-view checks against publisher labels, not unseen RGB accuracy.
Missing table/background surfaces and incomplete utensil geometry remain visible.

The left-hand repair uses only 7.0–8.4667 s, fixes publisher object motion and
withholds source image 15. Its 31 contact samples have collision-gap P90 0.528 mm,
observed-visual-gap P90 1.581 mm, maximum collision penetration 2.079 mm and
withheld image error 17.82 px. Slip P90 is 0.08059 m/s, failing the unchanged
0.06 m/s gate. The observed mug surface is open, so signed visual penetration
is unavailable. With only one withheld hand image and no independent recording,
this remains a rejected contact/scene candidate.

The run exposed false negative signed distances outside the collision AABB in
ray-based occupancy. Convex collision unions now determine signs with component
halfspaces while keeping distance magnitude on the union surface. A read-only
recheck corrected the first run's apparent 95 mm penetration to 2.4 mm; the fresh
fit above uses the corrected implementation. All metrics, checks and frozen
trajectories for the previous 12 desk PnP episodes remain unchanged.

All 31 G1 references preserve the repaired contact-center XYZ with zero numerical
alignment error, with head adaptation disabled. This is not Dex3 surface contact,
whole-body reachability or dynamics validation. The current native movie is
`runs/public-adt/contact-current-demo/movies/tabletop.mp4`; the scene uses textured
meshes, not a newly trained 3DGS background.

## Clean CPU reproduction

The [motion installation](../../../docs/installation.md#4-install-the-selected-components)
now uses a separate `motion` extra and a matching CPU Torch/TorchVision pair.
`requirements-egohsi3r.txt` delegates to this extra. Fresh installation exposed
missing `einops`, detector-checkpoint `dill` and model-checkpoint `omegaconf`;
all are explicit dependencies. Inference disables automatic package installation.
`workflow step/run` also returns a nonzero exit code for execution failure or
evidence blockage while retaining its JSON diagnostics. A completed but rejected
quality candidate is a separate outcome.

The local reproduction is `runs/public-adt/motion-portable`: a fresh pinned
EgoHSI3R checkout with the declared patch, no inherited site-packages, and fresh
inference outputs. The video, licensed weights and calibrated background were
reused after hash checks. All 312 raw/decoded arrays, 15 filtered arrays and 53
compared registered/exported arrays match exactly. The full-hand reproduction
also matches all 64 compared hand-sidecar and task-scene arrays. It reuses the
verified five-object scene after checking that its cameras, timestamps and
wrists exactly match the fresh motion export; it does not reconstruct that
geometry again.

To reproduce this separation, point `motion_python` at the new motion environment
and `hand_python` / `sim_python` at the clean contact environment. Use fresh
requests/runs with `workflow fork`; leave existing frozen runtime profiles and
outputs unchanged. RGB registration can use the contact environment's SIFT and
geometry dependencies here; background SAM segmentation still needs its own
documented runtime. This checks the CPU hand path, not a clean installation of
all photo/depth/segmentation/3DGS backends, and it does not change candidate 3/3
or any reconstruction/contact acceptance threshold.

`runs/public-adt/portable-plan.json` then executes fresh contact repair and
delivery from those hands. All 18 contact arrays, all 18 G1 arrays and every
contact metric/check match the previous run exactly. The new self-contained
38-file bundle is `runs/public-adt/contact-portable-demo`; its movie is
`movies/tabletop.mp4`. All 31 G1 samples preserve the repaired center exactly.
Slip and incomplete geometry still fail, so the bundle remains unaccepted.
