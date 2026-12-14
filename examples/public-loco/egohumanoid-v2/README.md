# EgoHumanoid-V2 articulated contact candidate

The official sample contains three 1280×720, 50 Hz human videos: closing a
laptop, opening a fridge and pulling a curtain. Their synchronized motion
NPZs contain 29 G1 joint angles, joint names and FPS. They do not supply root
poses, world cameras, object poses or contact ground truth. This recipe uses
RGB from the fridge task; supplied G1 angles are not imported as hand targets.

Download `source.json` with the [manifest downloader](../README.md). It pins
repository commit `682199e7b62c33495d88aa7050bffc58d6746eaf` and attachment hashes.
Configure the shared [runtime profile](../egohumanoid/runtimes.json) and installed
models as described in [installation](../../../docs/installation.md). From the
repository root, with a fresh `runs/public-egohumanoid-v2` directory:

```bash
.venv-map/bin/python -m ego_sim inventory \
  data/public-loco/egohumanoid-v2/videos runs/public-egohumanoid-v2/inventory \
  --samples 16 --max-size 1280
.venv-map/bin/python -m ego_sim photos \
  examples/public-loco/egohumanoid-v2/photos.json runs/public-egohumanoid-v2/photo \
  --backend pi4 --profile configs/photo-pi4.json \
  --segmentation examples/public-loco/egohumanoid-v2/photo-segmentation.json \
  --inference-python .venv-moge/bin/python --mesh-python .venv-map/bin/python \
  --sim-python .venv-interaction-cpu/bin/python --no-render --software-render
.venv-map/bin/python -m ego_sim photos export \
  runs/public-egohumanoid-v2/photo/scene runs/public-egohumanoid-v2/baseline
.venv-map/bin/python -m ego_sim plan run \
  examples/public-loco/egohumanoid-v2/plan.json --until motion
```

Inspect the source sheets and photo segmentation before advancing motion.
The seven selected photos exclude the human and refrigerator, including its
moving reflective door. All views come from one recording; this is not
independent validation.

Prepare the exact source-bound cabinet/door masks, inspect
`assembly-masks/segmentation.jpg`, then continue:

```bash
.venv-map/bin/python -m ego_sim.perception.segmentation segment \
  runs/public-egohumanoid-v2/assembly-masks \
  examples/public-loco/egohumanoid-v2/assembly-prompts.json \
  --images examples/public-loco/egohumanoid-v2/assembly-images.json
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export PYOPENGL_PLATFORM=egl MPLCONFIGDIR=/tmp/ego-mpl WARP_CACHE_PATH=/tmp/ego-warp
.venv-map/bin/python -m ego_sim plan run \
  examples/public-loco/egohumanoid-v2/plan.json
.venv-map/bin/python -m ego_sim demo status \
  runs/public-egohumanoid-v2/contact-demo
.venv-map/bin/python -m ego_sim retarget status \
  runs/public-egohumanoid-v2/g1-references/open-fridge
```

The plan binds motion outputs into full-hand reconstruction, constructs
independent cabinet and hinged-door assets, then fits contact and exports G1.
Geometry, source-pixel landmarks,
angle keys and native mask checks are in `assembly.json`; there is no fridge
pose-repair script. Dimensions, hidden surfaces and hinge motion remain priors.
Inputs refer to the first attempt of this fresh recipe. Changed settings or
failed attempts need a new fork and evidence bindings, not in-place edits.

The current recipe is the final camera/scale configuration (3/3): 384 input
and the existing bidirectional flow matcher. It recovers 40 passing PnP cameras
and three early depth-scale anchors without lowering gates. All cameras remain
independent of the depth-scale validity mask. Full-hand reconstruction exports
482 left-hand and 528 right-hand samples on the 586-sample canonical timeline.
These are model estimates, not calibrated camera or contact ground truth.

Inspect `assembly/operations/assembly.review/000/comparison.jpg`,
`contact/operations/surface_contact.review/000/comparison.jpg` and
`contact-demo/movies/open-fridge.mp4`. Closed-door IoU is 0.871, but open-door
IoU is 0.164 against the unchanged 0.8 gate. Hand projections and background
coverage also remain inaccurate. `videos[].contact_target: "door"` selects the
existing hinged instance for hand-only fitting; its motion stays fixed, and
frame interpolation follows the hinge angle. Other participants stay obstacles.
No duplicate free object or changed primary trajectory is introduced.

This recipe deliberately preserves the estimated source hand center over the
reviewed 15–17 s interval. Contact gap P90 improves from 0.430 to 0.319 model
units, but slip and held-out image error worsen; the candidate is rejected.
Preserving an inaccurate input center cannot repair scene/hand alignment.
The 61-sample G1 reference aligns its grasp center numerically, but prescribed
Dex3 geometry remains roughly 0.296 model units from the door at gap P90.
These are failure diagnostics, not successful contact or metric grasp results.
The 196-frame mesh video includes original playback outside the repaired window;
there is no 3DGS or robot policy in this recipe.

`events.json` binds observed contact at 15 and 17 s and broadly brackets onset
and release using 0 and 19.5 s. It does not invent exact event times or lift-off.
The input checker uses the same event scheduler as preparation before loading
MANO or native simulation.

The earlier 384/SIFT candidate had cameras but no hand scale; a 512/SIFT trial
was unlocalized at the first frame. Camera-only output preserves missing hands,
and entirely unlocalized batches report `insufficient_evidence` before export.
Use `--until motion` or `--until assembly` for component inspection. See the
[executed results and limitations](../../../docs/public_loco_resources.md).
