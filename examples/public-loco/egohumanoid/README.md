# EgoHumanoid RGB carrying example

This recipe uses the public human recording's 48–68 s carton-carry interval.
The source camera, hands and object motion are inferred from RGB. Seven reviewed
frames from the same recording supply background views; they do not constitute
independent validation. The bin and carton geometry are explicit priors.

Run from the repository root after following [installation](../../../docs/installation.md).
Download the pinned files using [`../source.json`](../source.json) and the
[manifest downloader](../README.md). Configure `runtimes.json` for the installed
Pi4, vision and hand/simulation environments. The following commands use the
checked local environment names; Pi4 requires CUDA. Start with a fresh
`runs/public-egohumanoid` directory.

```bash
.venv-map/bin/python -m ego_sim inventory \
  data/public-loco/egohumanoid/example/human/videos/chunk-000/observation.images.left/episode_000000.mp4 \
  runs/public-egohumanoid/inventory --samples 24 --max-size 960
.venv-map/bin/python -m ego_sim photos \
  examples/public-loco/egohumanoid/photos.json runs/public-egohumanoid/photo \
  --backend pi4 --profile configs/photo-pi4.json \
  --segmentation examples/public-loco/egohumanoid/photo-segmentation.json \
  --inference-python .venv-moge/bin/python --mesh-python .venv-map/bin/python \
  --sim-python .venv-interaction-cpu/bin/python --no-render --software-render
.venv-map/bin/python -m ego_sim photos export \
  runs/public-egohumanoid/photo/scene runs/public-egohumanoid/baseline
```

`photos.json` selects the exact source images and their order using relative
paths and hashes, without copying a curated image folder. Inspect the inventory
contact sheet and `photo/scene/segmentation/segmentation.jpg`. The moving hands,
carton and cushion must stay excluded from the static surface. Export verifies
the completed photo run and carries its input/artifact/code dependencies into
the scene baseline; it does not certify metric scale or complete geometry.

Recover camera and hand motion, then prepare the source-bound bin/lid masks:

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export PYOPENGL_PLATFORM=egl MPLCONFIGDIR=/tmp/ego-mpl WARP_CACHE_PATH=/tmp/ego-warp
.venv-map/bin/python -m ego_sim plan run \
  examples/public-loco/egohumanoid/plan.json --until motion
.venv-map/bin/python -m ego_sim.perception.segmentation segment \
  runs/public-egohumanoid/bin-masks examples/public-loco/egohumanoid/bin-prompts.json \
  --images examples/public-loco/egohumanoid/bin-images.json
```

Inspect `bin-masks/segmentation.jpg` before continuing. The image selection binds
the three source captures at 57, 60 and 61.5 s; its paths refer to the initial
attempt of this fresh recipe. If a failed stage needs another attempt, inspect
its logs and fork/rebind the evidence rather than replacing frozen files.

```bash
.venv-map/bin/python -m ego_sim plan run examples/public-loco/egohumanoid/plan.json
.venv-map/bin/python -m ego_sim demo status runs/public-egohumanoid/demo
.venv-map/bin/python -m ego_sim retarget status runs/public-egohumanoid/g1-references/carton-carry
```

The six stages are motion, assembly, full hand, rigid object motion, task
trajectory and surface contact. The bin and carton share one assembly request.
Upstream scene/inference paths are bound by the root plan, and delivery needs no
separate gallery configuration. Hand-occlusion refinement runs for fresh masks
as well as cached observations; fresh raw masks remain in `rigid.observe/.../raw`.
`occlusion-prompts.json` and `events.json` bind source images and preserve the
reviewed event brackets. Support contact inside the bin remains unobserved.

The expected output is `runs/public-egohumanoid/demo/movies/carton-carry.mp4`.
The plan also exports `g1-references/carton-carry` from that verified bundle,
with head disabled; no separate G1 scene path is needed.
Keep execution, delivery and quality acceptance separate. The prior run failed
bin geometry and contact checks; the moving lid, complete background and support
geometry are unfinished. The carton can deform, while this model is rigid.
G1 export preserves the repaired contact center but does not validate Dex3
contact or whole-body control. This recipe retains the existing scientific
parameters and thresholds; it must not be used to reset repair budgets. See
[recorded results](../../../docs/public_loco_resources.md).

## Add observed background from the video

After the contact recipe, this optional plan reuses its completed contact run
and adds a visual background candidate. It samples eight additional views from
the same recording, uses reviewed foreground exclusions, runs MoGe depth and
photo localization, and merges only uncovered surfaces supported by two views.
The contact files and collision assets remain unchanged. No independent
validation is available, so the background cannot be accepted.

```bash
.venv-map/bin/python -m ego_sim inventory \
  data/public-loco/egohumanoid/example/human/videos/chunk-000/observation.images.left/episode_000000.mp4 \
  runs/public-egohumanoid/background/inventory --samples 155 --max-size 768
.venv-map/bin/python -m ego_sim plan run \
  examples/public-loco/egohumanoid/background-plan.json
.venv-map/bin/python -m ego_sim demo status runs/public-egohumanoid/background/demo
```

Use fresh output directories. The example requires the MoGe-3 checkpoint and
depth runtime declared in `background.json`; keep the offscreen environment
variables from above. Inspect the segmentation and native comparison in the
background workflow. `background-prompts.json` removes carpet false positives
and excludes both the bin body and moving lid from static fusion. The final
video is `runs/public-egohumanoid/background/demo/movies/carton-carry.mp4`.
This is configuration 3/3 of the foreground/background investigation, not a
new repair budget. Further quality claims require additional source evidence.

## Articulated lid diagnostic

The optional `lid-plan.json` continues from the background scene and adds a
passive hinged lid while preserving the repaired contact reference. This is
the rejected final configuration (3/3) of the existing bin investigation, not
an accurate lid reconstruction or a new tuning budget. Closed views partially
match, but the hand-specified hinge/angle priors fail all four open-lid views.

```bash
.venv-map/bin/python -m ego_sim.perception.segmentation segment \
  runs/public-egohumanoid/lid/masks examples/public-loco/egohumanoid/lid-prompts.json \
  --images examples/public-loco/egohumanoid/lid-images.json
.venv-map/bin/python -m ego_sim workflow fork \
  --from-run runs/public-egohumanoid/assembly \
  --request examples/public-loco/egohumanoid/lid.json \
  --run runs/public-egohumanoid/lid/workflow
.venv-map/bin/python -m ego_sim plan run examples/public-loco/egohumanoid/lid-plan.json
.venv-map/bin/python -m ego_sim demo status runs/public-egohumanoid/lid/demo
```

Use fresh outputs, inspect `masks/segmentation.jpg`, then run workflow
`status`, `diagnose` and `next` before advancing the plan. The final movie is
`runs/public-egohumanoid/lid/demo/movies/carton-carry.mp4`; inspect the source,
ego and orbit panels together with every `assembly.review` instance image.
Submit a hash-bound rejection when reproducing the recorded failure.

Reference playback interpolates the hinge angle; free simulation retains the
passive joint without prescribing its motion. These are separate behaviors.
The original arrays and contact files are preserved, but a new obstacle does
not inherit contact acceptance. Contact preparation includes moving actors
even when an old static collision-prefix list omits their names. Source-driven
hinge geometry still needs constraints. The optional `hinge.landmarks` interface
now fits angles from source pixels with fixed cameras, geometry and joint limits;
it does not recover the hinge itself. In the additional bounded diagnostic,
both marked open views saturated at 1.55 rad with 59 and 112 px RMS residuals.
Angle fitting alone did not resolve the rejected scene; the recipe above retains
its original configuration and budget.

## Gaussian background appearance

After the background plan, `appearance-plan.json` trains gsplat on the five
registered, foreground-masked video views. It keeps the observed surface anchors,
collision geometry, cameras and contact reference fixed; only colors, opacities
and bounded Gaussian scales are learned. The rejected lid prior is not included.
The example needs the optional CUDA runtime described in [installation](../../../docs/installation.md).

```bash
export CUDA_HOME="$PWD/.venv-splat/cuda"
export TORCH_EXTENSIONS_DIR="$PWD/.venv-splat/torch-extensions"
export PATH="$PWD/.venv-splat/bin:$PATH" MAX_JOBS=2
# RTX 5060 Laptop; select the architecture of your own GPU.
export TORCH_CUDA_ARCH_LIST=12.0
.venv-map/bin/python -m ego_sim plan run \
  examples/public-loco/egohumanoid/appearance-plan.json
.venv-map/bin/python -m ego_sim demo status runs/public-egohumanoid/gaussian/demo
```

Keep the offscreen environment variables above. Use fresh outputs and your own
CUDA toolkit path. Inspect all five `appearance.review` panels: source, native
mesh, initial Gaussian, fitted Gaussian and hybrid. These are fitting views;
neither low training error nor a complete movie supplies independent validation.
The review rejects image-error regressions against the native mesh as well as
poor coverage. Exact thresholds and source masks are not relaxed.

The movie is `runs/public-egohumanoid/gaussian/demo/movies/carton-carry.mp4`.
Its ego and orbit panels combine trained Gaussians with native task objects.
Observed mesh visibility keeps hands and objects in front; uncovered pixels
retain native rendering. This is a background appearance layer, with no Gaussian
collision or free-grasp claim. Interactive Viser geometry remains mesh-based;
Gaussian rendering is available in the offscreen videos and native ego panel.

## Combined delivery after contact changes

`integrated-plan.json` records the local integration run: verified fused background
and Gaussian appearance feed the corrected contact stage, followed by video and
G1 export. It requires the existing runs named in the plan. A contact-only rerun
from the earlier task scene omits these later visual assets; use this combined
plan for the complete candidate. This preserves the scientific settings and does
not certify the remaining object geometry or scene coverage.
Use the CUDA environment exports above, including the runtime's `bin` directory
on `PATH` for Ninja, in a terminal with GPU access.

```bash
.venv-map/bin/python -m ego_sim plan run examples/public-loco/egohumanoid/integrated-plan.json
```
