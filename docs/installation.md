# Installation and model preparation

Run commands from the repository root. Linux and Python 3.11 are the current
reference platform. The workflow uses POSIX file locks; Windows is not tested.
Use an editable source checkout: source snapshots, configs and scripts live
alongside the Python package. A standalone wheel is not the supported distribution.

## Choose an installation tier

Run `python -m ego_sim models --preflight TIER` from an editable checkout. Use `--runtimes path/to/profile.json` to override the template. Each row lists the stage, interpreter, model names, licensing steps, missing prerequisites and actions. Exit code 1 means at least one required stage is blocked. A pass covers file availability and imports. It does not grant a license, load checkpoints, verify the GPU driver for every model or guarantee reconstruction quality.

### Tier 1 · Synthetic transfer

Use the [README quick start](../README.md#快速开始) with one CPU environment. Activate it and run `python -m ego_sim models --preflight synthetic`. Without a profile this probes the active interpreter. No upstream checkout, model or dataset is required. The four videos and their G1 references exercise only the calibrated, kinematic endpoint.

### Tier 2 · Public examples

Start with [HOT3D](../examples/public-loco/hot3d/README.md). Read the dataset terms, obtain the pinned files, the annotation decoder, SAM2 and licensed MANO_RIGHT, and install DexAgent for contact. Follow the component recipes below. Use one vision interpreter and one combined contact/simulation interpreter. Point both hand and sim roles to the latter. The example names it `.venv-interaction-cpu`; if using `.venv-contact`, update the interpreter in the commands and profile. Run `python -m ego_sim models --preflight public` against `examples/public-loco/runtimes.json` before importing. Provide the decoder on PYTHONPATH as shown in the example. The RGB [EgoHumanoid recipe](../examples/public-loco/egohumanoid/README.md) instead uses the photo and motion roles from tier 3. Inventory and source inspection can run before installing the neural runtimes.

### Tier 3 · Your captures

First read the [capture protocol](capture_protocol.md). Install the components used in the [contact pipeline](contact_workflow.md) and adapt `examples/contact-pipeline/runtimes.json`. Run `python -m ego_sim models --preflight own` on the target machine. For optional SAM 3 add `--segmentation-backend sam3`. The preflight covers the standard path. Optional SAM 3D Objects and FoundationPose have separate upstream environments and access restrictions documented in [object adapters](object_model_adapters.md).

| Role | Stages and model files | Sharing and constraints |
|---|---|---|
| Active Python or sim_python | Synthetic fit, native assembly and playback, G1 export. No weights | One CPU Torch, mjlab and Mesa EGL environment suffices. Use the pinned mjviser version below to avoid replacing the MuJoCo namespace. |
| hand_python and sim_python | Hand decoding, native contact and review. MANO_RIGHT and DexAgent sources | Both roles can use the contact extra. The own-data template shares .venv-contact. Tier 1 needs only sim. |
| vision_python | RGB inventory, masks and geometry. GroundingDINO and SAM2 or SAM 3. The HOT3D prompt route only needs SAM2 | Keep segmentation packages out of the minimal viewer. Geometry uses OpenCV headless while motion pins the desktop wheel. Avoid installing both cv2 providers together. |
| photo_python | Photo pointmaps. Pi4 checkpoint | Pi4 needs CUDA and compiled FlexGEMM. A CPU rendering environment cannot replace it. |
| depth_python | Depth prediction. MoGe-3 checkpoint | Use the patched upstream source. GPU refinement has additional requirements. Share with Pi4 only in a verified compatible build. |
| motion_python | RGB camera and hand inference. EgoHSI3R, detector, mean parameters, MANO | Uses the pinned TorchVision and Transformers stack. A combined motion and contact runtime is possible with compatible builds. Check native operators before reuse. |
| appearance_python, pose_python | Optional gsplat rendering or FoundationPose weights | Additional compiled CUDA dependencies, including nvdiffrast and PyTorch3D for pose. These roles are outside the three default checks. |

The next sections give reusable component recipes. Select just the rows for your tier. Profile paths are relative to the profile, and checkpoint paths use the repository layout in `configs/model-stack.json`.

## 1. Lightweight tools

```bash
python3.11 -m venv .venv-map
.venv-map/bin/python -m pip install -e .
.venv-map/bin/python -m ego_sim --help
.venv-map/bin/python -m ego_sim workflow catalog
.venv-map/bin/python -m ego_sim models
```

No checkpoint or GPU is needed. `models` reporting `ready: false` is expected
before weights are installed; the command inventories files, not neural runtime
health. CI builds a source archive, installs its `geometry,captures,robot` extras and
runs the tests from the unpacked archive. This also checks the shipped examples.

## 2. Separate runtime environments

| Request key | Suggested environment | Needed for |
|---|---|---|
| `vision_python` | `.venv-map/bin/python` | CLI, video sampling, detection/segmentation, registration and mesh operations |
| `photo_python` | `.venv-pi4/bin/python` | Pi4 CUDA inference |
| `depth_python` | `.venv-moge/bin/python` | MoGe-3 depth |
| `motion_python` | `.venv-motion/bin/python` | EgoHSI3R inference and raw MANO decoding |
| `hand_python` | `.venv-contact/bin/python` | Registered MANO reconstruction, contact fitting and review |
| `sim_python` | `.venv-sim/bin/python` or shared `.venv-contact/bin/python` | Native mjlab rendering and collision checks |

These paths are defaults in example JSON, relative to the request file. They are
not mandatory environment names. Update all runtime paths to actual executable
paths; do not resolve a venv Python symlink to its system interpreter. A combined
hand/sim environment must also contain the simulator dependencies needed by its
review steps. The full-hand contact `review` runs in `hand_python`.

The complete example shares `examples/contact-pipeline/runtimes.json` across
stages. A request accepts either an inline mapping or `"runtimes": "runtimes.json"`;
profile paths resolve from the profile's directory, preserving venv symlinks.
The profile is included in frozen input dependencies.

```bash
.venv-map/bin/python -m ego_sim models --runtimes examples/contact-pipeline/runtimes.json
.venv-map/bin/python -m ego_sim bootstrap examples/contact-pipeline/bootstrap.json --check
```

These checks import runtime dependencies without loading model weights. They
detect missing Pi4/FlexGEMM support, Torch/TorchVision import mismatches and CUDA
visibility in the calling process. A sandbox can hide a working host GPU; check
the intended inference execution context before diagnosing a missing driver.
Failed checks return a nonzero exit status and do not create a reconstruction.

The upstream models require different Torch/Transformers/NumPy combinations.
`requirements-*.txt` and `third_party.lock.json` are component/provenance records,
not a single universally solvable lockfile. Never install every upstream's
requirements into a shared training environment. This source release has not
repeated a clean full-stack download/build/inference run.

## 3. Obtain pinned upstream checkouts

Read [third-party terms](../THIRD_PARTY_NOTICES.md) first. None of the upstream
repositories or weights are included in the source package. Clone each required
repository at the commit in `third_party.lock.json`:

```python
import json
import subprocess
from pathlib import Path

lock = json.loads(Path("third_party.lock.json").read_text())
folders = {"Pi4": "Pi4", "MoGe-3": "MoGe", "EgoHSI3R": "EgoHSI3R",
           "sam2": "sam2", "DexAgent": "DexAgent"}
Path("third_party").mkdir(exist_ok=True)
for name, folder in folders.items():
    row = lock[name]
    dest = Path("third_party") / folder
    if dest.exists():
        raise RuntimeError(f"Inspect existing checkout before reusing: {dest}")
    subprocess.run(["git", "clone", row["url"], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", row["commit"]], check=True)
    if row.get("local_patch"):
        patch = str(Path(row["local_patch"]).resolve())
        subprocess.run(["git", "-C", str(dest), "apply", "--check", patch], check=True)
        subprocess.run(["git", "-C", str(dest), "apply", patch], check=True)
```

Run the snippet only for a new setup; it intentionally stops on existing folders.
The MoGe patch lazily imports sparse refinement, and the EgoHSI3R patch fixes a
main-guard indentation issue. A patch mismatch needs inspection, not a forced
application. ContactOpt's small adapter and license are already included under
`ego_sim/` and `licenses/`; cloning the full ContactOpt project is unnecessary.
DexAgent is used for its geometry helpers only.

## 4. Install the selected components

**Geometry and simulator.** These commands do not install the neural backends:

```bash
.venv-map/bin/python -m pip install -e '.[geometry]'
python3.11 -m venv .venv-sim
.venv-sim/bin/python -m pip install -e '.[sim]'
```

The simulator distribution chooses its required Torch/Warp dependencies. Follow
[mjlab installation](https://mujocolab.github.io/mjlab/) for your platform and GPU.
Mesa EGL may be used for native offscreen rendering; it does not provide CUDA
inference. A supported NVIDIA driver/CUDA combination is needed for GPU stages.

The `sim` extra fixes `mjviser==0.0.14` alongside `mjlab==1.6.0`. A clean install
without this bound selected `mjviser 0.0.17`, whose `mujoco-core>=4.0.1` dependency
overwrote the `mujoco` namespace supplied by MuJoCo 3.11. Package dependency checks
passed, but native imports failed. This is why an import/render check is needed
in addition to `pip check`. Use a fresh environment for the recipe below.

**Contact from existing hand references.** Calibrated MANO annotations and
previously reconstructed full hands can use a CPU environment with this project's
`contact` extra (geometry, simulator and SMPL-X):

```bash
python3.11 -m venv .venv-contact
.venv-contact/bin/python -m pip install \
  torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-contact/bin/python -m pip install -e '.[contact]'
.venv-contact/bin/python -m pip check
.venv-contact/bin/python -c 'import torch, torchvision, smplx, open3d, mujoco, mjlab; assert torchvision.extension._has_ops()'
```

The two CPU packages must come from the same official index: installing CPU
Torch alone let the simulator's training dependency pull a different TorchVision
build, which failed its native operator import. These versions were checked on
Linux/Python 3.11 in a fresh environment without inherited site-packages. Licensed
MANO weights and the pinned DexAgent geometry checkout remain separate inputs.
HOT3D also uses its pinned publisher decoder. RGB hand inference still needs the
EgoHSI3R environment below; it is not a dependency of reference-only contact repair.
Point both `hand_python` and `sim_python` at this environment for contact/review.
The [HOT3D recipe](../examples/public-loco/hot3d/README.md#clean-cpu-source-installation-check)
records the executed import, asset rebuild, contact fit, native video and G1
reference check, including unchanged quality failures. Its source data and model
assets were reused; the Python environment and outputs were fresh.

**G1 reference geometry and video.** The small `robot` extra installs MuJoCo 3.12
and video encoding without mjlab/Torch. Use it in a separate CPU environment;
mjlab currently requires MuJoCo 3.11. The [robot video recipe](g1_retarget.md#原生-3d-视频)
checks declared collision geometry at unchanged reference poses. MuJoCo 3.12
includes the [mesh-distance fix](https://github.com/google-deepmind/mujoco/issues/3383).
Inconsistent native distance/witness results are recorded as unmeasured, including
in older environments that can still render the video. These diagnostics do not
verify grasp dynamics or alter source contacts.

**Optional Gaussian appearance.** Use a separate `.venv-splat` with CUDA-enabled
Torch compatible with the GPU, then install `-e '.[sim,appearance]'` in it.
`appearance_python` selects that runtime. Root-plan delivery detects Gaussian
assets and chooses it automatically; mesh-only `sim_python` can remain separate.
The checked runtime uses Python 3.11, Torch 2.11.0+cu128, gsplat 1.5.3 and CUDA
12.8.93 on an RTX 5060 Laptop. This reused an existing Torch environment; a clean
installation has not been verified.

gsplat builds its CUDA rasterizer on first use. A working CUDA toolkit containing
`nvcc`, headers and libraries is required in addition to Torch's runtime. Set
`CUDA_HOME` to that toolkit, put the environment's `bin` on `PATH` for Ninja, and
set `MAX_JOBS=2` if compiler memory is limited. `TORCH_CUDA_ARCH_LIST=12.0` is the
checked GPU's architecture, not a portable default. The local toolkit is under
`.venv-splat/cuda`; users must supply their own toolkit path. First compilation
took about 162 seconds; subsequent runs reuse the extension cache. Mesh-only
workflows do not import gsplat or require this environment.

**Detection/segmentation.** Install a matching Torch + TorchVision pair for your
CPU or CUDA target in `.venv-map`, then:

```bash
SAM2_BUILD_CUDA=0 .venv-map/bin/python -m pip install \
  --no-build-isolation -r requirements-reconstruction.txt
```

`SAM2_BUILD_CUDA=0` avoids building its optional CUDA extension; it is not a global
instruction forcing every model to run on CPU. Detection code can select CUDA
when available. The pinned GroundingDINO adapter uses Transformers 4.57.6.

**Pi4.** Create `.venv-pi4`, install the pinned upstream's CUDA dependencies and
its package, then install this project in that environment. For example, after
checking the upstream CUDA requirements:

```bash
python3.11 -m venv .venv-pi4
.venv-pi4/bin/python -m pip install -e third_party/Pi4
.venv-pi4/bin/python -m pip install -e .
```

The current wrapper explicitly rejects CPU inference. It can reuse verified
completed predictions for CPU meshing; it does not silently substitute a model.

**MoGe.** Create `.venv-moge`, apply the recorded patch, then follow the pinned
upstream installation and install Ego Sim editable in that environment. CPU
inference needs `refine_steps=0`; sparse refinement requires CUDA. The full
upstream dependency graph includes GPU-related packages, so a CPU inference
option does not imply that all upstream packages build without a CUDA toolchain.
Do not treat the CPU option as a complete installer recipe.

**RGB motion inference.** With the pinned, patched EgoHSI3R checkout from step 3,
install this wrapper's `motion` extra in a separate environment:

```bash
python3.11 -m venv .venv-motion
.venv-motion/bin/python -m pip install \
  torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.venv-motion/bin/python -m pip install -e '.[motion]'
.venv-motion/bin/python -m pip check
.venv-motion/bin/python -c 'import torch, torchvision, transformers, smplx, roma, ultralytics, einops; assert torchvision.extension._has_ops()'
```

Set `motion_python` to this interpreter and `motion.device` to `cpu`. Keep
registration in `vision_python` and registered hand/contact work in the contact
environment above. The extra includes the runtime used by Ego Sim's inference
wrapper; it does not install the upstream training or interactive viewer stack.
The legacy `requirements-egohsi3r.txt` delegates to this same extra, so it no
longer maintains a conflicting NumPy pin. Official model/detector checkpoints,
MANO assets and upstream source remain separate required inputs.

`motion` uses `opencv-python` as required by its detector; geometry/contact use
the headless distribution. Keep these environments separate to avoid two
distributions writing the same `cv2` namespace. The CPU recipe does not certify
CUDA inference; use a compatible Torch/TorchVision pair for that execution target.

The ADT reproduction used a fresh Python 3.11 environment and fresh pinned
EgoHSI3R source, with only the declared import-guard patch. Its 20 RGB predictions
and MANO decode reproduce all 312 saved arrays exactly. The source video and
licensed checkpoints were reused after hash checks; inference outputs were
recomputed. Registration/export in the separate clean contact runtime also
reproduce the compared 53 arrays exactly. See the
[ADT recipe](../examples/public-loco/adt/README.md) for the scene-quality limits.
This verifies this CPU hand path, not a clean installation of every neural backend.

For an already prepared compatible installation,
`scripts/prepare_interaction_cpu.py --sites ...` can make a local CPU overlay.
This is an advanced reuse helper, not the recommended clean-install path. Supply
explicit Python-compatible site-packages directories in CPU Torch/TorchVision
first order; do not use it to mix incompatible runtimes.

## 5. Obtain model files separately

The expected minimal layout is:

```text
models/
├── pi4/model.safetensors
├── moge-3-vitl/model.pt
├── egohsi3r/
│   ├── egohsi3r.pth
│   ├── detector.pt
│   └── mano/mano_mean_params.npz
├── mano/MANO_RIGHT.pkl
├── sam2/sam2.1_hiera_tiny.pt
└── hf/hub/models--IDEA-Research--grounding-dino-tiny/...
```

- Pi4: the `yyfz233/Pi4` model repository and revision recorded in the lock file.
- MoGe: `Ruicheng/moge-3-vitl`; verify `model.pt` against the recorded SHA256.
- EgoHSI3R: the upstream ModelScope source, plus its WiLoR detector and mean
  parameters as described by upstream. Do not assume the main checkpoint includes
  all runtime files.
- SAM2: the official checkpoint URL in the lock file.
- MANO: obtain the asset directly from its provider under the applicable license.
  Do not commit it or redistribute a copy inside a demo/source archive.

For Hugging Face-backed stages the workflow sets `HF_HOME=models/hf` and offline
flags. Populate the complete GroundingDINO snapshot **including processor and
configuration files**, not just its weights, before running a frozen workflow:

```bash
HF_HOME="$PWD/models/hf" hf download IDEA-Research/grounding-dino-tiny \
  --revision a2bb814dd30d776dcf7e30523b00659f4f141c71
```

The optional `scripts/download_model.py` takes an official URL, expected byte
count and SHA256 for resumable downloads. It does not authorize access to a
restricted asset or replace provider terms. Verify known checkpoint hashes with
`sha256sum`; `python -m ego_sim models` only checks required-file availability.

## 6. Verify before long runs

1. Run `python -m compileall -q ego_sim scripts`, check `python -m ego_sim --help`,
   and inspect `python -m ego_sim workflow catalog`.
2. Confirm runtime imports and actual device availability in each environment.
3. Run one small inference stage on your own data before a full scene request.
4. Run `status` / `diagnose` / `next`; inspect a failed stage log before retrying.
5. Run native offscreen comparisons separately from opening a socket-based viewer.

A local rendered reference is useful for downstream training experiments but
is not proof of continuous collision freedom or dynamic grasp stability. Keep
those conclusions separate in your request and reports.

## Optional object adapters

SAM 3, SAM 3D Objects and FoundationPose require separately provisioned environments and checkpoints. Their official real-checkpoint GPU smoke tests passed on the recorded RTX PRO 6000 environment. Real desk-can segmentation, mesh generation, scale fitting, depth/pose initialization and trajectory refinement have run. Both complete candidates regressed against the frozen source baseline. The final candidate preserving mesh colors passed 28/50 common frames versus the baseline's 34/50; all twelve episodes are evaluated and the three-candidate investigation is closed. These results do not certify other installations or reconstruction quality. Keep the default stack; the new adapters remain optional. See [object adapter setup and evidence](object_model_adapters.md), [common evaluation results](../maintenance/model-convergence-20261209/candidate-appearance-evaluation-results/REPORT.md) and [third-party terms](../THIRD_PARTY_NOTICES.md). Runtime import checks support `python -m ego_sim models --runtimes runtimes.json --segmentation-backend sam3`; import checks alone do not establish GPU compatibility.
