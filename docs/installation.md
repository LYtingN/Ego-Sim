# Installation and model preparation

Run commands from the repository root. Linux and Python 3.11 are the current
reference platform. The workflow uses POSIX file locks; Windows is not tested.
Use an editable source checkout: source snapshots, configs and scripts live
alongside the Python package. A standalone wheel is not the supported distribution.

## 1. Lightweight tools

```bash
python3.11 -m venv .venv-map
.venv-map/bin/python -m pip install -e '.[test]'
.venv-map/bin/python -m ego_sim --help
.venv-map/bin/python -m ego_sim workflow catalog
.venv-map/bin/python -m ego_sim models
```

No checkpoint or GPU is needed. `models` reporting `ready: false` is expected
before weights are installed; the command inventories files, not neural runtime
health. Core CI uses only this installation.

## 2. Separate runtime environments

| Request key | Suggested environment | Needed for |
|---|---|---|
| `vision_python` | `.venv-map/bin/python` | CLI, video sampling, detection/segmentation, registration and mesh operations |
| `photo_python` | `.venv-pi4/bin/python` | Pi4 CUDA inference |
| `depth_python` | `.venv-moge/bin/python` | MoGe-3 depth |
| `motion_python` / `hand_python` | `.venv-hand/bin/python` | EgoHSI3R inference, MANO decode/contact fitting |
| `sim_python` | `.venv-sim/bin/python` | Native mjlab rendering and collision checks |

These paths are defaults in example JSON, relative to the request file. They are
not mandatory environment names. Update all runtime paths to actual executable
paths; do not resolve a venv Python symlink to its system interpreter. A combined
hand/sim environment must also contain the simulator dependencies needed by its
review steps. The full-hand contact `review` runs in `hand_python`.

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

**EgoHSI3R / MANO / contact.** Create `.venv-hand`; follow the pinned EgoHSI3R
requirements in isolation, using its documented Torch/TorchVision pair, then
install this project and the required mjlab/geometry dependencies. The retained
`requirements-egohsi3r.txt` lists supplemental hand dependencies, not a complete
standalone environment. Check compatibility before adding those pins. Ensure
these imports work in the selected environment:

```bash
.venv-hand/bin/python -c 'import torch, torchvision, smplx, roma, ultralytics, mujoco, mjlab, open3d, trimesh'
```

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

1. Run core contracts and inspect the operation catalog.
2. Confirm runtime imports and actual device availability in each environment.
3. Run one small inference stage on your own data before a full scene request.
4. Run `status` / `diagnose` / `next`; inspect a failed stage log before retrying.
5. Run native offscreen comparisons separately from opening a socket-based viewer.

A local rendered reference is useful for downstream training experiments but
is not proof of continuous collision freedom or dynamic grasp stability. Keep
those conclusions separate in your request and reports.
