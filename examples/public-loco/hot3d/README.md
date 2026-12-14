# HOT3D source-to-contact reproduction

This recipe rebuilds the inspected clip from public raw files: source import →
SAM masks → seven-asset assembly → contact fitting → native video → G1 reference.
It uses supplied camera, object and hand annotations. It is a calibrated contact
fixture, not RGB reconstruction or a locomotion benchmark; use
[EgoHumanoid](../README.md) for the executed walking/carrying sample.

## CPU setup from a fresh checkout

Run these commands from the repository root on Linux with the [quick start](../../../README.md#快速开始) system libraries and uv. Review the [HOT3D terms](https://www.projectaria.com/datasets/hot3d/license/) and [upstream licenses](../../../THIRD_PARTY_NOTICES.md) before downloading. Request [MANO](https://mano.is.tue.mpg.de/) separately and place the licensed right-hand model in `models/mano/MANO_RIGHT.pkl`. If you have the synthetic environment, inspect missing items immediately, before installing either extra environment or downloading any data.

```bash
.venv-sim/bin/python -m ego_sim models --preflight public
```

Exit code 1 lists missing items. Without MANO access you can stop here and defer both environments, upstream checkouts, data and weights. If starting directly at this tier, use the same command with `.venv-map/bin/python` after the two installs below.

These names match [the runtime profile](../runtimes.json). The second environment includes `captures` to match the clean public-adapter setup. HOT3D uses PyAV from the geometry extra. The additional HDF5 and PLY readers are for other adapters and are optional for this clip. EgoHSI3R, Pi4 and MoGe are unnecessary here.

```bash
uv venv --python 3.11 .venv-map
uv venv --python 3.11 .venv-interaction-cpu
uv pip install --python .venv-map/bin/python --torch-backend cpu -e '.[geometry]' torch torchvision setuptools wheel
uv pip install --python .venv-interaction-cpu/bin/python --torch-backend cpu -e '.[contact,captures]' torch torchvision
git clone https://github.com/facebookresearch/hand_tracking_toolkit third_party/hand_tracking_toolkit
git -C third_party/hand_tracking_toolkit checkout --detach 1aed9608616f62b6468c9c1a1042d60e9c210c70
.venv-map/bin/python - <<'PY'
import hashlib, json, shutil, subprocess
from pathlib import Path
from urllib.request import urlopen

lock = json.loads(Path("third_party.lock.json").read_text())
for name in ("DexAgent", "sam2"):
    dest = Path("third_party") / name
    subprocess.run(["git", "clone", lock[name]["url"], dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "--detach", lock[name]["commit"]], check=True)
manifest = json.loads(Path("examples/public-loco/hot3d-source.json").read_text())
inputs = [(Path(manifest["destination"]) / f["path"], f["url"], f["sha256"]) for f in manifest["files"]]
inputs.append((Path("models/sam2/sam2.1_hiera_tiny.pt"), lock["sam2"]["checkpoint"], None))
for path, url, digest in inputs:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path if path.exists() else path.with_suffix(path.suffix + ".partial")
    if tmp != path:
        with urlopen(url, timeout=120) as source, tmp.open("wb") as target:
            shutil.copyfileobj(source, target)
    with tmp.open("rb") as stream:
        if digest and hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Bad digest for {tmp}")
    if tmp != path:
        tmp.rename(path)
PY
SAM2_BUILD_CUDA=0 uv pip install --python .venv-map/bin/python --no-build-isolation -e third_party/sam2
.venv-map/bin/python -m ego_sim models --preflight public
```

The eight data files have pinned SHA256 digests. For SAM2 the lock supplies the publisher URL only. Check all four preflight rows before continuing. The decoder is loaded on PYTHONPATH for the import command below. The expected result is a delivered candidate with failed quality checks.

Use a fresh `runs/public-hot3d` directory. Import all 150 source frames, preserving
their camera/object poses and timestamps, and generate source-bound review masks:

```bash
PYTHONPATH=$PWD/third_party/hand_tracking_toolkit \
  .venv-interaction-cpu/bin/python -m ego_sim.validation.hot3d \
  examples/public-loco/hot3d-audit.json runs/public-hot3d/source --export-scene
mkdir runs/public-hot3d/segmentation
ln -s ../source/review-inputs/images runs/public-hot3d/segmentation/images
.venv-map/bin/python -m ego_sim.perception.segmentation segment \
  runs/public-hot3d/segmentation examples/public-loco/hot3d/segmentation.json
```

Inspect `source/comparison.jpg`, the captured frames and
`segmentation/segmentation.jpg`. The prompt JSON binds six exact source images.
Published amodal/modal masks and hand boxes supply object and foreground masks;
SAM supplies the table, glasses and selected arm masks. Arm predictions at frames
30, 60 and 149 were rejected and remain unused. `assembly.json` lists every
evaluated target and ignore mask; multiple ignore masks are combined at evaluation
time, with all source hashes retained. No manually merged mask file is needed.

The table is a completion prior, six objects are supplied scans, and the vase
moves independently. The left UmeTrack surface is visual only; the right MANO
reference is canonical. `events.json` records inspected source-frame brackets,
including contact continuing at clip end. It does not invent a release or lift.

Build and deliver through the normal root plan:

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export PYOPENGL_PLATFORM=egl MPLCONFIGDIR=/tmp/ego-mpl WARP_CACHE_PATH=/tmp/ego-warp
.venv-map/bin/python -m ego_sim plan run examples/public-loco/hot3d/plan.json
.venv-map/bin/python -m ego_sim plan status examples/public-loco/hot3d/plan.json
.venv-map/bin/python -m ego_sim demo status runs/public-hot3d/demo
.venv-map/bin/python -m ego_sim retarget status runs/public-hot3d/g1-references/clip
```

The plan builds collision parts directly from raw GLBs, binds its assembly output
to contact preparation, and generates the gallery request. Its output is
`runs/public-hot3d/demo/movies/clip.mp4`, containing source, ego and orbit views.
The same plan exports `g1-references/clip` from the verified demo, with head
disabled. No separate G1 request or manual scene path is needed. G1 export covers
only the repaired interval and preserves its grasp center;
fingers and whole-body control are outside this check.

Execution and delivery should complete, while quality acceptance stays false.
Expected failures include table/glasses/mouse silhouettes, contact slip, unavailable
signed penetration for the open visual scan, and no independent recording.
The recipe reproduces the final scientific configuration (candidate 3/3); do not
relax its thresholds or add another fitting candidate to make it pass. Inspect
native comparison images before submitting a hash-bound workflow review. See
[results and remaining evidence](../../../docs/public_loco_resources.md).

For a changed configuration, use a fresh fork according to the
[workflow protocol](../../../docs/agent_workflow.md). Do not overwrite frozen
requests, masks or source evidence. Raw data, weights and generated runs are not
distributed in this example.

## Clean CPU source installation check

The source archive was unpacked outside the working checkout and installed in a
fresh Python 3.11 environment without inherited site-packages. The tested path
is the CPU `contact` installation in [installation.md](../../../docs/installation.md),
with `captures` added for the public input adapters. Licensed MANO weights, public
raw data and pinned publisher/DexAgent source checkouts were reused as explicit
external inputs. This does not verify clean neural RGB inference installation.

`runs/public-hot3d/clean-runtime` contains the fresh 150-frame import, seven-asset
rebuild, contact fit, native review, self-contained demo and G1 reference. The
import reproduces all 45 camera/hand/object arrays, 150 JPEGs and the source video
exactly. The six reviewed PNGs also match, so the existing SAM masks and event
evidence were reused by source identity; SAM inference was not rerun. Asset
construction was interrupted once and explicitly retried after the writer lock
released; both attempt logs remain available.

All 35 instance IoUs and all contact metrics match the prior candidate. The 24
prepared arrays, 221 geometry arrays and 19 repaired-reference arrays are exact
matches. The 169-file bundle is self-contained; G1 export has 90 valid frames and
zero grasp-center alignment error. Quality acceptance stays false for the same
documented failures. Inspect `demo/movies/clip.mp4` and `installation-evidence/`.

The clean contact environment runs 129 tests (127 pass, two optional tests skip).
The smaller geometry/capture CI environment runs the same suite (122 pass, seven
optional tests skip). Native contact/rendering was exercised separately by this
real run. Both execute the unpacked source distribution, including the shipped
recipe documentation.
