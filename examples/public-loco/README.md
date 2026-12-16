# Public datasets

Choose a recipe and review its data terms before downloading. Each recipe lists
the required checkpoints, runtimes and local paths.

| Recipe | Input | What you can check |
|---|---|---|
| [EgoHumanoid](egohumanoid/README.md) | One RGB recording | Camera and hand recovery, carton motion, contact and G1 reference export |
| [EgoHumanoid V2](egohumanoid-v2/README.md) | [RGB and joint angles](https://github.com/OpenDriveLab/EgoHumanoid-V2) | Fridge playback. No root or object poses in the motion files |
| [HOT3D](hot3d/README.md) | Calibrated Aria images, supplied poses and meshes | Hand and object projection, contact fitting and export |
| [Aria Digital Twin](adt/README.md) | Tutorial images, depth, cameras and poses | Registration and object motion. The sample lacks MANO meshes |
| [Xperience 2](xperience2/README.md) | Sparse RGB, motion and separate scans | LiDAR registration and 3DGS playback |

Frame splits from one recording support diagnostics only. Keep derived clips
under the same `source_sequence`. Compare candidates using the [workflow protocol](../../docs/agent_workflow.md).

## Manifest downloader

Run with Python 3.11 from the repository root. The default [manifest](source.json)
selects the Apache-2.0 EgoHumanoid human sample. Replace its path with the
manifest from your chosen recipe. Keep the [robot recordings](egohumanoid-robot-source.json)
separate from human inputs.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

manifest = json.loads(Path("examples/public-loco/source.json").read_text())
root = Path(manifest["destination"])
for item in manifest["files"]:
    path = root / item["path"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        with urlopen(item["url"], timeout=60) as source, temporary.open("wb") as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        with temporary.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
        temporary.rename(path)
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
```

## Check the carton recording

Set runtime paths in a local copy of the [runtime configuration](../contact-pipeline/runtimes.json).

```bash
python -m ego_sim inventory data/public-loco/egohumanoid/example/human/videos runs/public-loco/inventory --samples 24 --max-size 960
python -m ego_sim models --runtimes path/to/local-runtimes.json
```

Use `"interval_s": [48, 68]` and `"source_sequence": "OpenDriveLab/EgoHumanoid:human/episode_000000"`.
The [contact plan](../contact-pipeline/plan.json) supports candidate runs on one
recording. Background fusion requires independent recordings.

## Optional HOT3D checks

After the [setup and download](hot3d/README.md), run the calibration audit in
the contact environment with the licensed right-hand MANO asset. Add
`--export-scene` to produce a scene for downstream inspection.

```bash
PYTHONPATH=$PWD/third_party/hand_tracking_toolkit python -m ego_sim.validation.hot3d examples/public-loco/hot3d-audit.json runs/hot3d-audit
```

Inspect `audit.json` and the comparison images. The audit checks rectified
mesh projections and MANO conversion. Open meshes only support unsigned
distances. The following command builds convex parts with the `sim` extra.

```bash
python -m ego_sim assets build examples/public-loco/hot3d-assets.json --output runs/hot3d-assets
```
