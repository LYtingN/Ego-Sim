# EgoHumanoid public input smoke test

`source.json` pins the official Apache-2.0 human sample, including video and
metadata checksums. This is one source recording, not a complete independently
validated scene dataset. Resource selection and limitations are in
[public_loco_resources.md](../../docs/public_loco_resources.md).

The [EgoHumanoid recipe](egohumanoid/README.md) supplies relative requests,
source-frame selections and reviewed prompts/events for the RGB carrying path.
The [Xperience 2 recipe](xperience2/README.md) adds a third capture with synchronized
hands/cameras, rigid scan registration and native supplied-3DGS playback.

Download only this sample from the repository root:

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

Inspect the original recording, including the 48–68 second carton-carry interval:

```bash
python -m ego_sim inventory data/public-loco/egohumanoid/example/human/videos runs/public-loco/inventory --samples 24 --max-size 960
python -m ego_sim models --runtimes examples/contact-pipeline/runtimes.json
```

Configure real runtime paths before the second command. Preserve original source
times when selecting an inference interval: `"interval_s": [48, 68]` in the video
entry. Use `"source_sequence": "OpenDriveLab/EgoHumanoid:human/episode_000000"`
for any derived clips. Its human action arrays do not establish measured robot
contact or a calibrated scene, and robot episodes must not substitute for human
MANO evidence.

Use the existing [contact pipeline](../contact-pipeline/plan.json) for stage
bindings. The root plan's `mode: "candidate"` propagates to new stage requests;
task/contact candidates can execute this one recording, while independent
acceptance remains unavailable. The multi-video background bootstrap still
requires independent same-scene inputs; for this sample the executed route used
photo/motion candidates followed by asset assembly.

The public run reached contact fitting, G1 reference export and native video.
It did **not** pass reconstruction/contact acceptance: missing geometry,
penetration, slip and silhouette regression are recorded in the
[EgoHumanoid recipe](egohumanoid/README.md).
Event annotations and reviewed occlusion prompts bind to source images; they
are not supplied by the dataset action arrays. See the
[workflow protocol](../../docs/agent_workflow.md) for these interfaces.
No separate dataset-specific reconstruction script is needed.

`egohumanoid-robot-source.json` uses the same downloader for three independent
robot recordings (episodes 0, 24 and 49). They are optional static-background
evidence, not human MANO inputs. The nine-view registration trial failed against
the human photo map. Keep the [robot manifest](egohumanoid-robot-source.json)
separate from the human source.

Root plans can now declare delivery without a second gallery request or a
repeated runtime path:

```json
{
  "delivery": {
    "preview": "preview",
    "bundle": "demo",
    "render": {"width": 640, "fps": 10}
  }
}
```

Paths are relative to the plan. The final required stage supplies its verified
scene, contact/hand review and simulation runtime; the plan supplies all episode
IDs. The generated request is frozen beside the output. Existing explicit
delivery requests still work and must match their declared upstream. Delivery
can complete for a rejected candidate without making the plan ready for use.

## Calibrated HOT3D check

The [complete HOT3D recipe](hot3d/README.md) includes portable requests, reviewed
prompts and event evidence for raw import, assembly, contact, delivery and G1
reference export. It does not depend on a maintainer's previous run.

Use `hot3d-source.json` with the downloader above to obtain one official training
clip and its six scanned objects. HOT3D's dataset terms are separate from the
toolkit license. This check uses supplied camera/object/hand annotations, not
RGB inference, and does not supply a ground-truth contact label or full room.

In the contact runtime, with the separately licensed MANO_RIGHT asset installed:

```bash
git clone https://github.com/facebookresearch/hand_tracking_toolkit third_party/hand_tracking_toolkit
git -C third_party/hand_tracking_toolkit checkout 1aed9608616f62b6468c9c1a1042d60e9c210c70
PYTHONPATH=$PWD/third_party/hand_tracking_toolkit python -m ego_sim.validation.hot3d examples/public-loco/hot3d-audit.json runs/hot3d-audit
```

Add `--export-scene` to produce `runs/hot3d-audit/scene` in the existing scene
and full-hand formats. It retains source timestamps, camera/object poses, native
right MANO geometry and shape; the unavailable left MANO reference remains missing. The
camera is only a head proxy. `source.mp4` is a rectified viewing copy; captured
JPEGs and the original nanosecond timestamps remain the observation evidence.
The object starts without geometry: use the normal assembly request to attach
the downloaded mesh without replacing its supplied trajectory.

When the clip provides UmeTrack shape/pose annotations, its left-hand surface is
also exported as `visual_left_vertices` and `visual_left_faces`. This uses the
publisher's decoder and its own topology, not a mirrored MANO_RIGHT model.
It supplies native visual occlusion only: left MANO joints/rotations remain
missing, and contact optimization and G1 targets do not consume this surface.

The example's `scene_object_ids` also exports `object_pose_1`, `object_pose_16`,
`object_pose_23`, `object_pose_28` and `object_pose_31` into `episode.npz`.
They share the original timestamps and world frame. In this clip the vase (16)
moves independently of the primary mug (8). Attach its asset through
`assembly.episodes.clip.moving` with
`{"name":"vase","asset":"vase","trajectory":"object_pose_16"}`.
The holder, glasses, keyboard and mouse were observed stationary; their static
placements can use the corresponding source poses. This classification is
specific to the inspected clip, not inferred from object IDs.

Leave `surface_contact.collision_geom_prefixes` absent to include enabled scene
obstacles automatically. Moving collision parts retain their source motion in
optimization and review. Neither known poses nor a successful replay establishes
independent scene or grasp accuracy. The raw export still contains no table or
room; these need separate observed geometry or explicitly declared priors.

The exported `object-observations/masks.npz` contains rendered amodal annotations,
not measured contact or SAM2 visible masks. Source-code snapshots accompany the
audit/export so later code edits do not invalidate frozen data. Changed raw
inputs, captured images or snapshots still fail dependency checks.

For a source-initialized contact diagnostic, use the existing contact request
with `initialization: "source"`, `hand_evidence: "cached_full_hand"` and
`contact_prior: "nearest_surface"`. Source-reviewed events remain required;
unknown support/release events must stay unknown. A calibrated fixed-object
experiment can set `max_object_shift_m: 0`, omit `joint_fit`, and preserve the
grasp center. It then needs no object-observation path for hand-image review.
After the contact workflow, a gallery request needs only `workflow_run`, selected
episodes and render settings; it resolves and verifies the scene/review itself.

The resulting episode also works with `retarget export`: use the existing
[G1 request](../../configs/g1-retarget.example.json), point `scene` at its `mjlab`
directory and keep `include_head: false`. Source-initialized contact needs no
task stage or placeholder `source-reference.npz`. Only the repaired interval is
exported; missing left MANO remains an invalid robot target even when its
UmeTrack surface is rendered. The export checks grasp-center geometry, not
Dex3 contact or whole-body feasibility.

The audit rectifies RGB and masks with the publisher's fisheye model, compares
known mesh projections to amodal masks, and checks native PCA MANO against the
existing rotation/wrist interface. Output includes source-bound observations,
comparison images and `audit.json`. The source mesh stays unchanged; open meshes
only provide unsigned distances. This diagnostic does not replace the workflow's
scene/contact acceptance or the EgoHumanoid locomotion test.

The same downloaded mesh can enter the normal asset builder directly, in a
runtime with the `sim` extra (including CoACD):

```bash
python -m ego_sim assets build examples/public-loco/hot3d-assets.json --output runs/hot3d-assets
```

This preserves the metre-scale visual mesh and builds separate convex collision
parts. The open scan does not become a certified closed visual surface; generated
collision volume remains an approximation. An assembly request can use the same
asset entry without a separate conversion command.
