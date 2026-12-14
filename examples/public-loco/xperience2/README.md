# Xperience 2 registered scan candidate

This recipe imports one indoor walking/phone-carry capture, registers its
independent room scan, and renders supplied 3DGS appearance in native ego and
orbit cameras. It is not RGB-only reconstruction or contact validation.
The source license is CC BY-NC 4.0.

Use `source.json` with the downloader in [the parent README](../README.md).
The pinned selection is 20 files, about 2.30 GB. It contains sparse RGB keyframes,
physical-camera calibration, mapping poses, body/hand mocap, recording points,
the independent LiDAR mesh and its Gaussian asset. Scanner RGB images are not
downloaded. The extra COLMAP archive records scanner calibration.

Install `ego-sim[captures,geometry]` in the geometry runtime. Configure the
runtime paths in `scan.json`; Gaussian rendering uses the separate CUDA runtime
described in the [appearance recipe](../egohumanoid/README.md#gaussian-background-appearance).
Run from the repo root, using new output directories:

```bash
python -m ego_sim.validation.xperience examples/public-loco/xperience2/capture.json runs/public-xperience2/capture
python -m ego_sim plan run examples/public-loco/xperience2/plan.json
python -m ego_sim demo status runs/public-xperience2/scan-demo
```

Capture import produces cameras and hands without room geometry. The plan runs
`scan.register → scan.review`, then exports a self-contained playback bundle.
Registration uses FPFH/RANSAC and robust point-to-plane ICP with a spatial
holdout. It estimates one rigid transform without scale optimization. The full
scan supplies 918,164 vertices / 1,801,401 triangles; the native visibility mesh
is explicitly decimated to 200,000 triangles. All 1,060,062 supplied Gaussians
receive the same rigid transform. References and collision geometry are unchanged.

The geometric gates remain 70% of points within 8 cm and inlier RMSE ≤ 4 cm.
The first native candidate has fit/holdout fractions 0.7064 / 0.6999, held-out
median distance 2.67 cm and P90 50.0 cm. This fails the unchanged fraction gate;
the source camera images also show local appearance mismatch and floaters.
Spatial holdout is not a separate recording. No independent recording is
available, so the result remains an unaccepted visual candidate. Phone geometry,
phone motion and contact repair are not part of this scan stage.

The initial mapping-Ply import was rejected: 288,639 of 379,679 vertices have no
surface faces, and all 109,248 triangles connect only red/blue camera glyphs.
Rendering those triangles as a room was an importer mistake, exposed by native
inspection. The capture adapter no longer imports mapping geometry. Surface
validation rejects mixed triangle/point-cloud input rather than filling it in.

The exploratory import before this guard established two other interface issues:

- The 2.1–22.0 s interval has 125 irregularly sampled RGB frames, all matched to
  mocap timestamps within 10 microseconds. Only 90 left and 87 right hand samples
  are valid; unavailable hands remain missing. The derived video retains these
  times to within one microsecond, without treating repeated playback frames as
  additional observations.
- Mapping and mocap camera poses differ: median translation 0.192 m, median
  rotation 6.25 degrees. Directly combining supplied world hands and mapping
  cameras misprojects hands onto clothing. Camera-local annotations transformed
  through fixed physical-camera extrinsics and the selected mapping pose align
  with the inspected RGB. This is input coordinate registration; it does not
  scale hand size or alter a repaired contact reference during G1 retargeting.

The adapter preserves both per-hand MANO scales. Contact preparation now selects
the acting hand's scalar and still accepts older single-scale exports. Re-running
HOT3D contact preparation with scalar and equivalent per-hand inputs preserves
all 24 prepared arrays exactly and leaves the original source unchanged. A local
right-MANO roundtrip reproduces supplied right-hand geometry to submicrometre
numerical error. Mirroring the available right model differs from the supplied
left surface by up to 4 mm; this is not a validated left-hand contact model.

Historical rejection evidence is retained under `runs/public-xperience2/input-review.json`;
exploratory `import`, `registered` and `preview` outputs are invalid scene
candidates. The new `capture` input excludes that geometry; `scan-final` binds
all captured comparison images, scan sources, code and outputs. The root plan
selects the appearance runtime from actual Gaussian assets without a second
delivery runtime setting. Its bundle is complete playback, not acceptance.

The final portable run reproduces the initial geometric metrics to floating-point
precision. Its 137-file self-contained bundle contains a 121-frame video at 6 Hz.
The 17 episode arrays and 22 full-hand arrays are unchanged by scan registration,
as are object/support/collision settings. The actual source/ego/orbit video was
inspected across six times, including local cabinet/door misalignment. The final
candidate is rejected; no registration gate was relaxed. Current regression:
127 tests run, 126 pass, one optional GPU test skipped; native Gaussian rendering
was exercised separately by this real run.

Use [EgoHumanoid](../egohumanoid/README.md) for the executed RGB-to-contact/G1 path,
or [HOT3D](../hot3d/README.md) for the calibrated hand/object contact path. Neither
is an accepted complete-world or free-grasp result.

## Contact input investigation

The selected release has sparse mapping RGB, not the continuous 30 Hz task
video. Its file inventory lists no MP4 for this capture. In cam1, the clear
phone-front image at source 0 s precedes the hand mocap by about 67 ms; the next
RGB keyframe is at 2.1 s, when the phone is mostly edge-on. Source inspection
does not establish phone dimensions, its rigid trajectory, or certain contact
throughout the selected interval. The 125-frame import has 87 valid right-hand
samples; missing samples remain missing. Camera-local hand estimates and an
independent room scan cannot replace those object observations.

The contact preparation stage now writes `input-check.json` before loading
MANO or native simulation. It checks the declared task object, the reviewed
contact interval and the same reference initialization used by preparation.
`workflow diagnose` exposes these issues and the failed operation log. No new
configuration flag is required. Input readiness does not certify collision
geometry or contact quality.

`runs/public-xperience2/contact-input-investigation/workflow-final` exercises
this failure using the existing scan candidate. Its frozen parent preserves
the first diagnostic version; the child adds the missing contact-interval
check, without changing a scientific fit configuration. No optimizer ran and
no phone pose was attached to the hand as a substitute for observations.
Continuing this capture requires synchronized views resolving the phone,
measured dimensions or an independently supported shape/pose fit, and reviewed
contact intervals. Global scan registration remains rejected and unchanged.

The old 12-episode desk PnP request, EgoHumanoid and HOT3D all pass the new input
check. Repeating HOT3D preparation preserves all 24 prepared arrays exactly;
source files remain unchanged. The current suite runs 129 tests: 128 pass and
one optional GPU test is skipped. This does not claim that these candidates'
remaining contact or reconstruction quality failures have passed.
