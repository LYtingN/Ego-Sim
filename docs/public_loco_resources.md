# Public loco-manipulation inputs

Checked 2026-12-08 against publisher pages and downloadable file inventories.
Dataset availability is separate from a project's paper claims and code license.

| Resource | Useful for Ego-Sim | Public input checked | Limits |
|---|---|---|---|
| [EgoHumanoid](https://huggingface.co/datasets/OpenDriveLab/EgoHumanoid) | Human RGB reconstruction and locomotion/manipulation integration | Apache-2.0; one 1280×720 human recording, 3,101 frames at 12 Hz; 50 separate robot examples | Human sample has processed action fields, not object/contact ground truth. One recording cannot supply independent fit/validation episodes. |
| [EgoHumanoid-V2](https://github.com/OpenDriveLab/EgoHumanoid-V2) | Additional human RGB and action-alignment reference | Apache-2.0 repository; three downloaded 720p/50 Hz RGB/motion demos; fridge RGB executed through camera/hands and articulated scene playback | Motion NPZs contain 29 G1 joint angles, names and FPS, without root/world-camera/object/contact annotations. Open-door alignment and contact remain unresolved. |
| [HOT3D](https://facebookresearch.github.io/hot3d/) | Hand/object geometry and pose evaluation | Downloadable RGB Aria clips, hand/object poses, camera calibration and object models | Five-second clips are not a long-horizon locomotion benchmark. Fisheye images require calibrated rectification. Dataset-specific terms apply. |
| [Aria Digital Twin](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_digital_twin_dataset) | Calibrated cameras, metric object motion, depth and body skeleton for interface evaluation | Official public tutorial sample downloaded; 300 source frames, 99 decoded observations | Ten-second tabletop activity, not long-range walking; no MANO mesh, no body occlusion in the supplied depth, and object meshes require a separate download. Non-commercial research terms restrict redistribution. |
| [HOLD](https://github.com/rai-opensource/hold) | Human carrying/pushing motions and G1 motion comparisons | CC BY 4.0; BVH motions and retargeted G1 trajectories | Does not supply the calibrated ego RGB scene inputs required by this reconstruction pipeline. Its 80% body scaling must not be applied to our repaired contact-center XYZ. |
| [HIW-500](https://huggingface.co/datasets/BitRobot/HIW-500-LeRobot) | Robot-side whole-body mobile manipulation comparisons | CC BY 4.0; public G1 camera/state/action data | Robot grippers are not human MANO observations; this is not a substitute input for human hand recovery. |
| [Xperience 2](https://huggingface.co/datasets/ropedia-ai/Ropedia-Xperience-2) | Sparse walk-through RGB, motion estimates and separately scanned worlds | CC BY-NC 4.0; one capture plus independent LiDAR mesh / 3DGS downloaded and registered | The pinned capture has no continuous task-video file. Mapping/mocap poses differ; scan registration remains unaccepted. Phone geometry/motion and contact evidence are missing. |
| [HOI4D](https://hoi4d.github.io/) | RGB-D, scene point clouds, camera trajectories, object meshes/poses and MANO annotations | CC BY-NC 4.0; [official format instructions](https://github.com/leolyliu/HOI4D-Instructions) inspected | Not executed. Official RGB download redirected to OneDrive and returned HTTP 403 on 2026-12-08. A coherent sample must be obtained and inspected before claiming locomotion coverage or adding an adapter. |

[HumanVerse's public viewer](https://huggingface.co/spaces/lambda-humanoid/HumanVerse-500-Viewer)
contains 20 eight-second excerpts. Its README says no dataset license is specified;
the linked raw sample returned HTTP 401. It is a useful preview, not the selected
redistributable fixture. [Workhorse](https://hybridrobotics.github.io/workhorse/)
is a method reference; the checked project page did not expose a downloadable
code/data release.

## Reproduction recipes

Use the pinned manifests and [download instructions](../examples/public-loco/README.md).
Select one input route:

- [EgoHumanoid RGB](../examples/public-loco/egohumanoid/README.md): camera/hand estimation, scene assembly, contact repair and G1 task reference.
- [HOT3D calibrated](../examples/public-loco/hot3d/README.md): supplied camera, hand and object geometry; exercises contact and export independently of RGB reconstruction.
- [ADT](../examples/public-loco/adt/README.md): supplied cameras/depth/poses; RGB hand recovery remains incomplete.
- [Xperience 2 scan](../examples/public-loco/xperience2/README.md): registered external LiDAR/3DGS; not an RGB-only reconstruction result.

Recipes require their declared source files and licensed model assets. They do
not ship generated runs. Local run directories are disposable outputs, not
public download URLs. Historical experiment logs are excluded from the source
release; cleanup preserves selected demos and archived evidence.

No listed result certifies complete geometry or free-dynamics grasp execution.
The latest EgoHumanoid background reconstruction improves fitted-view coverage;
object-local silhouette reconstruction did not improve held-out views and remains
rejected. Single-recording frame splits are not independent validation videos.
Use the same frozen inputs, metrics and native image review when comparing a new
candidate; do not infer acceptance from successful export.
