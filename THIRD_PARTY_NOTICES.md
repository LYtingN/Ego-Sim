# Third-party code and assets

The root MIT license covers original Ego Sim code and documentation. It does
not relicense external repositories, checkpoints, datasets, MANO assets, or
third-party portions identified below. The source release excludes `third_party/`,
`models/`, raw private captures, complete reconstructed scene bundles and run history.

The repository also contains [edited demonstration media](docs/demos/README.md).
The chair transfer is an authorized project recording for display. The original footage and generated scene bundles remain local.
The other clips and animations have separate source terms, including the HOT3D
terms for sequence, hand and model data. The code license does not apply to the media.

## Material included in this source release

| Material | Attribution and terms |
|---|---|
| `ego_sim/contact/geometry.py::capsule_contact` | Adapts the capsule-distance/contact mapping from Facebook Research ContactOpt. Copyright Facebook, Inc. and its affiliates; MIT. Full notice in [licenses/ContactOpt/LICENSE](licenses/ContactOpt/LICENSE). |
| `licenses/ContactOpt/INTEGRATION.json` | Records the adapter's scope and provenance limitations. No verified upstream commit is claimed and no DeepContact checkpoint is included. |
| `patches/moge-v3-lazy-refiner.patch` | A small patch to the external MoGe checkout. The upstream license/embedded notices are preserved in [licenses/MoGe/LICENSE](licenses/MoGe/LICENSE). |
| `patches/egohsi3r-import-guard.patch` | Indentation correction for a main-guarded example in the external EgoHSI3R checkout. The upstream project does not have a top-level LICENSE in the pinned local checkout. This patch is not a license grant for that project or its incorporated code. |

## Separately installed components

Versions, revisions, checkpoint hashes and patch paths are recorded in
[third_party.lock.json](third_party.lock.json). This is a provenance inventory,
not a complete transitive dependency or CUDA environment lock.

| Component | Use here | License boundary / official source |
|---|---|---|
| Pi4 | Unordered-photo geometry inference | Code and model weights at the pinned revision use CC BY-NC 4.0; they are not redistributed. See [code license](https://github.com/yyfz/Pi4/blob/32dfbea9ce6268ea17446208a804710df9475c32/LICENSE) and [model license](https://github.com/yyfz/Pi4/blob/32dfbea9ce6268ea17446208a804710df9475c32/LICENSE_MODEL). |
| MoGe | Keyframe depth | Consult the [upstream license](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/LICENSE) and model card; included components retain their notices. |
| EgoHSI3R | Camera and hand inference | [Upstream](https://github.com/pmz-enterprise/egohsi3r) incorporates other projects and assets. No blanket permissive license is inferred from public availability. Obtain and review its code/weight terms separately. |
| GroundingDINO | Text-conditioned detection | [Model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny); use via Transformers. |
| SAM2 | Segmentation and tracking | [Upstream](https://github.com/facebookresearch/sam2), Apache-2.0 for the main code; separately supplied datasets/components have their own terms. |
| SAM 3 | Optional text/visual segmentation and video tracking | [SAM License](https://github.com/facebookresearch/sam3/blob/931158ed160467ef343b345a2e7d6a413d61ac45/LICENSE). Gated weights require separately approved access; neither code nor weights are included. |
| SAM 3D Objects | Optional completion-prior mesh generation | [SAM License](https://github.com/facebookresearch/sam-3d-objects/blob/f91db411c50efee93d8db7aeb323885650f6f722/LICENSE). External checkout and gated weights are installed separately. Generated geometry is not observed or metrically calibrated evidence. |
| FoundationPose | Optional mesh pose initialization | [NVIDIA license, section 3.3](https://github.com/NVlabs/FoundationPose/blob/a1b694b83e633c2cb6115b9063d940a687759392/LICENSE) limits use to non-commercial research/evaluation. This repository provides interface calls only and includes no FoundationPose code or weights. The adapter requires explicit use confirmation before loading the external estimator. |
| DexAgent | Geometry export and penetration helpers | [Upstream](https://github.com/dexagent1/DexAgent), MIT in the pinned checkout. The full DexAgent agent pipeline is not integrated. |
| ContactOpt | Analytic contact formulation | [Upstream](https://github.com/facebookresearch/ContactOpt), MIT; included adapter attributed above. |
| MANO | Parametric hand geometry | [Official license](https://mano.is.tue.mpg.de/license.html). Obtain licensed model files from the provider. They are not included or automatically downloaded. |
| SMPL-X software | MANO decoding and differentiable geometry in the optional `contact` installation | [Software terms](https://github.com/vchoutas/smplx/blob/main/LICENSE) cover non-commercial scientific research; installed separately from PyPI. Model weights are separate licensed inputs. |
| Hand Tracking Toolkit / HOT3D | Optional calibrated camera and MANO interface audit | [Toolkit](https://github.com/facebookresearch/hand_tracking_toolkit) is Apache-2.0. [HOT3D data](https://facebookresearch.github.io/hot3d/) has separate dataset terms; raw clips and mesh files are obtained separately. The README includes edited views. |
| Ropedia Xperience 2 | Optional synchronized capture input audit | [Dataset](https://huggingface.co/datasets/ropedia-ai/Ropedia-Xperience-2), CC BY-NC 4.0. Images, motion and scene assets are downloaded separately and are not included in the source release. |
| mjlab / MuJoCo / CoACD | Simulation, native rendering, collision decomposition | Install from their official distributions and retain their own license notices. |
| gsplat | Optional Gaussian background appearance fitting and rendering | [Upstream](https://github.com/nerfstudio-project/gsplat), Apache-2.0. Version 1.5.3 is installed separately; CUDA and PyTorch retain their own terms. |

CPF and HOMan inform the regional contact and joint-fitting objectives. This
project does not distribute their pretrained systems or claim a complete
reproduction. The research index
[agent-real2sim2real](https://github.com/YanjieZe/agent-real2sim2real) is background
reading, not an executable dependency or an upstream code fork.

An MIT license for the orchestration code does not make the complete model stack
unrestricted for commercial use. A different deployment must satisfy the terms
of every separately selected component.
