# Third-party code and assets

The root MIT license covers original Ego Sim code and documentation. It does
not relicense external repositories, checkpoints, datasets, MANO assets, or
third-party portions identified below. The source release excludes `third_party/`,
`models/`, private captures, reconstructed demo assets and run history.

## Material included in this source release

| Material | Attribution and terms |
|---|---|
| `ego_sim/contactopt_kernel.py` | Adapts the capsule-distance/contact mapping from Facebook Research ContactOpt. Copyright Facebook, Inc. and its affiliates; MIT. Full notice in [licenses/ContactOpt/LICENSE](licenses/ContactOpt/LICENSE). |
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
| DexAgent | Geometry export and penetration helpers | [Upstream](https://github.com/dexagent1/DexAgent), MIT in the pinned checkout. The full DexAgent agent pipeline is not integrated. |
| ContactOpt | Analytic contact formulation | [Upstream](https://github.com/facebookresearch/ContactOpt), MIT; included adapter attributed above. |
| MANO | Parametric hand geometry | [Official license](https://mano.is.tue.mpg.de/license.html). Obtain licensed model files from the provider. They are not included or automatically downloaded. |
| mjlab / MuJoCo / CoACD | Simulation, native rendering, collision decomposition | Install from their official distributions and retain their own license notices. |

CPF and HOMan inform the regional contact and joint-fitting objectives. This
project does not distribute their pretrained systems or claim a complete
reproduction. The research index
[agent-real2sim2real](https://github.com/YanjieZe/agent-real2sim2real) is background
reading, not an executable dependency or an upstream code fork.

An MIT license for the orchestration code does not make the complete model stack
unrestricted for commercial use. A different deployment must satisfy the terms
of every separately selected component.
